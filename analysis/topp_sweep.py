import argparse, glob, json, os, pickle, random, re, statistics as stx, sys, time
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F

from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors, QED, Crippen, RDConfig
sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
import sascorer
RDLogger.DisableLog('rdApp.*')

# ----------------------------------------------------------------- Table 2
n_head, n_layer, block_size, dropout, ff_size_factor = 12, 12, 256, 0.15, 4
n_embd = n_head * 32
device = 'cuda' if torch.cuda.is_available() else 'cpu'
vocab_size = None

BINDING = ['bpe', 'spe', 'kmer', 'brics']     
BRICS_BUILD_BUDGET_S = 3.0                    


# ------------------------------------------------- architecture 
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)
        self.head_size = head_size

    def forward(self, x):
        k, q, v = self.key(x), self.query(x), self.value(x)
        T = x.shape[1]
        wei = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        return self.dropout(F.softmax(wei, dim=-1)) @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(torch.cat([h(x) for h in self.heads], dim=-1)))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, ff_size_factor * n_embd), nn.GELU(),
            nn.Linear(ff_size_factor * n_embd, n_embd), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class DrugGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        T = idx.shape[1]
        x = (self.token_embedding_table(idx)
             + self.position_embedding_table(torch.arange(T, device=idx.device)))
        return self.lm_head(self.ln_f(self.blocks(x))), None


# ------------------------------------------------------------- tokenizers
def load_tok(path):
    if path.lower().endswith('.pt'):
        try:
            return torch.load(path, map_location='cpu', weights_only=False)
        except TypeError:
            return torch.load(path, map_location='cpu')
    return pickle.load(open(path, 'rb'))


def build_decoder(d):
    """Return (kind, sos, eos, decode_fn, minlen) replicating each notebook."""
    if isinstance(d, dict) and 'fragment_to_idx' in d:              # BRICS
        f2i = d['fragment_to_idx']; i2f = d['idx_to_fragment']
        specials = {'<PAD>', '<START>', '<END>', '<UNK>'}

        def dec(ids):
            frags = [i2f.get(i) for i in ids]
            frags = [x for x in frags if x and x not in specials]
            if not frags:
                return None
            mols = [m for m in (Chem.MolFromSmiles(x) for x in frags) if m is not None]
            if not mols:
                return None
            t0 = time.time()
            try:
                for i, nm in enumerate(BRICS.BRICSBuild(mols)):
                    if i >= 50 or time.time() - t0 > BRICS_BUILD_BUDGET_S:
                        break
                    try:
                        Chem.SanitizeMol(nm)
                        smi = Chem.MolToSmiles(nm)
                        if '*' not in smi:
                            return smi
                    except Exception:
                        continue
            except Exception:
                return None
            return None
        return 'brics', f2i['<START>'], f2i['<END>'], dec, 3

    if isinstance(d, dict) and isinstance(d.get('itos'), dict):     # k-mer style
        itos = {int(k): v for k, v in d['itos'].items()}
        stoi = d['stoi']
        drop = {'<PAD>', '<UNK>', '<', '>'}

        def dec(ids):
            toks = [itos.get(i, '<UNK>') for i in ids]
            return ''.join(t for t in toks if t not in drop)
        return 'joinitos', stoi['<'], stoi['>'], dec, 5

    v = d.get('vocab') if isinstance(d, dict) else None             # BPE / SPE style
    if isinstance(v, dict):
        i2t = {i: t for t, i in v.items()}

        def dec(ids):
            return ''.join(i2t.get(i, '<UNK>') for i in ids).replace('<', '').replace('>', '').strip()
        return 'joinvocab', v['<'], v['>'], dec, 5
    if isinstance(v, (list, tuple)):
        i2t = {i: t for i, t in enumerate(v)}

        def dec(ids):
            return ''.join(i2t.get(i, '<UNK>') for i in ids).replace('<', '').replace('>', '').strip()
        return 'joinvocab', v.index('<'), v.index('>'), dec, 5
    return None


# ---------------------------------------------------------------- metrics
def check_validity(smi):
    """Verbatim from utils.py."""
    m = Chem.MolFromSmiles(smi, sanitize=False)
    if m is None:
        return 0
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return 0
    return 1


def props(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    mw = Descriptors.MolWt(m)
    return dict(mw=mw, qed=QED.qed(m), sa=sascorer.calculateScore(m),
                lip=int(mw <= 500 and Crippen.MolLogP(m) <= 5
                        and Descriptors.NumHDonors(m) <= 5
                        and Descriptors.NumHAcceptors(m) <= 10))


# ------------------------------------------------------- nucleus sampling
@torch.no_grad()
def gen_nucleus(model, sos, eos, top_p, temperature, max_len):
    idx = torch.tensor([[sos]], dtype=torch.long, device=device)
    sizes = []
    for _ in range(max_len):
        logits, _ = model(idx[:, -block_size:])
        probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
        sp, si = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sp, dim=-1)
        drop = (cum - sp) > top_p
        sizes.append(int((~drop).sum().item()))
        sp = sp.masked_fill(drop, 0.0)
        sp = sp / sp.sum(dim=-1, keepdim=True)
        nxt = si.gather(-1, torch.multinomial(sp, 1))
        if nxt.item() == eos:
            break
        idx = torch.cat((idx, nxt), dim=1)
    return idx[0].tolist(), sizes


def one_run(model, sos, eos, dec, minlen, top_p, n_samples, max_len):
    out, fails, nsz = [], 0, []
    for _ in range(n_samples):
        temp = random.uniform(0.7, 1.2)
        try:
            ids, sizes = gen_nucleus(model, sos, eos, top_p, temp, max_len)
            nsz.extend(sizes)
            smi = dec(ids)
            if smi and len(smi) > minlen:
                out.append(smi)
            else:
                fails += 1
        except Exception:
            fails += 1
    return out, fails, nsz


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--runs', type=int, default=10)
    ap.add_argument('--samples', type=int, default=500)
    ap.add_argument('--max-len', type=int, default=100)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--only', default=None, help='comma-separated subset, e.g. brics,bpe')
    ap.add_argument('--out', default='topp_results.json')
    a = ap.parse_args()

    global vocab_size
    want = [s.strip() for s in a.only.split(',')] if a.only else BINDING
    print(f'device: {device}   top_p: {a.top_p}   runs: {a.runs} x {a.samples}')

    print('loading novelty reference ...')
    text = open(a.corpus, encoding='utf-8', errors='ignore').read()
    training_set = set(re.findall(r'<([^<>]+)>', text))
    print(f'  {len(training_set):,} distinct training SMILES')
    del text

    ckpts = [p for p in sorted(glob.glob(os.path.join(a.root, '**', '*.pt'), recursive=True))
             if 'tokenizer' not in os.path.basename(p).lower()]

    results = {}
    for ck in ckpts:
        name = re.sub(r'^drugGPT[_-]?', '', os.path.basename(ck).replace('.pt', ''))
        if name not in want:
            continue
        d = os.path.dirname(ck)
        print('\n' + '=' * 78)
        print(f'{name}   ({ck})')

        obj = load_tok(ck)
        sd = obj['model_state_dict'] if isinstance(obj, dict) and 'model_state_dict' in obj else obj
        V = sd['token_embedding_table.weight'].shape[0]

        spec = None
        cands = sorted(glob.glob(os.path.join(d, '*.pkl')))
        cands += [p for p in sorted(glob.glob(os.path.join(d, '*.pt')))
                  if 'tokenizer' in os.path.basename(p).lower()]
        for p in cands:
            try:
                spec = build_decoder(load_tok(p))
            except Exception:
                spec = None
            if spec:
                print(f'  tokenizer: {os.path.basename(p)}  ({spec[0]})'); break
        if spec is None:
            print('  ! no usable tokenizer found — skipping'); continue
        kind, sos, eos, dec, minlen = spec
        print(f'  |V| = {V:,}   SOS = {sos}   EOS = {eos}   min length > {minlen}')

        vocab_size = V
        model = DrugGPT().to(device)
        model.load_state_dict(sd, strict=False)
        model.eval()

        random.seed(a.seed); torch.manual_seed(a.seed)
        rows, all_nsz = [], []
        for r in range(a.runs):
            t0 = time.time()
            gen, fails, nsz = one_run(model, sos, eos, dec, minlen, a.top_p,
                                      a.samples, a.max_len)
            all_nsz.extend(nsz[:20000])
            valid = [s for s in gen if check_validity(s)]
            unique = list(set(valid))
            novel = [s for s in unique if s not in training_set]
            P = [props(s) for s in novel]
            P = [p for p in P if p]
            row = dict(run=r, conversion_failures=fails,
                       n_valid=len(valid), validity=len(valid) / a.samples,
                       n_unique=len(unique), uniqueness=len(unique) / max(len(valid), 1),
                       n_novel=len(novel), novelty=len(novel) / max(len(unique), 1),
                       drug_likeness=(stx.mean(p['lip'] for p in P) if P else 0.0),
                       qed_mean=(stx.mean(p['qed'] for p in P) if P else 0.0),
                       sa_mean=(stx.mean(p['sa'] for p in P) if P else 0.0),
                       mw_mean=(stx.mean(p['mw'] for p in P) if P else 0.0))
            rows.append(row)
            print(f'  run {r+1}/{a.runs}  valid {row["validity"]*100:6.2f}%  '
                  f'uniq {row["uniqueness"]*100:6.2f}%  nov {row["novelty"]*100:6.2f}%  '
                  f'DL {row["drug_likeness"]*100:6.2f}%  MW {row["mw_mean"]:6.1f}  '
                  f'[{time.time()-t0:.0f}s]')

        def ms(k):
            v = [r[k] for r in rows]
            return stx.mean(v), (stx.pstdev(v) if len(v) > 1 else 0.0)

        summ = {k: dict(zip(('mean', 'std'), ms(k)))
                for k in ['validity', 'uniqueness', 'novelty', 'drug_likeness',
                          'qed_mean', 'sa_mean', 'mw_mean']}
        summ['mean_nucleus_size'] = dict(mean=float(np.mean(all_nsz)) if all_nsz else 0.0,
                                         std=float(np.std(all_nsz)) if all_nsz else 0.0)
        results[name] = dict(vocab=V, top_p=a.top_p, per_run=rows, summary=summ)

        print(f'  --- {name}, top_p = {a.top_p} ---')
        for k in ['validity', 'uniqueness', 'novelty', 'drug_likeness']:
            m, s = ms(k); print(f'    {k:14s} {m*100:6.2f}% +/- {s*100:.2f}')
        for k in ['qed_mean', 'sa_mean', 'mw_mean']:
            m, s = ms(k); print(f'    {k:14s} {m:7.3f} +/- {s:.3f}')
        print(f'    mean nucleus  {summ["mean_nucleus_size"]["mean"]:7.1f} tokens '
              f'({100*summ["mean_nucleus_size"]["mean"]/V:.2f}% of vocabulary)')

        del model
        if device == 'cuda':
            torch.cuda.empty_cache()
        json.dump(results, open(a.out, 'w'), indent=1)

    print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
