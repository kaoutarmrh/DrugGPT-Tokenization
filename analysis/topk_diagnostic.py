import argparse, glob, json, os, pickle, random, re, sys
import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F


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
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        wei = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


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
        B, T = idx.shape
        x = (self.token_embedding_table(idx)
             + self.position_embedding_table(torch.arange(T, device=idx.device)))
        x = self.ln_f(self.blocks(x))
        return self.lm_head(x), None


ATOM_LEVEL_PATTERN = re.compile(
    r"(\[[^\]]+\]"
    r"|Br|Cl|Si|Se|se|As|Te|te|Sb|Sn|Mg|Zn|Ca|Na|Li"
    r"|@@|@"
    r"|%[0-9]{2}"
    r"|.)")


def from_pickle(path):
    """Return (sos, eos) from a saved tokenizer (.pkl or .pt), or None."""
    try:
        if path.lower().endswith('.pt'):
            try:
                d = torch.load(path, map_location='cpu', weights_only=False)
            except TypeError:
                d = torch.load(path, map_location='cpu')
        else:
            d = pickle.load(open(path, 'rb'))
    except Exception:
        return None
    if hasattr(d, 'stoi') and isinstance(getattr(d, 'stoi'), dict):
        s = d.stoi                                   # a pickled tokenizer object
        if '<' in s and '>' in s:
            return s['<'], s['>']
    if hasattr(d, 'fragment_to_idx'):
        f = d.fragment_to_idx
        if '<START>' in f and '<END>' in f:
            return f['<START>'], f['<END>']
    if not isinstance(d, dict):
        return None
    if 'fragment_to_idx' in d:                       # BRICS style
        f = d['fragment_to_idx']
        if '<START>' in f and '<END>' in f:
            return f['<START>'], f['<END>']
    if isinstance(d.get('stoi'), dict):              # k-mer, SELFIES, DeepSMILES, AIS, FG
        s = d['stoi']
        if '<' in s and '>' in s:
            return s['<'], s['>']
    v = d.get('vocab')                               # BPE, SPE
    if isinstance(v, (list, tuple)) and '<' in v and '>' in v:
        return v.index('<'), v.index('>')
    if isinstance(v, dict) and '<' in v and '>' in v:
        return v['<'], v['>']
    return None


def from_corpus(corpus, mode):
    """Rebuild the vocabulary for character-level or atom-level, memory-light."""
    text = open(corpus, encoding='utf-8', errors='ignore').read()
    if mode == 'char':
        toks = sorted(set(text))
    else:
        seen = set()
        for mol in text.split('>'):                  # molecule boundary, safe to split on
            if mol:
                seen.update(ATOM_LEVEL_PATTERN.findall(mol + '>'))
        toks = sorted(seen)
    stoi = {t: i for i, t in enumerate(toks)}
    if '<' not in stoi or '>' not in stoi:
        return None, len(toks)
    return (stoi['<'], stoi['>']), len(toks)


# ----------------------------------------------------------- the diagnostic
@torch.no_grad()
def diagnose(model, sos, eos, V, n_seq, max_len, seed):
    random.seed(seed); torch.manual_seed(seed)
    model.eval()
    m30, m100, n95, n99 = [], [], [], []
    for _ in range(n_seq):
        idx = torch.tensor([[sos]], dtype=torch.long, device=device)
        temp = random.uniform(0.7, 1.2)             
        for _ in range(max_len):
            logits, _ = model(idx[:, -block_size:])
            probs = F.softmax(logits[:, -1, :] / temp, dim=-1)
            sp, si = torch.sort(probs, descending=True, dim=-1)
            cum = torch.cumsum(sp, dim=-1)[0]
            m30.append(float(cum[min(29, cum.numel() - 1)]))
            m100.append(float(cum[min(99, cum.numel() - 1)]))
            n95.append(int((cum < 0.95).sum().item()) + 1)
            n99.append(int((cum < 0.99).sum().item()) + 1)
            nxt = si.gather(-1, torch.multinomial(sp, 1))     
            if nxt.item() == eos:
                break
            idx = torch.cat((idx, nxt), dim=1)
    n95 = np.array(n95); n99 = np.array(n99)
    return dict(vocab=V, steps=int(n95.size),
                mass_top30=float(np.mean(m30)), mass_top30_p5=float(np.percentile(m30, 5)),
                mass_top100=float(np.mean(m100)),
                nuc95_mean=float(n95.mean()), nuc95_median=float(np.median(n95)),
                nuc95_p95=float(np.percentile(n95, 95)), nuc95_max=int(n95.max()),
                nuc99_mean=float(n99.mean()), nuc99_p95=float(np.percentile(n99, 95)),
                frac_above_30=float((n95 > 30).mean()),
                frac_above_100=float((n95 > 100).mean()))


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True, help='folder containing the per-condition subfolders')
    ap.add_argument('--corpus', default=None, help='data_for_generation_mol.txt (char/atom only)')
    ap.add_argument('--n-seq', type=int, default=40)
    ap.add_argument('--max-len', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default='topk_diagnostic.json')
    a = ap.parse_args()

    global vocab_size
    ckpts = [p for p in sorted(glob.glob(os.path.join(a.root, '**', '*.pt'), recursive=True))
             if 'tokenizer' not in os.path.basename(p).lower()]
    if not ckpts:
        sys.exit(f'no .pt checkpoints found under {a.root}')
    print(f'device: {device}')
    print(f'found {len(ckpts)} checkpoint(s)\n')

    results = {}
    for ck in ckpts:
        name = re.sub(r'^drugGPT[_-]?', '', os.path.basename(ck).replace('.pt', ''))
        d = os.path.dirname(ck)
        print('=' * 78)
        print(f'{name}   ({ck})')
        try:
            try:
                obj = torch.load(ck, map_location='cpu', weights_only=False)
            except TypeError:                       # torch < 1.13 has no weights_only
                obj = torch.load(ck, map_location='cpu')
        except Exception as e:
            print(f'  ! could not load: {e}'); continue
        sd = obj['model_state_dict'] if isinstance(obj, dict) and 'model_state_dict' in obj else obj
        key = 'token_embedding_table.weight'
        if key not in sd:
            print(f'  ! no {key} in checkpoint; keys: {list(sd)[:4]}'); continue
        V = sd[key].shape[0]

        # --- resolve SOS / EOS
        se = None
        cands = sorted(glob.glob(os.path.join(d, '*.pkl')))
        cands += [p for p in sorted(glob.glob(os.path.join(d, '*.pt')))
                  if 'tokenizer' in os.path.basename(p).lower()]
        for p in cands:
            se = from_pickle(p)
            if se:
                print(f'  tokens from {os.path.basename(p)}'); break
        if se is None:
            low = name.lower()
            mode = 'char' if 'char' in low else ('atom' if low.startswith('atom_') or low == 'atom-level' else None)
            if mode and a.corpus and os.path.exists(a.corpus):
                print(f'  rebuilding {mode}-level vocabulary from the corpus ...')
                se, nv = from_corpus(a.corpus, mode)
                if se and nv != V:
                    print(f'  ! rebuilt |V|={nv} but checkpoint says {V}; skipping')
                    se = None
            if se is None:
                print('  ! could not resolve START/END — skipping (pass --corpus, or add the pickle)')
                continue
        sos, eos = se
        print(f'  |V| = {V:,}   SOS = {sos}   EOS = {eos}')

        vocab_size = V
        model = DrugGPT().to(device)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            print(f'  ! missing weights: {list(missing)[:4]}')
        r = diagnose(model, sos, eos, V, a.n_seq, a.max_len, a.seed)
        results[name] = r
        print(f'  steps measured                        : {r["steps"]:,}')
        print(f'  mass captured by top-30               : {r["mass_top30"]*100:.3f}%'
              f'   (5th pct {r["mass_top30_p5"]*100:.2f}%)')
        print(f'  mass captured by top-100              : {r["mass_top100"]*100:.3f}%')
        print(f'  tokens for 95% of mass                : mean {r["nuc95_mean"]:.1f}'
              f'  median {r["nuc95_median"]:.0f}  95th pct {r["nuc95_p95"]:.0f}'
              f'  max {r["nuc95_max"]}')
        print(f'  tokens for 99% of mass                : mean {r["nuc99_mean"]:.1f}'
              f'  95th pct {r["nuc99_p95"]:.0f}')
        print(f'  steps needing >30 tokens for 95% mass : {r["frac_above_30"]*100:.2f}%   <-- decisive')
        print(f'  steps needing >100 tokens             : {r["frac_above_100"]*100:.2f}%')
        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

    if results:
        print('\n' + '=' * 96)
        print('SUMMARY')
        print('=' * 96)
        print(f'{"condition":20s}{"|V|":>9s}{"top-30 mass":>13s}{"95% mass in":>13s}'
              f'{"max":>7s}{">30 tok":>10s}{">100 tok":>10s}')
        for k, r in sorted(results.items(), key=lambda kv: kv[1]['vocab']):
            print(f'{k:20s}{r["vocab"]:9,}{r["mass_top30"]*100:12.3f}%'
                  f'{r["nuc95_mean"]:12.1f}{r["nuc95_max"]:7d}'
                  f'{r["frac_above_30"]*100:9.2f}%{r["frac_above_100"]*100:9.2f}%')
        json.dump(results, open(a.out, 'w'), indent=1)
        print(f'\nwrote {a.out}')


if __name__ == '__main__':
    main()
