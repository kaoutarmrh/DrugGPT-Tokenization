import re, random, sys, os, json, signal
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS, Descriptors, QED, Crippen, RDConfig
sys.path.append(os.path.join(RDConfig.RDContribDir,'SA_Score')); import sascorer
RDLogger.DisableLog('rdApp.*')
N=int(sys.argv[1]); PER_MOL_S=3; MAX_ATT=50
class TO(Exception): pass
def _h(s,f): raise TO()
signal.signal(signal.SIGALRM,_h)
def rec(frags):
    fm=[Chem.MolFromSmiles(f) for f in frags]; fm=[m for m in fm if m]
    if not fm: return None
    try:
        for i,nm in enumerate(BRICS.BRICSBuild(fm)):
            if i>=MAX_ATT: break
            try:
                Chem.SanitizeMol(nm); s=Chem.MolToSmiles(nm)
                if '*' not in s: return s
            except Exception: continue
    except TO: raise
    except Exception: return None
    return None
def props(smi):
    m=Chem.MolFromSmiles(smi)
    if m is None: return None
    mw=Descriptors.MolWt(m)
    return dict(mw=mw,qed=QED.qed(m),sa=sascorer.calculateScore(m),heavy=m.GetNumAtoms(),
        lip=int(mw<=500 and Crippen.MolLogP(m)<=5 and Descriptors.NumHDonors(m)<=5 and Descriptors.NumHAcceptors(m)<=10))
mols=re.findall(r'<([^<>]+)>',open('chembl_extract/data_for_generation_mol.txt').read())
random.seed(2024); random.shuffle(mols)
rec_l=[]; n_tried=n_fail=n_to=n_nofrag=0
for smi in mols:
    if len(rec_l)>=N: break
    m=Chem.MolFromSmiles(smi)
    if m is None: continue
    p0=props(smi)
    if p0 is None: continue
    n_tried+=1
    try: frags=list(BRICS.BRICSDecompose(m))
    except Exception: continue
    if not frags or len(frags)<2: n_nofrag+=1; continue
    signal.alarm(PER_MOL_S)
    try: out=rec(frags)
    except TO: n_to+=1; out=None
    finally: signal.alarm(0)
    if out is None: n_fail+=1; continue
    p1=props(out)
    if p1 is None: n_fail+=1; continue
    rec_l.append(dict(orig=Chem.MolToSmiles(m),out=out,nf=len(frags),o=p0,r=p1))
print(f'attempted {n_tried}  single-fragment {n_nofrag}  returned-None {n_fail}  timed-out {n_to}  succeeded {len(rec_l)}',flush=True)
ident=sum(1 for r in rec_l if r['out']==r['orig'])
print(f'identical to original: {ident}/{len(rec_l)} = {100*ident/len(rec_l):.2f}%',flush=True)
def a(k,w): return np.array([r[w][k] for r in rec_l])
print(f'{"":16s}{"original":>12s}{"reconstructed":>15s}{"change":>10s}',flush=True)
for k,l in [('mw','MW (Da)'),('heavy','heavy atoms'),('qed','QED'),('sa','SA score'),('lip','Lipinski %')]:
    x,y=a(k,'o'),a(k,'r'); sc=100 if k=='lip' else 1
    print(f'{l:16s}{x.mean()*sc:12.3f}{y.mean()*sc:15.3f}{(y.mean()-x.mean())*sc:+10.3f}',flush=True)
print(f'smaller than original: {(a("mw","r")<a("mw","o")).mean()*100:.1f}%   median dMW {np.median(a("mw","r")-a("mw","o")):+.1f} Da',flush=True)
byn={}
for r in rec_l: byn.setdefault(r['nf'],[]).append(r)
print(f'{"frags in":>9s}{"n":>6s}{"identical%":>12s}{"mean dMW":>11s}',flush=True)
for n in sorted(byn):
    g=byn[n]
    if len(g)<15: continue
    print(f'{n:9d}{len(g):6d}{100*sum(1 for r in g if r["out"]==r["orig"])/len(g):11.1f}%{np.mean([r["r"]["mw"]-r["o"]["mw"] for r in g]):+11.1f}',flush=True)
json.dump(dict(n=len(rec_l),identical_pct=100*ident/len(rec_l),
  fail_pct=100*n_fail/max(n_tried,1),timeout=n_to,
  mw_o=float(a('mw','o').mean()),mw_r=float(a('mw','r').mean()),
  qed_o=float(a('qed','o').mean()),qed_r=float(a('qed','r').mean()),
  sa_o=float(a('sa','o').mean()),sa_r=float(a('sa','r').mean()),
  lip_o=float(a('lip','o').mean()*100),lip_r=float(a('lip','r').mean()*100)),
  open('brics_audit.json','w'),indent=1)
