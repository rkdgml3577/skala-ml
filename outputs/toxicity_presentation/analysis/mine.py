# Morgan 조각 전수 마이닝 — 데이터가 직접 말하는 부분구조
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import fisher_exact
from collections import defaultdict
RDLogger.DisableLog("rdApp.*")

ROOT="/Users/rkdgml/workspace/skala-ml"
df=pd.read_csv(f"{ROOT}/train.csv", usecols=["SMILES","label"])
mols=[Chem.MolFromSmiles(s) for s in df.SMILES]
y=(df.label.values==0).astype(int); N=len(mols); base=y.mean()

def bh(p):
    p=np.asarray(p); o=np.argsort(p); q=np.empty_like(p)
    q[o]=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    return np.minimum(q,1)

# 반지름 0~2 비해시 Morgan 조각 수집 + 사람이 읽을 SMILES 복원
present=defaultdict(set); example={}
for i,m in enumerate(mols):
    if m is None: continue
    bi={}
    rdMolDescriptors.GetMorganFingerprint(m,2,bitInfo=bi)
    for fid,envs in bi.items():
        present[fid].add(i)
        if fid not in example:
            a,r=envs[0]
            if r==0: example[fid]=(m.GetAtomWithIdx(a).GetSymbol(), r)
            else:
                env=Chem.FindAtomEnvironmentOfRadiusN(m,r,a)
                atoms=set([a])
                for b in env: atoms.update([m.GetBondWithIdx(b).GetBeginAtomIdx(), m.GetBondWithIdx(b).GetEndAtomIdx()])
                example[fid]=(Chem.MolFragmentToSmiles(m,atomsToUse=list(atoms),bondsToUse=env,canonical=True), r)
print(f"고유 Morgan 조각 {len(present):,}개 (반지름 0-2)")

MIN=60
rows=[]
for fid,idx in present.items():
    n=len(idx)
    if n<MIN or n>N-MIN: continue
    hit=np.zeros(N,bool); hit[list(idx)]=True
    tin=int(y[hit].sum()); rin=tin/n; rout=y[~hit].mean()
    p=fisher_exact([[tin,n-tin],[int(y[~hit].sum()),int((~hit).sum())-int(y[~hit].sum())]])[1]
    rows.append((example[fid][0], example[fid][1], n, rin*100, (rin-rout)*100, p, fid))
M=pd.DataFrame(rows,columns=["조각","반지름","보유","독성%","대비%p","p","fid"])
M["q"]=bh(M.p.values)
print(f"{MIN}건 이상 등장한 조각 {len(M):,}개 중 q<0.01 로 유의한 것 {int((M.q<0.01).sum()):,}개\n")

sig=M[M.q<0.01].sort_values("대비%p",ascending=False)
# 같은 조각 SMILES 중복 제거 (가장 큰 반지름만)
def dedup(d):
    seen=set(); out=[]
    for _,r in d.iterrows():
        if r.조각 in seen: continue
        seen.add(r.조각); out.append(r)
    return pd.DataFrame(out)

print("="*96); print("독성 쪽으로 가장 강하게 쏠린 조각 (상위 18개)"); print("="*96)
print(f"{'조각 SMILES':<40}{'r':>3}{'보유':>7}{'독성%':>8}{'대비%p':>9}{'q값':>10}")
for _,r in dedup(sig).head(18).iterrows():
    print(f"{str(r.조각)[:38]:<40}{int(r.반지름):>3}{int(r.보유):>7}{r['독성%']:>8.1f}{r['대비%p']:>+9.1f}{r.q:>10.1e}")

print("\n"+"="*96); print("비독성 쪽으로 가장 강하게 쏠린 조각 (상위 18개)"); print("="*96)
print(f"{'조각 SMILES':<40}{'r':>3}{'보유':>7}{'독성%':>8}{'대비%p':>9}{'q값':>10}")
for _,r in dedup(sig.sort_values("대비%p")).head(18).iterrows():
    print(f"{str(r.조각)[:38]:<40}{int(r.반지름):>3}{int(r.보유):>7}{r['독성%']:>8.1f}{r['대비%p']:>+9.1f}{r.q:>10.1e}")

# ── 황화물(sulfide) 신호가 특정 시리즈 때문인지 점검 ──────────────
print("\n"+"="*96); print("점검: fr_sulfide(+30.5%p) 가 특정 동족 시리즈 때문인가?"); print("="*96)
SULF=Chem.MolFromSmarts("[#6][SX2][#6]")
hit=np.array([bool(m.HasSubstructMatch(SULF)) if m else False for m in mols])
sc=np.array([MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else "" for m in mols])
print(f"  티오에터 보유 {int(hit.sum()):,}건 / 독성 {y[hit].mean()*100:.1f}% (기준선 {base*100:.1f}%)")
top=pd.Series(sc[hit]).value_counts().head(5)
print("  이 중 상위 골격:")
for s,n in top.items():
    yy=y[(sc==s)]
    print(f"    n={n:<5} 독성 {yy.mean()*100:5.1f}%   {s[:58]}")
big=set(top.index[:3])
keep=hit & ~np.isin(sc,list(big))
rout=y[~hit].mean()
print(f"\n  상위 3개 골격 제외 후: 보유 {int(keep.sum()):,}건, 독성 {y[keep].mean()*100:.1f}% "
      f"(대비 {(y[keep].mean()-rout)*100:+.1f}%p)")
