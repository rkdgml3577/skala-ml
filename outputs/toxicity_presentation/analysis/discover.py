# SMILES 에서 뽑을 수 있는 모든 것으로 독성 분자의 특징 찾기
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import mannwhitneyu, fisher_exact
from sklearn.metrics import roc_auc_score
RDLogger.DisableLog("rdApp.*")
pd.set_option("display.width", 200)

ROOT = "/Users/rkdgml/workspace/skala-ml"
df = pd.read_csv(f"{ROOT}/train.csv", usecols=["SMILES","label"])
mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
y = (df.label.values == 0).astype(int)   # label 0 = 독성 → 1
N = len(mols); base = y.mean()
print(f"분자 {N:,}건 / 독성 {y.sum():,}건 ({base*100:.1f}%)\n")

def bh(p):   # Benjamini-Hochberg FDR
    p = np.asarray(p); o = np.argsort(p); q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    return np.minimum(q,1)

# ══ 1. RDKit 전체 디스크립터 (약 210개) 단변량 판별력 ══════════════
print("="*100); print("1. RDKit 전체 디스크립터 — 독성/비독성 판별력 상위"); print("="*100)
desc = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols])
desc = desc.replace([np.inf,-np.inf], np.nan).dropna(axis=1)
rows=[]
for c in desc.columns:
    v = desc[c].values
    if np.nanstd(v)==0: continue
    a = roc_auc_score(y, v)                       # 단변량 AUC
    p = mannwhitneyu(v[y==1], v[y==0]).pvalue
    rows.append((c, a, max(a,1-a), p, v[y==1].mean(), v[y==0].mean()))
D = pd.DataFrame(rows, columns=["디스크립터","AUC","판별력","p","독성평균","비독성평균"])
D["q"] = bh(D.p.values)
D = D.sort_values("판별력", ascending=False)
print(f"{'디스크립터':<26}{'단변량AUC':>10}{'독성평균':>12}{'비독성평균':>12}{'q값':>10}   방향")
for _,r in D.head(25).iterrows():
    dirn = "독성↑" if r.AUC>0.5 else "독성↓"
    print(f"{r.디스크립터:<26}{r.AUC:>10.3f}{r.독성평균:>12.2f}{r.비독성평균:>12.2f}{r.q:>10.1e}   {dirn}")
print(f"\n  q<0.05 인 디스크립터: {(D.q<0.05).sum()} / {len(D)}개")

# ══ 2. 작용기 개수 (fr_*) — 해석 가능한 조각 ════════════════════════
print("\n"+"="*100); print("2. 작용기(fr_*) 보유 여부별 독성비율 — n>=50, q<0.05"); print("="*100)
fr = [c for c in desc.columns if c.startswith("fr_")]
rows=[]
for c in fr:
    hit = desc[c].values > 0
    n = int(hit.sum())
    if n < 50 or n > N-50: continue
    rin = y[hit].mean(); rout = y[~hit].mean()
    p = fisher_exact([[int(y[hit].sum()), n-int(y[hit].sum())],
                      [int(y[~hit].sum()), int((~hit).sum())-int(y[~hit].sum())]])[1]
    rows.append((c.replace("fr_",""), n, rin*100, (rin-rout)*100, p))
F = pd.DataFrame(rows, columns=["작용기","보유","독성%","기준선대비%p","p"])
F["q"] = bh(F.p.values); F = F[F.q<0.05].sort_values("기준선대비%p", ascending=False)
print(f"{'작용기':<28}{'보유':>7}{'독성%':>8}{'대비%p':>9}{'q값':>10}")
for _,r in pd.concat([F.head(12), F.tail(12)]).iterrows():
    print(f"{r.작용기:<28}{int(r.보유):>7}{r['독성%']:>8.1f}{r['기준선대비%p']:>+9.1f}{r.q:>10.1e}")

# ══ 3. 원소 구성 ═══════════════════════════════════════════════════
print("\n"+"="*100); print("3. 원소 보유 여부"); print("="*100)
els = ["F","Cl","Br","I","S","P","N","O","B","Si","Se"]
print(f"{'원소':<8}{'보유':>8}{'독성%':>8}{'대비%p':>9}{'p값':>10}")
for e in els:
    hit = np.array([any(a.GetSymbol()==e for a in m.GetAtoms()) for m in mols])
    n=int(hit.sum())
    if n<20: print(f"{e:<8}{n:>8}{'표본적음':>8}"); continue
    rin=y[hit].mean(); rout=y[~hit].mean()
    p=fisher_exact([[int(y[hit].sum()),n-int(y[hit].sum())],
                    [int(y[~hit].sum()),int((~hit).sum())-int(y[~hit].sum())]])[1]
    print(f"{e:<8}{n:>8}{rin*100:>8.1f}{(rin-rout)*100:>+9.1f}{p:>10.1e}")

# ══ 4. Murcko 스캐폴드 농축 ════════════════════════════════════════
print("\n"+"="*100); print("4. Murcko 스캐폴드 — 15건 이상 등장한 골격"); print("="*100)
sc = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else "" for m in mols]
S = pd.DataFrame({"sc":sc,"y":y})
g = S.groupby("sc").agg(n=("y","size"), tox=("y","mean")).query("n>=15")
rows=[]
for s,r in g.iterrows():
    hit = S.sc.values==s; n=int(hit.sum())
    p=fisher_exact([[int(y[hit].sum()),n-int(y[hit].sum())],
                    [int(y[~hit].sum()),int((~hit).sum())-int(y[~hit].sum())]])[1]
    rows.append((s,n,r.tox*100,(r.tox-y[~hit].mean())*100,p))
SC = pd.DataFrame(rows, columns=["스캐폴드","n","독성%","대비%p","p"]); SC["q"]=bh(SC.p.values)
print(f"  15건 이상 골격 {len(SC)}개 / q<0.05 인 것 {int((SC.q<0.05).sum())}개   (빈 스캐폴드=비고리 분자 {int((S.sc=='').sum()):,}건)")
sig = SC[SC.q<0.05].sort_values("대비%p", ascending=False)
print(f"\n{'스캐폴드 SMILES':<46}{'n':>6}{'독성%':>8}{'대비%p':>9}{'q값':>10}")
for _,r in pd.concat([sig.head(10), sig.tail(10)]).iterrows():
    nm = r.스캐폴드 if r.스캐폴드 else "(비고리)"
    print(f"{nm[:44]:<46}{int(r.n):>6}{r['독성%']:>8.1f}{r['대비%p']:>+9.1f}{r.q:>10.1e}")
