# 구조 경보 피처 5개 생성 → outputs/alert_features.csv
import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog
RDLogger.DisableLog("rdApp.*")

SRC = "/Users/rkdgml/workspace/skala-ml/train.csv"
OUT = "/Users/rkdgml/workspace/skala-ml/outputs/alert_features.csv"

df = pd.read_csv(SRC, usecols=["SMILES", "label"])
mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
print(f"분자 {len(mols):,}건 (파싱 실패 {sum(m is None for m in mols)}건)")

def catalog(name):
    p = FilterCatalog.FilterCatalogParams()
    p.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, name))
    c = FilterCatalog.FilterCatalog(p)
    print(f"  {name}: 규칙 {c.GetNumEntries()}개")
    return c

cats = {"brenk_hits": catalog("BRENK"), "lint_hits": catalog("CHEMBL_LINT"), "pains_hits": catalog("PAINS")}

# 중복 규칙명은 1회로 — 같은 경보가 분자 내 여러 곳에 맞아도 1개로 센다
feat = {k: np.zeros(len(mols), np.int16) for k in cats}
for col, cat in cats.items():
    for i, m in enumerate(mols):
        if m is None: continue
        feat[col][i] = len({e.GetDescription() for e in cat.GetMatches(m)})

ARYL_NITRO = Chem.MolFromSmarts("[c][N+](=O)[O-]")       # 기존 EDA 와 동일한 SMARTS
CARBAMATE  = Chem.MolFromSmarts("[NX3][CX3](=O)O[#6]")
feat["has_aryl_nitro"] = np.array([int(m.HasSubstructMatch(ARYL_NITRO)) if m else 0 for m in mols], np.int8)
feat["has_carbamate"]  = np.array([int(m.HasSubstructMatch(CARBAMATE))  if m else 0 for m in mols], np.int8)

out = pd.DataFrame(feat)
out.insert(0, "SMILES", df.SMILES.values)
out.to_csv(OUT, index=False)
print(f"\n저장: {OUT}  ({out.shape[0]:,}행 × {out.shape[1]}열)\n")

# ── 생성된 피처 점검 ──────────────────────────────────────────────
TOXIC = 0   # label 0 = 독성 있음
y = (df.label.values == TOXIC).astype(int)   # 1 = 독성
print(f"기준선 독성비율 {y.mean()*100:.1f}%\n")
print(f"{'컬럼':<18}{'0 비율':>9}{'평균':>8}{'최대':>6}{'고유값':>7}   독성비율 (값별)")
for c in ["brenk_hits","lint_hits","pains_hits","has_aryl_nitro","has_carbamate"]:
    v = out[c].values
    byval = []
    for u in sorted(set(v))[:5]:
        n = int((v==u).sum())
        byval.append(f"{u}:{y[v==u].mean()*100:.0f}%(n={n:,})")
    print(f"{c:<18}{(v==0).mean()*100:>8.1f}%{v.mean():>8.2f}{v.max():>6}{len(set(v)):>7}   " + "  ".join(byval))

from scipy.stats import pointbiserialr
print()
for c in out.columns[1:]:
    r, p = pointbiserialr(y, out[c].values)
    print(f"  {c:<18} 독성과의 상관 r={r:+.3f}  p={p:.2g}")
