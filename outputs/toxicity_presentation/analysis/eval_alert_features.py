import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.stats import ttest_rel

ROOT = "/Users/rkdgml/workspace/skala-ml"
df = pd.read_csv(f"{ROOT}/train.csv")
al = pd.read_csv(f"{ROOT}/outputs/alert_features.csv")
assert (df.SMILES.values == al.SMILES.values).all(), "행 순서 불일치"

ALERT = ["brenk_hits","lint_hits","pains_hits","has_aryl_nitro","has_carbamate"]
DESC  = ["MolWt","clogp","sa_score","qed"]
FP    = [c for c in df.columns if c.startswith(("ecfp_","ptfp_"))]
y = (df.label.values == 0).astype(int)   # label 0 = 독성 → 1

X_all = pd.concat([df[FP + DESC], al[ALERT]], axis=1)

CONFIGS = {
    "A. 디스크립터 4개":          DESC,
    "B. A + 경보 5개":            DESC + ALERT,
    "C. 전체 (fp+디스크립터)":    FP + DESC,
    "D. C + 경보 5개":            FP + DESC + ALERT,
}
PARAMS = dict(objective="binary", n_estimators=400, learning_rate=0.05, num_leaves=31,
              min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
              reg_lambda=1.0, verbose=-1, n_jobs=-1, random_state=42)

skf = StratifiedKFold(5, shuffle=True, random_state=42)
folds = list(skf.split(X_all, y))
auc_per_fold, res = {}, {}
for name, cols in CONFIGS.items():
    aucs, aps = [], []
    for tr, va in folds:
        m = lgb.LGBMClassifier(**PARAMS).fit(X_all[cols].iloc[tr], y[tr])
        p = m.predict_proba(X_all[cols].iloc[va])[:, 1]
        aucs.append(roc_auc_score(y[va], p)); aps.append(average_precision_score(y[va], p))
    auc_per_fold[name] = np.array(aucs)
    res[name] = (np.mean(aucs), np.std(aucs), np.mean(aps), len(cols))
    print(f"{name:<24} 피처 {len(cols):>5}개   AUC {np.mean(aucs):.4f} ± {np.std(aucs):.4f}   PR-AUC {np.mean(aps):.4f}")

print("\n── 경보 피처 추가 효과 (fold 쌍별 비교) ──")
for base, plus in [("A. 디스크립터 4개","B. A + 경보 5개"), ("C. 전체 (fp+디스크립터)","D. C + 경보 5개")]:
    d = auc_per_fold[plus] - auc_per_fold[base]
    t, p = ttest_rel(auc_per_fold[plus], auc_per_fold[base])
    print(f"  {base.split('.')[0]} → {plus.split('.')[0]}:  ΔAUC {d.mean():+.4f} (fold별 {np.round(d,4)})  paired t p={p:.3f}")

print("\n── D 모델에서 경보 피처의 중요도 순위 (전체 3,082개 중) ──")
m = lgb.LGBMClassifier(**PARAMS).fit(X_all, y)
imp = pd.Series(m.feature_importances_, index=X_all.columns).sort_values(ascending=False)
rank = {c: int(np.where(imp.index == c)[0][0]) + 1 for c in ALERT + DESC}
for c in ALERT + DESC:
    print(f"  {c:<18} 중요도 {imp[c]:>5.0f}   순위 {rank[c]:>5} / {len(imp):,}")
print(f"\n  상위 10개 피처: {list(imp.index[:10])}")
