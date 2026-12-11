import warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
RDLogger.DisableLog("rdApp.*")
ROOT="/Users/rkdgml/workspace/skala-ml"
df=pd.read_csv(f"{ROOT}/train.csv"); al=pd.read_csv(f"{ROOT}/outputs/alert_features.csv")
mols=[Chem.MolFromSmiles(s) for s in df.SMILES]
y=(df.label.values==0).astype(int)
sc=np.array([MurckoScaffold.MurckoScaffoldSmiles(mol=m) if m else "" for m in mols])

S=pd.DataFrame({"sc":sc,"y":y}).groupby("sc").agg(n=("y","size"),tox=("y","mean"))
print(f"고유 Murcko 골격 {len(S):,}개 / 분자 {len(df):,}건  → 골격당 평균 {len(df)/len(S):.1f}건")
for k in [1,2,5,10]:
    sub=S[S.n>=k]; pure=((sub.tox>=0.95)|(sub.tox<=0.05)).mean()
    print(f"  {k}건 이상 골격 {len(sub):>5}개 중 라벨이 한쪽으로 완전히 쏠린 비율(≥95% 또는 ≤5%): {pure*100:5.1f}%")
m2=S[S.n>=2]
print(f"\n  2건 이상 골격 {len(m2):,}개가 분자 {int(m2.n.sum()):,}건({m2.n.sum()/len(df)*100:.0f}%)을 차지")
print(f"  그 중 라벨이 100% 한쪽인 골격: {int(((m2.tox==0)|(m2.tox==1)).sum()):,}개 "
      f"({((m2.tox==0)|(m2.tox==1)).mean()*100:.1f}%)")

FP=[c for c in df.columns if c.startswith(("ecfp_","ptfp_"))]
X=pd.concat([df[FP+["MolWt","clogp","sa_score","qed"]],
             al[["brenk_hits","lint_hits","pains_hits","has_aryl_nitro","has_carbamate"]]],axis=1)
P=dict(objective="binary",n_estimators=400,learning_rate=0.05,num_leaves=31,subsample=0.8,
       subsample_freq=1,colsample_bytree=0.8,reg_lambda=1.0,verbose=-1,n_jobs=-1,random_state=42)

def cv(splits,tag):
    a=[]
    for tr,va in splits:
        mdl=lgb.LGBMClassifier(**P).fit(X.iloc[tr],y[tr])
        a.append(roc_auc_score(y[va],mdl.predict_proba(X.iloc[va])[:,1]))
    print(f"  {tag:<34} AUC {np.mean(a):.4f} ± {np.std(a):.4f}   fold별 {np.round(a,3)}")
    return np.mean(a)

print("\n── 분할 방식에 따른 성능 ──")
r=cv(list(StratifiedKFold(5,shuffle=True,random_state=42).split(X,y)),"무작위 5-fold (지금 쓰는 방식)")
s=cv(list(GroupKFold(5).split(X,y,groups=sc)),               "스캐폴드 분할 5-fold")
print(f"\n  → 스캐폴드 분할 시 AUC {r-s:+.4f} ({(s-r)/r*100:+.1f}%)")
