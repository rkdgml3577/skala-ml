import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score,roc_auc_score
import graph_model as gm

def main():
 df=pd.read_csv(gm.ROOT/'train.csv');y=df.label.to_numpy()
 z=np.load(gm.ROOT/'outputs/lgbm_two_features/features.npz');x=np.column_stack([z['prop'],z['rdkit']])
 split=pd.read_csv(gm.ROOT/'outputs/target_f1_087/splits.csv');tr=np.flatnonzero(split.split=='train');g=split.group.to_numpy()
 preds={e:np.zeros(len(tr)) for e in [3,6]}
 for fold,(a,c) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y[tr],g[tr])):
  p=gm.train_predict(df,x,tr[a],tr[c],epochs=6,prefix=f'foundation_fold{fold}',checkpoints=(3,6),foundation=True)
  for e in preds:preds[e][c]=p[e]
 for e,p in preds.items():
  np.save(gm.OUT/f'oof_Foundation_finetune{e}.npy',p)
  ts=np.arange(.05,.951,.005);fs=[f1_score(y[tr],p>=t) for t in ts]
  print('RESULT',e,'F1',max(fs),'AUC',roc_auc_score(y[tr],p),flush=True)
if __name__=='__main__':main()
