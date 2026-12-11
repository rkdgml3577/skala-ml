"""Requested fixed recipe: 0.25*A+0.25*B+0.50*TanimotoSVM, threshold=0.39."""
import json,time
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
import search,finalize
OUT=search.OUT/'user_recipe';OUT.mkdir(exist_ok=True)
NAMES=['baseline_A','baseline_B','SVM_ecfp_C10'];W=[.25,.25,.5];TH=.39

def main():
 _,y,b,g,rows=search.load();tr=rows['train'];va=rows['valid'];te=rows['test'];dev=np.r_[tr,va]
 oofs={};results=[];valid={}
 for name in NAMES:
  path=search.OUT/f'oof_{name}.npy'
  if path.exists():oofs[name]=np.load(path)
  else:
   p=np.zeros(len(tr))
   for i,(a,c) in enumerate(search.StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y[tr],g[tr])):
    p[c],_=search.fit_predict(search.SPECS[name],b,y,g,tr[a],tr[c]);print('OOF',name,i+1,flush=True)
   np.save(path,p);oofs[name]=p
  valid[name],_=search.fit_predict(search.SPECS[name],b,y,g,tr,va)
 po=sum(w*oofs[n] for n,w in zip(NAMES,W));pv=sum(w*valid[n] for n,w in zip(NAMES,W))
 for stage,yy,pr in [('train_OOF',y[tr],po),('validation',y[va],pv)]:
  row=dict(stage=stage,model='LGB_AB + TanimotoSVM',**search.scores(yy,pr,TH));results.append(row);print(row,flush=True)
 # Fixed user-provided threshold; no tuning against validation or test.
 (OUT/'recipe_before_test.json').write_text(json.dumps(dict(models=NAMES,weights=W,threshold=TH),indent=2))
 test={};models={}
 for name in NAMES:
  test[name],models[name]=search.fit_predict(search.SPECS[name],b,y,g,dev,te)
  joblib.dump(models[name],OUT/f'{name}.joblib')
 pt=sum(w*test[n] for n,w in zip(NAMES,W))
 results.append(dict(stage='legacy_test',model='LGB_AB + TanimotoSVM',**search.scores(y[te],pt,TH)))
 for name in NAMES:results.append(dict(stage='legacy_test',model=name,**search.scores(y[te],test[name],TH)))
 pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False);print(pd.DataFrame(results).to_string(index=False),flush=True)
 new=pd.read_csv(search.ROOT/'predict_input.csv');names=json.loads((search.ROOT/'outputs/lgbm_two_features/feature_names.json').read_text())
 new=new[['SMILES']+search.ab.PROP+names['provided']]
 bn=finalize.new_features(new,set())
 pnew={n:finalize.predict_saved(models[n],b,bn) for n in NAMES};p=sum(w*pnew[n] for n,w in zip(NAMES,W))
 out=pd.DataFrame({'SMILES':new.SMILES,'label':(p>=TH).astype(int),'proba_nontoxic':p})
 assert len(out)==len(new) and np.isfinite(p).all()
 out.to_csv(OUT/'prediction_details.csv',index=False);out[['SMILES','label']].to_csv(OUT/'predict_output_최강희.csv',index=False)
 pd.DataFrame({'row':te,'label':y[te],**test,'ensemble':pt}).to_csv(OUT/'test_predictions.csv',index=False)
 print('DONE',len(out),flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=3):main()
