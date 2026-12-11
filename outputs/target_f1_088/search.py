"""Grouped OOF model/feature search. Legacy validation is read only after selection.
python search.py --stage search|validate|final
"""
from pathlib import Path
import argparse, importlib.util, json, time, warnings, hashlib
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as FG
from threadpoolctl import threadpool_limits

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]; SEED=42
sp=importlib.util.spec_from_file_location('ab',ROOT/'outputs/lgbm_two_features/run_experiment.py')
ab=importlib.util.module_from_spec(sp);sp.loader.exec_module(ab)
RDLogger.DisableLog('rdApp.*');warnings.filterwarnings('ignore',message='X does not have valid feature names')
BASIC=['prop','rdkit','flags']; REST=['apcount','ttcount','maccs','erg']
RECIPES={
 'A':BASIC+['mcount']+REST,
 'B':BASIC+['mcount']+REST+['provided'],
 'A_chiral':BASIC+['m2c']+REST,
 'B_chiral':BASIC+['m2c']+REST+['provided'],
 'A_r3':BASIC+['mcount','m3c']+REST,
 'B_r3':BASIC+['mcount','m3c']+REST+['provided'],
 'rich':BASIC+['m2c','m3c','fm2']+REST+['provided'],
 'compact':BASIC+['m3c','fm2','maccs','erg'],
 'phys':BASIC+['maccs','erg'],
 'mordred':BASIC+['mordred','m2c','fm2','maccs','erg'],
 'rich_mordred':BASIC+['mordred','m2c','m3c','fm2']+REST+['provided'],
 'foundation':BASIC+['foundation'],
 'foundation_rich':BASIC+['foundation','m2c','m3c','fm2']+REST+['provided'],
}
SPECS={}
def spec(name,recipe='B',family='lgb',**kw):SPECS[name]=dict(recipe=recipe,family=family,**kw)
spec('baseline_A','A');spec('baseline_B','B')
for r in ['A_chiral','B_chiral','A_r3','B_r3','rich','compact']:spec('lgb_'+r,r)
spec('lgb_B_slow','B',n_estimators=1500,learning_rate=.02,num_leaves=31,min_child_samples=10,colsample_bytree=.6,reg_lambda=5)
spec('lgb_rich_slow','rich',n_estimators=1500,learning_rate=.02,num_leaves=31,min_child_samples=10,colsample_bytree=.5,reg_lambda=5)
spec('lgb_rich_deep','rich',n_estimators=700,num_leaves=127,min_child_samples=5,colsample_bytree=.5,reg_lambda=5)
spec('lgb_rich_top512','rich',select=512,n_estimators=1000,num_leaves=31,learning_rate=.03)
spec('lgb_rich_top2048','rich',select=2048,n_estimators=1000,num_leaves=31,learning_rate=.03)
spec('lgb_compact_reg','compact',n_estimators=1000,num_leaves=15,learning_rate=.03,min_child_samples=30,reg_lambda=10)
spec('RF_rich','rich','rf');spec('ET_rich','rich','et')
for c in [1,10,100]:spec(f'SVM_mix_C{c}',family='svm',C=c)
spec('MLP_compact_20','compact','mlp',epochs=20)
spec('MLP_compact_40','compact','mlp',epochs=40)
for c in [1,10,100]:spec(f'SVM_phys_C{c}',family='svm_phys',C=c)
spec('LGB_mordred','mordred')
spec('LGB_rich_mordred','rich_mordred')
spec('LGB_mordred_top512','rich_mordred',select=512,num_leaves=31,n_estimators=1000,learning_rate=.03)
for e in [10,20,30]:spec(f'Graph_epoch{e}',family='graph',epochs=e)
spec('LGB_foundation','foundation',num_leaves=31,reg_lambda=5)
spec('LGB_foundation_rich','foundation_rich',num_leaves=63,reg_lambda=5)
spec('LGB_foundation_reg','foundation',num_leaves=15,n_estimators=1000,learning_rate=.03,reg_lambda=10)
for c in [1,10,100]:spec(f'SVM_foundation_C{c}',family='svm_foundation',C=c)
for e in [3,6]:spec(f'Foundation_finetune{e}',family='graph',epochs=e,foundation=True)
spec('SVM_ecfp_C10',family='svm_ecfp',C=10)


def load():
    df=pd.read_csv(ROOT/'train.csv');y=df.label.to_numpy()
    manifest=json.loads((ROOT/'outputs/lgbm_two_features/manifest.json').read_text())
    assert hashlib.sha256((ROOT/'train.csv').read_bytes()).hexdigest()==manifest['data_sha256']
    z=np.load(ROOT/'outputs/lgbm_two_features/features.npz');blocks={k:z[k] for k in z.files}
    split=pd.read_csv(ROOT/'outputs/target_f1_087/splits.csv')
    rows={k:np.flatnonzero(split.split==v) for k,v in [('train','train'),('valid','validation'),('test','test_locked')]}
    if (OUT/'extra_features.npz').exists():
        z=np.load(OUT/'extra_features.npz');blocks.update({k:z[k] for k in z.files})
    else:
        mols=[Chem.MolFromSmiles(s) for s in df.SMILES];extra={}
        inv=FG.GetMorganFeatureAtomInvGen()
        gens={'m2c':FG.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),
              'm3c':FG.GetMorganGenerator(radius=3,fpSize=4096,includeChirality=True),
              'fm2':FG.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=inv)}
        for n,g in gens.items():
            extra[n]=np.asarray([g.GetCountFingerprintAsNumPy(m) for m in mols],np.float32)
            print('FEATURE',n,extra[n].shape,flush=True)
        np.savez_compressed(OUT/'extra_features.npz',**extra);blocks.update(extra)
    if (OUT/'mordred.npy').exists():blocks['mordred']=np.load(OUT/'mordred.npy')
    if (OUT/'foundation.npy').exists():blocks['foundation']=np.load(OUT/'foundation.npy')
    return df,y,blocks,split.group.to_numpy(),rows


def matrix(b,r):return np.column_stack([b[k] for k in RECIPES[r]])


def best_th(y,p):
    ts=np.round(np.arange(.05,.951,.005),3)
    pp=p[:,None]>=ts;tp=(pp&(y[:,None]==1)).sum(0)
    fs=2*tp/np.maximum(pp.sum(0)+y.sum(),1)
    best=np.flatnonzero(np.isclose(fs,fs.max(),atol=1e-12,rtol=0))
    i=best[np.argmin(abs(ts[best]-.5))]
    return float(ts[i]),float(fs[i])


def scores(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(F1=float(f1_score(y,p>=t)),AUC=float(roc_auc_score(y,p)),SPEC=float(tn/(tn+fp)),passed_toxic=int(fp),threshold=t)


def tanimoto(a,b):
    a=sparse.csr_matrix(a);b=sparse.csr_matrix(b)
    dot=(a@b.T).toarray()
    den=np.asarray(a.multiply(a).sum(1))+np.asarray(b.multiply(b).sum(1)).T-dot
    return np.divide(dot,den,out=np.zeros_like(dot),where=den>0)


def kernel(b,tr,ev):
    k=np.zeros((len(ev),len(tr)),np.float32)
    for name,w in [('m2c',.3),('m3c',.3),('fm2',.2),('provided',.2)]:
        k+=w*tanimoto(b[name][ev],b[name][tr])
    return k.astype(np.float64)


def ecfp_kernel(b,tr,ev):
    names=json.loads((ROOT/'outputs/lgbm_two_features/feature_names.json').read_text())['provided']
    ix=[i for i,n in enumerate(names) if n.startswith('ecfp_')]
    return tanimoto(b['provided'][ev][:,ix],b['provided'][tr][:,ix]).astype(np.float64)


def fit_predict(s,b,y,g,tr,ev):
    if s['family']=='graph':
        import subprocess,sys,os
        key=hashlib.sha256(tr.tobytes()+ev.tobytes()+json.dumps(s,sort_keys=True).encode()).hexdigest()[:12]
        path=OUT/f'graph_job_{key}.json'
        path.write_text(json.dumps(dict(train=tr.tolist(),evaluate=ev.tolist(),epochs=s['epochs'],prefix=f'graph_job_{key}',foundation=s.get('foundation',False))))
        env=os.environ.copy();env['MPLCONFIGDIR']='/tmp/codex-ml-mpl'
        subprocess.run([sys.executable,str(OUT/'graph_model.py'),'--job',str(path)],check=True,env=env)
        return np.load(OUT/f'graph_job_{key}_pred.npy'),dict(spec=s,checkpoint=str(OUT/f'graph_job_{key}_epoch{s["epochs"]}.pt'))
    if s['family'] in ['svm_phys','svm_foundation']:
        # Nested grouped calibration; descriptor scaling is fitted separately in every fold.
        def train_svm(a,c):
            phys=matrix(b,'foundation') if s['family']=='svm_foundation' else np.column_stack([b['prop'],b['rdkit']])
            xt,state=ab.fit_preprocess(phys[a],b['rdkit'].shape[1],True,phys.shape[1])
            sc=StandardScaler().fit(xt)
            xt=np.clip(sc.transform(xt),-5,5)
            xv=np.clip(sc.transform(ab.transform(phys[c],state)),-5,5)
            k=rbf_kernel(xt,xt,gamma=1/xt.shape[1])
            kv=rbf_kernel(xv,xt,gamma=1/xt.shape[1])
            if s['family']=='svm_phys':
                k=.6*kernel(b,a,a)+.4*k
                kv=.6*kernel(b,a,c)+.4*kv
            est=SVC(C=s['C'],kernel='precomputed',cache_size=512).fit(k,y[a])
            return est.decision_function(kv),dict(model=est,phys_state=state,scaler=sc,phys_train=xt)
        margins=np.zeros(len(tr))
        folds=StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(tr,y[tr],g[tr])
        for a,c in folds:margins[c],_=train_svm(tr[a],tr[c])
        calibration=LogisticRegression(C=1e6).fit(margins[:,None],y[tr])
        margin,model=train_svm(tr,ev)
        return calibration.predict_proba(margin[:,None])[:,1],dict(**model,calibration=calibration,spec=s,training_rows=tr)
    if s['family'] in ['svm','svm_ecfp']:
        folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(tr,y[tr],g[tr]))
        model=CalibratedClassifierCV(SVC(C=s['C'],kernel='precomputed',cache_size=512),
                method='sigmoid',cv=folds,ensemble=False,n_jobs=1)
        kern=ecfp_kernel if s['family']=='svm_ecfp' else kernel
        model.fit(kern(b,tr,tr),y[tr]);p=model.predict_proba(kern(b,tr,ev))[:,1]
        return p,dict(model=model,spec=s,training_rows=tr)
    x=matrix(b,s['recipe']);provided_start=x.shape[1]-(b['provided'].shape[1] if 'provided' in RECIPES[s['recipe']] else 0)
    ndesc=b['rdkit'].shape[1]+(19+b['mordred'].shape[1] if 'mordred' in RECIPES[s['recipe']] else 0)
    xt,state=ab.fit_preprocess(x[tr],ndesc,True,provided_start)
    xv=ab.transform(x[ev],state)
    selected=None
    if s['family']=='mlp':
        import neural
        nphys=int(state['keep'][:4+b['rdkit'].shape[1]+19].sum())
        p,model=neural.fit_predict(xt,y[tr],xv,epochs=s['epochs'],nphys=nphys)
        return p,dict(model=model,preprocessing=state,selected=None,spec=s)
    if s.get('select'):
        sel=LGBMClassifier(n_estimators=200,num_leaves=31,verbosity=-1,n_jobs=4,random_state=SEED)
        sel.fit(xt,y[tr]);selected=np.argsort(sel.feature_importances_)[-s['select']:]
        xt=xt[:,selected];xv=xv[:,selected]
    params={k:v for k,v in s.items() if k not in ['recipe','family','select']}
    if s['family']=='lgb':
        args=dict(n_estimators=500,learning_rate=.05,num_leaves=63,colsample_bytree=.8,reg_lambda=1,
                  n_jobs=4,random_state=SEED,verbosity=-1)
        args.update(params);model=LGBMClassifier(**args)
    elif s['family']=='rf':model=RandomForestClassifier(n_estimators=700,max_features=.3,min_samples_leaf=1,n_jobs=4,random_state=SEED)
    else:model=ExtraTreesClassifier(n_estimators=700,max_features=.5,min_samples_leaf=2,n_jobs=4,random_state=SEED)
    model.fit(xt,y[tr]);p=model.predict_proba(xv)[:,1]
    return p,dict(model=model,preprocessing=state,selected=selected,spec=s)


def search():
    _,y,b,g,rows=load();tr=rows['train']
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(tr,y[tr],g[tr]))
    results=[];preds={}
    (OUT/'specs.json').write_text(json.dumps(SPECS,indent=2))
    for name,s in SPECS.items():
        path=OUT/f'oof_{name}.npy';t0=time.time()
        if path.exists():p=np.load(path)
        else:
            p=np.zeros(len(tr))
            for i,(a,c) in enumerate(folds):
                assert not set(g[tr[a]])&set(g[tr[c]])
                p[c],_=fit_predict(s,b,y,g,tr[a],tr[c]);print(name,'fold',i+1,flush=True)
            np.save(path,p)
        th,f=best_th(y[tr],p);row=dict(model=name,**scores(y[tr],p,th),seconds=round(time.time()-t0))
        results.append(row);preds[name]=p
        pd.DataFrame(results).sort_values('F1',ascending=False).to_csv(OUT/'oof_search.csv',index=False)
        print('RESULT',row,flush=True)
    choose(y[tr],preds)


def choose(y,preds):
    # Greedy ensemble selection by repeated inclusion. Threshold selected on train OOF only.
    names=list(preds);M=np.column_stack([preds[n] for n in names]);total=np.zeros(len(y));counts=np.zeros(len(names),int)
    best=None;history=[]
    for i in range(1,31):
        candidates=[]
        for j in range(len(names)):
            p=(total+M[:,j])/i;th,f=best_th(y,p);candidates.append((f,j,th))
        f,j,th=max(candidates,key=lambda x:x[0]);total+=M[:,j];counts[j]+=1
        history.append(dict(step=i,added=names[j],F1=f,threshold=th))
        if best is None or f>best['oof_selection_F1']+1e-9:
            best=dict(models={names[k]:int(v)/i for k,v in enumerate(counts) if v},threshold=th,oof_selection_F1=f)
    (OUT/'selection.json').write_text(json.dumps(best,indent=2))
    pd.DataFrame(history).to_csv(OUT/'blend_search.csv',index=False)
    print('LOCKED SELECTION',best,flush=True)


def validate():
    _,y,b,g,rows=load();sel=json.loads((OUT/'selection.json').read_text());specs=json.loads((OUT/'specs.json').read_text())
    preds={};result=[]
    for name in set(sel['models'])|{'baseline_A','baseline_B'}:
        p,model=fit_predict(specs[name],b,y,g,rows['train'],rows['valid']);preds[name]=p
        joblib.dump(model,OUT/f'valid_model_{name}.joblib')
        th,_=best_th(y[rows['train']],np.load(OUT/f'oof_{name}.npy'))
        result.append(dict(model=name,**scores(y[rows['valid']],p,th)))
    p=sum(preds[n]*w for n,w in sel['models'].items())
    result.append(dict(model='selected_ensemble',**scores(y[rows['valid']],p,sel['threshold'])))
    pb=(preds['baseline_A']+preds['baseline_B'])/2
    po=(np.load(OUT/'oof_baseline_A.npy')+np.load(OUT/'oof_baseline_B.npy'))/2
    th,_=best_th(y[rows['train']],po)
    result.append(dict(model='baseline_AB_mean',**scores(y[rows['valid']],pb,th)))
    pd.DataFrame(result).to_csv(OUT/'validation_results.csv',index=False)
    pd.DataFrame({'row':rows['valid'],'label':y[rows['valid']],**preds,'selected':p}).to_csv(OUT/'validation_predictions.csv',index=False)
    print(pd.DataFrame(result).to_string(index=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',default='search');args=parser.parse_args()
    with threadpool_limits(limits=4):
        if args.stage=='search':search()
        elif args.stage=='validate':validate()
