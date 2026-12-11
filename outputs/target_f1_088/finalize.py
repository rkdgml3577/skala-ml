"""Lock selection on train OOF, report validation, refit selected models on dev, score legacy test once."""
from pathlib import Path
import json,time,argparse
import numpy as np
import pandas as pd
import joblib
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as FG
from threadpoolctl import threadpool_limits
import search


def collect():
    _,y,_,_,rows=search.load();tr=rows['train'];preds={};records=[]
    for name,s in search.SPECS.items():
        p=search.OUT/f'oof_{name}.npy'
        if not p.exists():continue
        v=np.load(p);assert len(v)==len(tr) and np.isfinite(v).all()
        preds[name]=v;t,_=search.best_th(y[tr],v)
        records.append(dict(model=name,**search.scores(y[tr],v,t)))
    search.choose(y[tr],preds)
    pd.DataFrame(records).sort_values('F1',ascending=False).to_csv(search.OUT/'all_oof_results.csv',index=False)
    (search.OUT/'specs.json').write_text(json.dumps(search.SPECS,indent=2))
    print('CANDIDATES',len(preds),flush=True)


def new_features(df,needed):
    b,_=search.ab.features(df)
    mols=[Chem.MolFromSmiles(s) for s in df.SMILES]
    inv=FG.GetMorganFeatureAtomInvGen()
    gens={'m2c':FG.GetMorganGenerator(radius=2,fpSize=2048,includeChirality=True),
          'm3c':FG.GetMorganGenerator(radius=3,fpSize=4096,includeChirality=True),
          'fm2':FG.GetMorganGenerator(radius=2,fpSize=2048,atomInvariantsGenerator=inv)}
    for n,g in gens.items():b[n]=np.asarray([g.GetCountFingerprintAsNumPy(m) for m in mols],np.float32)
    if 'mordred' in needed:
        from mordred import Calculator,descriptors
        c=Calculator(descriptors,ignore_3D=True)
        c.descriptors=[d for d in c.descriptors if '.DetourMatrix' not in type(d).__module__]
        assert [str(d) for d in c.descriptors]==json.loads((search.OUT/'mordred_names.json').read_text())
        b['mordred']=np.asarray([np.asarray(c(m).fill_missing(np.nan),np.float32) for m in mols],np.float32)
    if 'foundation' in needed:b['foundation']=np.load(search.OUT/'foundation_predict.npy')
    return b


def predict_saved(bundle,b,bnew):
    s=bundle['spec'];family=s['family']
    if family=='graph':
        import subprocess,sys,os
        out=search.OUT/'graph_prediction.npy';env=dict(os.environ,MPLCONFIGDIR='/tmp/codex-ml-mpl')
        subprocess.run([sys.executable,str(search.OUT/'graph_model.py'),'--predict',bundle['checkpoint'],'--output',str(out)],check=True,env=env)
        return np.load(out)
    if family.startswith('svm'):
        n=len(b['prop']);needed=set(bnew)&set(b)
        both={k:np.concatenate([b[k],bnew[k]]) for k in needed}
        ev=np.arange(n,n+len(bnew['prop']));tr=bundle['training_rows']
        if family in ['svm','svm_ecfp']:
            kern=search.ecfp_kernel if family=='svm_ecfp' else search.kernel
            return bundle['model'].predict_proba(kern(both,tr,ev))[:,1]
        phys=search.matrix(bnew,'foundation') if family=='svm_foundation' else np.column_stack([bnew['prop'],bnew['rdkit']])
        xv=np.clip(bundle['scaler'].transform(search.ab.transform(phys,bundle['phys_state'])),-5,5)
        kv=search.rbf_kernel(xv,bundle['phys_train'],gamma=1/xv.shape[1])
        if family=='svm_phys':kv=.6*search.kernel(both,tr,ev)+.4*kv
        margin=bundle['model'].decision_function(kv)
        return bundle['calibration'].predict_proba(margin[:,None])[:,1]
    x=search.ab.transform(search.matrix(bnew,s['recipe']),bundle['preprocessing'])
    if bundle['selected'] is not None:x=x[:,bundle['selected']]
    if family=='mlp':
        import neural
        return neural.predict(bundle['model'],x)
    return bundle['model'].predict_proba(x)[:,1]


def final():
    df,y,b,g,rows=search.load();dev=np.r_[rows['train'],rows['valid']];test=rows['test']
    sel=json.loads((search.OUT/'selection.json').read_text());specs=json.loads((search.OUT/'specs.json').read_text())
    folds=list(search.StratifiedGroupKFold(3,shuffle=True,random_state=42).split(dev,y[dev],g[dev]))
    oofs={}
    for name in sel['models']:
        path=search.OUT/f'dev_oof_{name}.npy'
        if path.exists():p=np.load(path)
        else:
            p=np.zeros(len(dev))
            for fold,(a,c) in enumerate(folds):
                p[c],_=search.fit_predict(specs[name],b,y,g,dev[a],dev[c]);print('DEV',name,fold+1,flush=True)
            np.save(path,p)
        oofs[name]=p
    po=sum(oofs[n]*w for n,w in sel['models'].items());th,foof=search.best_th(y[dev],po)
    frozen=dict(**sel,dev_threshold=th,dev_oof_F1=foof,target=.88)
    (search.OUT/'selection_before_test.json').write_text(json.dumps(frozen,indent=2))
    ptes={};models={}
    for name in sel['models']:
        p,model=search.fit_predict(specs[name],b,y,g,dev,test)
        ptes[name]=p;models[name]=model;joblib.dump(model,search.OUT/f'final_{name}.joblib')
    pt=sum(ptes[n]*w for n,w in sel['models'].items());result=search.scores(y[test],pt,th)
    (search.OUT/'test_results.json').write_text(json.dumps(result,indent=2))
    pd.DataFrame({'row':test,'label':y[test],**ptes,'ensemble':pt}).to_csv(search.OUT/'test_predictions.csv',index=False)
    print('FINAL TEST',result,flush=True)
    new=pd.read_csv(search.ROOT/'predict_input.csv')
    names=json.loads((search.ROOT/'outputs/lgbm_two_features/feature_names.json').read_text())
    new=new[['SMILES']+search.ab.PROP+names['provided']]
    needed=set()
    for model in models.values():
        needed.update(search.RECIPES[model['spec']['recipe']])
        if model['spec']['family']=='svm_foundation':needed.add('foundation')
    bn=new_features(new,needed)
    pn={name:predict_saved(model,b,bn) for name,model in models.items()}
    p=sum(pn[n]*w for n,w in sel['models'].items())
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    out=pd.DataFrame({'SMILES':new.SMILES,'label':(p>=th).astype(int),'proba_nontoxic':p})
    out.to_csv(search.OUT/'submission.csv',index=False)
    out[['SMILES','label']].to_csv(search.OUT/'predict_output_최강희.csv',index=False)
    print('SAVED PREDICTIONS',len(out),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['collect','validate','final'],required=True);args=p.parse_args()
    with threadpool_limits(limits=4):
        if args.stage=='collect':collect()
        elif args.stage=='validate':search.validate()
        else:final()
