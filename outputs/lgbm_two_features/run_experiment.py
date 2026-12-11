"""Two LightGBM feature views, equal probability averaging, fold-local 1% clipping.
Run: .venv/bin/python outputs/lgbm_two_features/run_experiment.py
"""
from pathlib import Path
import json, hashlib, time, warnings
import numpy as np
import pandas as pd
import joblib
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdReducedGraphs, rdFingerprintGenerator as FG
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SEED = 42
PROP = ['MolWt', 'clogp', 'sa_score', 'qed']
# Explicitly defined here: the user's table did not specify the exact 19 SMARTS.
FLAGS = {
 'nitro':'[N+](=O)[O-]', 'aryl_nitro':'[a][N+](=O)[O-]',
 'carboxylic_acid':'[CX3](=O)[OX2H1]', 'aniline':'[NX3;!$(N[C,S,P]=O)]-[c]',
 'primary_amine':'[NX3;H2;!$(N[C,S,P]=O)]', 'secondary_amine':'[NX3;H1;!$(N[C,S,P]=O)]',
 'tertiary_amine':'[NX3;H0;!$(N[C,S,P]=O)]', 'amide':'[NX3][CX3](=[OX1])',
 'ester':'[CX3](=O)[OX2H0][#6]', 'aldehyde':'[CX3H1](=O)[#6]',
 'ketone':'[#6][CX3](=O)[#6]', 'alcohol':'[CX4][OX2H]', 'phenol':'[c][OX2H]',
 'thiol':'[SX2H]', 'nitrile':'[CX2]#[NX1]', 'aryl_halogen':'[a][F,Cl,Br,I]',
 'epoxide':'[OX2r3]1[CX4r3][CX4r3]1', 'sulfonamide':'[SX4](=O)(=O)[NX3]',
 'isocyanate':'[NX2]=[CX2]=[OX1]'}
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore', message='X does not have valid feature names')


def features(df):
    mols = [Chem.MolFromSmiles(s) for s in df.SMILES]
    if any(m is None for m in mols): raise ValueError('Invalid SMILES')
    pats = [Chem.MolFromSmarts(s) for s in FLAGS.values()]
    assert all(p is not None for p in pats)
    blocks = {'prop': df[PROP].to_numpy(np.float32)}
    names = {'prop': PROP.copy()}
    print('Computing 217 RDKit descriptors', flush=True)
    rdx = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols])
    blocks['rdkit'] = rdx.replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    names['rdkit'] = list(rdx.columns)
    blocks['flags'] = np.array([[m.HasSubstructMatch(p) for p in pats] for m in mols], np.float32)
    names['flags'] = list(FLAGS)
    generators = {'mcount': FG.GetMorganGenerator(radius=2, fpSize=2048),
                  'apcount': FG.GetAtomPairGenerator(fpSize=2048),
                  'ttcount': FG.GetTopologicalTorsionGenerator(fpSize=1024)}
    for name, gen in generators.items():
        blocks[name] = np.asarray([gen.GetCountFingerprintAsNumPy(m) for m in mols], np.float32)
        names[name] = [f'{name}_{j}' for j in range(blocks[name].shape[1])]
    blocks['maccs'] = np.asarray([list(MACCSkeys.GenMACCSKeys(m)) for m in mols], np.float32)
    blocks['erg'] = np.asarray([rdReducedGraphs.GetErGFingerprint(m) for m in mols], np.float32)
    for name in ['maccs', 'erg']: names[name] = [f'{name}_{j}' for j in range(blocks[name].shape[1])]
    names['provided'] = [c for c in df if c.startswith(('ecfp_', 'fcfp_', 'ptfp_'))]
    blocks['provided'] = df[names['provided']].to_numpy(np.float32)
    assert blocks['flags'].shape[1] == 19
    return blocks, names


def matrices(blocks):
    a = np.column_stack([blocks[k] for k in ['prop','rdkit','flags','mcount','apcount','ttcount','maccs','erg']])
    return {'A': a, 'B': np.column_stack([a, blocks['provided']])}


def fit_preprocess(x, ndesc, clip, provided_start):
    """All statistics, feature decisions and cutoffs use model training rows only."""
    finite = np.isfinite(x)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        med = np.nanmedian(np.where(finite, x, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0).astype(np.float32)
    clean = np.where(finite, x, med)
    lo, hi = np.full(x.shape[1], -np.inf), np.full(x.shape[1], np.inf)
    # Only genuinely continuous descriptors, not flags, counts, or fingerprint bits.
    continuous = []
    for j in range(4 + ndesc):
        v = clean[:, j]
        if j < 4 or np.any(np.abs(v - np.round(v)) > 1e-5): continuous.append(j)
    if clip:
        q = np.quantile(clean[:, continuous], [.01, .99], axis=0)
        lo[continuous], hi[continuous] = q
        clean = np.clip(clean, lo, hi).astype(np.float32)
    keep = np.ptp(clean, axis=0) > 0
    if provided_start < x.shape[1]:
        ones = clean[:, provided_start:].sum(0)
        keep[provided_start:] &= (ones >= max(2, int(np.ceil(.005 * len(x))))) & (ones < len(x))
        seen = set()
        for j in range(provided_start, x.shape[1]):
            if not keep[j]: continue
            key = clean[:, j].tobytes()
            if key in seen: keep[j] = False
            seen.add(key)
    state = dict(median=med, lower=lo, upper=hi, keep=keep,
                 continuous_indices=continuous, clipped=clip)
    return clean[:, keep], state


def transform(x, state):
    clean = np.where(np.isfinite(x), x, state['median'])
    return np.clip(clean, state['lower'], state['upper'])[:, state['keep']].astype(np.float32)


def fit_pair(xs, y, tr, ev, ndesc, clip):
    predictions, models = {}, {}
    for name, x in xs.items():
        xt, state = fit_preprocess(x[tr], ndesc, clip, xs['A'].shape[1])
        model = LGBMClassifier(n_estimators=500, learning_rate=.05, num_leaves=63,
                              colsample_bytree=.8, reg_lambda=1, n_jobs=4,
                              random_state=SEED, verbosity=-1)
        model.fit(xt, y[tr])
        predictions[name] = model.predict_proba(transform(x[ev], state))[:, 1]
        models[name] = dict(model=model, preprocessing=state)
    predictions['mean'] = (predictions['A'] + predictions['B']) / 2
    return predictions, models


def threshold(y, p):
    grid = np.round(np.arange(.05,.96,.01),2)
    f = np.array([f1_score(y,p>=t) for t in grid])
    best = np.flatnonzero(np.isclose(f, f.max(), atol=1e-12, rtol=0))
    i = best[np.argmin(abs(grid[best]-.5))]
    return float(grid[i])


def metrics(y,p,t):
    tn,fp,fn,tp = confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(F1=float(f1_score(y,p>=t)), AUC=float(roc_auc_score(y,p)),
                SPEC=float(tn/(tn+fp)), passed_toxic=int(fp), threshold=t)


def main():
    t0 = time.time()
    df = pd.read_csv(ROOT/'train.csv'); y = df.label.to_numpy()
    # Reuse the exact previous split for meaningful comparisons.
    split = pd.read_csv(ROOT/'outputs/target_f1_087/splits.csv')
    assert len(split)==len(df) and np.array_equal(split.row, np.arange(len(df)))
    old_manifest = json.loads((ROOT/'outputs/target_f1_087/manifest.json').read_text())
    assert hashlib.sha256((ROOT/'train.csv').read_bytes()).hexdigest()==old_manifest['data_sha256']
    groups = split.group.to_numpy()
    train=np.flatnonzero(split.split=='train'); valid=np.flatnonzero(split.split=='validation')
    test=np.flatnonzero(split.split=='test_locked'); dev=np.r_[train,valid]
    for a,b in [(train,valid),(train,test),(valid,test)]: assert not set(groups[a]) & set(groups[b])
    cache=OUT/'features.npz'
    if cache.exists():
        z=np.load(cache); blocks={k:z[k] for k in z.files}
        names=json.loads((OUT/'feature_names.json').read_text())
    else:
        blocks,names=features(df)
        np.savez_compressed(cache,**blocks)
        (OUT/'feature_names.json').write_text(json.dumps(names,ensure_ascii=False,indent=2))
    xs=matrices(blocks); ndesc=blocks['rdkit'].shape[1]
    print('RAW FEATURES', {k:x.shape[1] for k,x in xs.items()},flush=True)
    folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(train,y[train],groups[train]))
    rows=[]; oofs={}
    # Prespecified control: same features and models, without clipping.
    for clip in [False,True]:
        oof={k:np.zeros(len(train)) for k in ['A','B','mean']}
        for i,(tr,va) in enumerate(folds):
            pred,_=fit_pair(xs,y,train[tr],train[va],ndesc,clip)
            for k in oof:oof[k][va]=pred[k]
            print(f'OOF clip={clip} fold={i+1}/3 elapsed={time.time()-t0:.0f}s',flush=True)
        oofs[str(clip)]=oof
        pred,_=fit_pair(xs,y,train,valid,ndesc,clip)
        for k in oof:
            th=threshold(y[train],oof[k])
            rows.append(dict(stage='validation',clip=clip,model=k,OOF_F1=metrics(y[train],oof[k],th)['F1'],
                             **metrics(y[valid],pred[k],th)))
    table=pd.DataFrame(rows); table.to_csv(OUT/'validation_metrics.csv',index=False)
    print(table.to_string(index=False),flush=True)
    # Finalize the requested clipped 50:50 model. Test never selects settings.
    oof={k:np.zeros(len(dev)) for k in ['A','B','mean']}
    for i,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=SEED).split(dev,y[dev],groups[dev])):
        pred,_=fit_pair(xs,y,dev[tr],dev[va],ndesc,True)
        for k in oof:oof[k][va]=pred[k]
        print(f'FINAL OOF fold={i+1}/3',flush=True)
    th={k:threshold(y[dev],oof[k]) for k in oof}
    (OUT/'selection_before_test.json').write_text(json.dumps(dict(weights=[.5,.5],clip_quantiles=[.01,.99],thresholds=th),indent=2))
    pred,models=fit_pair(xs,y,dev,test,ndesc,True)
    final=pd.DataFrame([dict(model=k,**metrics(y[test],pred[k],th[k])) for k in pred])
    final.to_csv(OUT/'test_metrics.csv',index=False);print('TEST\n'+final.to_string(index=False),flush=True)
    joblib.dump(dict(models=models,thresholds=th,names=names,flags=FLAGS),OUT/'models.joblib')
    counts={k:int(v['preprocessing']['keep'].sum()) for k,v in models.items()}
    manifest=dict(raw_features={k:x.shape[1] for k,x in xs.items()},used_features=counts,
                  block_counts={k:v.shape[1] for k,v in blocks.items()},rare_bit_min_frequency=.005,
                  clipping='per-training-fold 1/99% continuous prop/RDKit only; rows preserved',
                  flags=FLAGS,seed=SEED,split_sizes={'train':len(train),'valid':len(valid),'test':len(test)},
                  data_sha256=old_manifest['data_sha256'],weights=[.5,.5],thresholds=th)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    new=pd.read_csv(ROOT/'predict_input.csv'); bn,_=features(new); xn=matrices(bn)
    pn={k:v['model'].predict_proba(transform(xn[k],v['preprocessing']))[:,1] for k,v in models.items()}
    mean=(pn['A']+pn['B'])/2
    output=pd.DataFrame({'SMILES':new.SMILES,'label':(mean>=th['mean']).astype(int),
                         'proba_nontoxic':mean,'proba_A':pn['A'],'proba_B':pn['B']})
    output.to_csv(OUT/'submission.csv',index=False)
    print('DONE used_features',counts,'prediction_rows',len(output),'seconds',round(time.time()-t0),flush=True)
    return final

if __name__=='__main__':
    with threadpool_limits(limits=4): main()
