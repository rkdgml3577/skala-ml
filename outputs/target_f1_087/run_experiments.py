"""Target F1=.87, label 1 = non-toxic. Never evaluates the legacy test set.

Run from repository root: .venv/bin/python outputs/target_f1_087/run_experiments.py
Select candidates/thresholds using 3-fold grouped OOF on legacy training rows.
Only then evaluate the locked choice and two prespecified baselines on validation.
SVM sigmoid margins are scores, not calibrated probabilities.
"""
from pathlib import Path
import hashlib
import importlib.metadata
import itertools
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors as D, rdFingerprintGenerator as FG
from rdkit.Chem.Scaffolds import MurckoScaffold

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent
SEED = 42
JOBS = 4
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore', message='X does not have valid feature names')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, p, th):
    pred = np.asarray(p) >= th
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(F1=float(f1_score(y, pred)), AUC=float(roc_auc_score(y, p)),
                toxic_recall=float(tn / (tn + fp)), toxic_missed=int(fp),
                TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp), threshold=float(th))


def threshold(y, p):
    grid = np.linspace(.10, .80, 141)
    pred = np.asarray(p)[:, None] >= grid
    tp = (pred & (y[:, None] == 1)).sum(0)
    f = 2 * tp / np.maximum(pred.sum(0) + y.sum(), 1)
    # Favor the threshold closest to .5 when F1 ties.
    choices = np.flatnonzero(np.isclose(f, f.max(), atol=1e-12, rtol=0))
    j = choices[np.argmin(abs(grid[choices] - .5))]
    return float(grid[j]), float(f[j])


def molecular_features(mols, clogp):
    patterns = [Chem.MolFromSmarts(s) for s in [
        '[NX3;H2,H1,H0;!$(N[#6]=[O,N,S]);!$(N[a]);!$(N=*);!$([N+])]',
        '[a][N+](=O)[O-]', '[CX3](=O)[OX2H1]', '[a][F,Cl,Br,I]']]
    rows = []
    for m in mols:
        ctr = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
        rows.append([D.CalcTPSA(m), D.CalcNumHBD(m), D.CalcNumHBA(m),
                     D.CalcNumRotatableBonds(m), D.CalcNumAromaticRings(m),
                     D.CalcNumRings(m), D.CalcFractionCSP3(m), m.GetNumHeavyAtoms(),
                     len(m.GetSubstructMatches(patterns[0])),
                     *[int(m.HasSubstructMatch(p)) for p in patterns[1:]],
                     sum(v != '?' for _, v in ctr), sum(v == '?' for _, v in ctr),
                     sum(b.GetStereo() != Chem.BondStereo.STEREONONE for b in m.GetBonds())])
    x = np.asarray(rows, dtype=np.float32)
    return np.column_stack([x, clogp * x[:, 0] / 100, (clogp > 3) & (x[:, 0] < 75), clogp / x[:, 7]])


def prepare():
    data_path = ROOT / 'train.csv'
    manifest = dict(data_sha256=sha(data_path), notebook_sha256=sha(ROOT / '모델링_독성예측_DAY2.ipynb'),
                    script_sha256=sha(Path(__file__)), seed=SEED, target_f1=.87,
                    positive_label='1 = non-toxic', test_evaluated=False,
                    versions={k: importlib.metadata.version(k) for k in
                              ['numpy', 'pandas', 'scikit-learn', 'lightgbm', 'rdkit']})
    df = pd.read_csv(data_path)
    fpcols = [c for c in df if c.startswith(('ecfp_', 'fcfp_', 'ptfp_'))]
    allfp = df[fpcols].to_numpy(np.uint8)
    y = df.label.to_numpy()
    # Reproduce the DAY2 random-number consumption and grouping exactly.
    rng = np.random.default_rng(SEED)
    rng.integers(1, 2**61, size=len(df), dtype=np.int64)
    wc = rng.integers(1, 2**61, size=len(fpcols), dtype=np.int64)
    h = allfp.astype(np.int64) @ wc
    groups = pd.Series(h).groupby(h).ngroup().to_numpy()
    # Confirm no distinct input rows were joined by hash collisions.
    _, counts = np.unique(groups, return_counts=True)
    for g in np.flatnonzero(counts > 1):
        v = allfp[groups == g]
        assert np.all(v == v[0])
    dev, test = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(allfp, y, groups))
    tr, va = next(StratifiedGroupKFold(4, shuffle=True, random_state=SEED).split(dev, y[dev], groups[dev]))
    train, valid = dev[tr], dev[va]
    for a, b in [(train, valid), (train, test), (valid, test)]:
        assert not set(groups[a]) & set(groups[b])
    split = np.full(len(df), 'test_locked', object)
    split[train] = 'train'; split[valid] = 'validation'
    pd.DataFrame({'row': np.arange(len(df)), 'group': groups, 'split': split}).to_csv(OUT / 'splits.csv', index=False)
    manifest['split_sizes'] = {k: int((split == k).sum()) for k in np.unique(split)}
    print('SPLITS', manifest['split_sizes'], flush=True)
    # Only train+validation features are computed. No test scoring occurs below.
    indices = np.r_[train, valid]
    d = df.iloc[indices].reset_index(drop=True)
    mols = [Chem.MolFromSmiles(s) for s in d.SMILES]
    assert all(m is not None for m in mols)
    base = np.column_stack([d[['MolWt', 'clogp', 'sa_score', 'qed']].to_numpy(np.float32),
                            molecular_features(mols, d.clogp.to_numpy())]).astype(np.float32)
    fp = d[fpcols].to_numpy(np.float32)
    blocks = {'base': base, 'provided': fp,
              'ecfp': d[[c for c in fpcols if c.startswith('ecfp_')]].to_numpy(np.float32),
              'fcfp': d[[c for c in fpcols if c.startswith('fcfp_')]].to_numpy(np.float32)}
    for name, radius, chirality in [('m2', 2, False), ('m2chiral', 2, True), ('m3chiral', 3, True)]:
        gen = FG.GetMorganGenerator(radius=radius, fpSize=2048, includeChirality=chirality)
        blocks[name] = np.asarray([gen.GetCountFingerprintAsNumPy(m) for m in mols], np.float32)
    print('Calculating RDKit descriptors', flush=True)
    desc = pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols]).replace([np.inf, -np.inf], np.nan)
    blocks['rdkit'] = desc.to_numpy(np.float32)
    scaffold = np.asarray([MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols])
    manifest['rdkit_descriptor_names'] = list(desc.columns)
    manifest['provided_feature_names'] = fpcols
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    np.savez_compressed(OUT / 'features.npz', **blocks, y=y[indices], group=groups[indices],
                        row=indices, ntrain=len(train), scaffold=scaffold)
    return blocks, y[indices], groups[indices], len(train)


RECIPES = {'F3': ['base', 'provided'], 'F6': ['base', 'provided', 'm2'],
           'extended': ['base', 'provided', 'm2chiral', 'rdkit'],
           'count_r3': ['base', 'm3chiral', 'rdkit']}


def feature_matrix(blocks, recipe):
    return np.column_stack([blocks[k] for k in RECIPES[recipe]])


def tanimoto(x, z):
    # Dot-product Tanimoto; binary inputs reduce to intersection / union.
    xx, zz = sparse.csr_matrix(x), sparse.csr_matrix(z)
    dot = (xx @ zz.T).toarray()
    denom = (x * x).sum(1)[:, None] + (z * z).sum(1)[None, :] - dot
    return np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)


def build_kernel(blocks, a, b, kind, scaler=None):
    if kind == 'provided':
        k = .5 * tanimoto(blocks['ecfp'][a], blocks['ecfp'][b])
        k += .5 * tanimoto(blocks['fcfp'][a], blocks['fcfp'][b])
    else:
        k = .5 * tanimoto(blocks['m2chiral'][a], blocks['m2chiral'][b])
        k += .5 * tanimoto(blocks['m3chiral'][a], blocks['m3chiral'][b])
    # Scaling is fitted only on the model's training rows (b).
    if scaler is None:
        scaler = StandardScaler().fit(blocks['base'][b])
    pa = scaler.transform(blocks['base'][a]); pb = scaler.transform(blocks['base'][b])
    k = .8 * k + .2 * rbf_kernel(pa, pb, gamma=1 / pa.shape[1])
    return np.asarray(k, dtype=np.float64), scaler


def fit_predict(spec, blocks, y, train, evaluate, save_path=None):
    if spec['family'] == 'svm':
        kernel, scaler = build_kernel(blocks, train, train, spec['kernel'])
        model = SVC(C=spec['C'], kernel='precomputed', cache_size=512, random_state=SEED)
        model.fit(kernel, y[train])
        del kernel
        k, _ = build_kernel(blocks, evaluate, train, spec['kernel'], scaler)
        pred = expit(model.decision_function(k))
        if save_path:
            joblib.dump(dict(model=model, scaler=scaler, spec=spec, training_indices=train,
                             score_type='sigmoid decision margin; not calibrated probability'), save_path)
        return pred
    x = feature_matrix(blocks, spec['features'])
    # Select constants and exact duplicate columns on each training fold only.
    xt = x[train]
    good = np.isfinite(xt).any(0) & (np.nanstd(xt, axis=0) > 0)
    selected = np.flatnonzero(good)
    _, unique = np.unique(xt[:, good].T, axis=0, return_index=True)
    selected = selected[np.sort(unique)]
    imputer = SimpleImputer(strategy='median')
    tr = imputer.fit_transform(x[train][:, selected])
    ev = imputer.transform(x[evaluate][:, selected])
    family = spec['family']
    if family == 'lgb':
        model = LGBMClassifier(n_estimators=500, learning_rate=.05, num_leaves=63,
                              verbosity=-1, n_jobs=JOBS, random_state=SEED, **spec.get('params', {}))
    elif family == 'rf':
        model = RandomForestClassifier(n_estimators=500, n_jobs=JOBS, random_state=SEED)
    else:
        model = ExtraTreesClassifier(n_estimators=500, n_jobs=JOBS, random_state=SEED)
    model.fit(tr, y[train])
    if save_path:
        joblib.dump(dict(model=model, selected=selected, imputer=imputer, spec=spec), save_path)
    return model.predict_proba(ev)[:, 1]


SPECS = {
    'RF_F3': dict(family='rf', features='F3'),
    'LGB_F3': dict(family='lgb', features='F3'),
    'LGB_F6': dict(family='lgb', features='F6'),
    'RF_F6': dict(family='rf', features='F6'),
    'LGB_extended': dict(family='lgb', features='extended'),
    'LGB_count_r3': dict(family='lgb', features='count_r3'),
    'ET_extended': dict(family='et', features='extended'),
    **{f'SVM_{k}_C{c}': dict(family='svm', kernel=k, C=c)
       for k in ['provided', 'counts'] for c in [1, 10, 100]},
}


def main():
    t0 = time.time()
    blocks, y, groups, ntrain = prepare()
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=SEED).split(
        np.arange(ntrain), y[:ntrain], groups[:ntrain]))
    fold_id = np.empty(ntrain, int)
    for i, (a, b) in enumerate(folds):
        assert not set(groups[a]) & set(groups[b])
        fold_id[b] = i
    results = []; predictions = {}
    for name, spec in SPECS.items():
        started = time.time(); p = np.empty(ntrain)
        for f, (a, b) in enumerate(folds):
            p[b] = fit_predict(spec, blocks, y, a, b)
            print(name, 'fold', f + 1, f'F1@.5={f1_score(y[b], p[b]>=.5):.4f}', flush=True)
        th, tuned = threshold(y[:ntrain], p)
        results.append(dict(model=name, **metrics(y[:ntrain], p, th),
                            F1_at_05=f1_score(y[:ntrain], p >= .5), seconds=time.time()-started))
        predictions[name] = p
        pd.DataFrame(results).to_csv(OUT / 'oof_search.csv', index=False)
        np.savez_compressed(OUT / 'oof_predictions.npz', **predictions, y=y[:ntrain], fold=fold_id)
        print('OOF_SELECTION', name, f'F1={tuned:.4f}', f'AUC={results[-1]["AUC"]:.4f}', flush=True)
    # Select a single model or two-model mixture entirely from training OOF.
    chosen = max(results, key=lambda r: r['F1'])
    selection = dict(models=[chosen['model']], weights=[1.0], threshold=chosen['threshold'],
                     oof_selection_f1=chosen['F1'])
    for a, b in itertools.combinations(predictions, 2):
        for w in [.25, .5, .75]:
            th, f = threshold(y[:ntrain], w*predictions[a]+(1-w)*predictions[b])
            if f > selection['oof_selection_f1']:
                selection = dict(models=[a,b], weights=[w,1-w], threshold=th, oof_selection_f1=f)
    (OUT/'selection_locked_before_validation.json').write_text(json.dumps(selection, indent=2))
    print('LOCKED SELECTION', selection, flush=True)
    # Fit/evaluate only the locked choice and prespecified baselines.
    train = np.arange(ntrain); valid = np.arange(ntrain, len(y))
    candidates = list(dict.fromkeys(['RF_F3', 'LGB_F3'] + selection['models']))
    vp = {}
    for name in candidates:
        vp[name] = fit_predict(SPECS[name], blocks, y, train, valid, OUT/f'{name}.joblib')
    report = []
    for name in ['RF_F3', 'LGB_F3']:
        th, _ = threshold(y[:ntrain], predictions[name])
        report.append(dict(model=name+'@0.5', **metrics(y[valid], vp[name], .5)))
        report.append(dict(model=name+'@OOF_threshold', **metrics(y[valid], vp[name], th)))
    final = sum(w*vp[name] for name, w in zip(selection['models'],selection['weights']))
    score = metrics(y[valid], final, selection['threshold'])
    report.append(dict(model='OOF_selected', **score))
    pd.DataFrame(report).to_csv(OUT/'validation_results.csv', index=False)
    pd.DataFrame({'row': np.load(OUT/'features.npz')['row'][valid], 'label': y[valid],
                  'score_nontoxic': final, 'prediction': (final>=selection['threshold']).astype(int)}).to_csv(
                      OUT/'validation_predictions.csv', index=False)
    print('VALIDATION\n'+pd.DataFrame(report).to_string(index=False), flush=True)
    print(f'Target met on validation: {score["F1"]>=.87}. Legacy test remains unscored. Seconds: {time.time()-t0:.0f}', flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=JOBS):
        main()
