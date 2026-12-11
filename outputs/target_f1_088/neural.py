"""Fingerprint SVD + descriptor MLP. Every transform fits only training rows."""
import warnings
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning


def encode(x,bundle):
    n=bundle['nphys']
    phys=np.clip(bundle['physical_scaler'].transform(x[:,:n]),-5,5)
    fp=sparse.csr_matrix(np.log1p(np.maximum(x[:,n:],0)))
    projected=bundle['svd'].transform(fp)
    projected=np.clip(bundle['fingerprint_scaler'].transform(projected),-5,5)
    return np.column_stack([phys,projected]).astype(np.float32)


def fit_predict(x,y,xv,epochs=40,seed=42,nphys=240):
    ps=StandardScaler().fit(x[:,:nphys])
    fp=sparse.csr_matrix(np.log1p(np.maximum(x[:,nphys:],0)))
    svd=TruncatedSVD(n_components=min(256,fp.shape[1]-1),random_state=seed)
    projected=svd.fit_transform(fp)
    fs=StandardScaler().fit(projected)
    bundle=dict(physical_scaler=ps,fingerprint_scaler=fs,svd=svd,nphys=nphys,epochs=epochs)
    model=MLPClassifier(hidden_layer_sizes=(128,64),alpha=1.0,batch_size=128,
                        learning_rate_init=.001,max_iter=epochs,early_stopping=False,
                        random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        model.fit(encode(x,bundle),y)
    bundle['model']=model
    return model.predict_proba(encode(xv,bundle))[:,1],bundle


def predict(bundle,x):return bundle['model'].predict_proba(encode(x,bundle))[:,1]
