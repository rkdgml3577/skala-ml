"""Frozen CheMeleon embeddings. Public descriptor-pretrained encoder, no local labels used.
Source: https://chemprop.readthedocs.io/en/main/chemeleon_foundation_finetuning.html
Weights: https://zenodo.org/records/15460715/files/chemeleon_mp.pt
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from chemprop import data,featurizers,nn
from chemprop.data.collate import collate_batch
from rdkit import RDLogger
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]


def main():
 path=OUT/'chemeleon_mp.pt'
 assert hashlib.md5(path.read_bytes()).hexdigest()=='6a80b54fdb7de37ef0374d302f01e8ce','Model checksum mismatch'
 torch.set_num_threads(3);RDLogger.DisableLog('rdApp.*')
 state=torch.load(path,weights_only=True)
 mp=nn.BondMessagePassing(**state['hyper_parameters']);mp.load_state_dict(state['state_dict']);mp.eval()
 agg=nn.MeanAggregation();t=time.time()
 for src,name in [('train.csv','foundation.npy'),('predict_input.csv','foundation_predict.npy')]:
  df=pd.read_csv(ROOT/src,usecols=['SMILES'])
  pts=[data.MoleculeDatapoint.from_smi(s) for s in df.SMILES]
  ds=data.MoleculeDataset(pts,featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer());ds.cache=True
  dl=DataLoader(ds,batch_size=128,shuffle=False,num_workers=0,collate_fn=collate_batch)
  chunks=[]
  with torch.no_grad():
   for i,b in enumerate(dl):
    chunks.append(agg(mp(b.bmg),b.bmg.batch).numpy())
    if i%10==0:print(src,'batch',i,'seconds',round(time.time()-t),flush=True)
  a=np.concatenate(chunks);assert len(a)==len(df) and np.isfinite(a).all();np.save(OUT/name,a)
  print('SAVED',name,a.shape,flush=True)
 (OUT/'foundation_source.json').write_text(json.dumps(dict(url='https://zenodo.org/records/15460715/files/chemeleon_mp.pt',md5='6a80b54fdb7de37ef0374d302f01e8ce',local_labels_used=False,representation='frozen descriptor-pretrained CheMeleon'),indent=2))
if __name__=='__main__':main()
