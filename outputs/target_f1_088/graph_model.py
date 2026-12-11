"""Chemprop message passing plus fold-scaled RDKit descriptors; no LightGBM import."""
from pathlib import Path
import argparse,json,time,warnings
import numpy as np
import pandas as pd
import torch
from torch import nn as tnn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score,roc_auc_score
from rdkit import RDLogger
from chemprop import data,featurizers,nn,models
from chemprop.data.collate import collate_batch
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
RDLogger.DisableLog('rdApp.*')


def preprocess(x,tr):
 with warnings.catch_warnings():
  warnings.simplefilter('ignore',RuntimeWarning)
  med=np.nanmedian(np.where(np.isfinite(x[tr]),x[tr],np.nan),axis=0)
 med=np.nan_to_num(med);z=np.where(np.isfinite(x),x,med)
 continuous=np.array([j<4 or np.any(abs(z[tr,j]-np.round(z[tr,j]))>1e-5) for j in range(z.shape[1])])
 lo=np.full(z.shape[1],-np.inf);hi=np.full(z.shape[1],np.inf)
 lo[continuous],hi[continuous]=np.quantile(z[tr][:,continuous],[.01,.99],axis=0)
 z=np.clip(z,lo,hi);mu=z[tr].mean(0);sd=z[tr].std(0);sd[sd<1e-6]=1
 return np.clip((z-mu)/sd,-5,5).astype(np.float32),dict(median=med,lower=lo,upper=hi,mean=mu,std=sd)


def network(nphys,foundation=False):
 if foundation:
  pre=torch.load(OUT/'chemeleon_mp.pt',weights_only=True)
  mp=nn.BondMessagePassing(**pre['hyper_parameters']);mp.load_state_dict(pre['state_dict'])
 else:mp=nn.BondMessagePassing(d_h=128,depth=3,dropout=.15)
 ffn=nn.BinaryClassificationFFN(input_dim=mp.output_dim+nphys,hidden_dim=128,n_layers=2,dropout=.25)
 return models.MPNN(mp,nn.MeanAggregation(),ffn)


def train_predict(df,x,tr,ev,epochs=30,seed=42,prefix=None,checkpoints=(10,20,30),foundation=False):
 torch.set_num_threads(3);torch.manual_seed(seed)
 xx,state=preprocess(x,tr)
 pts=[data.MoleculeDatapoint.from_smi(s,y=np.array([v],np.float32),x_d=d)
      for s,v,d in zip(df.SMILES,df.label,xx)]
 ds=data.MoleculeDataset(pts,featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())
 ds.cache=True
 train=DataLoader(torch.utils.data.Subset(ds,tr.tolist()),batch_size=64,shuffle=True,
                  collate_fn=collate_batch,num_workers=0,generator=torch.Generator().manual_seed(seed))
 evaluation=DataLoader(torch.utils.data.Subset(ds,ev.tolist()),batch_size=128,shuffle=False,collate_fn=collate_batch,num_workers=0)
 model=network(x.shape[1],foundation)
 opt=torch.optim.AdamW([{'params':model.message_passing.parameters(),'lr':.0001 if foundation else .001},
                       {'params':model.predictor.parameters(),'lr':.001}],weight_decay=.001)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=10 if foundation else 30,eta_min=.00001 if foundation else .0001)
 preds={};t=time.time()
 for epoch in range(1,epochs+1):
  model.train();loss_sum=0
  for batch in train:
   logits=model.predictor.train_step(model.fingerprint(batch.bmg,batch.V_d,batch.X_d))
   loss=tnn.functional.binary_cross_entropy_with_logits(logits,batch.Y*.98+.01)
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();loss_sum+=loss.item()
  scheduler.step()
  if foundation or epoch%5==0:print(prefix,'epoch',epoch,'loss',round(loss_sum/len(train),4),'seconds',round(time.time()-t),flush=True)
  if epoch in checkpoints:
   model.eval()
   with torch.no_grad():preds[epoch]=np.concatenate([model(b.bmg,b.V_d,b.X_d).numpy().ravel() for b in evaluation])
   if prefix:torch.save(dict(state_dict=model.state_dict(),preprocessing=state,epoch=epoch,nphys=x.shape[1],foundation=foundation),OUT/f'{prefix}_epoch{epoch}.pt')
 return preds


def main():
 df=pd.read_csv(ROOT/'train.csv');y=df.label.to_numpy()
 z=np.load(ROOT/'outputs/lgbm_two_features/features.npz');x=np.column_stack([z['prop'],z['rdkit']])
 split=pd.read_csv(ROOT/'outputs/target_f1_087/splits.csv');tr=np.flatnonzero(split.split=='train');g=split.group.to_numpy()
 preds={e:np.zeros(len(tr)) for e in [10,20,30]}
 for fold,(a,c) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y[tr],g[tr])):
  p=train_predict(df,x,tr[a],tr[c],prefix=f'graph_fold{fold}')
  for e in preds:preds[e][c]=p[e]
 for e,p in preds.items():
  np.save(OUT/f'oof_Graph_epoch{e}.npy',p)
  ts=np.arange(.05,.951,.005);fs=[f1_score(y[tr],p>=t) for t in ts]
  print('RESULT',e,'F1',max(fs),'AUC',roc_auc_score(y[tr],p),'threshold',ts[np.argmax(fs)],flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--job');parser.add_argument('--predict');parser.add_argument('--output');args=parser.parse_args()
 if args.predict:
  from rdkit import Chem
  from rdkit.Chem import Descriptors
  torch.set_num_threads(3)
  ckpt=torch.load(args.predict,weights_only=False);model=network(ckpt['nphys'],ckpt.get('foundation',False));model.load_state_dict(ckpt['state_dict']);model.eval()
  df=pd.read_csv(ROOT/'predict_input.csv');mols=[Chem.MolFromSmiles(s) for s in df.SMILES]
  rd=pd.DataFrame([Descriptors.CalcMolDescriptors(m) for m in mols]).replace([np.inf,-np.inf],np.nan)
  x=np.column_stack([df[['MolWt','clogp','sa_score','qed']],rd]).astype(np.float32);st=ckpt['preprocessing']
  x=np.where(np.isfinite(x),x,st['median']);x=np.clip(x,st['lower'],st['upper'])
  x=np.clip((x-st['mean'])/st['std'],-5,5).astype(np.float32)
  pts=[data.MoleculeDatapoint.from_smi(s,x_d=d) for s,d in zip(df.SMILES,x)]
  ds=data.MoleculeDataset(pts,featurizer=featurizers.SimpleMoleculeMolGraphFeaturizer())
  dl=DataLoader(ds,batch_size=128,shuffle=False,num_workers=0,collate_fn=collate_batch)
  with torch.no_grad():p=np.concatenate([model(b.bmg,b.V_d,b.X_d).numpy().ravel() for b in dl])
  np.save(args.output,p)
 elif args.job:
  j=json.loads(Path(args.job).read_text());df=pd.read_csv(ROOT/'train.csv')
  z=np.load(ROOT/'outputs/lgbm_two_features/features.npz');x=np.column_stack([z['prop'],z['rdkit']])
  p=train_predict(df,x,np.array(j['train']),np.array(j['evaluate']),epochs=j['epochs'],prefix=j['prefix'],checkpoints=(j['epochs'],),foundation=j.get('foundation',False))
  np.save(OUT/f"{j['prefix']}_pred.npy",p[j['epochs']])
 else:main()
