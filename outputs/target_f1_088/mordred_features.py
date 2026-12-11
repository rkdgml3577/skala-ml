from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from rdkit import Chem,RDLogger
from mordred import Calculator,descriptors
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]

def main():
 RDLogger.DisableLog('rdApp.*')
 df=pd.read_csv(ROOT/'train.csv',usecols=['SMILES']);calc=Calculator(descriptors,ignore_3D=True)
 # Exact longest-path descriptors can dominate runtime; retain other 2D families.
 calc.descriptors=[d for d in calc.descriptors if '.DetourMatrix' not in type(d).__module__]
 names=[str(d) for d in calc.descriptors]
 print('descriptors',len(names),flush=True)
 mols=[Chem.MolFromSmiles(s) for s in df.SMILES];rows=[];t=time.time()
 for i,r in enumerate(calc.map(mols,nproc=2,quiet=True),1):
  rows.append(np.asarray(r.fill_missing(np.nan),dtype=np.float32))
  if i%500==0:print('molecules',i,'seconds',round(time.time()-t),flush=True)
 x=np.asarray(rows,np.float32);x[~np.isfinite(x)]=np.nan
 np.save(OUT/'mordred.npy',x)
 (OUT/'mordred_names.json').write_text(json.dumps(names))
 print('DONE',x.shape,flush=True)
if __name__=='__main__':
 with threadpool_limits(limits=1):main()
