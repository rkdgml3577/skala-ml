import argparse,time,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import search

def main(prefix):
    _,y,b,g,rows=search.load();tr=rows['train']
    folds=list(search.StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y[tr],g[tr]))
    results=[]
    for name,s in search.SPECS.items():
        if not any(name.startswith(p) for p in prefix.split(',')):continue
        path=search.OUT/f'oof_{name}.npy';t=time.time()
        if path.exists():p=np.load(path)
        else:
            p=np.zeros(len(tr))
            for i,(a,c) in enumerate(folds):
                p[c],_=search.fit_predict(s,b,y,g,tr[a],tr[c]);print(name,'fold',i+1,round(time.time()-t),flush=True)
            np.save(path,p)
        th,_=search.best_th(y[tr],p)
        row=dict(model=name,**search.scores(y[tr],p,th),seconds=round(time.time()-t));results.append(row)
        print('RESULT',row,flush=True)
    pd.DataFrame(results).to_csv(search.OUT/f'extra_{prefix.replace(",","_")}.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prefix',required=True);a=p.parse_args()
    with threadpool_limits(limits=3):main(a.prefix)
