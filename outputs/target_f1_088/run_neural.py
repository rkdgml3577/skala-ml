import time
import numpy as np
from threadpoolctl import threadpool_limits
import search

def main():
    _,y,b,g,rows=search.load();tr=rows['train']
    folds=list(search.StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y[tr],g[tr]))
    for name in ['MLP_compact_20','MLP_compact_40']:
        t=time.time();p=np.zeros(len(tr));s=search.SPECS[name]
        if (search.OUT/f'oof_{name}.npy').exists():continue
        for i,(a,c) in enumerate(folds):
            p[c],_=search.fit_predict(s,b,y,g,tr[a],tr[c]);print(name,i+1,round(time.time()-t),flush=True)
        np.save(search.OUT/f'oof_{name}.npy',p)
        th,f=search.best_th(y[tr],p);print('RESULT',name,search.scores(y[tr],p,th),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=4):main()
