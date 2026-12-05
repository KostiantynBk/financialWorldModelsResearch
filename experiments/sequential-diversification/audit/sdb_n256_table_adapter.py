"""Frozen-policy tables only. Set SDB_TABLES to the table dir after a freeze receipt has been checked.
Evaluation does not import the author's scoring, training, hidden-state filter or book mechanics.
The on-policy action table is meaningful only on its own policy's book. Separately check against capsules.
"""
from pathlib import Path
import os, numpy as np

def get_policies():
    root=Path(os.environ['SDB_TABLES']).resolve(); out={}
    for p in sorted(root.glob('*.npz')):
        with np.load(p,allow_pickle=False) as data:
            stages={d+4:np.asarray(data[f'd{d+1}']).reshape(-1).copy() for d in range(3)}
        for depth,v in stages.items():
            assert len(v)==4**depth and v.dtype.kind in 'iu' and v.min()>=0 and v.max()<=5
        def f(h,b,stages=stages):
            # Author: A down/up=0/1, B down/up=2/3. Auditor: B down/up=0/1, A down/up=2/3.
            hh=np.bitwise_xor(h.astype(np.int64),2); n=hh.shape[1]; ix=hh@(4**np.arange(n-1,-1,-1,dtype=np.int64)); return stages[n][ix]
        key=p.stem
        if key in ('H','F','C1','M'):key='author_'+key
        assert key not in out;out[key]=f
    assert len(out)>=10, (root,list(out))
    return out
