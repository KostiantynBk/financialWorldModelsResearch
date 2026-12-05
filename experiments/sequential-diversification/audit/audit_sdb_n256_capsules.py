"""Post-freeze auditor. Independently reconstructs greedy decisions from safe NumPy weights and
observed history, and checks those decisions against the author's frozen tables. Includes a
probability-calibration audit against the exact *observable event* law (not hidden state labels).
Run only after checking a complete freeze receipt; no refit/selection.
"""
from pathlib import Path
import sys, os, json, hashlib, importlib.util
import numpy as np
ROOT=Path(__file__).resolve().parent

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
S=module('n256_score',ROOT/'verify_sdb_n256.py');AD=module('n256_tables',ROOT/'sdb_n256_table_adapter.py')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    cfg=json.loads((p/'config.json').read_text(encoding='utf-8-sig')); w={}
    if 'weights_sha256' in cfg:
        f=p/'weights.npz';assert cfg['weights_sha256']==sha(f)
        with np.load(f,allow_pickle=False) as z:w={k:np.ascontiguousarray(z[k]) for k in z.files};assert all(np.isfinite(v).all() for v in w.values())
        h=hashlib.sha256()
        for k,v in sorted(w.items()):h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        assert h.hexdigest()==cfg['content_digest']
    return cfg,w

def slots(h):
    n,depth=h.shape;out=np.zeros((n,7,3));out[:,:depth,0]=1;out[:,:depth,1]=2*(h%2)-1;out[:,:depth,2]=2*(h//2)-1;return out.reshape(n,-1)

def feat(h,b):
    n,depth=h.shape;one=np.zeros((n,3));one[:,depth-4]=1;s=b[:,1:].sum(1)
    return np.column_stack((slots(h),np.log(b[:,0]/s),b[:,1]/s-.5,one))

def forward(X,w,key):
    for i in [0,2,4]:
        X=X@w[f'{key}p{i}']+w[f'{key}p{i+1}'];X=np.tanh(X) if i<4 else X
    return X

def decide(q,b):
    target=np.array([0,0,.25,.5,.75,1.]);y=b[:,1]/b[:,1:].sum(1);m=np.column_stack([np.ones(len(b),bool),np.abs(y[:,None]-target[None,1:])>1e-12]);q=np.where(m,q,-np.inf);out=q.argmax(1);tie=(q>=q.max(1,keepdims=True)-1e-14)&m
    for i in np.flatnonzero(tie.sum(1)>1):
        if tie[i,0]:out[i]=0;continue
        ca=np.flatnonzero(tie[i]);turn={c:S.transact(b[i:i+1],np.array([c]))[2].item() for c in ca};mt=min(turn.values());out[i]=min([c for c in ca if turn[c]<=mt+1e-12],key=lambda c:(abs(target[c]-.5),target[c]))
    return out

def check_net(path,cfg,w,tab):
    diffs=[]
    def policy(h,b):
        typ=cfg['type'];Q=forward(feat(h,b),w,('actor_' if typ=='actor' else f'd{h.shape[1]-3}_'))
        if typ=='D':
            assert Q.shape[1]==12,('D not fixed two-feedback contract',Q.shape);Q=Q.reshape(len(h),2,6).max(1)  # locked direct head: column = 6 * continuation + action
        ac=decide(Q,b);tbl=tab(h,b);diffs.append(int((ac!=tbl).sum()));return ac
    metrics,actions,_=S.run(policy);return dict(independent_net_log_bp=metrics['net_log_bp'],differences_vs_frozen_table_per_stage=diffs,table_agrees=not any(diffs))

def wm_check(w,blind):
    results=[]
    for n in [4,5,6]:
        h,prob=S.P[n];oh=np.zeros((len(h),7));oh[:,n]=1;X=forward(np.column_stack([slots(h),oh]),w,'wm_');P=np.exp(X-X.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
        a=np.array([S.gate.pA(tuple(int(c)//2 for c in row)) for row in h]);truth=np.column_stack([a,a,1-a,1-a])/2 # AUTHOR coding A-/A+/B-/B+
        def loss(p):return float(-np.sum(prob[:,None]*truth*np.log(np.maximum(p,1e-300))))
        out={'decision':n-3,'conditional_model_event_nll_nats':loss(P),'true_observable_law_event_nll_nats':loss(truth),'conditional_model_mean_abs_cushion_probability_error':float(prob@np.abs(P[:,:2].sum(1)-a)),'conditional_model_mean_abs_up_probability_error':float(prob@np.abs(P[:,1::2].sum(1)-.5))}
        if blind is not None:out['blind_event_nll_nats']=loss(np.asarray(blind)[None,:])
        results.append(out)
    return results

def main():
    base=Path(sys.argv[1]).resolve();out_path=Path(sys.argv[2]).resolve();os.environ['SDB_TABLES']=str(base/'tables');tables=AD.get_policies();caps={p.parent.name:(p.parent,*load(p.parent)) for p in (base/'capsules').glob('*/config.json')};out={};blind=None
    for name,(p,c,w) in caps.items():
        if c.get('type') in ('blind','null','N-model'):
            for k in ['probs','p','event_probs']:
                if k in c and np.shape(c[k])==(4,):blind=c[k]
    for name,(p,c,w) in sorted(caps.items()):
        if c['type'] in ('actor','D'):
            out[name]=check_net(p,c,w,tables[name])
        if c['type']=='wm':out[name]={'true_observable_calibration':wm_check(w,blind)}
    assert sum(1 for _,(_,c,_) in caps.items() if c['type']=='actor')==8
    text=json.dumps({'n_capsules':len(caps),'results':out},indent=2,allow_nan=False);out_path.write_text(text+'\n',encoding='utf-8');print(text)
if __name__=='__main__':main()
