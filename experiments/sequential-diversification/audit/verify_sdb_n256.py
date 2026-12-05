"""Independent, ex-ante SDB pilot scorer. Enumerate *all* warm-up signs as well as future observations.
python -I -B verify_sdb_n256.py [--adapter reviewed_inference_adapter.py] [--out file.json]
The optional adapter defines get_policies() -> dict name -> callable(past_codes,book)-> action_ids.
Past event code: 2*[cushion A]+[core +]. Book columns are core, A, B before next fill; no future.
Action IDs: 0 HOLD, 1 target 0, 2 target .25, 3 target .50, 4 target .75, 5 target 1.
No author training program is imported or used by the scoring algorithm.
"""
import argparse, hashlib, importlib.util, json
from pathlib import Path
from itertools import product
import numpy as np

HERE=Path(__file__).resolve().parent
FEE=.001; ETA=(1-FEE)/(1+FEE); LEVEL=np.array([0,0,.25,.5,.75,1.]); KSCORE=-36.55362776826142

def mod_file(s,path):
    m=importlib.util.spec_from_file_location(s,path);lib=importlib.util.module_from_spec(m);m.loader.exec_module(lib);return lib
# Marginal masses computed by summing hidden identity paths in an independently written Gate-0 solver.
gate=mod_file('sdb_gate_independent',HERE/'verify_sdb_gate0.py')

def paths(n):
    a=np.array(list(product(range(4),repeat=n)),dtype=np.int8)
    w=np.array([gate.numer[tuple(int(c)//2 for c in row)]/(gate.den*(2**n)) for row in a]);assert abs(w.sum()-1)<2e-14
    return a,w
P={n:paths(n) for n in range(4,8)}

def transact(book,acts):
    core,a,b=book.T; sat=a+b;y=a/sat
    assert ((acts>=0)&(acts<=5)).all()
    x=np.where(acts==0,y,LEVEL[acts]); x=np.where(np.abs(y-x)<=1e-14,y,x)
    sellA=np.maximum(a-x*sat,0)/(1-x*(1-ETA));sellB=np.maximum(x*sat-a,0)/(ETA+x*(1-ETA))
    sellA=np.where(x<y,sellA,0);sellB=np.where(x>y,sellB,0)
    turn=(1+ETA)*(sellA+sellB);fee=FEE*turn
    new=np.column_stack([core,a-sellA+ETA*sellB,b-sellB+ETA*sellA]); tiny=np.abs(new)<1e-14;new[tiny]=0
    assert (new>=0).all() and np.max(np.abs(new.sum(1)+fee-book.sum(1)))<1e-13
    assert np.max(np.abs(x-new[:,1]/new[:,1:].sum(1)))<1e-13
    duplicate=np.logical_and(acts!=0,turn==0)
    return new,x,turn,fee,duplicate

def increment(book):
    # The four children of each observable prefix are lexicographic: B down / B up / A down / A up.
    E=np.array([[.9,.9,1.1],[1.1,1.1,.9],[.9,1.1,.9],[1.1,.9,1.1]])
    return (book[:,None,:]*E[None,:,:]).reshape(-1,3)

def never(h,b):return np.zeros(len(h),dtype=int)
def fixed(h,b):return np.where(np.abs(b[:,1]/b[:,1:].sum(1)-.5)<1e-14,0,3)
def myopic(h,b,priv=False):
    # enumerated HOLD first, then less turnover, nearest .5 and lower fraction on exact ties
    ph=(1+(h[:,-4:]//2).sum(1))/6 if not priv else np.array([gate.pA(tuple(int(c)//2 for c in row)) for row in h]);probs=np.stack([(1-ph)*.5,(1-ph)*.5,ph*.5,ph*.5],1)
    vals=[];turns=[];ys=[]
    for i in range(6):
        n,y,t,_,_=transact(b,np.full(len(b),i,dtype=int));rows=increment(n).sum(1).reshape(-1,4);vals.append((probs*np.log(rows)).sum(1));turns.append(t);ys.append(y)
    q=np.stack(vals,1);mx=q.max(1);out=np.empty(len(b),dtype=np.int8)
    for j in range(len(b)):
        out[j]=min((i for i in range(6) if q[j,i]>=mx[j]-1e-14),key=lambda i:(i!=0,turns[i][j],abs(ys[i][j]-.5),ys[i][j]))
    return out

def run(fun):
    book=np.tile([1.,.5,.5],(len(P[4][0]),1)); cost=trades=turnover=dup=0.; records=[];root=None; means=[]
    for depth in (4,5,6):
        h,w=P[depth]; assert h.shape==(len(book),depth)
        hp=h.copy();bp=book.copy();hp.setflags(write=False);bp.setflags(write=False)
        raw=np.asarray(fun(hp,bp));assert raw.shape==(len(h),) and np.isfinite(raw).all() and (raw.astype(int)==raw).all();acts=raw.astype(int)
        new,y,t,f,du=transact(book,acts); cost+=w@f;trades+=w@(t>1e-14);dup+=w@du;turnover+=w@(t/book.sum(1))
        records.append((acts,y));means.append(dict(satellite_A=float(w@y),postfill_core_weight=float(w@(new[:,0]/new.sum(1)))))
        if root is None:root=[float(w@(acts==i)) for i in range(6)]
        book=increment(new)
    w=P[7][1];wealth=book.sum(1);ew=float(w@wealth);score=float(w@np.log(wealth/2)*10000);assert abs(ew+cost-2)<3e-13 and score<=KSCORE+1.e-8
    return dict(net_log_bp=score,regret_bp=KSCORE-score,gain_over_never_trade_bp=score+37.83713133597592,expected_terminal_wealth=ew,expected_total_fees=float(cost),expected_trade_boundaries=float(trades),expected_turnover_over_own_nav_sum=float(turnover),weighted_duplicate_hold_choices_over_three=float(dup),root_action_probabilities=root,weight_means_per_decision=means),records,wealth

def pair(a,b):
    gap=a[0]['net_log_bp']-b[0]['net_log_bp']; ratios={};ds=[];al=[];dev=[]
    for i,((aa,x),(bb,y)) in enumerate(zip(a[1],b[1])):
        w=P[4+i][1];ds.append(float(w@(np.abs(x-y)>1e-9)));al.append(float(w@(aa!=bb)));dev.append(float(w@np.abs(x-y)))
    dreg=b[0]['regret_bp'];return dict(paired_net_log_gain_bp=gap,fraction_of_comparator_regret_removed=gap/dreg if dreg>1e-9 else None,probability_different_actual_satellite_mix_by_decision=ds,mean_probability_different_actual_mix=float(np.mean(ds)),mean_abs_satellite_mix_difference=float(np.mean(dev)),probability_different_action_label_by_decision=al,probability_more_terminal_dollars=float(P[7][1]@(a[2]>b[2]+1e-12)),probability_fewer_terminal_dollars=float(P[7][1]@(a[2]<b[2]-1e-12)))

def main():
    cmd=argparse.ArgumentParser();cmd.add_argument('--adapter',type=Path);cmd.add_argument('--out',type=Path);args=cmd.parse_args();funs={'H':never,'F':fixed,'C1':myopic,'M':lambda h,b:myopic(h,b,True)};custom=[]
    if args.adapter:
        ext=mod_file('sdb_frozen_policy_bridge',args.adapter); fs=ext.get_policies();assert not set(fs)&set(funs);custom=list(fs);funs.update(fs)
    res={k:run(f) for k,f in funs.items()};checks={'H':-37.83713133597592,'F':-38.46130832464539,'C1':-36.94853206966199,'M':-36.80852773413935};err=max(abs(res[k][0]['net_log_bp']-s) for k,s in checks.items());assert err<1e-8
    pairs={k+' minus '+j:pair(res[k],res[j]) for k in custom for j in funs if j!=k};d=dict(scope='Independent exhaustive synthetic evaluation only; actor weights held fixed; 16384 terminal paths, not training replications.',action_ids=['HOLD',0,.25,.5,.75,1],decision_prefix_counts=[256,1024,4096],terminal_histories=len(P[7][0]),known_optimal_net_log_bp=KSCORE,max_reference_replay_error_bp=err,results={k:v[0] for k,v in res.items()},paired=pairs)
    text=json.dumps(d,indent=2,allow_nan=False);(args.out.write_text(text+'\n',encoding='utf-8') if args.out else print(text))
    if args.out:print('Reference replay error (log bp):',err);print('\n'.join(f'{k:<18} score={v[0]["net_log_bp"]:.7f} regret={v[0]["regret_bp"]:.7f} trades={v[0]["expected_trade_boundaries"]:.4f}' for k,v in res.items()))
if __name__=='__main__':main()
