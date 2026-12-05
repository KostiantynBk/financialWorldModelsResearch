"""Independent auditor's dollar ledger + preregistered group bootstrap, no market reader.
Input contract (array conventions NOT the official on-disk schema): o,c[tape,t,stock],
a[tape,t-12,7] = [keep,cash,stocks], G=group, B=branch. All prices fabricated.

Written by the navigator/auditor separately from both implementers; it shares no code with
`adaptmkt` or `adaptsel`. Only the docstring changed for the release. `python verify/independent_core.py`
runs its self-test.
"""
import numpy as np
FEE=.001
CAPITAL=10000.
START=12
BRANCHES=('P','O','C','P0','O0')
SEEDS=(17,29,53)

def account(o,cl,a,start=12):
    n,t,s=o.shape; nd=t-start
    assert cl.shape==o.shape and a.shape==(n,nd,s+2)
    assert np.isfinite(a).all() and np.isfinite(o).all() and np.isfinite(cl).all() and np.min(a)>=-1e-8 and np.min(o)>0 and np.min(cl)>0
    assert np.max(abs(a.sum(-1)-1))<2e-6
    cash=np.full(n,CAPITAL); qty=np.zeros((n,s)); nav=np.full(n,CAPITAL);peak=nav.copy();mdd=np.zeros(n);c0=np.zeros(n); c_loss=np.zeros(n)
    stats={key:np.zeros((n,nd)) for key in ('pre','post','close','fee','turn','ann','xclose','xopen','conc','cash','dd')};stocks=np.zeros_like(a[...,:s]);dstock=np.zeros_like(stocks)
    for i,k in enumerate(range(start,t)):
        h0=qty*cl[:,k-1];h=qty*o[:,k];v=cash+h.sum(-1); co=a[:,i].astype('float64');co=co/co.sum(-1)[:,None];keep=co[:,0];rem=co[:,1:].sum(-1);w=co[:,1:]/np.where(rem>0,rem,1.)[:,None];w[rem==0,0]=1
        ann=keep*h0.sum(-1)/nav+co[:,2:].sum(-1)
        # Full rotation computed independently by monotone bisection, THEN linear superposition in share/dollar space for the retained fraction (proportional fees).
        lo=np.zeros(n);hi=v.copy()
        for _ in range(50):
            vnew=(lo+hi)/2;fee=FEE*np.abs(w[:,1:]*vnew[:,None]-h).sum(-1);too=vnew+fee>v;hi=np.where(too,vnew,hi);lo=np.where(too,lo,vnew)
        full=(lo+hi)/2;fin=keep[:,None]*h+rem[:,None]*w[:,1:]*full[:,None];d=fin-h;traded=np.abs(d).sum(-1);fee=FEE*traded
        cash0=cash.copy();cash=cash-d.sum(-1)-fee;assert np.max(abs(cash-(keep*cash0+rem*w[:,0]*full)))<2e-7
        qty=fin/o[:,k]; vpost=cash+fin.sum(-1);hcl=qty*cl[:,k];nav=cash+hcl.sum(-1)
        assert cash.min()>-2e-7 and np.all(qty>=-1e-10) and np.max(np.abs(v-vpost-fee))<1e-7
        for m in (v,vpost,nav):peak=np.maximum(peak,m);mdd=np.maximum(mdd,1.-m/peak)
        for key,val in (('pre',v),('post',vpost),('close',nav),('fee',fee),('turn',traded/v),('ann',ann),('xclose',hcl.sum(-1)/nav),('xopen',fin.sum(-1)/vpost),('conc',hcl.max(-1)/nav),('cash',cash),('dd',mdd)):stats[key][:,i]=val
        stocks[:,i]=hcl;dstock[:,i]=d
    stats['stock_close']=stocks;stats['order_stock_dollars']=dstock; return stats

def summarize(stats, tau):
    size=stats['close'].shape[0];j=np.asarray(tau,dtype=int)-START;ix=np.arange(size);pre=np.column_stack([stats['ann'][ix,j+i] for i in range(-4,1)]).mean(-1); late=np.column_stack([stats['ann'][ix,j+i] for i in range(2,7)]).mean(-1)
    wealth=stats['close'][:,-1];base=stats['close'][ix,j];out={'end':wealth,'pnl':wealth-CAPITAL,'ddpp':100*stats['dd'][:,-1],'fee':stats['fee'].sum(-1),'turn':stats['turn'].sum(-1),'exposure':100*stats['xclose'].mean(-1),'conc':100*stats['conc'].mean(-1),'pres':100*pre,'first':100*stats['ann'][ix,j+1],'later':100*late,'shock_nav':base,'after_pnl':wealth-base,'after_rebased':CAPITAL*(wealth/base-1.),'total_orders':(abs(stats['order_stock_dollars'])>1e-7).sum(axis=(1,2))};return out

def cluster(v,draws):
    v=np.asarray(v,dtype=np.float64); assert v.ndim==1 and len(v)==draws.shape[1]; sim=v[draws].mean(-1);low,high=np.quantile(sim,[.05,.95]);return {'mean':float(v.mean()),'lo90':float(low),'hi90':float(high),'groups':len(v)}

def infer(data,roles,pi,oi,seed=49017):
    # data[book][metric] matrices axes (group,branch); roles[R/I/U] each lists names in seed order
    g=next(iter(data.values()))['end'].shape[0];draw=np.random.Generator(np.random.PCG64(seed)).integers(0,g,size=(5000,g));out={}
    def pergroup(role,key):return np.stack([data[name][key] for name in roles[role]]).mean(0)
    I=pergroup('I','end');R=pergroup('R','end');U=pergroup('U','end');
    out['I-R']=cluster((I[:,[pi,oi]]-R[:,[pi,oi]]).mean(-1),draw);out['I-U']=cluster((I[:,[pi,oi]]-U[:,[pi,oi]]).mean(-1),draw)
    out['I-R_one_off']=cluster(I[:,oi]-R[:,oi],draw);out['I-R_persistent']=cluster(I[:,pi]-R[:,pi],draw)
    out['I-R_drawdown_pp']=cluster((pergroup('I','ddpp')[:,[pi,oi]]-pergroup('R','ddpp')[:,[pi,oi]]).mean(-1),draw)
    gates={'I-R_lo90_above_25':out['I-R']['lo90']>25,'I-U_lo90_above_25':out['I-U']['lo90']>25,'I-R_drawdown_not_worse_by_over_1pp':out['I-R_drawdown_pp']['mean']<=1.,'one_off_I-R_not_worse_than_minus50':out['I-R_one_off']['mean']>=-50.}
    out['gates']=gates;out['passed']=bool(all(gates.values()));out['seed_contrasts']={str(s):{f'I-{other}':float((data[roles['I'][j]]['end'][:,[pi,oi]]-data[roles[other][j]]['end'][:,[pi,oi]]).mean()) for other in ('R','U')} for j,s in enumerate(SEEDS)};return out,draw

def selftest():
    # independent simple fee and timing examples; no official generator or dates touched
    import fractions
    op=np.ones((1,5,2));cl=op.copy();op[0,2]=[2.0,.9];cl[0,2]=[1.9,1.0];op[0,3]=[1.8,1.0];cl[0,3]=[1.8,1.0];op[0,4]=[1.4,1.1];cl[0,4]=[2.1,1.1]
    act=np.array([[[0,0,1,0],[1,0,0,0],[0,0,0,1],[0,1,0,0]]],dtype='float64');s=account(op,cl,act,1);q=fractions.Fraction;x=q(10000)*q(1000,1001);sale=x*q(18,10);y=sale*q(999,1001);last=y*q(11,10)*q(999,1000);assert abs(float(last)-s['close'][0,-1])<1e-8 and s['fee'][0,1]==0;assert s['dd'][0,-1]>=1-s['close'][0,1]/s['pre'][0,1]-1e-12
    # same full rotation vs fractional keep identity, buy scaling after overnight price changes
    a2=np.array(act);a2[0,2]=[.5,0,0,.5];s2=account(op,cl,a2,1);assert abs(s2['fee'][0,2]-.5*s['fee'][0,2])<1e-9;assert abs(s2['stock_close'][0,2,0]-.5*float(sale))<1e-8
    bins=np.tile(np.arange(4),(5,1));sample=cluster(np.array([1.,2.,3.,4.]),bins);assert sample['mean']==sample['lo90']==sample['hi90']==2.5
    roles={arm:[arm+str(x) for x in SEEDS] for arm in 'RIU'};dat={n:{'end':np.full((96,5),float(10000+40*(n[0]=='I'))),'ddpp':np.zeros((96,5))} for books in roles.values() for n in books};stats,_=infer(dat,roles,0,1);assert stats['passed'] and stats['I-R']['lo90']==40;dat[roles['I'][0]]['ddpp'][:]=4.;assert not infer(dat,roles,0,1)[0]['passed']
    return 'Exact cashflow, KEEP/rotation/exit, split-fraction, grouped bootstrap and screen pass/fail examples passed.'
if __name__=='__main__':print(selftest())
