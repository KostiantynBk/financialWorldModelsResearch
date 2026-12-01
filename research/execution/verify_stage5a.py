"""Read-only audit of the published/local Stage 5a gate. Call with the experiment directory as argv[1].
Uses only existing Jan 2023-Dec 2025 BTC/ETH spot archives. No download, neural fit, test tape or repo writes.
Reuses the local data parser, time grid, liquidity factor and randomized log/rule fitting. Independently builds
all schedules, derives cost coefficients, implements receding-horizon planning, and resamples calendar days.
Also checks the fitting-window boundary without changing the registered result. Single-thread BLAS is recommended.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import volatility as vol
import impact as imp
from calibrate_crypto import to_bars, last_return, log_price_bps, imbalance


def market_before_2026(s):
    months = vol.TRAIN + vol.VALIDATION
    assert months[-1] == '2025-12' and all(x < '2026' for x in months)
    files = [root / 'data' / 'binance' / f'{s}-1m-{m}.zip' for m in months]
    assert all(p.is_file() for p in files)
    b = to_bars(np.vstack([vol._file_rows(p) for p in files]))
    return vol.Market(s, b.minute, last_return(log_price_bps(b.close)), np.log1p(b.volume), imbalance(b.volume,b.taker_buy), b.observed)


def grid(blocks, weights, lives):
    actions = np.array([v + (True,) for v in itertools.product([True,False],repeat=blocks-1)],bool)
    rem = np.ones(len(actions)); f = np.zeros((len(actions),blocks*5))
    for k in range(blocks):
        u = actions[:,k]*rem/(blocks-k); f[:,5*k:5*k+5] = u[:,None]/5; rem -= u
    assert np.allclose(f.sum(1),1) and (f>=0).all()
    if blocks==12: assert np.max(np.cumsum(f,axis=1)-(np.arange(60)+1)/60)<1e-12
    m = np.arange(5*blocks); lag = m[None,:]-m[:,None]; w = np.asarray(weights); rho = 2.**(-1./np.asarray(lives))
    kernel = sum(p*np.where(lag>0, r**np.maximum(0,lag), 0) for p,r in zip(w,rho))
    # Coefficient of eta[t] in cost for a whole schedule: self cost and its effect on every later fill.
    q = f*(f/2. + f @ kernel.T)
    tail = f @ (rho[None,:]**m[:,None]); return f, q, tail


def forecasts(m, train_end, strict):
    x = np.log(m); idx = np.arange(0,train_end,7); a = np.zeros(60); b = np.ones(60); ends=[]
    for j in range(1,60):
        good = np.isfinite(x[idx]) & np.isfinite(x[idx+j]); ends.append(int((good & (idx+j>=train_end)).sum()))
        if strict: good &= idx+j < train_end
        b[j],a[j] = np.polyfit(x[idx[good]],x[idx[good]+j],1)
    return a,b,max(ends)


def choose(e_obs, forecast, weights, lives):
    # Observed strengths through the previous block update the disturbance; forecast() only uses current state.
    n = len(e_obs); rem = np.ones(n); w=np.asarray(weights); rho=2.**(-1./np.asarray(lives)); d = np.zeros((n,len(w)))
    v=np.zeros_like(e_obs); delta=np.zeros((n,11))
    for k in range(12):
        steps = 12-k; start=k*5
        if steps==1: now=np.ones(n,bool)
        else:
            _,q,tail = grid(steps,w,lives); h=len(q)//2; z=forecast(start)
            for s in range(0,n,128):
                sl=slice(s,s+128); score=(z[sl] @ q.T)*rem[sl,None]**2 + (d[sl] @ tail.T)*rem[sl,None]
                delta[sl,k]=score[:,:h].min(1)-score[:,h:].min(1)
            now=delta[:,k]<=0
        u=now*rem/steps; rem-=u
        for t in range(start,start+5):
            v[:,t]=u/5; d=(d+np.outer(v[:,t]*e_obs[:,t],w))*rho
    assert np.allclose(v.sum(1),1)
    return v,delta


def evaluate(v, eta, w, lives):
    rho = 2.**(-1./np.asarray(lives)); d = np.zeros((len(v),len(rho))); c=np.zeros(len(v)); w=np.asarray(w)
    for i in range(60):
        c+=v[:,i]*(d.sum(axis=1)+eta[:,i]*v[:,i]/2); d=(d+np.outer(eta[:,i]*v[:,i],w))*rho
    return c


def bci(v,day):
    _,idx=np.unique(day,return_inverse=True); num=np.bincount(idx,v); den=np.bincount(idx)
    blocks=np.random.default_rng(0).integers(len(num),size=(2000,len(num)))
    return [float(v.mean()),*map(float,np.quantile(num[blocks].sum(1)/den[blocks].sum(1),[.025,.975]))]


def world(w,lives,exp,market,m,ids,tr_ids,seed,fc,strict_fc,train_end,strict_rules=False):
    w,lives=tuple(w),tuple(lives); f,q,_=grid(12,w,lives); base=5./q[0].sum(); idx=ids[:,None]+np.arange(60); eta=base*m[idx]**exp
    logs,obs,hrs=imp.make_logs(market,tr_ids,imp.Law(w,lives,exp,base),m,3000,seed); rule,info=imp.fit_recovery_rule(logs,obs)
    rule_uses_val=int((hrs+89>=train_end).sum()); rule_s=rule
    if strict_rules and rule_uses_val:
        v2,p2,_=imp.make_logs(market,tr_ids[tr_ids+89<train_end],imp.Law(w,lives,exp,base),m,3000,seed); rule_s,_=imp.fit_recovery_rule(v2,p2)
    fixed=int(np.argmin(q @ eta.mean(axis=0))); hind=np.empty(len(ids),int)
    for j in range(0,len(ids),128): hind[j:j+128]=(eta[j:j+128] @ q.T).argmin(axis=1)
    def true_schedule(co):
        a,b,_=co
        return choose(eta,lambda t: base*np.exp((a[None,:60-t]+np.outer(np.log(m[ids+t]),b[:60-t]))*exp),w,lives)
    vt,delta=true_schedule(fc)
    def rule_schedule(rr):
        # Constant liquidity + identical starting inventories imply same decisions for every hour within this market.
        e_r=np.full((1,60),rr.eta); vf,_=choose(e_r,lambda t:e_r[:,t:],rr.weights,rr.half_lives); return np.broadcast_to(vf,eta.shape)
    vr=rule_schedule(rule)
    vs={'true':vt,'rule':vr,'twap':np.broadcast_to(f[0],eta.shape),'hindsight':f[hind],'best_fixed':np.broadcast_to(f[fixed],eta.shape)}
    c={n:evaluate(v,eta,w,lives) for n,v in vs.items()}; c['strict_true']=c['true']; c['strict_rule']=c['rule']
    if exp:
        vst,_=true_schedule(strict_fc); c['strict_true']=evaluate(vst,eta,w,lives)
        if rule_uses_val: c['strict_rule']=evaluate(rule_schedule(rule_s),eta,w,lives)
    move=np.column_stack([np.zeros(len(ids)),np.cumsum(market.r[idx[:,:-1]],axis=1)]); short={n:c[n]+(v*move).sum(1) for n,v in vs.items()}
    return c,short,{'rule':info,'logged_responses_crossing_cutoff':rule_uses_val,'max_liquidity_regression_pairs_crossing_cutoff_per_horizon':fc[2], 'wait_share_true':float((delta>0).mean()), 'mean_abs_delta':float(abs(delta).mean()),'max_control_or_hindsight_gap':float(np.max(np.abs(c['true']-c['hindsight'])))}


def main():
    reported=json.loads((root/'results/stage5a_gate.json').read_text()); records={k:[] for k in ('C','S')}; meta={}; days=[]
    for name,seed in [('BTCUSDT',5001),('ETHUSDT',5002)]:
        market=market_before_2026(name); m=imp.liquidity_factor(market,vol.TRAIN); tr=vol.hour_starts(market,vol.TRAIN); val=vol.hour_starts(market,vol.VALIDATION)
        d=market.minute[val]//1440; days.append(d); tr_end=val[0]; assert vol.month_of(market.minute[[tr_end-1,tr_end]]).tolist()==['2025-06','2025-07']
        fc=forecasts(m,tr_end,False); sf=forecasts(m,tr_end,True); meta[name]={}
        for n,w,l,e in [('S',(.5,.5),(2,30),1),('C',(1.,),(5,),0)]:
            c,s,info=world(w,l,e,market,m,val,tr,seed,fc,sf,tr_end,strict_rules=True); records[n].append((c,s)); meta[name][n]=info
    result={'source':'local archives, Jan 2023-Dec 2025 only; no Stage 5 test months','market_hours':len(np.concatenate(days)),'calendar_days':len(np.unique(np.concatenate(days))),'metadata':meta}
    day=np.concatenate(days)
    for name,values in records.items():
        c={n:np.concatenate([i[0][n] for i in values]) for n in values[0][0]}; short={n:np.concatenate([i[1][n] for i in values]) for n in values[0][1]}; means={n:float(v.mean()) for n,v in c.items()}; sh={n:float(v.mean()) for n,v in short.items()}
        keys=list(short); icis={n:bci(c['true']-c[n],day) for n in ['twap','rule','best_fixed']}; cv={n:float(np.sort(v)[-round(len(v)*.05):].mean()) for n,v in short.items()}
        max_diff=max(abs(means[n]-reported[name]['mean_cost'][n]) for n in keys)
        max_ci_diff=max(max(abs(np.array(icis[n])-reported[name]['true-'+n])) for n in icis)
        assert max_diff<1e-9 and max_ci_diff<1e-9 and all(abs(sh[n]-reported[name]['shortfall'][n])<1e-9 for n in keys) and all(abs(cv[n]-reported[name]['shortfall_cvar95'][n])<1e-9 for n in keys)
        result[name]={'cost':means,'full_shortfall':sh,'cvar95_shortfall':cv,'known_law_minus_comparator_95':icis,'max_abs_mean_cost_diff':float(max_diff),'max_abs_ci_diff':float(max_ci_diff),'strict_cutoff_true_minus_rule_95':bci(c['strict_true']-c['strict_rule'],day),'strict_cutoff_true_minus_twap_95':bci(c['strict_true']-c['twap'],day)}
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__': main()
