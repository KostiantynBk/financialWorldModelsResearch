"""Independent SDB Gate 0: exact observed-history masses by summing ALL hidden sequences,
exhaustive causal backward induction, separate forward execution of each chosen policy.
Uses float64 only for valuations/logs and normalized transition probabilities. No RNG,
market data, imports from the author, model fitting, repository paths or external services.
python -I -B verify_sdb_gate0.py
"""
from itertools import product
from functools import lru_cache
from math import fsum,log
import json, hashlib
from pathlib import Path

FEE=.001; ETA=(1-FEE)/(1+FEE); A=1; B=0
BOOK=(1.,.5,.5); MENU=(0.,.25,.5,.75,1.); EPS=1.e-14
hidden=list(product((B,A),repeat=7));den=2*10**6*5**7
prior=[9**sum(s==t for s,t in zip(h,h[1:])) for h in hidden]
# Direct brute force marginalization using integer weights for each observed cushion sequence.
numer={o:sum(p*4**sum(i==j for i,j in zip(h,o)) for h,p in zip(hidden,prior)) for o in hidden}
assert sum(numer.values())==den
for length in reversed(range(7)):
    for h in product((B,A),repeat=length):numer[h]=numer[h+(B,)]+numer[h+(A,)]
assert numer[()]==den

def pA(h):return numer[h+(A,)]/numer[h]

def fill(book,x=None):
    core,a,b=book;sat=a+b;y=a/sat
    if x is None or abs(x-y)<1.e-15:return book,0.,0.
    # Sell enough of the overweight holding to buy the other, paying for both legs from sales.
    if y>x:
        sold=(a-x*sat)/(1-x*(1-ETA));after=(core,a-sold,b+sold*ETA)
    else:
        sold=(x*sat-a)/(ETA+x*(1-ETA));after=(core,a+sold*ETA,b-sold)
    assert sold>0 and min(after)>-5.e-15 and abs(after[1]/(after[1]+after[2])-x)<1.e-14
    turn=sold*(1+ETA);fee=FEE*turn;assert abs(sum(book)-sum(after)-fee)<2.e-15
    return after,turn,fee

def actions(book):
    y=book[1]/(book[1]+book[2]);return (None,)+tuple(x for x in MENU if abs(y-x)>1.e-15)

def best(values,book):
    mx=max(s for _,s in values)
    def key(x):return (x is not None,0 if x is None else fill(book,x)[1],0 if x is None else abs(x-.5),0 if x is None else x)
    return min((x for x,s in values if mx-s<=EPS),key=key)

def nextbook(book,obs,coin):
    c,a,b=book;cush=1-coin*.1;other=1+coin*.1
    return (c*other,a*(cush if obs==A else other),b*(other if obs==A else cush))

def branches(h,book,prob):
    for o,p in [(A,prob),(B,1-prob)]:
        for coin in (-1,1):yield p*.5,h+(o,),nextbook(book,o,coin)

def one(book,q):
    values=[]
    for act in actions(book):
        after=fill(book,act)[0]
        v=fsum(p*log(sum(b)/2.) for p,_,b in branches((),after,q));values.append((act,v))
    return best(values,book)

def opt(h,book,actions_log):
    if len(h)==7:return log(sum(book)/2)
    values=[]
    for act in actions(book):
        after=fill(book,act)[0]
        v=fsum(p*opt(hh,bb,actions_log) for p,hh,bb in branches(h,after,pA(h)));values.append((act,v))
    pick=best(values,book);actions_log[(h,book)]=pick
    return next(s for x,s in values if x==pick)

def evaluate():
    warm=list(product((B,A),repeat=4));pol={};root=fsum((numer[h]/den)*opt(h,BOOK,pol) for h in warm)
    def decide(arm,h,book):
        if arm=='H':return None
        if arm=='F':return .5
        if arm=='M':return one(book,pA(h))
        if arm=='C1':return one(book,(1+sum(h[-4:]))/6.)
        if arm=='K':return pol[h,book]
        raise KeyError(arm)
    results={};edge={};seen=set()
    for arm in ['H','F','C1','M','K']:
        rows=[];roots={}
        # Forward scoring is independent of the Bellman recursion: fixed complete outcome paths,
        # terminal probability from hidden-trajectory marginalization, and actual pre-fill holdings.
        for o,weight in sorted((p,numer[p]) for p in hidden):
            for flips in product((-1,1),repeat=3):
                prob=weight/(den*8);book=BOOK;fee=0.;ntr=0
                for i,coin in enumerate(flips):
                    h=o[:4+i];action=decide(arm,h,book)
                    if i==0:roots[h]=action
                    if arm=='K':seen.add((h,book))
                    after,turn,charge=fill(book,action);fee+=charge;ntr+=turn>0
                    book=nextbook(after,o[4+i],coin)
                rows.append((prob,log(sum(book)/2)*10000.,sum(book),fee,ntr))
        vals=[fsum(r[0]*r[i] for r in rows) for i in range(1,5)]
        assert abs(fsum(r[0] for r in rows)-1)<1e-14 and abs(vals[1]+vals[2]-2)<5e-14
        results[arm]=dict(zip(('expected_net_log_bps','expected_terminal_wealth','expected_fees','expected_number_of_trading_boundaries'),vals))
        for h,x in roots.items():
            mirror=tuple(1-v for v in h);assert x is None and roots[mirror] is None or x is not None and abs(x+roots[mirror]-1)<1.e-12
        edge[arm]={''.join('A' if v else 'B' for v in h):x for h,x in sorted(roots.items()) if x is not None}
    k=results['K']['expected_net_log_bps'];assert abs(k-root*10000)<1.e-9;assert all(k+1e-10>=r['expected_net_log_bps'] for r in results.values());assert all(one((c,.5,.5),.5) is None for c in (.5,1.,2.))
    base=max(('H','F','C1'),key=lambda a:results[a]['expected_net_log_bps']);a=k-results[base]['expected_net_log_bps'];b=k-results['H']['expected_net_log_bps']
    return {'scope':'No learning, sampling, or observed market data. Exhaustive mathematical probe on a finite invented law. Gains here are in expected log wealth, not mean dollars.',
        'protocol_hashes':{'proposed_law':'e749172eccc366ef61dcaa52163d3c8f7dd93adf23ff9d7f67f7ee37eec0816b','before_results_clarifications':'67c981ce023c02bc88d12167dfef7c44f10f360b477bed32c0e288ee66423fec'},
        'independent_method':'Integer sums over 128 hidden trajectories for each cushion path; four warm-up market signs integrated out; float64 log valuation. Separate backward and forward passes.',
        'observable_paths':4**7,'payoff_distinct_paths':len(hidden)*8,'visited_K_book_and_public_history_states':len(seen),'backward_forward_K_error_bps':abs(k-root*10000),
        'results':results,'best_feasible':base,'K_minus_best_feasible_net_log_bps':a,'K_minus_myopic_known_law_net_log_bps':k-results['M']['expected_net_log_bps'],'K_minus_never_trade_net_log_bps':b,
        'economic_room_strictly_over_1_bp':a>1,'learning_room_at_least_1_bp':b>=1,'first_nonhold_targets_including_initial_F_noops':edge}

if __name__=='__main__':print(json.dumps(evaluate(),indent=2,allow_nan=False))
