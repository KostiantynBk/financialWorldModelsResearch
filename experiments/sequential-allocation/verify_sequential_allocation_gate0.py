"""Independent exact opportunity check. No use of the author's code, seeds, estimates or data.
Fixed-notional mathematical fixture only. All profits/costs are bps of that notional over six intervals.
To persist the audit: python -I verify_sequential_allocation_gate0.py > verified-sequential-allocation-gate0.json
"""
from fractions import Fraction as F
from itertools import product
import json
N=6; SIGN=(-1,1); W=(F(0),F(1,2),F(1)); COST=F(10)
H={t:list(product(SIGN,repeat=t)) for t in range(1,N+1)}
def tree_mass(retention):
    m={}
    for t,paths in H.items():
        for path in paths:
            same=sum(i==j for i,j in zip(path,path[1:]));flip=t-1-same
            m[path]=sum(p**same*(1-p)**flip for p in retention)/(2*len(retention))
        assert sum(m[p] for p in paths)==1
    return m

def solve(mass,excess):
    # Work in JOINT (un-normalized) probabilities. Children are averaged before a parent picks an action.
    v,chosen={},{}
    for t in reversed(range(1,N+1)):
        for h in H[t]:
            mu=mass[h]
            for old in W:
                rows={new:mu*(excess*h[-1]*new-COST*abs(old-new)) + (sum(v[h+(s,),new] for s in SIGN) if t<N else -mu*COST*new) for new in W}
                mx=max(rows.values());new=min((w for w,s in rows.items() if s==mx),key=lambda w:(abs(w-old),w));chosen[h,old]=new;v[h,old]=rows[new]
    return chosen,sum(v[(s,),F(0)] for s in SIGN)

def score(rule,m,excess):
    earn=fees=0;by={}
    for path in H[N]:
        before=F(0);path_earn=path_fee=0;acts=[]
        for t in range(1,N+1):
            h=path[:t];now=rule(h,before);acts.append(now);path_earn+=now*excess*h[-1];path_fee+=COST*abs(now-before);before=now
        path_fee+=COST*before
        earn+=m[path]*path_earn;fees+=m[path]*path_fee;by[path]=acts
    return earn-fees,earn,fees,by

def experiment(qs,expect):
    m=tree_mass(qs);pooled=tree_mass([sum(qs)/len(qs)]);smart,root=solve(m,expect);plain,root_simple=solve(pooled,expect);v={};holdings={}
    for k,fun in [('known_law',lambda h,x:smart[h,x]),('pooled',lambda h,x:plain[h,x]),('sign',lambda h,x:F(h[-1]>0)),('cash',lambda h,x:F(0))]:
        net,gross,fees,by=score(fun,m,expect);v[k]={'net_exact':str(net),'net_bps_per_episode':float(net),'gross_bps_per_episode':float(gross),'fees_bps_per_episode':float(fees)};holdings[k]=by
    assert F(v['known_law']['net_exact'])==root
    changed=[h for h in H[N] if holdings['known_law'][h]!=holdings['pooled'][h]];gap=root-max(F(x['net_exact']) for k,x in v.items() if k!='known_law');return {'expected_net_bps_by_policy':v,'best_known_law_advantage_exact_bps':str(gap),'best_known_law_advantage_bps':float(gap),'six_sign_sequences':len(H[N]),'sequences_with_difference':len(changed),'true_probability_of_a_difference':float(sum(m[h] for h in changed)),'first_decision_stages_with_difference_zero_indexed':sorted(set(j for h in changed for j,(a,b) in enumerate(zip(holdings['known_law'][h],holdings['pooled'][h])) if a!=b))}

if __name__=='__main__':
    q=[F(9,10),F(1,2)]; net=F(40)*(2*F(65,100)-1);p=experiment(q,net);n=experiment([F(7,10)]*2,net);a=experiment(q,F(0));assert F(p['best_known_law_advantage_exact_bps'])==F(9989,50000);assert F(n['best_known_law_advantage_exact_bps'])==F(a['best_known_law_advantage_exact_bps'])==0 and n['sequences_with_difference']==0;assert a['expected_net_bps_by_policy']['known_law']['net_bps_per_episode']==0
    print(json.dumps({'scope':'Exact invented six-interval mathematical example. No fitting, simulation sampling, protected data, Arena change or market backtest.','opportunity_gate_bps_per_episode_strictly_greater_than':1,'passes':p['best_known_law_advantage_bps']>1,'primary':p,'indistinguishable_regimes':n,'no_directional_signal':a},indent=2,allow_nan=False))
