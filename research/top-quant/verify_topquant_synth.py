"""Independent navigator harness. Run with python -B -X utf8 this_file.py; synthetic only."""
import sys, json, math
from pathlib import Path
from datetime import timedelta
from fractions import Fraction as F

BUILD=Path(__file__).resolve().parents[2] / 'experiments' / 'top-quant-synthetic'
sys.path.insert(0,str(BUILD))
from synthledger.calendar import make_calendar
from synthledger.data import MarketData, Quote, Filing, Split, CashDividend, MembershipEvent
from synthledger.errors import LedgerError, LookAheadError

A,B='ZZQ-PAPER','ZZQ-INK'
OUT={}
def eq(name, actual, expected):
    if isinstance(expected, (int,float,F)) and not isinstance(expected,bool):
        assert math.isclose(actual,float(expected),rel_tol=0,abs_tol=1e-8),(name,actual,expected)
    else: assert actual==expected,(name,actual,expected)
    OUT[name]=actual

def asof_checks():
    c=make_calendar(28); prior=c[0].open_ts-timedelta(days=1); after=c[1].close_ts+timedelta(seconds=1)
    pe=prior.date()-timedelta(days=20); f0=Filing(A,pe,0,after,(('operating-cash-flow',5.),)); f1=Filing(A,pe,1,c[4].close_ts,(('operating-cash-flow',500.),)); timed=[MembershipEvent(A,'ADD',prior,0),MembershipEvent(B,'ADD',c[1].close_ts+timedelta(seconds=1),4)]
    mk=lambda last: MarketData(c,[{A:Quote(15 if s<4 else last), B:Quote(10)} for s in range(len(c))],timed,(f0,f1))
    x,y=mk(1),mk(1000); before=x.as_of(1); after_view=x.as_of(2)
    eq('after-close filing unavailable before release',before.filings(A),[])
    eq('eligible at close after one full session',[f.values[0][1] for f in after_view.filings(A)],[5.])
    eq('later restatement does not overwrite first publication',[f.values[0][1] for f in x.as_of(15).filings(A)],[5.]); eq('future addition not announced at t=1', any(e.security==B for e in before.announced_membership()),False); eq('future member not current before effective',B in x.as_of(3).members_now(),False); eq('added at effective session',B in x.as_of(4).members_now(),True)
    eq('altering unseen price leaves past returns unchanged',x.as_of(3).total_returns(A,3),y.as_of(3).total_returns(A,3));
    try: before.quote(A,2)
    except LookAheadError: eq('future quote refused',True,True)
    else: raise AssertionError('future quote allowed')

def accounting_checks():
    from synthledger.assumptions import Assumptions
    from synthledger.ledger import Ledger,Decision
    c=make_calendar(45); prior=c[0].open_ts-timedelta(days=1)
    def toy(ap,bp,events=(),actions=(),halt=()):
        n=len(c); return MarketData(c,[{A:Quote(ap(s),s not in halt),B:Quote(bp(s))} for s in range(n)], [MembershipEvent(A,'ADD',prior,0),MembershipEvent(B,'ADD',prior,0),*events],actions=actions)
    def buy(l,weights): return l.submit(Decision.weights(l.arm,l.t,'fixed',weights))
    def hold(l): return l.submit(Decision.hold(l.arm,l.t))
    m=toy(lambda s:10 if s<=1 else 12,lambda s:10,[MembershipEvent(A,'EXIT',c[2].close_ts,3)],halt=(3,)); l=Ledger(m,'exit',Assumptions(fee_rate=.01),initial_nav=101); buy(l,{A:1}); r=l.advance(); eq('full buy fee',r.fee,1); eq('full buy shares',l.shares[A],10); eq('full buy NAV',r.nav,100); hold(l); r=l.advance(); eq('hold at 12 NAV',r.nav,120); eq('no optional hold fee',r.fee,0); hold(l); r=l.advance(); eq('halted exit no phantom sale',r.traded_value,0); r=l.advance(); eq('compulsory exit fee',r.compulsory_fee,1.2); eq('compulsory exit net cash',r.cash,F(1188,10)); eq('final charge only once incl terminal',l.finish()['total_fees'],2.2)
    actions=(CashDividend(A,c[0].close_ts,2,4,1),); m=toy(lambda s:10 if s<2 else 9,lambda s:10,actions=actions); l=Ledger(m,'div',Assumptions(fee_rate=0),initial_nav=100); buy(l,{A:1}); l.advance(); hold(l); r=l.advance(); eq('ex cash nonspendable',r.cash,0); eq('div receivable',r.receivable,10); eq('ex NAV no windfall',r.nav,100); buy(l,{B:1}); r=l.advance(); eq('sold A but retained receivable',r.receivable,10); eq('could buy only 9 B',l.shares[B],9); r=l.advance(); eq('pay date cash',r.cash,10); eq('receivable cleared',r.receivable,0); eq('pay NAV not double counted',r.nav,100)
    m=toy(lambda s:10 if s<2 else 5,lambda s:10,actions=(Split(A,c[0].close_ts,2,2),)); l=Ledger(m,'split',Assumptions(fee_rate=.01),initial_nav=101); buy(l,{A:1}); l.advance(); r=l.advance(); eq('2:1 doubles shares',l.shares[A],20); eq('2:1 no fabricated return',r.nav,100); eq('2:1 no fee',r.fee,0)
    def drift(last):
        m=toy(lambda s:10 if s<=20 else last,lambda s:10); l=Ledger(m,'drift',Assumptions(fee_rate=.01),initial_nav=1000); buy(l,{A:.4,B:.4}); l.advance(); eq('entry cash after buying 800 with fee',l.cash,192);
        while l.t<20:l.advance()
        receipt=buy(l,{A:.4,B:.4}); return l,l.advance(),receipt
    l,r,rec=drift(15); l2,r2,rec2=drift(10); eq('t-known decision record invariant to next price',rec['sha256'],rec2['sha256']); eq('drifted equity notional',r.traded_value,200); eq('drifted fee',r.fee,2); eq('drifted end NAV',r.nav,1190); eq('drifted residual cash',r.cash,236.4); eq('future endpoints genuinely differ',abs(r.nav-r2.nav)>100,True)
    m=toy(lambda s:10 if s<2 else 11,lambda s:10 if s<2 else 9); ls=[Ledger(m,'hold'+str(i),Assumptions(fee_rate=0),initial_nav=100) for i in range(2)]; nav=[]
    for i,l in enumerate(ls): buy(l,{[A,B][i]:1}); l.advance(); hold(l); nav.append(l.advance().nav)
    eq('identical HOLD different positions different wealth',nav,[110.,90.]);

def randomized_cost_oracle():
    # Independent reference on integer/rational cash and prices, not code imported from the engine.
    import random
    from synthledger.ledger import plan_rebalance
    rng=random.Random(49481); largest=0.; cases=257
    for _ in range(cases):
        px=[rng.randrange(2,87),rng.randrange(3,62)]; q=[rng.randrange(21),rng.randrange(24)]; old=[F(x*y) for x,y in zip(px,q)]; cash=F(rng.randrange(1,151)); rec=F(rng.randrange(15)); v=sum(old)+cash+rec; wa=rng.randrange(101); w=[F(wa,100),F(rng.randrange(101-wa),100)]; k=F(rng.randrange(15),1000); h=F(rng.randrange(11),1000)
        target=[wt*v for wt in w]; sells=[max(0,x-y) for x,y in zip(old,target)]; buys=[max(0,y-x) for x,y in zip(old,target)]; pocket=cash+sum(sells)*(1-h)*(1-k); scale=min(1,pocket/(sum(buys)*(1+h)*(1+k))) if sum(buys) else 1; bought=[u*scale for u in buys]; costs=k*(sum(sells)*(1-h)+sum(bought)*(1+h))+h*(sum(sells)+sum(bought)); left=pocket-sum(bought)*(1+h)*(1+k); endval=[x-s+b for x,s,b in zip(old,sells,bought)]; assert sum(endval)+left+rec==v-costs
        names=(A,B); actual=plan_rebalance(dict(zip(names,q)),float(cash),float(rec),dict(zip(names,map(Quote,px))),tuple(zip(names,map(float,w))),set(names),float(k),float(h)); comparisons=[(actual.cost,costs),(actual.cash_after,left)]+[(actual.shares_after.get(n,0)*price,value) for n,price,value in zip(names,px,endval)]; largest=max(largest,max(abs(float(x)-float(y)) for x,y in comparisons)); assert largest<1e-8
    OUT['random self-financing rational oracle']={'cases':cases,'max_abs_error_currency_units':largest}

def regression_results(strict=False):
    from synthledger.assumptions import Assumptions
    from synthledger.ledger import Ledger,Decision
    from synthledger.data import StockDistribution
    c=make_calendar(6); ev=[MembershipEvent(s,'ADD',c[0].open_ts-timedelta(days=1),0) for s in (A,B)]; div=CashDividend(B,c[0].close_ts,2,4,1); sp=StockDistribution(A,c[0].close_ts,2,B,1); quotes=[{A:Quote(20 if i<2 else 10),B:Quote(11 if i<2 else 10)} for i in range(len(c))]; res=[]
    for acts in [(sp,div),(div,sp)]:
        try:
            m=MarketData(c,quotes,ev,actions=acts); l=Ledger(m,'test',Assumptions(fee_rate=0),initial_nav=100); l.submit(Decision.weights('test',0,'all',{A:1})); l.advance(); z=l.advance(); res.append([z.nav,z.receivable])
        except (ValueError,RuntimeError,LedgerError) as e: res.append('rejected:'+type(e).__name__)
    m=MarketData(c,quotes,ev); l=Ledger(m,'visibility'); seen=[]
    def obs(state):
        try: v=state.market.quotes(state.t+1)[A].price
        except (AttributeError,LookAheadError): v='unavailable'
        seen.append(v); return None
    l.run(obs,1); OUT['cross-name ex-date reversal (prior close entitlement is zero B)']=res; OUT['future quote through documented policy callback']=seen
    if strict: assert (res==[[100.,0],[100.,0]] or (isinstance(res[0],str) and res[0]==res[1])) and seen==['unavailable'],(res,seen)

def risk_checks():
    from synthledger.metrics import shadow_score, max_drawdown, annualized_mean_log_diff
    eq('flat cash score undefined',shadow_score([1.0]*21).value,None); eq('no spurious infinite score on constant growth',shadow_score([1.002**i for i in range(21)]).value,None); eq('equal terminal NAV but interim 20 percent drawdown',max_drawdown([1,.8,1]+[1.]*18),.2); eq('half-equity fixture 10 percent drawdown',max_drawdown([1,.9,1]+[1.]*18),.1); eq('flat path no drawdown',max_drawdown([1.]*21),0.); eq('paired net log differences telescope with equal terminal and start',annualized_mean_log_diff([1.0,.8,1.0],[1.0,1.0,1.0]),0.)

def addition_and_compulsory(strict=False):
    from synthledger.assumptions import Assumptions
    from synthledger.ledger import Ledger,Decision
    from synthledger.data import CashAcquisition
    c=make_calendar(6); prior=c[0].open_ts-timedelta(days=1); ae=MembershipEvent(A,'ADD',prior,0); join=MembershipEvent(B,'ADD',c[0].close_ts,1); q=[{A:Quote(10),**({B:Quote(17)} if i else {})} for i in range(len(c))]; m=MarketData(c,q,[ae,join]); l=Ledger(m,'join',Assumptions(fee_rate=.01),initial_nav=100)
    try:
        rec=l.submit(Decision.weights('join',0,'add',{B:.5})); out=l.advance(); join_result={'projected_fee_fraction':rec['projected_fee_fraction'],'actual_fraction':out.fee/100}; ok=abs(rec['projected_fee_fraction']-.005)<1e-10
    except LedgerError as e: join_result={'candidate_rejected':type(e).__name__}; ok=True
    q=[{A:Quote(10),B:Quote(10)} for s in c.sessions]; ev=[ae,MembershipEvent(B,'ADD',prior,0),MembershipEvent(B,'EXIT',c[1].close_ts,2)]; action=CashAcquisition(B,c[0].close_ts,2,4,10); m=MarketData(c,q,ev,actions=[action]); l=Ledger(m,'consideration',Assumptions(fee_rate=.01),initial_nav=101); l.submit(Decision.weights(l.arm,0,'old',{B:1})); l.advance(); target=((A,1.0),); projected=l.projected_fee_fraction(target); l.submit(Decision.weights(l.arm,1,'want-A',{A:1})); r=l.advance(); er={'projected':projected,'actual_optional_fee':r.fee-r.compulsory_fee,'receivable':r.receivable}; OUT['missing t quote does not create free option']=join_result; OUT['known unsettled cash consideration not buying power in projection']=er
    if strict: assert ok and abs(projected)<1e-10 and er['actual_optional_fee']==0 and er['receivable']==100,(join_result,er)

if __name__=='__main__':
    strict='--require-fixes' in sys.argv; asof_checks(); accounting_checks(); randomized_cost_oracle(); risk_checks(); regression_results(strict); addition_and_compulsory(strict); print(json.dumps(OUT,indent=2,sort_keys=True))
