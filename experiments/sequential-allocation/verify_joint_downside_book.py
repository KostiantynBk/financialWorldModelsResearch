"""Independent arithmetic audit; no market series, generator selection, sampling, training or external dependencies.

Start with fixed core shares and an A/B book worth 1. Sell an exact fraction of one holding,
use the sale proceeds to buy the other including fees, then mark the book. Compare this
real cash-flow arithmetic to the independent target-weight formula and exact no-trade test.
Run `python -I -B verify_joint_downside_book.py`; stdout is a small JSON audit receipt.
"""
from fractions import Fraction as F
from itertools import product
from math import log1p
import json

def sign(x): return (x>0)-(x<0)

def trade(y,k,direction,part):
    # direction +1 = sell B, buy A. Book value measured in fill-time dollars. Core unchanged.
    a,b=y,1-y
    size=(b if direction==1 else a)*part
    funds=size*(1-k)
    buy=funds/(1+k)
    if direction==1: a,b=a+buy,b-size
    else: a,b=a-size,b+buy
    fees=k*(size+buy)
    assert funds==buy*(1+k) and a+b==1-fees and min(a,b)>=0 and a+b>0
    return a,b,size,buy,fees

def audit():
    count=book=balanced=full=0
    # These are finite bookkeeping inputs, not a financial or stochastic data-generating process.
    for y,k,direction,part in product([F(0),F(1,4),F(1,2),F(3,4),F(1)], [F(0),F(1,1000),F(1,100),F(1,5)], [-1,1], [F(0),F(1,3),F(1)]):
        a,b,order,_,fees=trade(y,k,direction,part); x=a/(a+b); e=sign(x-y);z=abs(x-y); eta=(1-k)/(1+k)
        q=(1+k*e*(2*y-1))/(1+k*e*(2*y-1)+2*k*z)
        assert q==a+b and ((x==y and order==0) or (e==direction and order>0));book+=1
        for K,C,A,B in product([F(0),F(1),F(3)], [F(3,4),F(5,4)], [F(1,2),F(1),F(3,2)], [F(1,2),F(1),F(3,2)]):
            M=K*C+y*A+(1-y)*B; W=K*C+a*A+b*B
            bought,sold=(A,B) if direction==1 else (B,A)
            assert W-M==order*(eta*bought-sold)
            scaled=(z/(1+k*e*(2*y-1)+2*k*z))*(e*(A-B)-k*(A+B))/M
            assert W/M==1+scaled
            if order>0:
                assert sign(W-M)==sign(bought/sold-(1+k)/(1-k));full+=1
            if y==F(1,2):
                # Same core and swap A/B gross factors. Geometric mean comparison without log rounding.
                Wmirror=K*C+a*B+b*A
                assert W*Wmirror<=M*M
                assert (W*Wmirror==M*M) == (order==0 or (k==0 and A==B));balanced+=1
            count+=1
    # One human-readable accounting example. Size and trading charge are assumed for this unit check only.
    a,b,order,buy,fees=trade(F(1,2),F(1,1000),1,F(1));sat=50;core=50
    return {'scope':'Arithmetic fixtures only; no drawn market paths, economic parameter selection, fitting or performance estimate.',
      'independent_fill_books':book,'one_period_marks_verified':count,'positive_sales_break_even_sign_checks':full,
      'equal_mix_swap_symmetry_pair_checks':balanced,'comparison':'Exact fractions; buys plus buy fee equal net sale proceeds; no residual cash.',
      'unit_example':{'initial_core':core,'initial_A':25,'initial_B':25,'side_fee_fraction':'1/1000','sold_B':str(sat*order),'bought_A_ex_fee':str(sat*buy),'total_fees':str(sat*fees),'new_A':str(sat*a),'new_B':str(sat*b),'core_unchanged':core,'post_trade_wealth':str(core+sat*(a+b)),'bought_vs_sold_gross_ratio_for_statewise_break_even':'1001/999'}}

def hedge_check():
    # Two-outcome algebra only, not a new experimental market or training cell. Gross factors:
    # core and A move together by +/-u; B moves oppositely. No agent sees the shock before acting.
    checked=0
    def compare(u,k,part):
        a,b,_,_,fee=trade(F(1,2),k,-1,part); x=a/(a+b);z=F(1,2)-x
        hold=[1+h*u+(1+h*u)/2+(1-h*u)/2 for h in (1,-1)]
        wt=[(1+h*u)+a*(1+h*u)+b*(1-h*u) for h in (1,-1)]
        diff=wt[0]*wt[1]-hold[0]*hold[1]
        factored=4*z*(u*u-2*k-z*(3*k*k+(1-2*k)*u*u))/(1+2*k*z)**2
        assert diff==factored and (sum(wt)-sum(hold))/2==-fee
        assert abs(wt[0]-wt[1])<=abs(hold[0]-hold[1])
        if part==1:
            assert sign(diff)==sign(u*u*(1+2*k)-k*(4+3*k))
        if k>=u*u/2: assert diff<=0
        return z,wt,hold,diff
    for u in (F(1,50),F(1,10),F(1,2),F(9,10)):
        for k,part in product([F(0),F(3,1000),u*u/2,F(1,5),F(3,4)], [F(0),F(1,4),F(1,2),F(3,4),F(1)]):
            compare(u,k,part);checked+=1
    # Transparent witness of the analytically determined in-between region; not an economic calibration or search.
    u,k=F(1,10),F(3,1000);rows=[]
    for z_req in [F(0),F(1,4),F(1,2)]:
        # Solver for the amount sold to reach a post-fee B share; actual operations go via the cash-flow ledger.
        retained=1/(1+2*k*z_req);sold=F(1,2)-(F(1,2)-z_req)*retained;part=sold/F(1,2)
        z,wt,hold,diff=compare(u,k,part);assert z==z_req
        rows.append({'B_fraction_of_satellite_after_trade':float(F(1,2)+z),'net_wealth_two_states_from_2':[str(w) for w in wt],
                     'expected_net_simple_return_difference_bps':float((sum(wt)-sum(hold))/4*10000),
                     'expected_net_log_growth_difference_bps':5000*log1p(float(diff/(hold[0]*hold[1]))),
                     'one_step_return_sd_percent':float(abs(wt[0]-wt[1])*25)})
    assert rows[1]['expected_net_log_growth_difference_bps']>0>rows[2]['expected_net_log_growth_difference_bps']
    return {'scope':'Symbolic two-outcome ledger checks, not performance or evidence for RL. One terminal mark, no restoration trade.',
            'positive_control_factorization_checks':checked,'worked_example':{'shock_fraction':str(u),'fee_each_leg':str(k),'starting_total_wealth':2,'results':rows}}

if __name__=='__main__':
    d=audit();d['hedge_control']=hedge_check();print(json.dumps(d,indent=2,allow_nan=False))
