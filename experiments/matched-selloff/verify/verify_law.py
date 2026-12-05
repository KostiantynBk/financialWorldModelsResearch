"""No data-generation function. Verify relationships in revealed panels, without relying on the generating source.

Independent auditor's check of the invented severe-panel law (96 groups x 5 branches x 72 sessions x 5 stocks):
shared prefixes, identical gap noise, mean-only P/P0 and O/O0 differences, shared common factor, onset size.
`check_decisions` verifies that every policy acted identically on the common pre-fork history.
Release: unchanged apart from this docstring; the tests run it on a fabricated-seed panel.
"""
import numpy as np
import math

def verify(o,cl,tau,br):
    g,b,t,s=o.shape;assert (g,b,t,s)==(96,5,72,5) and cl.shape==o.shape;u=np.asarray(tau).reshape(g);assert np.all((u>=26)&(u<=34));ix={v:i for i,v in enumerate(br)};assert set(ix)=={'P','O','C','P0','O0'} and np.isfinite(cl).all() and np.isfinite(o).all() and min(cl.min(),o.min())>0
    prev=np.concatenate([np.full_like(cl[:,:,:1],100),cl[:,:,:-1]],axis=2);rs=cl/prev-1;gapnoise=np.log(o/prev)-.25*np.log1p(rs);mx={};
    def save(k,x,tol=2e-12):
        x=float(np.max(np.abs(x)));mx[k]=max(mx.get(k,0.),x);assert x<tol,(k,x,tol)
    save('identical_noise_at_open_all_forks',gapnoise-gapnoise[:,ix['C']:ix['C']+1]);assert np.max(np.abs(gapnoise))<=.001*math.sqrt(3)+1e-12
    pr,oo,cc,p0,o0=(rs[:,ix[z]] for z in ('P','O','C','P0','O0')); out={};severities=[];prefix=0
    for n,at in enumerate(u):
        dd=np.arange(t)-at
        for other in (ix['P0'],ix['O'],ix['O0']):
            for arr in (cl,o):assert np.array_equal(arr[n,ix['P'],:at+1],arr[n,other,:at+1]);prefix+=1
        for arr in (cl,o):assert np.array_equal(arr[n,ix['C'],:at],arr[n,ix['P'],:at]);prefix+=1
        save('O_minus_O0_mean_only',oo[n]-o0[n]-.0017*((dd>0)&(dd<=5))[:,None]);save('P_minus_P0_mean_only',pr[n]-p0[n]+.0028*((dd>0)&(dd<=15))[:,None]-.0017*((dd>15)&(dd<=20))[:,None]);
        save('oneoff_risk_only_returns_vs_calm_off_onset',(o0[n]-cc[n])[dd!=0]);save('persistent_risk_only_vs_calm_after_ordinary_resumes',(p0[n]-cc[n])[(dd<0)|(dd>15)]);
        fac=(p0[n]-cc[n])[(dd>0)&(dd<=15)]/.012;save('common_factor_increment_is_shared_across_assets',fac-fac[:,[0]],2e-12);assert abs(fac).max()<=math.sqrt(3)+2e-12
        idio=(cc[n][(dd>0)&(dd<=15)]-.0008-.003*fac[:,[0]])/.006;assert np.abs(idio).max()<=math.sqrt(3)+3e-12
        shock=-pr[n,at];assert np.min(shock)>=.065-.001*math.sqrt(3)-1e-12 and shock.max()<=.085+.001*math.sqrt(3)+1e-12 and shock.max()-shock.min()<=.002*math.sqrt(3)+1e-12;severities.extend(shock.tolist())
    assert np.abs(cc-.0008).max()<=.009*math.sqrt(3)+1e-12
    return {'path_prefix_bitwise_checks':prefix,'groups':g,'distinct_tau':np.unique(u).tolist(),'realized_onset_return_magnitude_minmax':[float(min(severities)),float(max(severities))],'mild_absolute_upper_bound':.03+.001*math.sqrt(3),'max_abs_discrepancies':mx}

def check_decisions(a,tau,br):
    # a[group, branch, 60, n+2] includes decision after common first selloff. Do not compare after the fork.
    p=br.index('P');mx=0.;mxc=0.;checks=0
    for n,t in enumerate(tau):
        for b in ('O','P0','O0'):
            upto=int(t)+1-12+1;mx=max(mx,float(np.abs(a[n,p,:upto]-a[n,br.index(b),:upto]).max()));checks+=upto
        upto=int(t)-12+1;mxc=max(mxc,float(np.abs(a[n,p,:upto]-a[n,br.index('C'),:upto]).max()));checks+=upto
    assert max(mx,mxc)<5e-10,(mx,mxc)
    return {'shock_prefix_max_abs_action_diff':mx,'calm_prefix_max_abs_action_diff':mxc,'comparisons':checks}
