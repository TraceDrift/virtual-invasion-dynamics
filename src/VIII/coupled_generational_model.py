"""VID 4.0 working paper VIII: cognition--organization--lineage feedback.

Exact rational arithmetic is used for every theorem-facing number.  The
independent enumerator expands two-child organization/cognition events without
using the scalar extinction reduction.  Monte Carlo uses demographic counts,
not the analytical recursions.
"""
from __future__ import annotations
import json
from functools import lru_cache
from fractions import Fraction as Fr
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'VIII'
ROOT.mkdir(parents=True, exist_ok=True)
S=(Fr(1,2),Fr(3,4))                 # reproduction chance: mismatch, match
RHO=(Fr(1,2),Fr(7,9))               # P(offspring organization F | parent cognition)
R=tuple(S[i]*RHO[i] for i in range(2))
Q={'H':Fr(5,8),'B':Fr(7,8),'avg':Fr(3,4)}
TAU=Fr(5,7)
ORGS=('F','L','R','U')
assert R==(Fr(1,4),Fr(7,12))

def fnum(x): return float(x)
def fstr(x): return str(x)
def env_of_a(a): return 'B' if org_fraction(a)>=TAU else 'H'
def org_fraction(a):
    """Expected F births / all births at parental correct fraction a."""
    return (R[0]*(1-a)+R[1]*a)/(S[0]*(1-a)+S[1]*a)
def core_multiplier(a): return 2*(R[0]*(1-a)+R[1]*a)
def total_birth_multiplier(a): return 2*(S[0]*(1-a)+S[1]*a)
def cognitive_map(a): return Q[env_of_a(a)]

def exact_finite_extinction(q,max_gen=12):
    """Exact Q[i,n]; horizons are capped to avoid exponential integer growth."""
    out=[(Fr(0),Fr(0))]
    for _ in range(max_gen):
        prev=out[-1]
        v=(1-q)*prev[0]+q*prev[1]
        out.append(tuple(1-S[i]+S[i]*(1-RHO[i]+RHO[i]*v)**2 for i in range(2)))
    return out

def numeric_finite_extinction(q,max_gen=30):
    """Same recursion in double precision for plotting beyond exact horizon 12."""
    out=[(0.0,0.0)];qf=float(q)
    sf=list(map(float,S));rf=list(map(float,RHO))
    for _ in range(max_gen):
        prev=out[-1];v=(1-qf)*prev[0]+qf*prev[1]
        out.append(tuple(1-sf[i]+sf[i]*(1-rf[i]+rf[i]*v)**2 for i in range(2)))
    return out

def exact_permanent(q):
    lam=core_multiplier(q)
    D=(1-q)*R[0]*RHO[0]+q*R[1]*RHO[1]
    if lam<=1:
        return {'lambda':lam,'D':D,'u':Fr(0),'survival':(Fr(0),Fr(0))}
    u=(lam-1)/D
    assert 0<u<1
    sig=tuple(R[i]*u*(2-RHO[i]*u) for i in range(2))
    assert (1-q)*sig[0]+q*sig[1]==u
    return {'lambda':lam,'D':D,'u':u,'survival':sig}

def mean_f_initial(i,q,n):
    """Expected F-core size at generation n from one initial type-i parent."""
    if n==0:return Fr(1)
    lam=core_multiplier(q)
    return 2*R[i]*lam**(n-1)

def mean_births_initial(i,q,n):
    """Expected all organization births at generation n, n>=1."""
    assert n>=1
    if n==1:return 2*S[i]
    lam=core_multiplier(q)
    mean_s=(1-q)*S[0]+q*S[1]
    return (2*R[i])*lam**(n-2)*(2*mean_s)

def brute_extinction(q,depth):
    """Independent two-child enumeration; never calls the scalar reduction."""
    # child outcomes: 0=F/wrong, 1=F/correct, 2=non-F reproductive dead end
    def child_probs(i):
        return (RHO[i]*(1-q),RHO[i]*q,1-RHO[i])
    # Non-F is split equally into L,R,U in the physical model.  Enumerating
    # their pooled reproductive contribution is exact because all three have
    # extinction contribution one; organization labels are checked separately.
    @lru_cache(maxsize=None)
    def u_initial(i,d):
        if d==0:return Fr(0)
        pc=child_probs(i)
        ans=1-S[i]
        for a in range(3):
            for b in range(3):
                pa=pc[a]*pc[b]
                def contribution(c):
                    if c==2:return Fr(1)
                    return u_initial(c,d-1)
                ans+=S[i]*pa*contribution(a)*contribution(b)
        return ans
    return tuple(u_initial(i,depth) for i in range(2))

def org_law(i):
    nonf=1-RHO[i]
    return {'F':RHO[i],'L':nonf/3,'R':nonf/3,'U':nonf/3}

def coupled_trajectory(a0,gens=12):
    a=a0;n=Fr(1);rows=[]
    for t in range(gens+1):
        E=env_of_a(a);x=org_fraction(a);growth=core_multiplier(a)
        rows.append({'generation':t,'a0':fstr(a0),'a':a,'environment':E,
                     'x_F_birth_fraction':x,'core_multiplier':growth,
                     'mean_F_core':n,'total_birth_multiplier':total_birth_multiplier(a)})
        n*=growth;a=cognitive_map(a)
    return rows

def simulate_fixed(env,nrep=200_000,max_gen=12,seed=8102026):
    q=fnum(Q[env]);rng=np.random.default_rng(seed)
    rows=[]
    for initial in (0,1):
        wrong=np.full(nrep,1 if initial==0 else 0,dtype=np.int64)
        correct=np.full(nrep,1 if initial==1 else 0,dtype=np.int64)
        exactQ=exact_finite_extinction(Q[env],max_gen)
        for gen in range(1,max_gen+1):
            n_by_type=(wrong,correct)
            new_wrong=np.zeros(nrep,dtype=np.int64)
            new_correct=np.zeros(nrep,dtype=np.int64)
            births=np.zeros(nrep,dtype=np.int64)
            for typ in (0,1):
                parents=n_by_type[typ]
                repro=rng.binomial(parents,fnum(S[typ]))
                b=2*repro
                fb=rng.binomial(b,fnum(RHO[typ]))
                cb=rng.binomial(fb,q)
                new_wrong+=fb-cb;new_correct+=cb;births+=b
            wrong,correct=new_wrong,new_correct
            alive=(wrong+correct)>0
            surv=float(alive.mean())
            exact_surv=fnum(1-exactQ[gen][initial])
            se=math.sqrt(max(surv*(1-surv)/nrep,1e-300))
            z=(surv-exact_surv)/se
            exact_f=fnum(mean_f_initial(initial,Q[env],gen))
            sim_f=float((wrong+correct).mean())
            # Normal z is diagnostic for large nrep; no small-sample claim.
            se_f=float((wrong+correct).std(ddof=1)/math.sqrt(nrep))
            zf=(sim_f-exact_f)/se_f if se_f>0 else 0.0
            exact_b=fnum(mean_births_initial(initial,Q[env],gen))
            sim_b=float(births.mean())
            se_b=float(births.std(ddof=1)/math.sqrt(nrep))
            zb=(sim_b-exact_b)/se_b if se_b>0 else 0.0
            rows.append({'environment':env,'initial_type':initial,'generation':gen,
                         'nrep':nrep,'exact_survival':exact_surv,'sim_survival':surv,
                         'se_survival':se,'z_survival':z,
                         'exact_mean_F':exact_f,'sim_mean_F':sim_f,'z_mean_F':zf,
                         'exact_mean_births':exact_b,'sim_mean_births':sim_b,'z_mean_births':zb})
    return rows

def simulate_coupled(a0,n0=128,nrep=5000,gens=12,seed=9102026):
    """Finite-population shared-environment simulation; not a mean-field test."""
    rng=np.random.default_rng(seed)
    initial_correct=round(float(a0)*n0)
    assert Fr(initial_correct,n0)==a0
    correct=np.full(nrep,initial_correct,dtype=np.int64)
    wrong=np.full(nrep,n0-initial_correct,dtype=np.int64)
    rows=[]
    for gen in range(1,gens+1):
        old=(wrong,correct);new=[np.zeros(nrep,dtype=np.int64) for _ in range(2)]
        total_b=np.zeros(nrep,dtype=np.int64);total_f=np.zeros(nrep,dtype=np.int64)
        for typ in (0,1):
            repro=rng.binomial(old[typ],fnum(S[typ]))
            b=2*repro;fb=rng.binomial(b,fnum(RHO[typ]))
            total_b+=b;total_f+=fb
            # Temporarily store F births; cognition assigned after global E.
            new[typ]+=fb
        fb_wrong,fb_correct=new
        allf=total_f
        active=total_b>0
        xf=np.divide(total_f,total_b,out=np.zeros(nrep,dtype=float),where=active)
        isB=active & (xf>=fnum(TAU))
        qb=np.where(isB,fnum(Q['B']),fnum(Q['H']))
        cb0=rng.binomial(fb_wrong,qb);cb1=rng.binomial(fb_correct,qb)
        wrong=(fb_wrong-cb0)+(fb_correct-cb1)
        correct=cb0+cb1
        alive=(wrong+correct)>0
        denom=max(int(alive.sum()),1)
        rows.append({'a0':fstr(a0),'generation':gen,'n0':n0,'nrep':nrep,
                     'mean_F_core':float((wrong+correct).mean()),
                     'survival':float(alive.mean()),
                     'P_B_given_active':float(isB[alive].sum()/denom),
                     'mean_correct_given_active':float(correct[alive].sum()/max(int((wrong+correct)[alive].sum()),1))})
    return rows

def make_figures(traj_df,ext_rows,mc_df,coupled_df):
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'figure.dpi':160})
    # Figure 1: organization feedback and growth classifier.
    aa=np.linspace(0,1,501)
    xx=np.array([fnum(org_fraction(Fr(str(v)))) for v in aa])
    rr=np.array([fnum(core_multiplier(Fr(str(v)))) for v in aa])
    fig,axs=plt.subplots(1,2,figsize=(8.0,3.15))
    ax=axs[0];ax.plot(aa,xx,color='#1f5a7a',lw=2,label=r'$x(a)$')
    ax.axhline(fnum(TAU),color='#7a4e1f',ls='--',lw=1.3,label=r'$\tau=5/7$')
    ax.axvline(9/13,color='#777',ls=':',lw=1.2)
    for a0,c,lab in [(Q['H'],'#9b3d3d','low H'),(Q['B'],'#19705a','high B')]:
        ax.scatter([fnum(a0)],[fnum(org_fraction(a0))],s=40,color=c,zorder=5)
    ax.set(xlabel='parental correct fraction $a$',ylabel='$F$ fraction among births',
           title='A. Organization constructs the next learning environment',ylim=(.64,.79))
    ax.legend(frameon=False,loc='upper left')
    ax=axs[1];ax.plot(aa,rr,color='#1f5a7a',lw=2,label=r'$\Lambda(a)$')
    ax.axhline(1,color='#7a4e1f',ls='--',lw=1.3,label='critical mean')
    ax.axvline(3/4,color='#777',ls=':',lw=1.2)
    for a0,c in [(Q['H'],'#9b3d3d'),(Q['avg'],'#7a4e1f'),(Q['B'],'#19705a')]:
        ax.scatter([fnum(a0)],[fnum(core_multiplier(a0))],s=40,color=c,zorder=5)
    ax.set(xlabel='parental correct fraction $a$',ylabel='mean $F$-core multiplier',
           title='B. The same parameters admit decay and growth',ylim=(.45,1.15))
    ax.legend(frameon=False,loc='upper left')
    for ax in axs:ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(ROOT/'viii_fig_map.png',bbox_inches='tight');plt.close(fig)
    # Figure 2: exact mean-field trajectories.
    fig,axs=plt.subplots(1,2,figsize=(8.0,3.0))
    for a0,c,lab in [(Fr(1,2),'#9b3d3d','$a_0=1/2$'),(Fr(7,8),'#19705a','$a_0=7/8$')]:
        d=traj_df[traj_df.a0==str(a0)].copy()
        axs[0].semilogy(d.generation,d.mean_F_core.astype(float),'.-',color=c,lw=1.8,label=lab)
        axs[1].plot(d.generation,d.a.astype(float),'.-',color=c,lw=1.8,label=lab)
    axs[0].axhline(1,color='#777',ls=':',lw=1);axs[0].set(title='A. Reproductive core: two fates',xlabel='generation',ylabel='mean $F$-core size')
    axs[1].axhline(9/13,color='#777',ls=':',lw=1);axs[1].set(title='B. Cognitive composition locks in',xlabel='generation',ylabel='correct fraction $a_n$',ylim=(.4,.95))
    for ax in axs:ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
    fig.tight_layout();fig.savefig(ROOT/'viii_fig_trajectories.png',bbox_inches='tight');plt.close(fig)
    # Figure 3: exact finite-generation survival and high-environment limits.
    fig,ax=plt.subplots(figsize=(6.6,3.2))
    ext=pd.DataFrame(ext_rows)
    for env,initial,c,lab in [('H',1,'#9b3d3d','H, correct founder'),('avg',1,'#7a4e1f','averaged $q=3/4$'),('B',0,'#d28445','B, wrong founder'),('B',1,'#19705a','B, correct founder')]:
        d=ext[(ext.environment==env)&(ext.initial_type==initial)&(ext.generation<=20)]
        ax.plot(d.generation,1-d.extinction.astype(float),'.-',ms=3,lw=1.5,color=c,label=lab)
    for initial,c in [(0,'#d28445'),(1,'#19705a')]:
        ax.axhline(fnum(exact_permanent(Q['B'])['survival'][initial]),color=c,ls='--',lw=1)
    ax.set(xlabel='generation horizon',ylabel='survival probability',title='Frozen-environment branching verification',xlim=(0,20),ylim=(0,.85))
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=8,ncol=2)
    fig.tight_layout();fig.savefig(ROOT/'viii_fig_survival.png',bbox_inches='tight');plt.close(fig)
    # Figure 4: finite population feedback simulation.
    fig,axs=plt.subplots(1,2,figsize=(8.0,3.0))
    for a0,c,lab in [('1/2','#9b3d3d','low initial composition'),('7/8','#19705a','high initial composition')]:
        d=coupled_df[coupled_df.a0==a0]
        axs[0].plot(d.generation,d.mean_F_core,'.-',color=c,lw=1.7,label=lab)
        axs[1].plot(d.generation,d.P_B_given_active,'.-',color=c,lw=1.7,label=lab)
    axs[0].set(title='A. Finite-population core',xlabel='generation',ylabel='mean $F$-core size')
    axs[1].set(title='B. Endogenous environment',xlabel='generation',ylabel=r'$P(E=B\mid\mathrm{active})$',ylim=(-.03,1.03))
    for ax in axs:ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=8)
    fig.tight_layout();fig.savefig(ROOT/'viii_fig_coupled_mc.png',bbox_inches='tight');plt.close(fig)

def main():
    verification={'model':'VID VIII coupled generational model','parameters':{
        's':list(map(fstr,S)),'rho':list(map(fstr,RHO)),'r':list(map(fstr,R)),
        'q_H':fstr(Q['H']),'q_B':fstr(Q['B']),'q_average':fstr(Q['avg']),'tau':fstr(TAU)}}
    # Exact fixed points, basin threshold, and organization laws.
    assert org_fraction(Fr(5,8))==Fr(44,63)<TAU
    assert org_fraction(Fr(7,8))==Fr(52,69)>=TAU
    assert core_multiplier(Q['H'])==Fr(11,12)
    assert core_multiplier(Q['B'])==Fr(13,12)
    assert core_multiplier(Q['avg'])==1
    # x(a)=(3+4a)/(6+3a); x(a)=5/7 iff a=9/13.
    assert org_fraction(Fr(9,13))==TAU
    for i in (0,1):assert sum(org_law(i).values())==1
    verification['fixed_points']={}
    for E in ('H','B'):
        a=Q[E]
        verification['fixed_points'][E]={'a':fstr(a),'x':fstr(org_fraction(a)),
            'multiplier':fstr(core_multiplier(a)),'self_consistent':env_of_a(a)==E}
    verification['basin_threshold']='9/13'
    # Permanent survival and scalar reproductive-value reduction.
    perm={E:exact_permanent(Q[E]) for E in ('H','B','avg')}
    assert perm['B']['u']==Fr(144,713)
    assert perm['B']['survival']==(Fr(48744,508369),Fr(110376,508369))
    assert perm['H']['survival']==(Fr(0),Fr(0))
    assert perm['avg']['survival']==(Fr(0),Fr(0))
    verification['permanent']={E:{'lambda':fstr(v['lambda']),'D':fstr(v['D']),
        'u':fstr(v['u']),'survival_wrong':fstr(v['survival'][0]),
        'survival_correct':fstr(v['survival'][1])} for E,v in perm.items()}
    # Independent enumeration audit.
    enum_errors=[]
    for E in ('H','B','avg'):
        exact=exact_finite_extinction(Q[E],4)
        for depth in range(1,5):
            brute=brute_extinction(Q[E],depth)
            assert brute==exact[depth],(E,depth,brute,exact[depth])
            enum_errors.append(max(abs(fnum(brute[i]-exact[depth][i])) for i in (0,1)))
    verification['independent_enumerator']={'cases':len(enum_errors),'max_error':max(enum_errors),
        'depths':[1,2,3,4],'environments':['H','B','avg'],'passed':True}
    # Exact trajectory table.
    initials=[Fr(0),Fr(1,2),Fr(9,13),Fr(3,4),Fr(7,8),Fr(1)]
    traj=[]
    for a0 in initials:traj.extend(coupled_trajectory(a0,12))
    traj_df=pd.DataFrame(traj)
    traj_df.to_csv(ROOT/'viii_step_data.csv',index=False)
    # Frozen-environment finite horizon table.
    ext_rows=[]
    for E in ('H','B','avg'):
        qs_exact=exact_finite_extinction(Q[E],12)
        qs_numeric=numeric_finite_extinction(Q[E],30)
        for initial in (0,1):
            for gen in range(0,31):
                value=qs_exact[gen][initial] if gen<=12 else qs_numeric[gen][initial]
                ext_rows.append({'environment':E,'initial_type':initial,'generation':gen,
                    'arithmetic':'exact_rational_then_decimal' if gen<=12 else 'float64',
                    'extinction':fnum(value),'survival':fnum(1-value),
                    'mean_F':fnum(mean_f_initial(initial,Q[E],gen))})
    pd.DataFrame(ext_rows).to_csv(ROOT/'viii_extinction_exact.csv',index=False)
    # Monte Carlo frozen controls and coupled feedback.
    mc=[]
    for k,E in enumerate(('H','B','avg')):mc.extend(simulate_fixed(E,seed=8102026+100*k))
    mc_df=pd.DataFrame(mc);mc_df.to_csv(ROOT/'viii_monte_carlo.csv',index=False)
    max_z=float(mc_df[['z_survival','z_mean_F','z_mean_births']].abs().max().max())
    verification['monte_carlo']={'rows':len(mc_df),'repetitions_per_case':200000,
        'max_abs_z':max_z,'passed_3_sigma':max_z<3}
    coupled=[]
    coupled.extend(simulate_coupled(Fr(1,2),seed=9102026))
    coupled.extend(simulate_coupled(Fr(7,8),seed=9202026))
    coupled_df=pd.DataFrame(coupled);coupled_df.to_csv(ROOT/'viii_coupled_monte_carlo.csv',index=False)
    # Controls are structural: removing either arrow destroys bistability.
    # Equal (s,rho) makes x independent of a; equal q makes cognition independent of E.
    verification['negative_controls']={
        'freeze_H':'unique a=5/8, multiplier 11/12, permanent survival 0',
        'freeze_B':'unique a=7/8, multiplier 13/12, positive permanent survival',
        'equal_marginal_q':'q=3/4, multiplier 1, permanent survival 0',
        'no_cognition_to_organization':'s0=s1 and rho0=rho1 imply x(a) constant',
        'no_organization_to_cognition':'qH=qB implies environment has no cognitive effect'}
    make_figures(traj_df,ext_rows,mc_df,coupled_df)
    with open(ROOT/'viii_verification.json','w',encoding='utf-8') as f:
        json.dump(verification,f,ensure_ascii=False,indent=2)
    print(json.dumps(verification,ensure_ascii=False,indent=2))
    print('\nCOUPLED MC ENDPOINTS')
    print(coupled_df.groupby('a0').tail(1).to_string(index=False))
    print('\nMAX |z|',max_z)

if __name__=='__main__':main()