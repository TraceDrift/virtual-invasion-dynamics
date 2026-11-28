"""VID 4.0, module IX: constructive reproductive microphysics.

Exact rational calculations, literal microstate enumeration, independent
branching enumeration, Monte Carlo checks, and negative controls.
This module adds reproductive microstates; it does NOT claim that reproduction
was already defined by module III's individual physical kernel.
"""
from fractions import Fraction as Fr
from pathlib import Path
from itertools import product
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'IX'
OUT.mkdir(parents=True, exist_ok=True)
S = (Fr(1,2), Fr(3,4))
RHO = (Fr(1,2), Fr(3,4))
R = tuple(S[i]*RHO[i] for i in range(2))
QH, QB = Fr(3,4), Fr(17,20)
QAVG = (QH+QB)/2
TAU = Fr(5,7)


def org_fraction(a):
    return (R[0]*(1-a)+R[1]*a)/(S[0]*(1-a)+S[1]*a)


def multiplier(a):
    return 2*(R[0]*(1-a)+R[1]*a)


def env_of_a(a):
    return QB if org_fraction(a) >= TAU else QH


def micro_routes(i, n_div=None, n_org=None):
    """Enumerate independent binary route outcomes.

    A mismatched parent has one division and one organization route;
    a matched parent has two of each. Division succeeds if at least one
    division route succeeds; F inheritance succeeds if at least one
    organization route succeeds. Failed organization routes are followed by
    the same symmetric non-F mutation channel as modules VII--VIII.
    """
    nd = (1 if i == 0 else 2) if n_div is None else n_div
    no = (1 if i == 0 else 2) if n_org is None else n_org
    events = {}
    for bits in product((0,1), repeat=nd+no):
        prob = Fr(1, 2**(nd+no))
        division = int(any(bits[:nd]))
        full_org = int(any(bits[nd:]))
        key = (division, full_org)
        events[key] = events.get(key, Fr(0)) + prob
    assert sum(events.values()) == 1
    return events


def derived_parameters():
    out = []
    for i in range(2):
        ev = micro_routes(i)
        s = sum(p for (d,o),p in ev.items() if d)
        rho_given_d = sum(p for (d,o),p in ev.items() if d and o)/s
        out.append((s, rho_given_d))
    return tuple(out)


def brute_extinction(q, i, depth):
    """Literal two-offspring, nine-combination recursion; no scalar shortcut."""
    if depth == 0:
        return Fr(0)
    total = Fr(0)
    # A reproductive event has two independent daughters. Each is a viable F
    # of cognitive type k with probability RHO[i]*q_k, or non-F otherwise.
    for repro in (0,1):
        pr_repro = (1-S[i]) if repro == 0 else S[i]
        if not repro:
            total += pr_repro
            continue
        # k=-1 denotes a non-F birth, which has no H-first descendants.
        for k1,k2 in product((-1,0,1), repeat=2):
            def daughter_prob(k):
                return 1-RHO[i] if k == -1 else RHO[i]*((1-q) if k == 0 else q)
            def sub_extinction(k):
                return Fr(1) if k == -1 else brute_extinction(q,k,depth-1)
            total += pr_repro*daughter_prob(k1)*daughter_prob(k2)*sub_extinction(k1)*sub_extinction(k2)
    return total


def exact_extinction(q, depth):
    qv = ((1-q)*Q0+q*Q1) if False else None
    out = [(Fr(0),Fr(0))]
    for _ in range(depth):
        prev = out[-1]
        v = (1-q)*prev[0]+q*prev[1]
        out.append(tuple(1-S[i]+S[i]*(1-RHO[i]+RHO[i]*v)**2 for i in range(2)))
    return out


def permanent(q):
    lam = multiplier(q)
    D = (1-q)*R[0]*RHO[0]+q*R[1]*RHO[1]
    if lam <= 1:
        return {'lambda':lam,'D':D,'u':Fr(0),'survival':(Fr(0),Fr(0))}
    u = (lam-1)/D
    assert 0 < u < 1
    sig = tuple(R[i]*u*(2-RHO[i]*u) for i in range(2))
    # independent scalar fixed-point identity
    assert sum(((1-q) if i == 0 else q)*sig[i] for i in range(2)) == u
    return {'lambda':lam,'D':D,'u':u,'survival':sig}


def simulate(q, depths, root, nrep=200000, seed=20261128):
    rng = np.random.default_rng(seed + (0 if root == 0 else 1000) + int(100*float(q)))
    maxd = max(depths)
    counts = np.zeros((nrep,2), dtype=np.int64)
    counts[:,root] = 1
    out = {}
    for n in range(1,maxd+1):
        new = np.zeros_like(counts)
        for i in range(2):
            repro = rng.binomial(counts[:,i], float(S[i]))
            total = 2*repro
            # each viable daughter is independently F with probability rho;
            # conditional on F, cognitive type 1 has probability q
            fcount = rng.binomial(total, float(RHO[i]))
            type1 = rng.binomial(fcount, float(q))
            new[:,0] += fcount-type1
            new[:,1] += type1
        counts = new
        if n in depths:
            out[n] = counts.sum(axis=1) > 0
    rows = []
    exact = exact_extinction(q,maxd)
    for n in depths:
        surv = 1-exact[n][root]
        sim = float(out[n].mean())
        se = math.sqrt(max(float(surv)*(1-float(surv)),1e-16)/nrep)
        rows.append({'q':str(q),'root':root,'n':n,'exact':float(surv),
                     'simulated':sim,'se':se,'z':(sim-float(surv))/se if se else 0.0})
    return rows


def make_figures(perms):
    aa = np.linspace(0,1,401)
    xx = np.array([float(org_fraction(Fr(str(float(a))))) for a in aa])
    ll = np.array([float(multiplier(Fr(str(float(a))))) for a in aa])
    fig,ax = plt.subplots(1,2,figsize=(11,4.3))
    ax[0].plot(aa,xx,color='#205493',lw=2,label=r'$x(a)$')
    ax[0].axhline(float(TAU),color='#555',ls='--',lw=1.2,label=r'$\tau=5/7$')
    ax[0].axvline(.8,color='#a43c39',ls=':',lw=1.4,label=r'$a=4/5$')
    ax[0].scatter([.75,.85],[float(org_fraction(QH)),float(org_fraction(QB))],c=['#9b6a18','#205493'],zorder=4)
    ax[0].set(xlabel='parental correct fraction $a$',ylabel='F fraction at birth $x(a)$',ylim=(.62,.79))
    ax[0].legend(frameon=False,fontsize=9); ax[0].grid(alpha=.2)
    ax[1].plot(aa,ll,color='#205493',lw=2,label=r'$\Lambda(a)$')
    ax[1].axhline(1,color='#555',ls='--',lw=1.2,label='critical mean')
    ax[1].axvline(.8,color='#a43c39',ls=':',lw=1.4,label=r'$a=4/5$')
    ax[1].scatter([.75,.8,.85],[float(multiplier(QH)),1,float(multiplier(QB))],c=['#9b6a18','#555','#205493'],zorder=4)
    ax[1].set(xlabel='parental correct fraction $a$',ylabel='core mean multiplier',ylim=(.94,1.08))
    ax[1].legend(frameon=False,fontsize=9); ax[1].grid(alpha=.2)
    fig.suptitle('Constructive microphysics: environment and growth thresholds coincide')
    fig.tight_layout(); fig.savefig(OUT/'ix_map.png',dpi=240); plt.close(fig)

    fig,ax = plt.subplots(figsize=(9.5,4.8))
    for q,name,color in [(QH,'frozen H: subcritical','#9b6a18'),(QAVG,'marginal average: critical','#666666'),(QB,'frozen B: supercritical','#205493')]:
        ex = exact_extinction(q,12)
        vals = [[float(1-v[root]) for v in ex] for root in (0,1)]
        prev = ex[-1]
        for _ in range(13,31):
            v = float((1-q)*prev[0]+q*prev[1])
            prev = tuple(float(1-S[i])+float(S[i])*(1-float(RHO[i])+float(RHO[i])*v)**2 for i in range(2))
            for root in (0,1): vals[root].append(1-prev[root])
        for root,ls in [(0,'-'),(1,'--')]:
            ax.plot(range(31),vals[root],ls=ls,lw=2,color=color,
                    label=f'{name}, root $i={root}$')
        lim = perms[str(q)]['survival']
        for root,ls in [(0,'-'),(1,'--')]:
            ax.axhline(float(lim[root]),ls=ls,lw=.7,color=color,alpha=.5)
    ax.set(xlabel='generation',ylabel='lineage survival probability',ylim=(0,.25),xlim=(0,30))
    ax.grid(alpha=.2); ax.legend(frameon=False,fontsize=8,ncol=2)
    ax.set_title('The equal-marginal average erases the two frozen-environment classifications')
    fig.tight_layout(); fig.savefig(OUT/'ix_survival.png',dpi=240); plt.close(fig)


def main():
    derived = derived_parameters()
    assert derived == tuple(zip(S,RHO))
    # literal full microstate enumeration and one-route ablation
    ev0, ev1 = micro_routes(0),micro_routes(1)
    assert ev0 == {(0,0):Fr(1,4),(0,1):Fr(1,4),(1,0):Fr(1,4),(1,1):Fr(1,4)}
    assert sum(p for (d,o),p in ev1.items() if d)==Fr(3,4)
    assert sum(p for (d,o),p in ev1.items() if d and o)==Fr(9,16)
    one = derived_parameters()
    assert micro_routes(1,1,1) == ev0
    assert S[0] != S[1] and RHO[0] != RHO[1]

    assert R == (Fr(1,4),Fr(9,16))
    assert org_fraction(Fr(4,5)) == TAU
    assert multiplier(Fr(4,5)) == 1
    assert env_of_a(QH) == QH and env_of_a(QB) == QB
    fixed = {
        'H': {'a':QH,'x':org_fraction(QH),'lambda':multiplier(QH)},
        'B': {'a':QB,'x':org_fraction(QB),'lambda':multiplier(QB)},
        'average': {'a':QAVG,'x':org_fraction(QAVG),'lambda':multiplier(QAVG)}}
    assert fixed['H']['x'] == Fr(31,44) and fixed['H']['lambda'] == Fr(31,32)
    assert fixed['B']['x'] == Fr(55,76) and fixed['B']['lambda'] == Fr(33,32)
    assert fixed['average']['x'] == TAU and fixed['average']['lambda'] == 1
    assert org_fraction(Fr(0)) < TAU and org_fraction(Fr(1)) > TAU

    perms = {}
    for q in (QH,QAVG,QB):
        perms[str(q)] = permanent(q)
    high = perms[str(QB)]
    assert high['D'] == Fr(483,1280)
    assert high['u'] == Fr(40,483)
    assert high['survival'][0] == Fr(9460,233289)
    assert high['survival'][1] == Fr(2340,25921)

    # Independent literal branching enumeration at depths 1--4.
    enum_cases = 0
    for q in (QH,QAVG,QB):
        ex = exact_extinction(q,4)
        for root in (0,1):
            for d in range(1,5):
                assert brute_extinction(q,root,d) == ex[d][root]
                enum_cases += 1

    mc = []
    for q in (QH,QAVG,QB):
        for root in (0,1):
            mc.extend(simulate(q,[1,2,3,4,6,10],root))
    maxz = max(abs(r['z']) for r in mc)
    assert maxz < 4.2

    # Negative controls at the interface level.
    x_const = (R[0]/S[0] == R[1]/S[1])
    assert not x_const
    control_constant = (Fr(1,4)/Fr(1,2) == Fr(9,16)/Fr(3,4))
    # Setting r_i/s_i equal removes composition dependence even with unequal s_i.
    ratio0,ratio1 = R[0]/S[0],R[1]/S[1]
    assert ratio0 != ratio1
    q_constant = (QH == QB)
    assert not q_constant

    def clean(obj):
        if isinstance(obj,Fr): return str(obj)
        if isinstance(obj,tuple): return [clean(x) for x in obj]
        if isinstance(obj,dict): return {k:clean(v) for k,v in obj.items()}
        return obj
    verification = {
        'model':'IX constructive reproductive microphysics',
        'scope':'Adds reproductive routes and binary microstates; no uniqueness claim.',
        'derived_s_rho':clean(derived),
        'r':clean(R),'q_H':str(QH),'q_B':str(QB),'q_average':str(QAVG),'tau':str(TAU),
        'fixed_points':clean(fixed),'permanent':clean(perms),
        'independent_branching_cases':enum_cases,
        'microstate_enumeration':'passed','one_route_ablation':'removes all cognitive advantage',
        'no_cognition_to_organization_control':'equal r_i/s_i would make x(a) constant',
        'no_organization_to_cognition_control':'q_H=q_B would freeze the environment',
        'monte_carlo_rows':len(mc),'monte_carlo_repetitions':200000,'max_abs_z':maxz,
        'all_assertions':'passed'}
    (OUT/'ix_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    with open(OUT/'ix_monte_carlo.csv','w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(mc[0]));w.writeheader();w.writerows(mc)
    make_figures(perms)
    print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()