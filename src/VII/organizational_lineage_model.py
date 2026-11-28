"""VID 4.0 VII: the III organization kernel embedded in V reproduction."""
from __future__ import annotations
from fractions import Fraction as F
from pathlib import Path
import csv,json,math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'VII'
OUT.mkdir(parents=True, exist_ok=True)
CN=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
# Organization states at a benign checkpoint, all in the III viability kernel.
# F=(3,1,1), L=(1,1,0), R=(3,1,0), U=(1,1,1)
TYPES=('F','L','R','U')

def challenge_and_recovery(i):
    """H-first protocol; reproduction is allowed only after recovery to F."""
    if i==0:return 0
    if i==1:return None  # L+H: resource reaches zero
    if i==2:return 'doomed'  # R+H: alive but C=0 cannot be regenerated
    if i==3:return None  # U+H: metabolism plus repair exceeds resource
    raise ValueError(i)

def extinction_rows(s,mu,horizon,rescue=False):
    a=F(0);rows=[]
    for n in range(horizon+1):
        if n==1:
            a=1-s
        elif n>1:
            a=(1-s)+s*((1-mu)*a+mu)**2 if not rescue else (1-s)+s*a*a
        mrep=2*s*(1-mu) if not rescue else 2*s
        mean_f=mrep**n
        mean_total=F(1) if n==0 else (2*s)*mrep**(n-1)
        rows.append({'n':n,'extinct':a,'survival':1-a,'mean_F':mean_f,'mean_total':mean_total})
    return rows

def no_discovery(s,mu,target,horizon,rescue=False):
    # Target is one of L,R,U. Root F is not target. Non-F H-first states are
    # reproductive dead ends; B-first rescue makes every non-target type equivalent to F.
    u=F(1);rows=[u]
    for n in range(1,horizon+1):
        branch=(1-mu)*u+2*mu/3 if not rescue else (1-mu/3)*u
        u=(1-s)+s*branch*branch
        rows.append(u)
    return rows

def innovation_rows(s,mu,horizon,rescue=False):
    # Symmetry among the three non-F organization states.
    us=no_discovery(s,mu,1,horizon,rescue)
    return [{'n':n,'F_new':1-us[n],'expected_distinct':1+3*(1-us[n])} for n in range(horizon+1)]

def brute_extinction(s,mu,depth):
    if depth==0:return F(0)
    probs=[1-mu,mu/3,mu/3,mu/3]
    total=F(0)
    for i in range(4):
        for j in range(4):
            child_i=(0 if depth==1 else 1) if i else brute_extinction(s,mu,depth-1)
            child_j=(0 if depth==1 else 1) if j else brute_extinction(s,mu,depth-1)
            total+=probs[i]*probs[j]*child_i*child_j
    return 1-s+s*total

def brute_no_discovery(s,mu,target,depth,rescue=False):
    if depth==0:return F(1)
    probs=[1-mu,mu/3,mu/3,mu/3]
    total=F(0)
    for i in range(4):
        for j in range(4):
            if rescue:
                ui=0 if i==target else brute_no_discovery(s,mu,target,depth-1,True)
                uj=0 if j==target else brute_no_discovery(s,mu,target,depth-1,True)
            else:
                ui=0 if i==target else (1 if i else brute_no_discovery(s,mu,target,depth-1,False))
                uj=0 if j==target else (1 if j else brute_no_discovery(s,mu,target,depth-1,False))
            total+=probs[i]*probs[j]*ui*uj
    return 1-s+s*total

def simulate(s,mu,horizons,nrep=200000,seed=20261129,rescue=False):
    rng=np.random.default_rng(seed);maxT=max(horizons)
    counts=np.zeros((nrep,4),dtype=np.int64);counts[:,0]=1
    seen=np.zeros((nrep,4),dtype=bool);seen[:,0]=True;out={}
    probs=[float(1-mu),float(mu/3),float(mu/3),float(mu/3)]
    for n in range(1,maxT+1):
        parents=counts.sum(axis=1) if rescue else counts[:,0]
        repro=rng.binomial(parents,float(s));total=2*repro
        drawn=np.zeros_like(counts);remaining=total.copy()
        for j in range(3):
            tail=sum(probs[j+1:]);prob=probs[j]/(probs[j]+tail)
            x=rng.binomial(remaining,prob);drawn[:,j]=x;remaining-=x
        drawn[:,3]=remaining;counts=drawn;seen|=counts>0
        if n in horizons:out[n]={'alive':counts.sum(axis=1)>0,'seen':seen.copy(),'distinct':seen.sum(axis=1)}
    rows=[]
    for n in horizons:
        a=out[n]['alive'];d=out[n]['distinct'];seenn=out[n]['seen']
        rows.append({'n':n,'survival_sim':float(a.mean()),
                     'distinct_sim':float(d.mean()),'distinct_se':float(d.std(ddof=1)/math.sqrt(nrep)),
                     'F_new_sim':float(seenn[:,1].mean())})
    return rows

def save_csv(path,fields,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    s,mu=F(3,4),F(1,8)
    assert [challenge_and_recovery(i) for i in range(4)]==[0,None,'doomed',None]
    ext=extinction_rows(s,mu,10);rescue=extinction_rows(s,mu,10,True)
    inn=innovation_rows(s,mu,10);inn_rescue=innovation_rows(s,mu,10,True)
    # Exact branching identities and independent depth-two enumeration.
    assert ext[1]['survival']==F(3,4)
    assert inn[1]['F_new']==F(47,768) and inn[1]['expected_distinct']==F(303,256)
    for depth in (1,2):
        assert brute_extinction(s,mu,depth)==ext[depth]['extinct']
        assert brute_no_discovery(s,mu,1,depth)==1-inn[depth]['F_new']
        assert brute_no_discovery(s,mu,1,depth,True)==1-inn_rescue[depth]['F_new']
    # Permanent survival: positive only if 2s(1-mu)>1.
    survival_inf=(2*s*(1-mu)-1)/(s*(1-mu)**2)
    assert survival_inf==F(80,147)
    assert 1-survival_inf==F(67,147)
    rescue_inf=(2*s-1)/s
    assert rescue_inf==F(2,3)
    # No-mutation and rescue controls.
    ext0=extinction_rows(s,F(0),10);inn0=innovation_rows(s,F(0),10)
    assert all(r['survival']==rescue[i]['survival'] for i,r in enumerate(ext0))
    assert all(r['expected_distinct']==1 for r in inn0)
    # Float limits only after exact ten-generation tables.
    sf=float(s);muf=float(mu);a=0.0;u=1.0;ur=1.0
    for _ in range(300):
        a=1-sf+sf*((1-muf)*a+muf)**2
        u=1-sf+sf*((1-muf)*u+2*muf/3)**2
        ur=1-sf+sf*((1-muf/3)*ur)**2
    limits={'H_first_survival':1-a,'H_first_F_new':1-u,'H_first_expected_distinct':1+3*(1-u),
            'B_first_F_new':1-ur,'B_first_expected_distinct':1+3*(1-ur)}
    assert abs(limits['H_first_survival']-float(survival_inf))<1e-12
    rows=[]
    for n in range(11):
        rows.append({'n':n,'survival_exact':str(ext[n]['survival']),'survival':float(ext[n]['survival']),
                     'rescue_survival_exact':str(rescue[n]['survival']),'rescue_survival':float(rescue[n]['survival']),
                     'mean_F_exact':str(ext[n]['mean_F']),'mean_F':float(ext[n]['mean_F']),
                     'mean_total_exact':str(ext[n]['mean_total']),'mean_total':float(ext[n]['mean_total']),
                     'F_new_exact':str(inn[n]['F_new']),'F_new':float(inn[n]['F_new']),
                     'expected_distinct_exact':str(inn[n]['expected_distinct']),'expected_distinct':float(inn[n]['expected_distinct']),
                     'rescue_expected_distinct':float(inn_rescue[n]['expected_distinct'])})
    save_csv(OUT/'vii_step_data.csv',list(rows[0]),rows)
    # Independent branching simulation for both developmental timings.
    mc=[]
    for rescued,label,seed in ((False,'H_first',20261129),(True,'B_first_rescue',20261229)):
        sims=simulate(s,mu,[1,2,3,4,6,8,10],seed=seed,rescue=rescued)
        ex=rescue if rescued else ext;exin=inn_rescue if rescued else inn
        for rec in sims:
            n=rec['n']
            for metric,exact,sim in [('survival',float(ex[n]['survival']),rec['survival_sim']),
                                     ('F_new',float(exin[n]['F_new']),rec['F_new_sim'])]:
                se=math.sqrt(max(exact*(1-exact),1e-16)/200000);z=abs(sim-exact)/se
                assert z<4.2,(label,n,metric,z)
                mc.append({'protocol':label,'n':n,'metric':metric,'exact':exact,'simulated':sim,'se':se,'abs_z':z})
            exact=float(exin[n]['expected_distinct']);sim=rec['distinct_sim'];se=rec['distinct_se'];z=abs(sim-exact)/se
            assert z<4.2,(label,n,'distinct',z)
            mc.append({'protocol':label,'n':n,'metric':'expected_distinct','exact':exact,'simulated':sim,'se':se,'abs_z':z})
    save_csv(OUT/'vii_monte_carlo.csv',list(mc[0]),mc)
    result={'parameters':{'reproduction_probability':str(s),'organization_mutation':str(mu),'types':TYPES},
            'H_first_permanent_survival_exact':str(survival_inf),'H_first_permanent_extinction_exact':str(1-survival_inf),
            'B_first_rescue_permanent_survival_exact':str(rescue_inf),'limits_numeric':limits,
            'selected':[r for r in rows if r['n'] in (1,2,3,4,6,10)],
            'max_abs_simulation_z':max(r['abs_z'] for r in mc),'all_assertions':'passed'}
    (OUT/'vii_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    ns=np.arange(11)
    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.plot(ns,[r['survival'] for r in rows],lw=2.3,color='#a43c39',label='先挑战：组织未就绪者不能复制')
    ax.plot(ns,[r['rescue_survival'] for r in rows],lw=2.3,color='#2171b5',label='先恢复：所有核内类型回到 F')
    ax.axhline(float(survival_inf),ls='--',lw=1.2,color='#a43c39',label='先挑战永久极限 80/147')
    ax.axhline(2/3,ls=':',lw=1.5,color='#2171b5',label='先恢复永久极限 2/3')
    ax.set_ylim(0,1.03);ax.set_xlabel('世代 n',fontproperties=CN);ax.set_ylabel('谱系存续概率',fontproperties=CN)
    ax.set_title('同一组织变异，在不同发育时序下产生不同选择后果',fontproperties=CN)
    ax.grid(alpha=.2);ax.legend(prop=CN,frameon=False);fig.tight_layout();fig.savefig(OUT/'vii_fig_timing.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.plot(ns,[r['mean_total'] for r in rows],lw=2.2,color='#9b6a18',label='期望总个体数')
    ax.plot(ns,[r['mean_F'] for r in rows],lw=2.2,color='#205493',label='期望可复制 F 个体数')
    ax.axhline(float(survival_inf),ls='--',lw=1.2,color='#a43c39',label='永久谱系存续概率（非同一纵轴含义）')
    ax.set_yscale('log');ax.set_xlabel('世代 n',fontproperties=CN);ax.set_ylabel('期望个体数（对数坐标）',fontproperties=CN)
    ax.set_title('期望人口增长仍不消除永久灭绝质量',fontproperties=CN)
    ax.grid(alpha=.2,which='both');ax.legend(prop=CN,frameon=False);fig.tight_layout();fig.savefig(OUT/'vii_fig_means.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5))
    ax.plot(ns,[r['F_new'] for r in rows],lw=2.2,color='#6a51a3',label='任一指定非 F 组织类型的首达概率')
    ax.plot(ns,[r['expected_distinct'] for r in rows],lw=2.2,color='#205493',label='累计不同组织类型数期望')
    ax.axhline(4,ls='--',lw=1.2,color='#a43c39',label='有限类型上界 4')
    ax.set_ylim(0,4.1);ax.set_xlabel('世代 n',fontproperties=CN);ax.set_ylabel('首达概率／类型数期望',fontproperties=CN)
    ax.set_title('组织新颖性可以增长，但仍是有限类型发现',fontproperties=CN)
    ax.grid(alpha=.2);ax.legend(prop=CN,frameon=False);fig.tight_layout();fig.savefig(OUT/'vii_fig_novelty.png',dpi=220);plt.close(fig)
    print(json.dumps({'status':'ok','survival_inf':str(survival_inf),'rescue_inf':str(rescue_inf),
                      'limits':limits,'max_z':result['max_abs_simulation_z']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()