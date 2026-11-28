from fractions import Fraction as F
from pathlib import Path
import csv,json
from math import sqrt
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'V'
OUT.mkdir(parents=True, exist_ok=True)
CN=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
# types: 0=empty, 1={A}, 2={B}, 3={A,B}

def mutation_matrix(mu,L=2):
    n=1<<L
    M=[[F(0) for _ in range(n)] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if j==i: M[i][j]+=1-mu
            if (j^i).bit_count()==1: M[i][j]+=mu/L
    for row in M: assert sum(row)==1
    return M

def extinction_rows(p,horizon):
    s=1-p; a=F(0); rows=[]
    for n in range(horizon+1):
        if n: a=p+s*a*a
        rows.append({'n':n,'extinct':a,'survival':1-a,'mean_population':(2*s)**n})
    return rows

def no_discovery(p,M,target,horizon):
    # u_n(i): probability that a depth-n subtree rooted at type i never
    # contains target, including the root. Reproduction replaces the parent
    # by two independently mutated offspring; non-reproduction leaves none.
    s=1-p
    u=[F(0) if i==target else F(1) for i in range(4)]
    rows=[u]
    for n in range(1,horizon+1):
        new=[]
        for i in range(4):
            if i==target:
                new.append(F(0)); continue
            branch=sum(M[i][j]*u[j] for j in range(4))
            new.append(p+s*branch*branch)
        u=new; rows.append(u)
    return rows

def brute_no_discovery(p,M,i,depth,target):
    # literally enumerates the two offspring types at every reproduction node;
    # independent implementation used for depth <= 2 verification.
    if i==target: return F(0)
    if depth==0: return F(1)
    val=p
    for j in range(4):
        for k in range(4):
            val+=(1-p)*M[i][j]*M[i][k]*brute_no_discovery(p,M,j,depth-1,target)*brute_no_discovery(p,M,k,depth-1,target)
    return val

def innovation_rows(p,M,horizon):
    all_u=[no_discovery(p,M,z,horizon) for z in (1,2,3)]
    rows=[]
    for n in range(horizon+1):
        fs=[1-all_u[j][n][0] for j in range(3)]
        rows.append({'n':n,'F_A':fs[0],'F_B':fs[1],'F_AB':fs[2],
                     'expected_distinct':1+sum(fs)})
    return rows

def population_dp(p,horizon):
    # independent population-size recursion, not the generating-function shortcut
    s=1-p; dist={1:F(1)}; rows=[dist]
    from math import comb
    for _ in range(horizon):
        new={}
        for n,pr in dist.items():
            for r in range(n+1):
                prob=pr*F(comb(n,r))*s**r*p**(n-r)
                new[2*r]=new.get(2*r,F(0))+prob
        dist=new; rows.append(dist)
    return rows

def simulate(p,M,horizons,nrep=200000,seed=20261129):
    rng=np.random.default_rng(seed)
    maxT=max(horizons)
    counts=np.zeros((nrep,4),dtype=np.int64); counts[:,0]=1
    seen=np.zeros((nrep,4),dtype=bool); seen[:,0]=True
    out={}
    targets=set(horizons)
    for n in range(1,maxT+1):
        new=np.zeros_like(counts)
        for i in range(4):
            repro=rng.binomial(counts[:,i],float(1-p))
            # Vectorised multinomial via conditional binomials. This is an
            # exact aggregate of independent offspring, not an approximation.
            total=2*repro
            probs=[float(x) for x in M[i]]
            remaining=total.copy()
            drawn=np.zeros((nrep,4),dtype=np.int64)
            for j in range(3):
                tail=sum(probs[j+1:])
                if probs[j]==0:
                    x=np.zeros(nrep,dtype=np.int64)
                elif tail==0:
                    x=remaining.copy()
                else:
                    x=rng.binomial(remaining,probs[j]/(probs[j]+tail))
                drawn[:,j]=x; remaining-=x
            drawn[:,3]=remaining
            new+=drawn
        counts=new
        seen|=counts>0
        if n in targets:
            alive=counts.sum(axis=1)>0
            distinct=seen.sum(axis=1)
            out[n]={'alive':alive,'distinct':distinct,'seen':seen.copy()}
    records=[]
    for n in horizons:
        a=out[n]['alive']; d=out[n]['distinct']; seen=out[n]['seen']
        rec={'n':n,'survival_sim':float(a.mean()),
             'survival_se':sqrt(max(float(a.mean())*(1-float(a.mean())),1e-16)/nrep),
             'distinct_sim':float(d.mean()),'distinct_se':float(d.std(ddof=1)/sqrt(nrep))}
        for j,name in enumerate(['','F_A','F_B','F_AB']):
            if j:
                rec[name+'_sim']=float(seen[:,j].mean())
                rec[name+'_se']=sqrt(max(rec[name+'_sim']*(1-rec[name+'_sim']),1e-16)/nrep)
        records.append(rec)
    return records

def plot_results(ext,innov,p):
    ns=np.array([r['n'] for r in ext])
    plt.figure(figsize=(10,5.6))
    for prob,color in [(F(1,4),'#205493'),(F(1,2),'#9b6a18'),(F(3,4),'#a43c39')]:
        rr=extinction_rows(prob,20)
        plt.plot([r['n'] for r in rr],[float(r['survival']) for r in rr],lw=2.1,
                 label=f'p={float(prob):.2f}，均值后代数={float(2*(1-prob)):.2f}',color=color)
    plt.axhline(float(F(2,3)),ls='--',lw=1.2,color='#205493')
    plt.ylim(0,1.03);plt.xlim(0,20);plt.xlabel('世代 n',fontproperties=CN);plt.ylabel('谱系存续概率',fontproperties=CN)
    plt.title('复制—死亡分支过程的灭绝相变',fontproperties=CN)
    plt.legend(prop=CN,frameon=False);plt.grid(alpha=.2);plt.tight_layout()
    plt.savefig(OUT/'lineage_fig_survival.png',dpi=220);plt.close()
    plt.figure(figsize=(10,5.6))
    plt.plot(ns,[float(r['expected_distinct']) for r in innov],lw=2.2,color='#205493',label='有变异：累计不同约束组合的发现数期望')
    plt.axhline(1,lw=2,color='#777777',label='无变异：始终只有初始组合')
    plt.axhline(4,ls='--',lw=1.4,color='#a43c39',label='有限类型空间上界 4')
    plt.ylim(.8,4.1);plt.xlim(0,max(ns));plt.xlabel('世代 n',fontproperties=CN);plt.ylabel('已发现不同组合数的期望',fontproperties=CN)
    plt.title('谱系创新可以发生，但有限模型不会自动开放式演化',fontproperties=CN)
    plt.legend(prop=CN,frameon=False,loc='lower right');plt.grid(alpha=.2);plt.tight_layout()
    plt.savefig(OUT/'lineage_fig_innovation.png',dpi=220);plt.close()
    fig,ax1=plt.subplots(figsize=(10,5.6))
    ax1.plot(ns,[float(r['mean_population']) for r in ext],lw=2.2,color='#9b6a18',label='期望后代个体数 $(3/2)^n$')
    ax1.set_yscale('log');ax1.set_xlabel('世代 n',fontproperties=CN);ax1.set_ylabel('期望后代个体数（对数坐标）',fontproperties=CN)
    ax2=ax1.twinx()
    ax2.plot(ns,[float(r['expected_distinct']) for r in innov],lw=2.2,color='#205493',label='不同约束组合发现数期望')
    ax2.set_ylabel('累计不同组合数期望',fontproperties=CN);ax2.set_ylim(.8,4.1)
    ax1.set_title('种群增长与新颖性不是同一坐标',fontproperties=CN)
    lines=ax1.lines+ax2.lines;labels=[l.get_label() for l in lines]
    ax1.legend(lines,labels,prop=CN,frameon=False,loc='upper left');ax1.grid(alpha=.2,which='both')
    fig.tight_layout();fig.savefig(OUT/'lineage_fig_scales.png',dpi=220);plt.close(fig)

def main():
    p,mu=F(1,4),F(1,4);M=mutation_matrix(mu)
    assert M[0]==[F(3,4),F(1,8),F(1,8),F(0)]
    assert M[3]==[F(0),F(1,8),F(1,8),F(3,4)]
    ext=extinction_rows(p,10);innov=innovation_rows(p,M,10)
    # exact branching identities
    assert ext[1]['survival']==F(3,4)
    assert ext[2]['survival']==F(45,64)
    assert ext[1]['mean_population']==F(3,2)
    # independent population DP through generation 10
    pop=population_dp(p,10)
    for n in range(11):
        assert pop[n].get(0,F(0))==ext[n]['extinct']
        assert sum(k*v for k,v in pop[n].items())==ext[n]['mean_population']
    # direct offspring enumeration and independent depth-two brute force
    assert innov[1]['F_A']==F(45,256)
    assert innov[1]['F_B']==F(45,256)
    assert innov[1]['F_AB']==F(0)
    assert innov[1]['expected_distinct']==F(173,128)
    for z in (1,2,3):
        for depth in (1,2):
            assert brute_no_discovery(p,M,0,depth,z)==no_discovery(p,M,z,depth)[depth][0]
    # no-mutation negative control: same survival, no innovation
    innov0=innovation_rows(p,mutation_matrix(F(0)),10)
    assert all(r['expected_distinct']==1 for r in innov0)
    # monotone finite-horizon first-discovery probabilities; finite type ceiling
    for z in ('F_A','F_B','F_AB'):
        assert all(innov[n][z]>=innov[n-1][z] for n in range(1,11))
    assert all(1<=r['expected_distinct']<=4 for r in innov)
    with open(OUT/'lineage_step_data.csv','w',newline='',encoding='utf-8-sig') as f:
        fields=['n','extinct_exact','survival_exact','mean_population_exact','F_A_exact','F_B_exact','F_AB_exact','expected_distinct_exact']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for e,i in zip(ext,innov):
            w.writerow({'n':e['n'],'extinct_exact':str(e['extinct']),'survival_exact':str(e['survival']),
                        'mean_population_exact':str(e['mean_population']),'F_A_exact':str(i['F_A']),
                        'F_B_exact':str(i['F_B']),'F_AB_exact':str(i['F_AB']),
                        'expected_distinct_exact':str(i['expected_distinct'])})
    sims=simulate(p,M,[1,2,3,4,6,8,10])
    mc=[]
    for s in sims:
        n=s['n'];e=ext[n];i=innov[n]
        s['survival_z']=(s['survival_sim']-float(e['survival']))/s['survival_se']
        s['distinct_z']=(s['distinct_sim']-float(i['expected_distinct']))/s['distinct_se']
        for name in ['F_A','F_B','F_AB']:
            s[name+'_z']=(s[name+'_sim']-float(i[name]))/s[name+'_se']
        assert max(abs(v) for k,v in s.items() if k.endswith('_z'))<4.2
        mc.append(s)
    with open(OUT/'lineage_monte_carlo.csv','w',newline='',encoding='utf-8-sig') as f:
        fields=list(mc[0]);w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(mc)
    # Float iterations of the same recurrences are used only for numerical
    # limits, avoiding needlessly huge exact numerators at generation 200.
    pf=float(p); sf=1-pf; a=0.0
    for _ in range(200): a=pf+sf*a*a
    extlim=1-a
    Mf=[[float(x) for x in row] for row in M]
    fs=[]
    for target in (1,2,3):
        u=[0.0 if i==target else 1.0 for i in range(4)]
        for _ in range(200):
            new=[]
            for i in range(4):
                if i==target: new.append(0.0); continue
                branch=sum(Mf[i][j]*u[j] for j in range(4))
                new.append(pf+sf*branch*branch)
            u=new
        fs.append(1-u[0])
    innlim={'F_A':fs[0],'F_B':fs[1],'F_AB':fs[2],'expected_distinct':1+sum(fs)}
    verification={
      'parameters':{'p':str(p),'reproduction_probability':str(1-p),'mu':str(mu),'types':4},
      'lineage_survival_limit_exact':'2/3','lineage_survival_limit_numeric':float(extlim),
      'innovation_limit_numeric':{k:float(innlim[k]) for k in ['F_A','F_B','F_AB','expected_distinct']},
      'selected':[{ 'n':e['n'],'survival':str(e['survival']),'survival_float':float(e['survival']),
                    'mean_population':str(e['mean_population']),
                    'expected_distinct':str(innov[e['n']]['expected_distinct']),
                    'expected_distinct_float':float(innov[e['n']]['expected_distinct'])}
                  for e in ext if e['n'] in [0,1,2,3,4,5,6,8,10,20]],
      'max_abs_simulation_z':max(abs(v) for r in mc for k,v in r.items() if k.endswith('_z')),
      'all_assertions':'passed'}
    (OUT/'lineage_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    plot_results(ext[:11],innov[:11],p)
    print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__=='__main__': main()