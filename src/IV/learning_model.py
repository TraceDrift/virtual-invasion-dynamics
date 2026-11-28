from fractions import Fraction as F
from math import comb, exp, sqrt
from pathlib import Path
from itertools import product
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'IV'
OUT.mkdir(parents=True, exist_ok=True)
B,H=0,1
CN=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')

def env_next(e,p):
    if e==B:
        return [(B,1-p),(H,p)]
    return [(B,F(1))]

def err_indicator(k,n):
    # true theta=1; ties are broken by an independent fair coin
    return F(1) if 2*k<n else (F(1,2) if 2*k==n else F(0))

def binomial_error(n,q):
    return sum(F(comb(n,k))*q**k*(1-q)**(n-k)*err_indicator(k,n)
               for k in range(n+1)) if n else F(1,2)

def safe_dp(p,q,horizon):
    # state after t updates: (current environment, samples, positive samples)
    dist={(B,0,0):F(1)}
    rows=[{'t':0,'survival':F(1),'error':F(1,2),'correct':F(1,2),
           'unsafe_survival':F(1),'unsafe_error':F(1,2),
           'unsafe_alive_correct':F(1,2),'mean_samples':F(0)}]
    for t in range(1,horizon+1):
        new={}
        for (e,n,k),mass in dist.items():
            if e==B:
                for z,pr in [(0,1-q),(1,q)]:
                    for en,pe in env_next(e,p):
                        key=(en,n+1,k+z)
                        new[key]=new.get(key,F(0))+mass*pr*pe
            else:
                for en,pe in env_next(e,p):
                    key=(en,n,k)
                    new[key]=new.get(key,F(0))+mass*pe
        dist=new
        assert sum(dist.values())==1
        err=sum(mass*err_indicator(k,n) for (e,n,k),mass in dist.items())
        ns=sum(mass*n for (e,n,k),mass in dist.items())
        rows.append({'t':t,'survival':F(1),'error':err,'correct':1-err,
                     'mean_samples':ns})
    return rows

def unsafe_dp(p,q,d,horizon):
    # risky H probe kills with probability d; conditional on survival, every
    # step supplies one independent observation. Death mass is not renormalised
    # until the conditional error is reported.
    dist={(B,0):F(1)}
    rows=[]
    for t in range(1,horizon+1):
        new={}
        for (e,k),mass in dist.items():
            live_factor=(1-d) if e==H else F(1)
            for z,pr in [(0,1-q),(1,q)]:
                for en,pe in env_next(e,p):
                    key=(en,k+z)
                    new[key]=new.get(key,F(0))+mass*live_factor*pr*pe
        dist=new
        surv=sum(dist.values())
        joint_err=sum(mass*err_indicator(k,t) for (e,k),mass in dist.items())
        cond_err=joint_err/surv
        rows.append({'t':t,'unsafe_survival':surv,'unsafe_error':cond_err,
                     'unsafe_alive_correct':surv-joint_err})
    return rows

def merge_rows(safe,unsafe):
    for a,b in zip(safe[1:],unsafe):
        a.update(b)
    return safe

def path_enumeration(p,q,d,T):
    # independent literal enumeration of environment and observation paths
    safe_err=F(0); unsafe_surv=F(0); unsafe_joint_err=F(0)
    for tail in product((B,H),repeat=T-1):
        ep=(B,)+tail  # E_0=B is fixed, not redrawn
        pe=F(1); e=B
        for en in ep[1:]:
            pe*=dict(env_next(e,p)).get(en,F(0)); e=en
        if pe==0: continue
        n=sum(e==B for e in ep)
        nh=T-n
        for zp in product((0,1),repeat=n):
            k=sum(zp); pr=pe*q**k*(1-q)**(n-k)
            safe_err+=pr*err_indicator(k,n)
        # unsafe observes at every step, including each surviving H probe
        for zp in product((0,1),repeat=T):
            k=sum(zp)
            pr=pe*(1-d)**nh*q**k*(1-q)**(T-k)
            unsafe_surv+=pr
            unsafe_joint_err+=pr*err_indicator(k,T)
    return safe_err,unsafe_surv,unsafe_joint_err/unsafe_surv,unsafe_surv-unsafe_joint_err

def fmt(x):
    if isinstance(x,F):
        return f'{float(x):.12g}'
    return f'{x:.12g}'

def simulate(p,q,d,horizons,nrep=200000,seed=20261128):
    rng=np.random.default_rng(seed)
    records=[]
    for T in horizons:
        # independent safe implementation
        e=np.zeros(nrep,dtype=np.int8); n=np.zeros(nrep,dtype=np.int16); k=np.zeros(nrep,dtype=np.int16)
        for _ in range(T):
            b=(e==0)
            z=(rng.random(nrep)<float(q)).astype(np.int16)
            n+=b; k+=b*z
            e=np.where(b,(rng.random(nrep)<float(p)).astype(np.int8),0)
        safe_wrong=np.where(2*k<n,1.0,np.where(2*k==n,0.5,0.0))
        safe_est=float(safe_wrong.mean())
        safe_se=sqrt(max(safe_est*(1-safe_est),1e-16)/nrep)
        # independent unsafe implementation
        e=np.zeros(nrep,dtype=np.int8); k=np.zeros(nrep,dtype=np.int16)
        alive=np.ones(nrep,dtype=bool)
        for _ in range(T):
            b=(e==0)
            h=(~b)&alive
            die=h&(rng.random(nrep)<float(d))
            alive&=~die
            z=(rng.random(nrep)<float(q)).astype(np.int16)
            k+=alive*z
            draw=rng.random(nrep)
            e=np.where(alive,np.where(b,(draw<float(p)).astype(np.int8),0),1)
        wrong=np.where(2*k<T,1.0,np.where(2*k==T,0.5,0.0))
        us=float(alive.mean()); use=sqrt(max(us*(1-us),1e-16)/nrep)
        ue=float(wrong[alive].mean()) if alive.any() else float('nan')
        na=int(alive.sum()); uee=sqrt(max(ue*(1-ue),1e-16)/max(na,1))
        uac=float((alive*(1-wrong)).mean()); uace=sqrt(max(uac*(1-uac),1e-16)/nrep)
        records.append({'t':T,'safe_error_sim':safe_est,'safe_error_se':safe_se,
                        'unsafe_survival_sim':us,'unsafe_survival_se':use,
                        'unsafe_error_sim':ue,'unsafe_error_se':uee,
                        'unsafe_alive_correct_sim':uac,'unsafe_alive_correct_se':uace})
    return records

def plot_results(rows,path_prefix='learning'):
    ts=np.array([r['t'] for r in rows])
    ss=np.array([float(r['survival']) for r in rows])
    us=np.array([float(r['unsafe_survival']) for r in rows])
    se=np.array([float(r['error']) for r in rows])
    ue=np.array([float(r['unsafe_error']) for r in rows])
    sc=np.array([float(r['correct']) for r in rows])
    uac=np.array([float(r['unsafe_alive_correct']) for r in rows])
    plt.figure(figsize=(10,5.6))
    plt.plot(ts,ss,label='安全学习器：生存率恒为 1',lw=2.2,color='#205493')
    plt.plot(ts,us,label='危险学习器：生存率',lw=2.2,color='#a43c39')
    plt.axhline(0,color='black',lw=.6); plt.ylim(-.02,1.04); plt.xlim(0,max(ts))
    plt.xlabel('更新步数 t',fontproperties=CN); plt.ylabel('生存概率',fontproperties=CN)
    plt.title('学习速度不能抵消危险探索的死亡质量',fontproperties=CN)
    plt.legend(prop=CN,frameon=False); plt.grid(alpha=.2)
    plt.tight_layout(); plt.savefig(OUT/f'{path_prefix}_fig_survival.png',dpi=220); plt.close()
    plt.figure(figsize=(10,5.6))
    plt.plot(ts,se,label='安全学习器：期望估计误差',lw=2.2,color='#205493')
    plt.plot(ts,ue,label='危险学习器：条件于存活的估计误差',lw=2.2,color='#a43c39')
    bound=np.exp(-ts/8)
    plt.plot(ts,bound,'--',label='危险学习器的 Hoeffding 上界 $e^{-t/8}$',lw=1.6,color='#666666')
    plt.yscale('log'); plt.ylim(1e-5,.6); plt.xlim(0,max(ts))
    plt.xlabel('更新步数 t',fontproperties=CN); plt.ylabel('估计错误概率（对数坐标）',fontproperties=CN)
    plt.title('危险探索只在“仍活着”的条件下降低估计误差',fontproperties=CN)
    plt.legend(prop=CN,frameon=False); plt.grid(alpha=.2,which='both')
    plt.tight_layout(); plt.savefig(OUT/f'{path_prefix}_fig_error.png',dpi=220); plt.close()
    plt.figure(figsize=(10,5.6))
    plt.plot(ts,sc,label='安全：存活且估计正确',lw=2.2,color='#205493')
    plt.plot(ts,uac,label='危险：存活且估计正确',lw=2.2,color='#a43c39')
    plt.ylim(0,1.02); plt.xlim(0,max(ts))
    plt.xlabel('更新步数 t',fontproperties=CN); plt.ylabel('联合成功概率',fontproperties=CN)
    plt.title('死亡质量不可从学习指标中丢弃',fontproperties=CN)
    plt.legend(prop=CN,frameon=False); plt.grid(alpha=.2)
    plt.tight_layout(); plt.savefig(OUT/f'{path_prefix}_fig_joint.png',dpi=220); plt.close()

def main():
    p,q,d=F(1,2),F(3,4),F(1,8)
    rows=merge_rows(safe_dp(p,q,40),unsafe_dp(p,q,d,40))
    # independent finite-path check, including death mass and tie handling
    pe=path_enumeration(p,q,d,6)
    r=rows[6]
    assert r['error']==pe[0]
    assert r['unsafe_survival']==pe[1]
    assert r['unsafe_error']==pe[2]
    assert r['unsafe_alive_correct']==pe[3]
    # exact one-/two-sample identities
    assert rows[1]['error']==F(1,4)
    assert rows[2]['unsafe_error']==F(1,4)
    assert rows[3]['unsafe_error']==F(5,32)
    assert all(r['survival']==1 for r in rows)
    assert all(0<r['unsafe_survival']<1 for r in rows[2:])
    assert rows[-1]['correct']>rows[-1]['unsafe_alive_correct']
    # fixed-n Hoeffding checks for eta=1/4: e_n <= exp(-n/8)
    for n in range(41):
        assert float(binomial_error(n,q))<=exp(-n/8)+1e-15
    with open(OUT/'learning_step_data.csv','w',newline='',encoding='utf-8-sig') as f:
        fields=['t','survival_exact','safe_error_exact','safe_correct_exact','mean_samples_exact',
                'unsafe_survival_exact','unsafe_conditional_error_exact','unsafe_alive_correct_exact']
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({'t':r['t'],'survival_exact':str(r['survival']),
                        'safe_error_exact':str(r['error']),'safe_correct_exact':str(r['correct']),
                        'mean_samples_exact':str(r['mean_samples']),
                        'unsafe_survival_exact':str(r['unsafe_survival']),
                        'unsafe_conditional_error_exact':str(r['unsafe_error']),
                        'unsafe_alive_correct_exact':str(r['unsafe_alive_correct'])})
    sims=simulate(p,q,d,[1,2,3,5,10,20,40])
    mc=[]
    for s in sims:
        r=rows[s['t']]
        z={}
        for key,exact,sim,se in [
            ('safe_error',r['error'],s['safe_error_sim'],s['safe_error_se']),
            ('unsafe_survival',r['unsafe_survival'],s['unsafe_survival_sim'],s['unsafe_survival_se']),
            ('unsafe_error',r['unsafe_error'],s['unsafe_error_sim'],s['unsafe_error_se']),
            ('unsafe_alive_correct',r['unsafe_alive_correct'],s['unsafe_alive_correct_sim'],s['unsafe_alive_correct_se'])]:
            z[key+'_z']=(sim-float(exact))/se if se else 0
        assert max(abs(v) for v in z.values())<4.2
        mc.append({**s,**{k:float(r[{'safe_error':'error'}.get(k,k)]) if k in r else None for k in []},**z})
    with open(OUT/'learning_monte_carlo.csv','w',newline='',encoding='utf-8-sig') as f:
        fields=list(mc[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(mc)
    selected=[1,2,3,4,5,10,20,40]
    verification={
        'parameters':{'p':str(p),'q':str(q),'eta':'1/4','d':str(d)},
        'path_enumeration_T6':{'safe_error':str(pe[0]),'unsafe_survival':str(pe[1]),
                               'unsafe_conditional_error':str(pe[2]),'unsafe_alive_correct':str(pe[3])},
        'selected':[{**{k:r[k] for k in ['t']},
                     **{k:str(r[k]) for k in ['error','correct','unsafe_survival','unsafe_error','unsafe_alive_correct']}}
                    for r in rows if r['t'] in selected],
        'max_abs_simulation_z':max(abs(v) for r in mc for k,v in r.items() if k.endswith('_z')),
        'all_assertions':'passed'}
    (OUT/'learning_verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2),encoding='utf-8')
    plot_results(rows)
    print(json.dumps(verification,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
