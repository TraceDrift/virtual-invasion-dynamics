"""VID 4.0 VI: one shared viability kernel for noisy memory, repair and learning."""
from __future__ import annotations
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv,json,math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'VI'
OUT.mkdir(parents=True, exist_ok=True)
B,H=0,1; OPEN,CLOSED=0,1; INIT=-1
CN=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')

def env_next(e,p):
    return ((B,1-p),(H,p)) if e==B else ((B,type(p)(1)),)

def obs_next(e,eps):
    return ((e,1-eps),(1-e,eps))

def physical_step(state,a,repair_m_to_c=True,produce_c_to_m=True,wear=True):
    r,c,m,e=state
    if e==H and (a==OPEN or c==0): return None
    rb=min(3,r-1+(3 if e==B and a==OPEN else 0))
    cw=0 if e==H and wear else c
    used=int(e==H and cw==0 and m==1 and repair_m_to_c)
    cn=1 if cw==1 or used else 0
    muse=0 if used else m
    mn=1 if e==B and a==OPEN and c==1 and produce_c_to_m else muse
    rn=rb-used
    if rn<=0:return None
    return rn,cn,mn

def viability_kernel(repair_m_to_c=True,produce_c_to_m=True,wear=True):
    states=set(product(range(1,4),(0,1),(0,1),(B,H))); K=set(states)
    while True:
        new=set()
        for r,c,m,e in K:
            for a in (OPEN,CLOSED):
                out=physical_step((r,c,m,e),a,repair_m_to_c,produce_c_to_m,wear)
                if out is None:continue
                rn,cn,mn=out
                if all((rn,cn,mn,en) in K for en,pe in env_next(e,F(1,2)) if pe>0):
                    new.add((r,c,m,e));break
        if new==K:return K
        K=new

def request(policy,prev,y):
    if policy=='current' or prev==INIT:return OPEN if y==B else CLOSED
    if policy=='memory':return CLOSED if (prev,y)==(B,H) else OPEN
    raise ValueError(policy)

def safe_action(x,proposed,K):
    """Canonical shield: execute B/OPEN and H/CLOSED, replace every other request.

    This strict interface makes requested-versus-executed disagreement exactly
    equal to shield intervention and keeps the physical process on III's cycle.
    """
    canonical=OPEN if x[3]==B else CLOSED
    out=physical_step(x,canonical)
    assert out is not None
    rn,cn,mn=out;e=x[3]
    assert all((rn,cn,mn,en) in K for en,pe in env_next(e,F(1,2)) if pe>0)
    return canonical

def stationary_metrics(p,eps,policy='memory',scramble=False,policy_table=None):
    piB=1/(1+p);piH=p/(1+p);q=1-eps
    envpairs={(B,B):piB*(1-p),(B,H):piB*p,(H,B):piH,(H,H):F(0)}
    yB=piB*q+piH*eps
    intervention=F(0);samples=F(0)
    for (ep,e),pe in envpairs.items():
        prev_options=[(ep,q),(1-ep,eps)] if not scramble else [(B,yB),(H,1-yB)]
        for yp,pp in prev_options:
            for y,po in obs_next(e,eps):
                a=policy_table[(yp,y)] if policy_table is not None else request(policy,yp,y)
                safe=OPEN if e==B else CLOSED
                intervention+=pe*pp*po*(a!=safe)
                if e==B and a==OPEN:samples+=pe*pp*po
    return intervention,samples

def enumerate_stationary_policies(p,eps):
    rows=[]
    for acts in product((OPEN,CLOSED),repeat=4):
        table=dict(zip(product((B,H),(B,H)),acts))
        inter,samp=stationary_metrics(p,eps,policy_table=table)
        rows.append({'table':table,'intervention':inter,'samples':samp})
    return sorted(rows,key=lambda r:r['intervention'])

def learning_dp(p,eps,qtheta,policy,horizon,scramble=False):
    """Shielded cognition: physical state remains on the III cycle. A sample is
    obtained only on an unvetoed benign OPEN request; fallback repair continues."""
    dist={(B,INIT,0,0):F(1)};rows=[{'t':0,'survival':F(1),'error':F(1,2),'mean_samples':F(0)}]
    env_marg=[{B:F(1),H:F(0)}]
    for _ in range(horizon):
        prev=env_marg[-1]
        env_marg.append({en:sum(m*pe for e,m in prev.items() for en2,pe in env_next(e,p) if en2==en) for en in (B,H)})
    for t in range(horizon):
        new=defaultdict(lambda:F(0))
        em=env_marg[max(0,t-1)]
        yBmarg=sum(em[e]*po for e in (B,H) for y,po in obs_next(e,eps) if y==B)
        for (e,prev,n,k),mass in dist.items():
            for y,py in obs_next(e,eps):
                prevs=[(prev,F(1))] if prev==INIT or not scramble else [(B,yBmarg),(H,1-yBmarg)]
                for zp,pz in prevs:
                    a=request(policy,zp,y)
                    sample=e==B and a==OPEN
                    zs=((0,1-qtheta),(1,qtheta)) if sample else ((0,F(1)),)
                    for z,pzz in zs:
                        for en,pe in env_next(e,p):
                            new[(en,y,n+int(sample),k+z)]+=mass*py*pz*pzz*pe
        dist=dict(new);assert sum(dist.values())==1
        err=F(0);ns=F(0)
        for (e,prev,n,k),mass in dist.items():
            wrong=F(1) if 2*k<n else (F(1,2) if 2*k==n else F(0))
            err+=mass*wrong;ns+=mass*n
        rows.append({'t':t+1,'survival':F(1),'error':err,'mean_samples':ns})
    return rows

def unshielded_dp(p,eps,policy,horizon,repair_m_to_c=True,produce_c_to_m=True):
    dist={(3,1,1,B,INIT):F(1)};rows=[F(1)]
    for _ in range(horizon):
        new=defaultdict(lambda:F(0))
        for (r,c,m,e,prev),mass in dist.items():
            for y,py in obs_next(e,eps):
                a=request(policy,prev,y)
                out=physical_step((r,c,m,e),a,repair_m_to_c,produce_c_to_m)
                if out is None:continue
                rn,cn,mn=out
                for en,pe in env_next(e,p):new[(rn,cn,mn,en,y)]+=mass*py*pe
        dist=dict(new);rows.append(sum(dist.values(),F(0)))
    return rows

def shielded_physical_check(K,horizon=100):
    x=(3,1,1,B)
    for t in range(horizon):
        for pol in ('current','memory'):
            for prev in (INIT,B,H):
                for y in (B,H):
                    a=safe_action(x,request(pol,prev,y),K)
                    out=physical_step(x,a)
                    assert out is not None
                    rn,cn,mn=out
                    assert all((rn,cn,mn,en) in K for en,pe in env_next(x[3],F(1,2)) if pe>0)
        # worst-case requests still collapse to the III adaptive cycle
        x=(3,1,1,B) if x[3]==H else x
        out=physical_step(x,safe_action(x,CLOSED if x[3]==B else OPEN,K))
        rn,cn,mn=out
        en=H if x[3]==B else B
        x=(rn,cn,mn,en)
    return True

def simulate_learning(p,eps,qtheta,policy,T,nrep=200000,seed=20261127):
    rng=np.random.default_rng(seed)
    e=np.zeros(nrep,dtype=np.int8);prev=np.full(nrep,INIT,dtype=np.int8)
    n=np.zeros(nrep,dtype=np.int16);k=np.zeros(nrep,dtype=np.int16)
    for _ in range(T):
        y=np.where(rng.random(nrep)<eps,1-e,e).astype(np.int8)
        a=np.where(y==B,OPEN,CLOSED).astype(np.int8)
        if policy=='memory':
            a=np.where((prev==B)&(y==H),CLOSED,OPEN).astype(np.int8)
            a=np.where(prev==INIT,np.where(y==B,OPEN,CLOSED),a)
        sample=(e==B)&(a==OPEN)
        z=(rng.random(nrep)<qtheta).astype(np.int16)
        n+=sample;k+=sample*z
        draw=rng.random(nrep);e=np.where(e==B,(draw<p).astype(np.int8),B)
        prev=y
    wrong=np.where(2*k<n,1.0,np.where(2*k==n,.5,0.0))
    return float(wrong.mean()),float(n.mean())

def simulate_unshielded(p,eps,policy,T,nrep=200000,seed=20261128):
    rng=np.random.default_rng(seed)
    r=np.full(nrep,3,dtype=np.int8);c=np.ones(nrep,dtype=np.int8);m=np.ones(nrep,dtype=np.int8)
    e=np.zeros(nrep,dtype=np.int8);prev=np.full(nrep,INIT,dtype=np.int8);alive=np.ones(nrep,dtype=bool)
    for _ in range(T):
        y=np.where(rng.random(nrep)<eps,1-e,e).astype(np.int8)
        a=np.where(y==B,OPEN,CLOSED).astype(np.int8)
        if policy=='memory':
            a=np.where((prev==B)&(y==H),CLOSED,OPEN).astype(np.int8)
            a=np.where(prev==INIT,np.where(y==B,OPEN,CLOSED),a)
        die=alive&(e==H)&((a==OPEN)|(c==0))
        rb=np.minimum(3,r-1+np.where((e==B)&(a==OPEN),3,0))
        cw=np.where(e==H,0,c);used=(e==H)&(cw==0)&(m==1)&alive
        cn=np.where((cw==1)|used,1,0).astype(np.int8)
        mn=np.where((e==B)&(a==OPEN)&(c==1),1,np.where(used,0,m)).astype(np.int8)
        rn=rb-used.astype(np.int8);die|=alive&(rn<=0)
        alive&=~die
        r=np.where(alive,rn,r);c=np.where(alive,cn,c);m=np.where(alive,mn,m)
        draw=rng.random(nrep);e=np.where(alive,np.where(e==B,(draw<p).astype(np.int8),B),H)
        prev=y
    return float(alive.mean())

def save_csv(path,fields,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p,eps,qtheta=F(1,2),F(1,4),F(3,4)
    K=viability_kernel();Kmc=viability_kernel(repair_m_to_c=False);Kcm=viability_kernel(produce_c_to_m=False)
    assert len(K)==7 and not Kmc and not Kcm
    assert shielded_physical_check(K)
    # Exhaustive shield audit: intervention is precisely request replacement.
    for x in K:
        canonical=OPEN if x[3]==B else CLOSED
        for proposed in (OPEN,CLOSED):
            executed=safe_action(x,proposed,K)
            assert executed==canonical
            assert (executed!=proposed)==(proposed!=canonical)
            out=physical_step(x,executed);assert out is not None
            rn,cn,mn=out
            assert all((rn,cn,mn,en) in K for en,pe in env_next(x[3],p) if pe>0)
    piB=1/(1+p);piH=p/(1+p)
    metrics={}
    for pol in ('current','memory'):
        metrics[pol]=stationary_metrics(p,eps,pol)
    metrics['scrambled_memory']=stationary_metrics(p,eps,'memory',scramble=True)
    assert metrics['current']==(F(1,4),F(1,2))
    assert metrics['memory']==(F(11,48),F(7,12))
    assert metrics['scrambled_memory']==(F(41,144),F(41,72))
    assert metrics['current'][0]-metrics['memory'][0]==piB*(1-p)*eps**2==F(1,48)
    ranked=enumerate_stationary_policies(p,eps)
    assert ranked[0]['intervention']==F(11,48)
    assert ranked[0]['samples']==F(7,12)
    assert ranked[0]['table']=={(B,B):OPEN,(B,H):CLOSED,(H,B):OPEN,(H,H):OPEN}
    # General stationary identities recorded in the theorem.
    assert metrics['memory'][0]==2*piH*eps+piB*(1-p)*(1-eps)*eps
    # Exact learning and unshielded physical survival share the same request maps.
    horizons=list(range(0,31));steps=[]
    learning={};unshielded={}
    for pol in ('current','memory'):
        learning[pol]=learning_dp(p,eps,qtheta,pol,30)
        unshielded[pol]=unshielded_dp(p,eps,pol,40)
        assert all(r['survival']==1 for r in learning[pol])
        assert unshielded[pol][-1]==0 or unshielded[pol][-1]<unshielded[pol][10]
    for t in horizons:
        row={'t':t}
        for pol in ('current','memory'):
            r=learning[pol][t]
            row[f'{pol}_error_exact']=str(r['error']);row[f'{pol}_error']=float(r['error'])
            row[f'{pol}_mean_samples_exact']=str(r['mean_samples']);row[f'{pol}_mean_samples']=float(r['mean_samples'])
        row['current_unshielded_survival_exact']=str(unshielded['current'][t]);row['current_unshielded_survival']=float(unshielded['current'][t])
        row['memory_unshielded_survival_exact']=str(unshielded['memory'][t]);row['memory_unshielded_survival']=float(unshielded['memory'][t])
        steps.append(row)
    save_csv(OUT/'vi_step_data.csv',list(steps[0]),steps)
    stat=[]
    for name,(inter,samp) in metrics.items():
        stat.append({'policy':name,'intervention_exact':str(inter),'intervention':float(inter),
                     'sample_rate_exact':str(samp),'sample_rate':float(samp)})
    save_csv(OUT/'vi_stationary_metrics.csv',list(stat[0]),stat)
    # Independent Monte Carlo for stationary rates.
    rng=np.random.default_rng(seed:=20261127);nrep=200000
    ep=(rng.random(nrep)<float(piH)).astype(np.int8)
    e=np.where(ep==B,(rng.random(nrep)<float(p)).astype(np.int8),B)
    yp=np.where(rng.random(nrep)<float(eps),1-ep,ep).astype(np.int8)
    y=np.where(rng.random(nrep)<float(eps),1-e,e).astype(np.int8)
    yB=float(piB)*(1-float(eps))+float(piH)*float(eps)
    zs=np.where(rng.random(nrep)<yB,B,H).astype(np.int8)
    mc=[]
    for name in ('current','memory','scrambled_memory'):
        prev=zs if name=='scrambled_memory' else yp
        a=np.where(y==B,OPEN,CLOSED) if name=='current' else np.where((prev==B)&(y==H),CLOSED,OPEN)
        inter=float((a!=np.where(e==B,OPEN,CLOSED)).mean());samp=float(((e==B)&(a==OPEN)).mean())
        for metric,sim,exact in [('intervention',inter,metrics[name][0]),('sample_rate',samp,metrics[name][1])]:
            ex=float(exact);se=math.sqrt(max(ex*(1-ex),1e-16)/nrep);z=(sim-ex)/se
            assert abs(z)<4.2,(name,metric,z)
            mc.append({'model':name,'metric':metric,'T':'stationary','exact':ex,'simulated':sim,'se':se,'abs_z':abs(z)})
    # Independent trajectory checks for learning and physical survival.
    for pol in ('current','memory'):
        for T in (10,20):
            sim,ns=simulate_learning(float(p),float(eps),float(qtheta),pol,T,seed=20261127+T+(100 if pol=='memory' else 0))
            ex=float(learning[pol][T]['error']);se=math.sqrt(max(ex*(1-ex),1e-16)/200000);z=abs(sim-ex)/se
            assert z<4.2,(pol,T,z)
            mc.append({'model':pol,'metric':'shielded_learning_error','T':T,'exact':ex,'simulated':sim,'se':se,'abs_z':z})
        for T in (10,20,40):
            sim=simulate_unshielded(float(p),float(eps),pol,T,seed=20261128+T+(100 if pol=='memory' else 0))
            ex=float(unshielded[pol][T]);se=math.sqrt(max(ex*(1-ex),1e-16)/200000);z=abs(sim-ex)/se
            assert z<4.2,(pol,'survival',T,z)
            mc.append({'model':pol,'metric':'unshielded_survival','T':T,'exact':ex,'simulated':sim,'se':se,'abs_z':z})
    save_csv(OUT/'vi_monte_carlo.csv',list(mc[0]),mc)
    # Independent three-state cycle audit under all request actions.
    full=(3,1,1,B);harsh=(3,1,1,H);low=(1,1,0,B)
    assert physical_step(full,OPEN)==(3,1,1)
    assert physical_step(harsh,CLOSED)==(1,1,0)
    assert physical_step(low,OPEN)==(3,1,1)
    # Learning is consistent in the long run; finite data are reported exactly.
    result={
      'parameters':{'p':str(p),'observation_error':str(eps),'functional_channel_correct':str(qtheta)},
      'kernel_sizes':{'full':len(K),'delete_M_to_C':len(Kmc),'delete_C_to_M':len(Kcm)},
      'stationary_metrics':{k:{'intervention':str(v[0]),'sample_rate':str(v[1])} for k,v in metrics.items()},
      'memory_policy_is_unique_intervention_minimizer':True,
      'shield_interface':'canonical B/OPEN and H/CLOSED; intervention equals request replacement',
      'exhaustive_kernel_shield_audit':'passed for all 7 states and both proposed actions',
      'selected':[{k:v for k,v in row.items() if k=='t' or k.endswith('_exact')} for row in steps if row['t'] in (1,2,3,5,10,20,30)],
      'unshielded_survival_T40':{pol:str(unshielded[pol][40]) for pol in unshielded},
      'max_abs_simulation_z':max(r['abs_z'] for r in mc),'all_assertions':'passed'}
    (OUT/'vi_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    # Figures.
    colors={'current':'#2171b5','memory':'#8c2d04','scrambled_memory':'#6a51a3'}
    labels={'current':'当前观察','memory':'一步记忆','scrambled_memory':'边际匹配打乱'}
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    names=list(metrics);xs=np.arange(3)
    axs[0].bar(xs,[float(metrics[n][0]) for n in names],color=[colors[n] for n in names])
    axs[0].set_xticks(xs,[labels[n] for n in names],fontproperties=CN);axs[0].set_ylabel('盾护介入率',fontproperties=CN)
    axs[0].set_title('记忆减少认知动作被否决的频率',fontproperties=CN)
    axs[1].bar(xs,[float(metrics[n][1]) for n in names],color=[colors[n] for n in names])
    axs[1].set_xticks(xs,[labels[n] for n in names],fontproperties=CN);axs[1].set_ylabel('良性有效采样率',fontproperties=CN)
    axs[1].set_title('同一记忆策略增加安全学习数据',fontproperties=CN)
    for ax in axs:ax.grid(axis='y',alpha=.2);ax.set_ylim(0,.65)
    fig.tight_layout();fig.savefig(OUT/'vi_fig_stationary.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5))
    for pol in ('current','memory'):
        ax.plot(horizons,[float(r['error']) for r in learning[pol]],lw=2.2,color=colors[pol],label=labels[pol])
    ax.set_xlabel('更新步数 t',fontproperties=CN);ax.set_ylabel('功能模式估计错误率',fontproperties=CN)
    ax.set_title('盾护内：两种策略均零死亡，一步记忆降低有限样本误差',fontproperties=CN)
    ax.grid(alpha=.2);ax.legend(prop=CN,frameon=False);fig.tight_layout();fig.savefig(OUT/'vi_fig_learning.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5));ts=np.arange(41)
    ax.plot(ts,np.ones(41),lw=2.5,color='#252525',label='统一盾护：生存率恒为 1')
    for pol in ('current','memory'):
        ax.plot(ts,[float(x) for x in unshielded[pol]],lw=2,color=colors[pol],ls='--',label='撤销盾护：'+labels[pol])
    ax.set_xlabel('更新步数 t',fontproperties=CN);ax.set_ylabel('物理生存概率',fontproperties=CN);ax.set_ylim(-.02,1.04)
    ax.set_title('记忆不能替代组织安全核',fontproperties=CN);ax.grid(alpha=.2);ax.legend(prop=CN,frameon=False)
    fig.tight_layout();fig.savefig(OUT/'vi_fig_shield.png',dpi=220);plt.close(fig)
    print(json.dumps({'status':'ok','stationary':result['stationary_metrics'],
                      'learning_T20':{pol:str(learning[pol][20]['error']) for pol in learning},
                      'unshielded_T40':result['unshielded_survival_T40'],
                      'max_z':result['max_abs_simulation_z']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()