"""VID 4.0 III: a finite two-constraint repair-closure model."""
from __future__ import annotations
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'III'
ROOT.mkdir(parents=True, exist_ok=True)
B,H=0,1
OPEN,CLOSED=0,1
CN=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=10)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})


def env_next(e,p):
    return ((B,1-p),(H,p)) if e==B else ((B,type(p)(1)),)


def physical_step(state,a,repair_m_to_c=True,produce_c_to_m=True,wear=True):
    """One controlled update; environment is already in state. Death returns None.
    C is boundary integrity, M is repair-unit integrity, r in {0,1,2,3}.
    M -> C: after harsh wear, M spends one resource to restore C.
    C -> M: during benign open production, intact C shelters regeneration of M.
    Simultaneous use of pre-update C and M avoids a hidden exogenous repairer.
    """
    r,c,m,e=state
    if e==H and (a==OPEN or c==0):
        return None
    resource_before_repair=min(3,r-1+(3 if (e==B and a==OPEN) else 0))
    c_after_wear=0 if (e==H and wear) else c
    used_repair=int(e==H and c_after_wear==0 and m==1 and repair_m_to_c)
    c_next=1 if (c_after_wear==1 or used_repair==1) else 0
    m_after_use=0 if used_repair else m
    m_next=1 if (e==B and a==OPEN and c==1 and produce_c_to_m) else m_after_use
    r_next=resource_before_repair-used_repair
    if r_next<=0:
        return None
    return r_next,c_next,m_next


def full_policy(e):
    return CLOSED if e==H else OPEN


def survival(p,horizon,repair_m_to_c=True,produce_c_to_m=True,wear=True,policy='adaptive'):
    dist={(3,1,1,B):Fraction(1) if isinstance(p,Fraction) else 1.0}
    zero=Fraction(0) if isinstance(p,Fraction) else 0.0
    curve=[dist[(3,1,1,B)]]
    reachable={(3,1,1,B)}
    for _ in range(horizon):
        nxt=defaultdict(lambda:zero)
        for (r,c,m,e),mass in dist.items():
            if mass==0:continue
            if policy=='adaptive':
                actions=((full_policy(e),1),)
            elif policy=='open':
                actions=((OPEN,1),)
            elif policy=='closed':
                actions=((CLOSED,1),)
            else:
                raise ValueError(policy)
            for a,pa in actions:
                out=physical_step((r,c,m,e),a,repair_m_to_c,produce_c_to_m,wear)
                if out is None:continue
                rn,cn,mn=out
                for en,pe in env_next(e,p):
                    nxt[(rn,cn,mn,en)]+=mass*pa*pe
        dist=dict(nxt);reachable|=set(dist);curve.append(sum(dist.values(),zero))
    return curve,reachable


def viability_kernel(repair_m_to_c=True,produce_c_to_m=True,wear=True):
    """Greatest fixed point for almost-sure viability in the finite support
    environment. An action must keep every positive-probability successor in K."""
    states=set(product(range(1,4),(0,1),(0,1),(B,H)))
    K=set(states)
    while True:
        new=set()
        for r,c,m,e in K:
            for a in (OPEN,CLOSED):
                out=physical_step((r,c,m,e),a,repair_m_to_c,produce_c_to_m,wear)
                if out is None:continue
                rn,cn,mn=out
                if all((rn,cn,mn,en) in K for en,pe in env_next(e,Fraction(1,2)) if pe>0):
                    new.add((r,c,m,e));break
        if new==K:
            return K
        K=new


def state_name(state):
    r,c,m,e=state
    return f'(r={r}, C={c}, M={m}, E={"B" if e==B else "H"})'


def save_csv(path,header,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)


def main():
    p=Fraction(1,2)
    kernels={
        'full':viability_kernel(),
        'delete_M_to_C':viability_kernel(repair_m_to_c=False),
        'delete_C_to_M':viability_kernel(produce_c_to_m=False),
        'no_wear':viability_kernel(wear=False),
    }
    assert len(kernels['full'])==7
    assert kernels['delete_M_to_C']==set()
    assert kernels['delete_C_to_M']==set()
    assert len(kernels['no_wear'])==10
    cycle={(3,1,1,B),(3,1,1,H),(1,1,0,B)}
    assert cycle <= kernels['full']
    # Exact recurrent cycle under the adaptive policy.
    out_h=physical_step((3,1,1,H),CLOSED)
    out_b=physical_step((1,1,0,B),OPEN)
    out_full=physical_step((3,1,1,B),OPEN)
    assert out_h==(1,1,0) and out_b==(3,1,1) and out_full==(3,1,1)

    curves={}
    for name,kwargs in (
        ('full',{}),
        ('delete_M_to_C',{'repair_m_to_c':False}),
        ('delete_C_to_M',{'produce_c_to_m':False}),
        ('no_wear',{'wear':False}),
        ('fixed_open',{}),
        ('fixed_closed',{}),
    ):
        pol='adaptive'
        if name=='fixed_open':pol='open'
        if name=='fixed_closed':pol='closed'
        curve,reach=survival(p,40,policy=pol,**kwargs)
        curves[name]=curve
    assert all(x==1 for x in curves['full'])
    assert curves['fixed_open']==[Fraction(1)]+[Fraction(1,2)**(t-1) for t in range(1,41)]
    assert curves['fixed_closed'][:4]==[Fraction(1),Fraction(1),Fraction(1,2),Fraction(0)]
    assert 0 < curves['delete_M_to_C'][-1] < 1
    assert 0 < curves['delete_C_to_M'][-1] < 1

    # Independent path enumeration up to T=10, using a separate recursion.
    def path_enumerate(T,kwargs):
        total=Fraction(0)
        def rec(r,c,m,e,t,weight):
            nonlocal total
            if t==T:
                total+=weight;return
            out=physical_step((r,c,m,e),full_policy(e),**kwargs)
            if out is None:return
            rn,cn,mn=out
            for en,pe in env_next(e,p):rec(rn,cn,mn,en,t+1,weight*pe)
        rec(3,1,1,B,0,Fraction(1))
        return total
    for name,kwargs in (('full',{}),('delete_M_to_C',{'repair_m_to_c'
:False}),('delete_C_to_M',{'produce_c_to_m':False})):
        assert path_enumerate(10,kwargs)==curves[name][10]

    # Independent Monte Carlo for the two ablations.
    def simulate(horizon,n,seed,kwargs):
        rng=np.random.default_rng(seed);counts=np.zeros(horizon+1,dtype=np.int64);counts[0]=n
        for _ in range(n):
            r,c,m,e=3,1,1,B
            for t in range(1,horizon+1):
                out=physical_step((r,c,m,e),full_policy(e),**kwargs)
                if out is None:break
                r,c,m=out
                counts[t]+=1
                e=H if (e==B and rng.random()<0.5) else B
        return counts/n
    mc=[]
    for name,kwargs in (('delete_M_to_C',{'repair_m_to_c':False}),('delete_C_to_M',{'produce_c_to_m':False})):
        for T in (5,10,20):
            exact=float(curves[name][T]);sim=float(simulate(T,200000,20261127+T+(100 if name=='delete_C_to_M' else 0),kwargs)[-1])
            se=math.sqrt(max(exact*(1-exact),1e-16)/200000);z=abs(sim-exact)/se
            assert z<4.2,(name,T,exact,sim,z)
            mc.append((name,T,exact,sim,se,z))

    # Structural outputs.
    result={
        'kernels':{name:{'size':len(K),'states':[state_name(s) for s in sorted(K)]} for name,K in kernels.items()},
        'recurrent_cycle':[state_name(s) for s in sorted(cycle)],
        'transition_checks':{'harsh':out_h,'benign_recovery':out_b,'benign_full':out_full},
        'selected_survival':{name:{str(T):{'exact':str(curve[T]),'decimal':float(curve[T])} for T in (0,1,2,3,4,5,10,20,40)} for name,curve in curves.items()},
        'path_enumeration_T10':'passed',
        'monte_carlo':[dict(zip(('model','T','exact','simulated','se','abs_z'),row)) for row in mc],
        'external_reset_note':'Reset after death restores (r,C,M)=(3,1,1) but leaves pre-reset death times unchanged; checkpoint survival is not endogenous viability.'
    }
    (ROOT/'closure_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    save_csv(ROOT/'closure_kernels.csv',['model','state'],[(name,state_name(s)) for name,K in kernels.items() for s in sorted(K)])
    save_csv(ROOT/'closure_survival.csv',['T','full','delete_M_to_C','delete_C_to_M','no_wear','fixed_open','fixed_closed'],
             [(T,*[float(curves[name][T]) for name in ('full','delete_M_to_C','delete_C_to_M','no_wear','fixed_open','fixed_closed')]) for T in range(41)])
    save_csv(ROOT/'closure_monte_carlo.csv',['model','T','exact','simulated','standard_error','abs_z'],mc)

    # Figure 1: causal two-constraint cycle.
    fig,ax=plt.subplots(figsize=(8,4.6));ax.axis('off')
    ax.text(.25,.67,'边界 C',ha='center',va='center',fontproperties=CN,fontsize=16,
            bbox=dict(boxstyle='round,pad=.6',fc='#deebf7',ec='#2171b5',lw=1.5))
    ax.text(.73,.67,'修复器 M',ha='center',va='center',fontproperties=CN,fontsize=16,
            bbox=dict(boxstyle='round,pad=.6',fc='#fee6ce',ec='#d94801',lw=1.5))
    ax.annotate('',xy=(.64,.72),xytext=(.36,.72),arrowprops=dict(arrowstyle='->',lw=2,color='#333'))
    ax.text(.5,.82,'良性开放时庇护 M 的再生',ha='center',fontproperties=CN,fontsize=11)
    ax.annotate('',xy=(.36,.60),xytext=(.64,.60),arrowprops=dict(arrowstyle='->',lw=2,color='#333'))
    ax.text(.5,.47,'严酷磨损后消耗资源修复 C',ha='center',fontproperties=CN,fontsize=11)
    ax.text(.5,.19,'删除任一箭头：Viab(K) = ∅',ha='center',fontproperties=CN,fontsize=13,
            bbox=dict(boxstyle='round,pad=.35',fc='#f5f5f5',ec='#555'))
    ax.set_xlim(0,1);ax.set_ylim(0,1);fig.tight_layout();fig.savefig(ROOT/'closure_fig_cycle.png',dpi=190);plt.close(fig)

    # Figure 2: survival under relation ablations and fixed policies.
    fig,ax=plt.subplots(figsize=(7.5,4.6));ts=np.arange(41)
    styles={'full':('完整双约束','#08519c','-'),'delete_M_to_C':('删除 M→C','#d94801','--'),
            'delete_C_to_M':('删除 C→M','#6a51a3','-.'),'fixed_open':('固定开放','#737373',':'),
            'fixed_closed':('固定关闭','#252525',':')}
    for name,(label,color,ls) in styles.items():ax.plot(ts,[float(x) for x in curves[name]],label=label,color=color,ls=ls)
    ax.set_xlabel('时域 T',fontproperties=CN);ax.set_ylabel('生存概率',fontproperties=CN)
    ax.set_ylim(-.02,1.04);ax.grid(alpha=.2);ax.legend(prop=CN);fig.tight_layout();fig.savefig(ROOT/'closure_fig_survival.png',dpi=190);plt.close(fig)

    # Figure 3: exact viability-kernel sizes under structural interventions.
    fig,ax=plt.subplots(figsize=(7.3,4.3))
    names=['完整模型','删除 M→C','删除 C→M','无边界磨损'];vals=[len(kernels[k]) for k in ('full','delete_M_to_C','delete_C_to_M','no_wear')]
    bars=ax.bar(range(4),vals,color=['#08519c','#d94801','#6a51a3','#737373'])
    ax.set_xticks(range(4),names,fontproperties=CN);ax.set_ylabel('可行性核状态数',fontproperties=CN);ax.set_ylim(0,11)
    for bar,val in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,val+.2,str(val),ha='center')
    ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(ROOT/'closure_fig_kernels.png',dpi=190);plt.close(fig)
    print(json.dumps({'status':'ok','kernel_sizes':{k:len(v) for k,v in kernels.items()},'cycle':[state_name(s) for s in sorted(cycle)]},ensure_ascii=False,indent=2))

if __name__=='__main__':main()