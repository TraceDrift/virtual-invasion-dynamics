"""VID 4.0 II: exact finite-horizon value of one-step observation memory."""
from __future__ import annotations
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'II'
ROOT.mkdir(parents=True, exist_ok=True)
B, H = 0, 1
OPEN, CLOSED = 0, 1
INIT = -1
CN = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', size=10)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


def env_next(e, p):
    return ((B, 1-p), (H, p)) if e == B else ((B, type(p)(1)),)


def obs_next(e, eps):
    return ((e, 1-eps), (1-e, eps))


def initial_policy(open_b=OPEN, open_h=OPEN):
    return {(INIT, B): open_b, (INIT, H): open_h}


def current_policy():
    # Natural current-signal policy: benign signal opens, harsh signal closes.
    return {**initial_policy(), B: OPEN, H: CLOSED}


def memory_policy():
    # Close only on (previous B, current H); otherwise open.
    return {**initial_policy(), (B, B): OPEN, (B, H): CLOSED,
            (H, B): OPEN, (H, H): OPEN}


def policy_space(memory=False):
    later = list(product([B, H], [B, H])) if memory else [B, H]
    keys = [(INIT, B), (INIT, H)] + later
    for actions in product([OPEN, CLOSED], repeat=len(keys)):
        yield dict(zip(keys, actions))


def survival(policy, p, eps, horizon, memory=False, r0=2, scramble=False):
    """Exact finite-horizon survival. scramble replaces previous Y by an
    independent draw with the same time-specific marginal, preserving Y itself."""
    one = Fraction(1) if isinstance(p, Fraction) else 1.0
    zero = Fraction(0) if isinstance(p, Fraction) else 0.0
    dist = {(r0, B, INIT): one}
    curve = [one]
    # Observation marginals do not depend on actions in this model.
    env_marginals = [{B: one, H: zero}]
    for _ in range(horizon):
        prev = env_marginals[-1]
        env_marginals.append({en: sum((mass*pe for e, mass in prev.items()
                                      for en2, pe in env_next(e, p) if en2 == en), zero)
                              for en in (B, H)})
    for t in range(horizon):
        nxt = defaultdict(lambda: zero)
        z_t = max(0, t-1)
        em = env_marginals[z_t]
        z_marginal = {z: sum((em[e]*po for e in (B, H)
                              for z2, po in obs_next(e, eps) if z2 == z), zero)
                      for z in (B, H)}
        for (r, e, previous_y), mass in dist.items():
            if mass == 0:
                continue
            for y, po in obs_next(e, eps):
                if previous_y == INIT:
                    zs = ((INIT, one),)
                elif scramble:
                    zs = tuple(z_marginal.items())
                else:
                    zs = ((previous_y, one),)
                for z, pz in zs:
                    key = (INIT, y) if previous_y == INIT else ((z, y) if memory else y)
                    a = policy[key]
                    if e == H and a == OPEN:
                        continue
                    recharge = 2 if (e == B and a == OPEN) else 0
                    r_next = min(2, r-1+recharge)
                    if r_next <= 0:
                        continue
                    for en, pe in env_next(e, p):
                        nxt[(r_next, en, y)] += mass*po*pz*pe
        dist = dict(nxt)
        curve.append(sum(dist.values(), zero))
    return curve


def class_optimum(p, eps, horizon, memory=False, scramble=False):
    policies = list(policy_space(memory))
    values = [survival(pol, p, eps, horizon, memory, scramble=scramble)[-1]
              for pol in policies]
    best = max(values)
    return best, [pol for pol, val in zip(policies, values) if val == best]


def simulate(policy, p, eps, horizon, n, seed, memory=False, scramble=False):
    rng = np.random.default_rng(seed)
    counts = np.zeros(horizon+1, dtype=np.int64)
    counts[0] = n
    for _ in range(n):
        r, e, previous_y = 2, B, INIT
        alive = True
        for t in range(1, horizon+1):
            y = e if rng.random() >= eps else 1-e
            if previous_y == INIT:
                key = (INIT, y)
            elif memory:
                if scramble:
                    # Only used for exact-value checks; simulation uses a
                    # second independent path to preserve the previous-Y law.
                    e_old = B
                    # Loop index t=1 is model time 0, so previous observation
                    # at loop t is model time t-2.
                    for __ in range(max(0, t-2)):
                        e_old = (H if (e_old == B and rng.random() < p) else B)
                    y_old = e_old if rng.random() >= eps else 1-e_old
                    key = (y_old, y)
                else:
                    key = (previous_y, y)
            else:
                key = y
            a = policy[key]
            if (e == H and a == OPEN):
                alive = False
            else:
                r = min(2, r-1+(2 if (e == B and a == OPEN) else 0))
                if r <= 0:
                    alive = False
            if alive:
                counts[t] += 1
                e = (H if (e == B and rng.random() < p) else B)
                previous_y = y
            else:
                break
    return counts/n


def save_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def main():
    p, eps = Fraction(1, 2), Fraction(1, 4)
    C, M = current_policy(), memory_policy()
    # Hand-derived three-step formulas, independently checked by exact DP.
    def vc_formula(pv, ev):
        return (1-ev)*(1-ev+2*ev*(1-pv)**2)
    def vm_formula(pv, ev):
        return vc_formula(pv, ev)+ev**2*(1-pv)**2
    assert survival(C, p, eps, 3)[-1] == vc_formula(p, eps) == Fraction(21, 32)
    assert survival(M, p, eps, 3, True)[-1] == vm_formula(p, eps) == Fraction(43, 64)
    assert vm_formula(p, eps)-vc_formula(p, eps) == Fraction(1, 64)

    exact = {'p': '1/2', 'epsilon': '1/4', 'three_step': {}, 'horizons': {}}
    for memory, name in ((False, 'current'), (True, 'memory')):
        best, optimizers = class_optimum(p, eps, 3, memory)
        exact['three_step'][name] = {'value': str(best), 'decimal': float(best),
                                     'optimizer_count': len(optimizers),
                                     'optimizer': {str(k): v for k, v in optimizers[0].items()}}
    scr_best, scr_opt = class_optimum(p, eps, 3, True, scramble=True)
    exact['three_step']['scrambled_memory'] = {
        'value': str(scr_best), 'decimal': float(scr_best),
        'optimizer_count': len(scr_opt)}
    assert exact['three_step']['current']['value'] == '21/32'
    assert exact['three_step']['memo'+'ry']['value'] == '43/64'
    assert scr_best == Fraction(21, 32)

    # Initial-resource finite-horizon viability sets.
    viability = {}
    for T in range(1, 5):
        viability[str(T)] = {}
        for memory, name in ((False, 'current'), (True, 'memory')):
            good = []
            for r0 in (1, 2):
                val = max(survival(pol, p, eps, T, memory, r0=r0)[-1]
                          for pol in policy_space(memory))
                if val == 1:
                    good.append(r0)
            viability[str(T)][name] = good
    exact['initial_resource_viability'] = viability
    assert viability['1']['current'] == viability['2']['current'] == [1, 2]
    assert viability['3']['current'] == viability['3']['memory'] == []

    rows = []
    for T in range(0, 11):
        if T == 0:
            c = m = s = Fraction(1)
        else:
            c = max(survival(pol, p, eps, T)[-1] for pol in policy_space(False))
            m = max(survival(pol, p, eps, T, True)[-1] for pol in policy_space(True))
            s = max(survival(pol, p, eps, T, True, scramble=True)[-1]
                    for pol in policy_space(True))
        rows.append((T, str(c), float(c), str(m), float(m), str(s), float(s), float(m-c)))
        exact['horizons'][str(T)] = {'current': str(c), 'memory': str(m), 'scrambled': str(s)}
    save_csv(ROOT/'memory_optimal_curves.csv',
             ['T','current_exact','current','memory_exact','memory','scrambled_exact','scrambled','memory_gain'], rows)

    # Parameter sweep at T=3: class-optimal gain and explicit-policy gain.
    sweep = []
    for pf in (0.1, 0.25, 0.5, 0.75, 0.9):
        for ef in (0.0, 0.1, 0.25, 0.4, 0.5):
            pf_r, ef_r = Fraction(str(pf)), Fraction(str(ef))
            c = class_optimum(pf_r, ef_r, 3, False)[0]
            m = class_optimum(pf_r, ef_r, 3, True)[0]
            explicit = survival(M, pf_r, ef_r, 3, True)[-1]-survival(C, pf_r, ef_r, 3)[-1]
            assert explicit == ef_r**2*(1-pf_r)**2
            sweep.append((pf, ef, float(c), float(m), float(m-c), float(explicit)))
    save_csv(ROOT/'memory_parameter_sweep.csv',
             ['p','epsilon','current_optimal','memory_optimal','class_gain','explicit_gain'], sweep)

    # Independent Monte Carlo coding check.
    mc_rows = []
    for name, pol, mem, scr in (('current', C, False, False), ('memory', M, True, False),
                                ('scrambled_memory', M, True, True)):
        for T in (3, 5, 10):
            exact_curve = survival(pol, p, eps, T, mem, scramble=scr)
            exact_value = float(exact_curve[-1])
            sim = simulate(pol, 0.5, 0.25, T, 200000, 20261127+T+100*mem+1000*scr, mem, scr)[-1]
            se = math.sqrt(max(exact_value*(1-exact_value), 1e-16)/200000)
            z = abs(sim-exact_value)/se
            mc_rows.append((name, T, exact_value, sim, se, z))
            assert z < 4.2, (name, T, exact_value, sim, z)
    save_csv(ROOT/'memory_monte_carlo.csv',
             ['policy','T','exact','simulated','standard_error','abs_z'], mc_rows)
    exact['monte_carlo'] = [dict(zip(['policy','T','exact','simulated','se','abs_z'], row)) for row in mc_rows]
    exact['scope'] = 'Class optima are exact for the declared 16 current-only and 64 one-step policies; no universal POMDP optimality claim.'
    (ROOT/'memory_verification.json').write_text(json.dumps(exact, ensure_ascii=False, indent=2), encoding='utf-8')

    # Figure 1: class-optimal finite-horizon survival.
    data = np.array([[r[0], r[2], r[4], r[6]] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.plot(data[:,0], data[:,2], 'o-', label='一步记忆最优', color='#8c2d04')
    ax.plot(data[:,0], data[:,1], 's--', label='当前信号最优', color='#2171b5')
    ax.plot(data[:,0], data[:,3], '^:', label='打乱历史最优', color='#6a51a3')
    ax.set_xlabel('时域 T', fontproperties=CN); ax.set_ylabel('最优生存概率', fontproperties=CN)
    ax.set_xticks(range(0,11)); ax.set_ylim(-0.02,1.04); ax.grid(alpha=.2)
    ax.legend(prop=CN); fig.tight_layout(); fig.savefig(ROOT/'memory_fig_survival.png',dpi=190); plt.close(fig)

    # Figure 2: exact class-optimal gain across p and epsilon.
    arr = np.array(sweep, dtype=float)
    gain = arr[:,4].reshape(5,5)
    fig, ax = plt.subplots(figsize=(7.2,4.7))
    im = ax.imshow(gain, origin='lower', aspect='auto', cmap='YlOrBr', vmin=0)
    ax.set_xticks(range(5), ['0','0.1','0.25','0.4','0.5'])
    ax.set_yticks(range(5), ['0.1','0.25','0.5','0.75','0.9'])
    ax.set_xlabel('观察错误率 ε', fontproperties=CN); ax.set_ylabel('危险转移概率 p', fontproperties=CN)
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f'{gain[i,j]:.3f}',ha='center',va='center',fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label('记忆最优值 − 当前最优值', fontproperties=CN)
    fig.tight_layout(); fig.savefig(ROOT/'memory_fig_gain.png',dpi=190); plt.close(fig)

    # Figure 3: explicit policies show finite-horizon gain and asymptotic loss.
    fig, ax = plt.subplots(figsize=(7.4,4.5))
    for ef, color in ((0.1,'#2171b5'),(0.25,'#8c2d04'),(0.5,'#6a51a3')):
        ts = np.arange(1,31)
        gains = [float(survival(M,p,Fraction(str(ef)),int(t),True)[-1]-survival(C,p,Fraction(str(ef)),int(t))[-1]) for t in ts]
        ax.plot(ts,gains,label=f'ε={ef}',color=color)
    ax.axhline(0,color='black',lw=.7)
    ax.set_xlabel('时域 T', fontproperties=CN); ax.set_ylabel('显式策略生存率差', fontproperties=CN)
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(ROOT/'memory_fig_decay.png',dpi=190); plt.close(fig)
    print(json.dumps({'status':'ok','three_step':exact['three_step'],'viability':viability},ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
