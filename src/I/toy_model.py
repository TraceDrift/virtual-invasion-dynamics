from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'I'
ROOT.mkdir(parents=True, exist_ok=True)
B, H = 'B', 'H'
OPEN, CLOSED = 0, 1


def env_transitions(e: str, p: float):
    if e == B:
        return ((B, 1.0 - p), (H, p))
    return ((B, 1.0),)


def action_probability(policy: str, e: str, p: float, beta: float | None = None):
    """Return P(open) for the named policy."""
    if policy == 'perfect':
        return 1.0 if e == B else 0.0
    if policy == 'scrambled':
        return 1.0 / (1.0 + p)  # pi_B; independent of current e
    if policy == 'random':
        assert beta is not None
        return beta
    if policy == 'open':
        return 1.0
    if policy == 'closed':
        return 0.0
    raise ValueError(policy)


def survival_curve(policy: str, p: float, horizon: int, beta: float | None = None):
    """Exact finite-horizon alive probability after updates t=0,...,T."""
    dist = {(2, B): 1.0}
    curve = [1.0]
    reachable = {(2, B)}
    for _ in range(horizon):
        nxt = defaultdict(float)
        for (r, e), mass in dist.items():
            if mass == 0.0:
                continue
            p_open = action_probability(policy, e, p, beta)
            for a, pa in ((OPEN, p_open), (CLOSED, 1.0 - p_open)):
                if pa == 0.0:
                    continue
                if e == H and a == OPEN:
                    continue  # integrity failure
                recharge = 2 if (e == B and a == OPEN) else 0
                r_next = min(2, r - 1 + recharge)
                if r_next <= 0:
                    continue  # resource/constraint-regeneration failure
                for e_next, pe in env_transitions(e, p):
                    nxt[(r_next, e_next)] += mass * pa * pe
        dist = dict(nxt)
        reachable |= set(dist)
        curve.append(sum(dist.values()))
    return curve, reachable


def hazard_bound_curve(p: float, horizon: int):
    """E[pi_H^{N_H(T)}], the path-averaged hazard-only upper bound."""
    pi_h = p / (1.0 + p)
    weights = {B: 1.0}
    curve = [1.0]
    for _ in range(horizon):
        nxt = defaultdict(float)
        for e, weight in weights.items():
            survived_hazard = weight * (pi_h if e == H else 1.0)
            for e_next, pe in env_transitions(e, p):
                nxt[e_next] += survived_hazard * pe
        weights = dict(nxt)
        curve.append(sum(weights.values()))
    return curve


def monte_carlo(policy: str, p: float, horizon: int, n: int, seed: int, beta: float | None = None):
    rng = np.random.default_rng(seed)
    r = np.full(n, 2, dtype=np.int8)
    e = np.full(n, B, dtype='<U1')
    alive = np.ones(n, dtype=bool)
    curve = [1.0]
    for _ in range(horizon):
        p_open = action_probability(policy, B, p, beta)
        if policy == 'perfect':
            is_open = e == B
        else:
            is_open = rng.random(n) < p_open
        lethal_exposure = alive & (e == H) & is_open
        recharge = ((e == B) & is_open).astype(np.int8) * 2
        r_next = np.minimum(2, r - 1 + recharge)
        resource_death = alive & ~lethal_exposure & (r_next <= 0)
        alive &= ~(lethal_exposure | resource_death)
        r = np.where(alive, r_next, 0).astype(np.int8)
        was_b = e == B
        e_next = np.full(n, B, dtype='<U1')
        becomes_h = was_b & (rng.random(n) < p)
        e_next[becomes_h] = H
        e = e_next
        curve.append(float(alive.mean()))
    return curve


def main():
    p = 0.5
    horizon = 60
    pi_b = 1.0 / (1.0 + p)
    pi_h = p / (1.0 + p)
    policies = {
        'perfect': survival_curve('perfect', p, horizon),
        'scrambled': survival_curve('scrambled', p, horizon),
        'random_matched': survival_curve('random', p, horizon, beta=pi_b),
        'open': survival_curve('open', p, horizon),
        'closed': survival_curve('closed', p, horizon),
    }
    bound = hazard_bound_curve(p, horizon)

    # Analytical identities and invariants.
    perfect_curve, perfect_reachable = policies['perfect']
    assert perfect_reachable == {(2, B), (2, H), (1, B)}, perfect_reachable
    assert all(x == 1.0 for x in perfect_curve)
    closed_expected = [1.0, 1.0] + [0.0] * (horizon - 1)
    assert np.allclose(policies['closed'][0], closed_expected)
    open_expected = [1.0] + [(1.0 - p) ** t for t in range(horizon)]
    assert np.allclose(policies['open'][0], open_expected)
    assert np.allclose(policies['scrambled'][0], policies['random_matched'][0], atol=1e-15)
    scrambled = policies['scrambled'][0]
    assert all(s <= b + 1e-15 for s, b in zip(scrambled, bound))

    # Independent path-enumeration check for the conditional hazard bound.
    def enumerate_paths(t: int, e: str, nh: int, prob: float, out: dict):
        if t < 0:
            out[nh] = out.get(nh, 0.0) + prob
            return
        nh2 = nh + int(e == H)
        for e2, pe in env_transitions(e, p):
            enumerate_paths(t - 1, e2, nh2, prob * pe, out)

    path_check_t = 10
    path_dist = {}
    enumerate_paths(path_check_t - 1, B, 0, 1.0, path_dist)
    path_bound = sum(prob * pi_h ** nh for nh, prob in path_dist.items())
    assert math.isclose(path_bound, bound[path_check_t], rel_tol=0, abs_tol=1e-15)

    # Monte Carlo is only an independent numerical check; exact DP remains canonical.
    mc_horizon = 40
    mc_n = 200_000
    mc = monte_carlo('scrambled', p, mc_horizon, mc_n, seed=20261127)
    mc_check = []
    for t in (5, 10, 20, 30, 40):
        exact = scrambled[t]
        estimate = mc[t]
        se = math.sqrt(max(exact * (1.0 - exact), 1e-16) / mc_n)
        z = abs(estimate - exact) / se
        mc_check.append({'T': t, 'exact': exact, 'mc': estimate, 'se': se, 'abs_z': z})
        assert z < 4.0, mc_check[-1]

    # Main numerical table.
    selected_t = [0, 1, 2, 3, 5, 10, 20, 30, 40, 60]
    with (ROOT / 'survival_selected.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['T', 'perfect', 'scrambled', 'random_matched', 'open', 'closed', 'hazard_bound']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in selected_t:
            writer.writerow({
                'T': t,
                'perfect': perfect_curve[t],
                'scrambled': scrambled[t],
                'random_matched': policies['random_matched'][0][t],
                'open': policies['open'][0][t],
                'closed': policies['closed'][0][t],
                'hazard_bound': bound[t],
            })

    with (ROOT / 'survival_all_p05.csv').open('w', newline='', encoding='utf-8-sig') as f:
        fields = ['T', 'perfect', 'scrambled', 'random_matched', 'open', 'closed', 'hazard_bound']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in range(horizon + 1):
            writer.writerow({
                'T': t,
                'perfect': perfect_curve[t],
                'scrambled': scrambled[t],
                'random_matched': policies['random_matched'][0][t],
                'open': policies['open'][0][t],
                'closed': policies['closed'][0][t],
                'hazard_bound': bound[t],
            })

    # Robustness across environmental hazard probabilities.
    robustness = []
    for p_sweep in (0.1, 0.25, 0.5, 0.75, 0.9):
        perf, _ = survival_curve('perfect', p_sweep, 50)
        scr, _ = survival_curve('scrambled', p_sweep, 50)
        bnd = hazard_bound_curve(p_sweep, 50)
        assert np.allclose(perf, np.ones_like(perf), rtol=0.0, atol=1e-12)
        assert all(s <= b + 1e-15 for s, b in zip(scr, bnd))
        robustness.append({
            'p': p_sweep,
            'pi_B': 1.0 / (1.0 + p_sweep),
            'pi_H': p_sweep / (1.0 + p_sweep),
            'S_scrambled_10': scr[10],
            'S_scrambled_20': scr[20],
            'S_scrambled_50': scr[50],
            'bound_20': bnd[20],
            'perfect_50': perf[50],
        })
    with (ROOT / 'robustness.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(robustness[0]))
        writer.writeheader()
        writer.writerows(robustness)

    # Figure 1: exact survival curves.
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    cn = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', size=11)
    ts = np.arange(0, 41)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.plot(ts, perfect_curve[:41], color='#222222', lw=2.4, label='完美观察 $\\pi^*$')
    ax.plot(ts, scrambled[:41], color='#a33b32', lw=2.3, label='完全打乱 $\\tilde\\pi$')
    ax.plot(ts, policies['random_matched'][0][:41], color='#d29b38', lw=2.0, ls=(0, (4, 2)),
            label='同开放率随机策略（与打乱曲线重合）')
    ax.plot(ts, policies['open'][0][:41], color='#4e6e8e', lw=1.9, label='固定开放')
    ax.plot(ts, policies['closed'][0][:41], color='#777777', lw=1.7, ls=':', label='固定关闭')
    ax.set_xlabel('已完成更新步数 $T$', fontproperties=cn)
    ax.set_ylabel('精确生存概率 $S(T)=\\Pr(\\tau>T)$', fontproperties=cn)
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.025, 1.04)
    ax.set_xticks(np.arange(0, 41, 5))
    ax.grid(axis='y', alpha=0.18)
    ax.legend(loc='upper right', frameon=False, prop=cn)
    fig.tight_layout()
    fig.savefig(ROOT / 'fig_survival.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    # Figure 2: exact scrambled survival and the path-averaged hazard bound.
    ts = np.arange(0, 61)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.semilogy(ts, np.maximum(scrambled, 1e-16), color='#a33b32', lw=2.4, label='打乱策略：精确生存率')
    ax.semilogy(ts, np.maximum(bound, 1e-16), color='#4e6e8e', lw=2.0, ls='--',
                label='仅保留严酷暴露的上界 $\\mathbb{E}[\\pi_H^{N_H(T)}]$')
    ax.semilogy(ts, np.maximum(policies['open'][0], 1e-16), color='#777777', lw=1.7, ls=':', label='固定开放')
    ax.set_xlabel('已完成更新步数 $T$', fontproperties=cn)
    ax.set_ylabel('概率（对数坐标）', fontproperties=cn)
    ax.set_xlim(0, 60)
    ax.set_ylim(1e-16, 2)
    ax.set_xticks(np.arange(0, 61, 10))
    ax.grid(axis='y', which='both', alpha=0.16)
    ax.legend(loc='lower left', frameon=False, prop=cn)
    fig.tight_layout()
    fig.savefig(ROOT / 'fig_bound.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    # Figure 3: robustness, exact values only.
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ps = np.array([row['p'] for row in robustness])
    for t, color in ((10, '#4e6e8e'), (20, '#a33b32'), (50, '#555555')):
        ax.plot(ps, [row[f'S_scrambled_{t}'] for row in robustness], marker='o', ms=5, lw=2,
                color=color, label=f'打乱策略，$T={t}$')
    ax.plot(ps, [row['perfect_50'] for row in robustness], color='#222222', lw=2.2, ls='--',
            label='完美观察（任意 $T$）')
    ax.set_xlabel('环境危险转移概率 $p=\\Pr(E_{t+1}=H\\mid E_t=B)$', fontproperties=cn)
    ax.set_ylabel('精确生存概率', fontproperties=cn)
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(-0.025, 1.04)
    ax.grid(alpha=0.18)
    ax.legend(loc='upper right', frameon=False, prop=cn)
    fig.tight_layout()
    fig.savefig(ROOT / 'fig_robustness.png', dpi=220, bbox_inches='tight')
    plt.close(fig)

    report = {
        'parameters': {'p': p, 'pi_B': pi_b, 'pi_H': pi_h, 'horizon': horizon,
                       'initial_state': '(q=1,r=2,E=B)', 'matched_open_probability': pi_b},
        'perfect_reachable_states_r_E': sorted([list(x) for x in perfect_reachable]),
        'excluded_nonviable_safe_state': [1, H],
        'checks': {
            'perfect_survival_exactly_one': True,
            'open_matches_geometric_formula': True,
            'closed_death_at_update_index_1': True,
            'scrambled_equals_matched_random': True,
            'all_scrambled_values_below_bound': True,
            'path_enumeration_T': path_check_t,
            'path_enumeration_bound': path_bound,
            'recursive_bound_at_same_T': bound[path_check_t],
            'monte_carlo_replications': mc_n,
            'monte_carlo_seed': 20261127,
            'monte_carlo': mc_check,
        },
        'selected_values': [
            {'T': t, 'S_scrambled': scrambled[t], 'hazard_bound': bound[t],
             'S_open': policies['open'][0][t]} for t in selected_t
        ],
        'robustness': robustness,
    }
    (ROOT / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
