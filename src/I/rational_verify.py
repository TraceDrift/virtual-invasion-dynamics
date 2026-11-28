from fractions import Fraction
from collections import defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'I'
ROOT.mkdir(parents=True, exist_ok=True)
B, H = 'B', 'H'
p = Fraction(1, 2)
pi_b = Fraction(2, 3)


def trans(e):
    return ((B, 1-p), (H, p)) if e == B else ((B, Fraction(1)),)


def curve(policy, horizon=60):
    d = {(2, B): Fraction(1)}
    out = [Fraction(1)]
    for _ in range(horizon):
        nxt = defaultdict(Fraction)
        for (r, e), mass in d.items():
            if policy == 'perfect':
                actions = ((0 if e == B else 1, Fraction(1)),)
            elif policy == 'scrambled':
                actions = ((0, pi_b), (1, 1-pi_b))
            elif policy == 'open':
                actions = ((0, Fraction(1)),)
            elif policy == 'closed':
                actions = ((1, Fraction(1)),)
            for a, pa in actions:
                if e == H and a == 0:
                    continue
                r2 = min(2, r-1+(2 if e == B and a == 0 else 0))
                if r2 <= 0:
                    continue
                for e2, pe in trans(e):
                    nxt[(r2, e2)] += mass*pa*pe
        d = dict(nxt)
        out.append(sum(d.values(), Fraction(0)))
    return out


def bound(horizon=60):
    pi_h = Fraction(1, 3)
    w = {B: Fraction(1)}
    out = [Fraction(1)]
    for _ in range(horizon):
        nxt = defaultdict(Fraction)
        for e, mass in w.items():
            m = mass*(pi_h if e == H else 1)
            for e2, pe in trans(e):
                nxt[e2] += m*pe
        w = dict(nxt)
        out.append(sum(w.values(), Fraction(0)))
    return out


scr = curve('scrambled')
bnd = bound()
perf = curve('perfect')
opn = curve('open')
cls = curve('closed')
assert all(x == 1 for x in perf)
assert all(s <= b for s, b in zip(scr, bnd))
assert cls[:4] == [1, 1, 0, 0]
assert opn[:6] == [1, 1, Fraction(1,2), Fraction(1,4), Fraction(1,8), Fraction(1,16)]
selected = [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 60]
result = {
    'arithmetic': 'exact rational arithmetic with p=1/2, pi_B=2/3, pi_H=1/3',
    'values': [
        {'T': t, 'S_scrambled_fraction': str(scr[t]),
         'S_scrambled_decimal': format(float(scr[t]), '.16g'),
         'hazard_bound_fraction': str(bnd[t]),
         'hazard_bound_decimal': format(float(bnd[t]), '.16g')}
        for t in selected
    ],
    'all_assertions_passed': True,
}
(ROOT/'rational_verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
