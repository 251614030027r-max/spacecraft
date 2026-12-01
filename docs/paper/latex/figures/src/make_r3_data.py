"""Plot data of the Section V figures (Figs. 6-11) and Table IV from the round-3 formal evidence.

Run from figures/src:  python3 make_r3_data.py   -> data/*.dat, data/*.tex (read by fig_res_*.tex) and a summary.
Sources (repository root), evidence/R3_FORMAL/:
  TRAINING_CURVES.csv (Fig. 6); MAIN_TABLE.csv, EPISODES_WIDE.csv (Fig. 10); PAIRED.csv (Table IV);
  STRATIFIED.csv, SPIN_CURVE.csv, MAIN_TABLE.csv (Fig. 11); traj/ (2-s rows and 0.1-s traces of the cases, Figs. 7-9)
Mode intervals come from the 2-s rows: a row shows the mode before the check at its instant, so a switch is placed 2 s
before the first row that shows the new mode; this equals the event times of the decision records.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
FORMAL = ROOT / 'evidence' / 'R3_FORMAL'
OUT = HERE / 'data'
OUT.mkdir(exist_ok=True)
rd = lambda p: list(csv.DictReader(open(p, encoding='utf-8')))
T_R = 45.0  # terminal reserve
SEEDS = ('50', '51', '52')
MODE = {'stage': 'mStage', 'bridge': 'mEntry', 'hold': 'mHold', 'descent': 'mDesc'}
NAN = 'nan'
fmt = lambda v, s=1.0, d=4: NAN if v is None else f'{v * s:.{d}f}'

# ------------------------------------------------------------------ Fig. 6: training capture rate
tc = rd(FORMAL / 'TRAINING_CURVES.csv')
first, last = [], []
for cfg in ('ECC', 'SAC_MPC', 'TD3_MPC'):
    for s in SEEDS:
        xs = [float(x['decisions']) for x in tc if x['config'] == cfg and x['seed'] == s]
        first.append(min(xs)); last.append(max(xs))
GRID = np.arange(50 * math.ceil(max(first) / 50), 50 * math.floor(min(last) / 50) + 1, 50)
for cfg, key in (('ECC', 'ecc'), ('SAC_MPC', 'sac'), ('TD3_MPC', 'td3')):
    ys = []
    for seed in SEEDS:
        r = [x for x in tc if x['config'] == cfg and x['seed'] == seed]
        xs = np.array([float(x['decisions']) for x in r]); y = np.array([float(x['capture_rate']) for x in r])
        ys.append(np.interp(GRID, xs, y) * 100)
    ys = np.array(ys)
    with open(OUT / f'r3_train_{key}.dat', 'w') as f:
        f.write('x cap caplo caphi\n')
        for i, x in enumerate(GRID):
            f.write(f'{x} {ys[:, i].mean():.3f} {ys[:, i].min():.3f} {ys[:, i].max():.3f}\n')
    print('train', cfg, 'grid', GRID[0], GRID[-1], 'mean capture first/last', round(ys[:, 0].mean(), 1), round(ys[:, -1].mean(), 1),
          'range last', round(ys[:, -1].min(), 1), round(ys[:, -1].max(), 1))

# ------------------------------------------------------------------ Fig. 10: outcomes, completion time, velocity increment
mt = rd(FORMAL / 'MAIN_TABLE.csv')
ARMS = (('ECC', 'pooled'), ('SAC_MPC', 'pooled'), ('TD3_MPC', 'pooled'), ('pure', 'pooled'))
with open(OUT / 'r3_outcomes.dat', 'w') as f:
    f.write('x cap to unsafe fuel n\n')
    for i, (arm, row) in enumerate(ARMS):
        x = next(r for r in mt if r['arm'] == arm and r['seed'] == row)
        n = int(x['n'])
        v = [int(x[k]) for k in ('capture', 'timeout', 'unsafe', 'resource_exhausted')]
        f.write(f'{i} ' + ' '.join(f'{100 * u / n:.3f}' for u in v) + f' {n}\n')
        print('outcome', arm, v, n, round(100 * v[0] / n, 1))
with open(OUT / 'r3_seedrate.dat', 'w') as f:
    f.write('x rate\n')
    for i, (arm, _) in enumerate(ARMS[:3]):
        for s in SEEDS:
            x = next(r for r in mt if r['arm'] == arm and r['seed'] == s)
            f.write(f'{i} {100 * int(x["capture"]) / int(x["n"]):.3f}\n')
ew = rd(FORMAL / 'EPISODES_WIDE.csv')


def box(v):
    v = np.sort(np.asarray(v, float)); q1, med, q3 = np.percentile(v, [25, 50, 75]); iqr = q3 - q1
    lo = v[v >= q1 - 1.5 * iqr].min(); hi = v[v <= q3 + 1.5 * iqr].max()
    return med, q1, q3, lo, hi, v[(v < lo) | (v > hi)]


boxes = []
for i, (col, _) in enumerate(ARMS):
    rows = [r for r in ew if r[f'{col}_event'] == 'success' and (col != 'pure' or r['seed'] == SEEDS[0])]
    for q, unit in (('time_s', 'time'), ('delta_v', 'dv')):
        med, q1, q3, lo, hi, out = box([float(r[f'{col}_{q}']) for r in rows])
        boxes.append((unit, i, med, q1, q3, lo, hi, len(rows)))
        with open(OUT / f'r3_out_{unit}_{i}.dat', 'w') as f:
            f.write('x y\n')
            for u in out:
                f.write(f'{i} {u:.4f}\n')
    print('box', col, 'n', len(rows), 'median time, dv', [round(b[2], 3) for b in boxes[-2:]])
frag = {'time': [], 'dv': []}
for unit, i, med, q1, q3, lo, hi, n in boxes:
    frag[unit].append(f'\\addplot+[boxplot prepared={{draw position={i},median={med:.4f},lower quartile={q1:.4f},'
                      f'upper quartile={q3:.4f},lower whisker={lo:.4f},upper whisker={hi:.4f}}},boxstyle{i}] coordinates {{}};')
    frag[unit].append(f'\\addplot[only marks,mark=*,mark size=0.5pt,gray] table {{data/r3_out_{unit}_{i}.dat}};')
for unit in frag:
    (OUT / f'r3_box_{unit}.tex').write_text('\n'.join(frag[unit]) + '\n')

# ------------------------------------------------------------------ Table IV: paired comparisons
pa = rd(FORMAL / 'PAIRED.csv')
def pr(comp, metric):
    x = next(r for r in pa if r['comparison'] == comp and r['metric'] == metric)
    ci = json.loads(x['ci95']); fl = json.loads(x['flips']) if x['flips'] else None
    return float(x['estimate']), ci, int(x['n']), fl
for comp in ('ECC vs SAC_MPC', 'ECC vs TD3_MPC', 'ECC vs pure', 'c_10_0 vs b_10'):
    c, cci, n, fl = pr(comp, 'capture'); t, tci, nb, _ = pr(comp, 'time_s'); d, dci, _, _ = pr(comp, 'delta_v')
    print('paired', comp, f'capture {100 * c:+.1f} [{100 * cci[0]:+.1f}, {100 * cci[1]:+.1f}] n {n} flips {fl}',
          f'| both {nb}: time {t:+.2f} [{tci[0]:+.2f}, {tci[1]:+.2f}] dv {d:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}]')

# ------------------------------------------------------------------ Fig. 11: conditions
st = rd(FORMAL / 'STRATIFIED.csv')
sc = rd(FORMAL / 'SPIN_CURVE.csv')
rate = lambda arm, stratum, rng: 100 * next(float(x['capture_rate']) for x in st if x['arm'] == arm and x['stratum'] == stratum and x['range'] == rng)
pooled = lambda arm: 100 * next(float(x['capture_rate']) for x in mt if x['arm'] == arm and x['seed'] == 'pooled')
spin = lambda m, lo: 100 * next(float(x['capture_rate']) for x in sc if x['method'] == m and abs(float(x['spin_lo']) - lo) < 1e-9)
facets = {
    'deadline': [(b, rate('ECC', 'deadline_s', b), rate('SAC_MPC', 'deadline_s', b)) for b in ('140-155', '155-170', '170-185', '185-200')],
    'spin': [(f'{lo:.1f}-{lo + 0.3:.1f}', spin('ECC', lo), spin('SAC_MPC', lo)) for lo in (1.5, 1.8, 2.1, 2.4, 2.7, 3.0)],
    'axis': [('10-20', pooled('ECC'), pooled('SAC_MPC')), ('20-40', pooled('ECC+gen_nutation'), pooled('SAC_MPC+gen_nutation'))],
}
for k, v in facets.items():
    with open(OUT / f'r3_cond_{k}.dat', 'w') as f:
        f.write('x bin ecc sac\n')
        for i, (lab, e, s) in enumerate(v):
            r1 = lambda z: math.floor(z * 10 + 0.5 + 1e-9) / 10
            f.write(f'{i} {lab} {r1(e):.1f} {r1(s):.1f}\n')
    print('facet', k, [(lab, round(e, 1), round(s, 1), round(e - s, 1)) for lab, e, s in v])
for arm in ('ECC+gen_spin_low', 'SAC_MPC+gen_spin_low', 'ECC+gen_spin_high', 'SAC_MPC+gen_spin_high'):
    print('condition', arm, round(pooled(arm), 1))


# ------------------------------------------------------------------ cases
def traj(method, task):
    return json.loads((FORMAL / 'traj' / f'traj_{method}_fine_{task}.json').read_text(encoding='utf-8'))


def intervals(rows, t_end):
    out, cur, t0 = [], rows[0]['mode'], rows[0]['t']
    for r in rows[1:]:
        if r['mode'] != cur:
            ts = r['t'] - 2.0
            out.append((cur, t0, ts)); cur, t0 = r['mode'], ts
    out.append((cur, t0, t_end))
    return [(m, a, b) for m, a, b in out if b > a]


def write_trace(path, tr):
    with open(path, 'w') as f:
        f.write('t perr spd att w clr corr fov rad ax tot fx fy fz tx ty tz dv\n')
        for x in tr:
            m, te = x['margins'], x['terminal']
            fov = m.get('fov_margin_deg')
            f.write(' '.join([f"{x['t']:.1f}", fmt(te['position_error_m']), fmt(te['speed_m_s'], d=5),
                              fmt(te['attitude_error_rad'], 180 / math.pi, 3), fmt(te['angular_velocity_error_rad_s'], d=5),
                              fmt(m.get('collision_clearance_m')), fmt(m.get('union_margin_m')),
                              NAN if fov is None else f'{50.0 - fov:.3f}',
                              fmt(m.get('radial_envelope_margin_m_s')), fmt(m.get('axial_envelope_margin_m_s')),
                              fmt(m.get('total_speed_margin_m_s'))]
                             + [fmt(u) for u in x['force_n']] + [fmt(u) for u in x['torque_nm']] + [fmt(x['delta_v'])]) + '\n')


# Task A: ECC, complete capture without replacement
dA = traj('ECC', 302000)
rows = dA['rows']; T = dA['time_s']; Td = dA['mission']['deadline_s']
iv = intervals(rows, T)
with open(OUT / 'caseA_rows.dat', 'w') as f:
    f.write('t range psi lat\n')
    for r in rows:
        f.write(f"{r['t']:.1f} {r['range']:.4f} {r['port_los_deg']:.3f} {r['lat_err_deg']:.3f}\n")
write_trace(OUT / 'caseA_fine.dat', dA['trace'])
P = [np.asarray(r['rot']).T @ np.asarray(r['q']) for r in rows]
frag = []
for k, (m, a, b) in enumerate(iv):
    idx = [i for i, r in enumerate(rows) if a - 1e-6 <= r['t'] <= b + 1e-6]
    with open(OUT / f'caseA_seg{k}.dat', 'w') as f:
        f.write('x y z\n')
        for i in idx:
            f.write(f'{P[i][0]:.4f} {P[i][1]:.4f} {P[i][2]:.4f}\n')
    frag.append(f'\\addplot3[{MODE[m]},line width=1.1pt] table{{data/caseA_seg{k}.dat}};')
(OUT / 'caseA_traj.tex').write_text('\n'.join(frag) + '\n')


def at(t):
    i = min(range(len(rows)), key=lambda j: abs(rows[j]['t'] - t))
    return P[i]


t_entry = next(a for m, a, b in iv if m == 'bridge'); t_desc = next(a for m, a, b in iv if m == 'descent')
marks = [('start', 0.0, 'west'), ('entry', t_entry, 'west'), ('descent', t_desc, 'south west'), ('capture', T, 'south east')]
mk = []
for lab, t, anc in marks:
    p = at(t)
    mk.append(f'\\addplot3[only marks,mark=*,mark size=1.4pt,black] coordinates {{({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})}};')
    mk.append(f'\\node[anchor={anc},inner sep=1.5pt,font=\\scriptsize] at (axis cs:{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) {{{lab}}};')
(OUT / 'caseA_marks.tex').write_text('\n'.join(mk) + '\n')
print('case A points in F_T (start, entry, descent, capture):', [[round(u, 2) for u in at(t)] for _, t, _ in marks])
allP = np.array(P); print('  extent', allP.min(0).round(2), allP.max(0).round(2))
# translucent operation sphere and approach cone as single patches (silhouettes for the view of Fig. 7(a))
AZ, EL = math.radians(-150), math.radians(28)
dview = np.array([math.sin(AZ) * math.cos(EL), -math.cos(AZ) * math.cos(EL), math.sin(EL)])
u = np.cross(dview, [0, 0, 1.0]); u /= np.linalg.norm(u); v = np.cross(dview, u)
sil = [6 * (math.cos(s) * u + math.sin(s) * v) for s in np.linspace(0, 2 * math.pi, 73)]
apex, depth, tn = np.array([-1.5, 0, 0]), 9.0, math.tan(math.radians(35))
base = [apex + np.array([-depth, depth * tn * math.cos(s), depth * tn * math.sin(s)]) for s in np.linspace(0, 2 * math.pi, 145)]
scr = lambda p: np.array([np.dot(p, u), np.dot(p, v)])
pts = [apex] + base
S2 = np.array([scr(p) for p in pts])
order = sorted(range(len(pts)), key=lambda i: (S2[i][0], S2[i][1]))
cross2 = lambda o, a, b: (S2[a][0] - S2[o][0]) * (S2[b][1] - S2[o][1]) - (S2[a][1] - S2[o][1]) * (S2[b][0] - S2[o][0])
lower, upper = [], []
for i in order:
    while len(lower) >= 2 and cross2(lower[-2], lower[-1], i) <= 0: lower.pop()
    lower.append(i)
for i in reversed(order):
    while len(upper) >= 2 and cross2(upper[-2], upper[-1], i) <= 0: upper.pop()
    upper.append(i)
hull = lower[:-1] + upper[:-1]
c3 = lambda p: f'({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})'
(OUT / 'caseA_geom.tex').write_text(
    '\\addplot3[draw=gray!55,thin,fill=gray,fill opacity=0.07] coordinates {' + ' '.join(c3(p) for p in sil) + '};\n'
    + '\\addplot3[draw=none,fill=cDesc,fill opacity=0.13] coordinates {' + ' '.join(c3(pts[i]) for i in hull + [hull[0]]) + '};\n'
    + '\\addplot3[cDesc!70!black,thin] coordinates {' + ' '.join(c3(p) for p in base) + '};\n'
    + '\\addplot3[cDesc!70!black,thin] coordinates {' + c3(pts[hull[hull.index(0) - 1]]) + ' ' + c3(apex) + ' '
    + c3(pts[hull[(hull.index(0) + 1) % len(hull)]]) + '};\n')
(OUT / 'caseA_modes.tex').write_text(''.join(f'\\modeband{{{a:.1f}}}{{{b:.1f}}}{{{MODE[m]}}}\n' for m, a, b in iv))
(OUT / 'caseA_events.tex').write_text(f'\\def\\caseAT{{{T:.1f}}}\\def\\caseATd{{{Td:.1f}}}\n')
tr = dA['trace']
mins = {k: min(x['margins'][k] for x in tr if x['margins'].get(k) is not None) for k in
        ('collision_clearance_m', 'union_margin_m', 'radial_envelope_margin_m_s', 'axial_envelope_margin_m_s', 'total_speed_margin_m_s')}
print('case A', dA['event'], T, 'Td', Td, 'dv', round(dA['delta_v'], 3), 'modes', iv,
      'coordination', [(x['t'], x['coord']['kind']) for x in dA['decisions']], 're-timing', [(x['t'], x['slip_s']) for x in dA['window_recoveries']])
print('  minima', {k: round(v, 4) for k, v in mins.items()}, 'max view angle', round(max(50 - x['margins']['fov_margin_deg'] for x in tr), 2))
print('  final errors', tr[-1]['terminal'])
print('  entry range', round(next(r['range'] for r in rows if r['t'] >= t_entry), 2), 'initial lat', round(rows[0]['lat_err_deg'], 1))
print('  max |force| per axis', np.abs(np.array([x['force_n'] for x in tr])).max(0).round(3),
      'max |torque|', np.abs(np.array([x['torque_nm'] for x in tr])).max(0).round(3))
sA = traj('SAC_MPC', 302000)
print('  SAC-MPC on task A', sA['event'], sA['time_s'], round(sA['delta_v'], 3), intervals(sA['rows'], sA['time_s']))

# Task B: ECC (direct entry at the last window) and SAC-MPC
E, S = traj('ECC', 302001), traj('SAC_MPC', 302001)
for dd, key in ((E, 'ecc'), (S, 'sac')):
    with open(OUT / f'caseB_ts_{key}.dat', 'w') as f:
        f.write('t range lat psi\n')
        for r in dd['rows']:
            f.write(f"{r['t']:.1f} {r['range']:.4f} {r['lat_err_deg']:.3f} {r['port_los_deg']:.3f}\n")
    with open(OUT / f'caseB_ep_{key}.dat', 'w') as f:
        f.write('t perr\n')
        for x in dd['trace'][::5]:
            f.write(f"{x['t']:.1f} {x['terminal']['position_error_m']:.4f}\n")
        x = dd['trace'][-1]; f.write(f"{x['t']:.1f} {x['terminal']['position_error_m']:.4f}\n")
bars = []
for dd, y in ((E, 1), (S, 0)):
    for m, a_, b_ in intervals(dd['rows'], dd['time_s']):
        bars.append(f'\\fill[{MODE[m]}!75] (axis cs:{a_:.1f},{y + 0.2:.2f}) rectangle (axis cs:{b_:.1f},{y + 0.8:.2f});')
TdB = E['mission']['deadline_s']
(OUT / 'caseB_modes.tex').write_text('\\def\\caseBbars{' + ''.join(bars) + '}'
                                     + f'\n\\def\\caseBTd{{{TdB:.1f}}}\\def\\caseBTe{{{TdB - T_R:.1f}}}\\def\\caseBT{{{E["time_s"]:.1f}}}'
                                     + f'\\def\\caseBendE{{{E["trace"][-1]["terminal"]["position_error_m"]:.2f}}}'
                                     + f'\\def\\caseBendS{{{S["trace"][-1]["terminal"]["position_error_m"]:.2f}}}\n')
d0 = E['decisions'][0]
print('case B decision', d0['t'], d0['coord']['kind'], 'own event', d0['coord']['own_event'], 'grid events', [c['event'] for c in d0['coord']['cands']])
for dd, n in ((E, 'ECC'), (S, 'SAC')):
    print(n, dd['event'], dd['time_s'], round(dd['delta_v'], 3), intervals(dd['rows'], dd['time_s']),
          'end distance', round(dd['trace'][-1]['terminal']['position_error_m'], 3), 'min psi', round(min(r['port_los_deg'] for r in dd['rows']), 1))
print('Td', TdB, 'te', TdB - T_R, 'initial range, lat, phase', round(E['rows'][0]['range'], 2), round(E['rows'][0]['lat_err_deg'], 1), round(E['rows'][0]['phase_deg'], 1),
      'omega deg/s', round(math.degrees(np.linalg.norm(E['rows'][0]['omega'])), 3))
