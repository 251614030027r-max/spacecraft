"""Section V figures of the paper (Figs. 6-12), drawn with matplotlib from evidence/R3_FORMAL.

    python docs/paper/latex/figures/src/make_r3_figs.py          (from the repository root)

writes fig_res_{learn,caseA,caseA_con,mech,caseB,outcome,cond}.pdf into docs/paper/latex/figures/
(or into $FIG_OUT if set). The cells are the recorded plotting cells in order; later cells refine the
functions of earlier ones. Text in Liberation Serif (TrueType with Times metrics, as the paper), math in Computer Modern,
fonts embedded (Type 42). Each figure's data and processing are stated in its "# Methods:" comment.
"""
import glob as _glob, os, pathlib, tempfile, shutil
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[4]
DEST = pathlib.Path(os.environ.get('FIG_OUT', HERE.parent)); DEST.mkdir(parents=True, exist_ok=True)
_TMP = pathlib.Path(tempfile.mkdtemp()); os.chdir(_TMP)
os.environ.setdefault('CS_WORKDIR', str(_TMP))
_RC = {'axes.labelsize': 8.0, 'axes.linewidth': 0.6, 'axes.spines.right': False, 'axes.spines.top': False,
       'axes.titlelocation': 'left', 'axes.titlesize': 8.0, 'font.family': ['serif'], 'font.serif': ['Liberation Serif'], 'font.sans-serif': ['Liberation Serif', 'DejaVu Sans'],
       'font.size': 8.0, 'legend.borderaxespad': 0.2, 'legend.fontsize': 7.0, 'legend.frameon': False,
       'legend.handlelength': 1.8, 'lines.linewidth': 1.0, 'mathtext.fontset': 'cm', 'patch.linewidth': 0.6,
       'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.dpi': 400.0,
       'xtick.labelsize': 7.0, 'xtick.major.size': 2.5, 'xtick.major.width': 0.6,
       'ytick.labelsize': 7.0, 'ytick.major.size': 2.5, 'ytick.major.width': 0.6}
def apply_figure_style(**k):
    mpl.rcParams.update(_RC)
def render_check(*a, **k):               # the layout was checked by eye on the rendered figures
    return {}

# ---- cell 1 ------------------------------------------------------------
import math, json, numpy as np, pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
E = str(ROOT / 'evidence' / 'R3_FORMAL') + '/'
OUT = 'figs'; os.makedirs(OUT, exist_ok=True)
SCR = pathlib.Path(os.environ['CS_WORKDIR'])/'.cache'; SCR.mkdir(exist_ok=True)
apply_figure_style(frame="open", font="Liberation Serif", sizes=(8, 7, 7))
mpl.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif'], 'mathtext.fontset': 'cm',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0,
                     'legend.handlelength': 1.8, 'legend.borderaxespad': 0.2, 'pdf.fonttype': 42})
COLW, TEXTW = 240/72, 492/72          # IEEE TAES column and text widths (in)
# three decoupled palettes: methods, execution modes, outcomes/components
MC = {'ECC': '#D55E00', 'SAC': '#0072B2', 'TD3': '#009E73', 'MPC': '#CC79A7'}
MLS = {'ECC': '-', 'SAC': '--', 'TD3': '-.', 'MPC': ':'}
MMK = {'ECC': 'o', 'SAC': 's', 'TD3': '^', 'MPC': 'D'}
MNAME = {'ECC': 'ECC', 'SAC': 'SAC–MPC', 'TD3': 'TD3–MPC', 'MPC': 'MPC'}
MODE_D = {'stage': '#7F7F7F', 'bridge': '#6A51A3', 'descent': '#238B45', 'hold': '#BDBDBD'}
MODE_L = {'stage': '#E6E6E6', 'bridge': '#DCD8EC', 'descent': '#CDE9D3', 'hold': '#F4F4F4'}
MODE_N = {'stage': 'stage flight', 'bridge': 'entry transfer', 'descent': 'terminal descent', 'hold': 'hold'}
OC = {'capture': '#525252', 'timeout': '#D4D4D4', 'unsafe': '#000000', 'fuel': '#B8860B'}
CC = ['#1A1A1A', '#C08A1E', '#8C8C8C']   # x, y, z components / several quantities
CLS = ['-', '--', ':']
REF = '#9A9A9A'                          # reference and event lines

T = E + 'traj/'
trj = {k: json.load(open(T + f'traj_{m}_fine_{o}.json')) for k, (m, o) in
       {'A': ('ECC', 302000), 'A_sac': ('SAC_MPC', 302000), 'B': ('ECC', 302001), 'B_sac': ('SAC_MPC', 302001)}.items()}

def intervals(rows, t_end):
    """mode intervals from 2-s rows; a switch is placed 2 s before the first row showing the new mode"""
    out, cur, t0 = [], rows[0]['mode'], rows[0]['t']
    for r in rows[1:]:
        if r['mode'] != cur:
            ts = r['t'] - 2.0; out.append((cur, t0, ts)); cur, t0 = r['mode'], ts
    out.append((cur, t0, t_end))
    return [(m, a, b) for m, a, b in out if b > a]

def pos_T(rows):
    return np.array([np.asarray(r['rot']).T @ np.asarray(r['q']) for r in rows])

def save(fig, name, final_w, extra_png=True):
    p = f'{OUT}/{name}.pdf'; fig.savefig(p)
    png = SCR / f'{name}.png'; fig.savefig(png, dpi=300)
    found = render_check(fig, final_width_in=final_w, min_pt=6.5)
    from PIL import Image
    im = Image.open(png); w_in = im.size[0] / 300
    print(name, f'saved width {w_in:.2f} in (target {final_w:.2f});', {k: v for k, v in found.items() if v} or 'checks clean')
    plt.close(fig)

for k, d in trj.items():
    print(k, d['event'], d['time_s'], round(d['delta_v'], 3), intervals(d['rows'], d['time_s']))
el = pd.read_csv(E + 'EPISODES_LONG.csv')

# ---- cell 2 ------------------------------------------------------------
tc = pd.read_csv(E + 'TRAINING_CURVES.csv')
SEEDS = (50, 51, 52)
cfg = {'ECC': 'ECC', 'SAC': 'SAC_MPC', 'TD3': 'TD3_MPC'}
first = max(tc.groupby(['config', 'seed']).decisions.min()); last = min(tc.groupby(['config', 'seed']).decisions.max())
GRID = np.arange(50 * math.ceil(first / 50), 50 * math.floor(last / 50) + 1, 50)
def on_grid(sub, col):
    return np.array([np.interp(GRID, sub[sub.seed == s].decisions, sub[sub.seed == s][col]) for s in SEEDS])
print('common span', GRID[0], GRID[-1])

sub = tc[tc.config == 'ECC'].copy(); sub['interv'] = sub.corrections_per_episode + sub.long_entries_per_episode
Iv = on_grid(sub, 'interv')

# ---- cell 3 ------------------------------------------------------------
# Methods:
# 1. Training logs of the three runs per method: capture rate of the behavior policy over the last 100 training tasks, logged every 50 tasks against the number of decisions.
# 2. Each run is interpolated linearly onto a common grid of decisions covered by every run (no extrapolation).
# 3. (a) Line: mean over the three runs; band: minimum to maximum over the runs.
# 4. (b) ECC only: replacements per training task (grid-intent replacements plus direct entries) over the same window; thin lines are the three runs on their own logged span, the thick line their mean on the common grid.
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COLW - 0.2, 2.55), sharex=True, gridspec_kw={'height_ratios': [1.35, 1], 'hspace': 0.12})
for k in ('SAC', 'TD3', 'ECC'):
    sub_ = tc[tc.config == cfg[k]]; Y = on_grid(sub_, 'capture_rate') * 100
    ax1.fill_between(GRID, Y.min(0), Y.max(0), color=MC[k], alpha=0.10 if k != 'ECC' else 0.18, lw=0)
    ax1.plot(GRID, Y.mean(0), color=MC[k], ls=MLS[k], lw=1.3 if k == 'ECC' else 1.0, zorder=3 if k == 'ECC' else 2)
ax1.set_ylim(30, 100); ax1.set_yticks([40, 60, 80, 100]); ax1.set_ylabel('Capture rate (%)')
h = [Line2D([], [], color=MC[k], ls=MLS[k], lw=1.3 if k == 'ECC' else 1.0) for k in ('ECC', 'SAC', 'TD3')]
ax1.legend(h, [MNAME[k] for k in ('ECC', 'SAC', 'TD3')], loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=1.2)
for s in SEEDS:
    q = sub[sub.seed == s]; ax2.plot(q.decisions, q.interv, color=MC['ECC'], lw=0.6, alpha=0.4)
ax2.plot(GRID, Iv.mean(0), color=MC['ECC'], lw=1.4)
ax2.set_ylim(0, 1.0); ax2.set_yticks([0, 0.5, 1.0]); ax2.set_ylabel('Replacements\nper task')
ax2.set_xlim(0, 6000); ax2.set_xticks([0, 2000, 4000, 6000]); ax2.set_xlabel('Decisions')
ax2.legend([Line2D([], [], color=MC['ECC'], lw=0.6, alpha=0.6), Line2D([], [], color=MC['ECC'], lw=1.4)], ['ECC, single run', 'ECC, mean of runs'],
           loc='lower right', ncol=2, frameon=False, columnspacing=1.0)
for ax, l in ((ax1, 'a'), (ax2, 'b')):
    ax.text(-0.27, 1.04, f'({l})', transform=ax.transAxes, ha='left', va='top', fontsize=8)
fig.align_ylabels([ax1, ax2])
save(fig, 'fig_res_learn', COLW)

# ---- cell 4 ------------------------------------------------------------
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.gridspec as gridspec
from matplotlib.ticker import LogLocator, NullFormatter
dA = trj['A']; rowsA = dA['rows']; ivA = intervals(rowsA, dA['time_s']); TA = dA['time_s']; TdA = dA['mission']['deadline_s']
PA = pos_T(rowsA); tA = np.array([r['t'] for r in rowsA])
trA = dA['trace']; tf = np.array([x['t'] for x in trA])

def draw_target(ax, cone_len=9.0):
    hx, hy, hz = 0.62, 0.51, 0.37
    V = np.array([[sx*hx, sy*hy, sz*hz] for sx in (-1,1) for sy in (-1,1) for sz in (-1,1)])
    F = [[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
    ax.add_collection3d(Poly3DCollection([V[f] for f in F], facecolor='#BFBFBF', edgecolor='#555555', lw=0.4, alpha=0.9))
    ax.plot([-0.62, -1.5], [0, 0], [0, 0], color='#555555', lw=1.2)                   # grapple rod to the port
    ax.plot([-1.5, -1.5 - cone_len - 1.5], [0, 0], [0, 0], color='#555555', lw=0.6, ls=(0, (4, 2)))   # port axis
    # approach cone (half-angle 35 deg, from l_min = 1 m) as a translucent surface
    th = np.linspace(0, 2*np.pi, 60); L = np.linspace(1.0, cone_len, 2)
    TH, LL = np.meshgrid(th, L); R = LL * np.tan(np.radians(35))
    ax.plot_surface(-1.5 - LL, R*np.cos(TH), R*np.sin(TH), color=MODE_D['descent'], alpha=0.10, lw=0, shade=False)
    ax.plot(-1.5 - cone_len + 0*th, cone_len*np.tan(np.radians(35))*np.cos(th), cone_len*np.tan(np.radians(35))*np.sin(th), color=MODE_D['descent'], lw=0.5, alpha=0.6)
    # operation sphere (radius 6 m): three great circles
    for a, b in ((0, 1), (0, 2), (1, 2)):
        c = np.zeros((3, 120)); c[a] = 6*np.cos(np.linspace(0, 2*np.pi, 120)); c[b] = 6*np.sin(np.linspace(0, 2*np.pi, 120))
        ax.plot(*c, color='#B0B0B0', lw=0.4)

def style3d(ax, lim, ticks):
    for a, (lo, hi) in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), lim): a(lo, hi)
    ax.set_box_aspect([hi - lo for lo, hi in lim])
    ax.set_xticks(ticks[0]); ax.set_yticks(ticks[1]); ax.set_zticks(ticks[2])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor('white'); axis.pane.set_edgecolor('#CCCCCC'); axis._axinfo['grid']['color'] = '#EEEEEE'; axis._axinfo['grid']['linewidth'] = 0.4
    ax.tick_params(pad=-2, labelsize=6.5)
    ax.set_xlabel(r'$x_{\mathrm{T}}$ (m)', labelpad=-8); ax.set_ylabel(r'$y_{\mathrm{T}}$ (m)', labelpad=-8); ax.set_zlabel(r'$z_{\mathrm{T}}$ (m)', labelpad=-9)

def at_t(t, P, tt): return P[np.argmin(abs(tt - t))]
dec_t = [x['t'] for x in dA['decisions']]
print('decision times', dec_t, 'extent', PA.min(0).round(1), PA.max(0).round(1))

# Methods:
# 1. Task A of the test set, ECC model of the first training run, truth simulation of the closed loop.
# 2. (a) Chaser position in the target body frame from the 2-s records, colored by the execution mode in force; markers at the four decisions, the start of the entry transfer and of the terminal descent, and the capture.
# 3. Target box, grapple rod, approach cone (35 deg half-angle from 1 m beyond the port) and operation sphere (6 m) drawn from the task geometry.
# 4. (b) The four capture errors at every 0.1-s control period on logarithmic axes, with the capture tolerances; vertical lines mark the mode switches and the capture.
fig = plt.figure(figsize=(TEXTW, 2.75))
gs = gridspec.GridSpec(1, 2, width_ratios=[0.40, 0.60], wspace=0.04, left=0.0, right=0.995, top=0.97, bottom=0.12)
ax3 = fig.add_subplot(gs[0], projection='3d', computed_zorder=False)
draw_target(ax3)
for m, a, b in ivA:
    k = (tA >= a - 1e-6) & (tA <= b + 1e-6); ax3.plot(*PA[k].T, color=MODE_D[m], lw=1.5, zorder=5)
for t in dec_t:
    p = at_t(t, PA, tA); ax3.scatter(*p, s=14, marker='o', facecolor='white', edgecolor='black', lw=0.7, zorder=8, depthshade=False)
for t, mk in ((58.0, '^'), (116.0, 's')):
    p = at_t(t, PA, tA); ax3.scatter(*p, s=18, marker=mk, color='black', zorder=8, depthshade=False)
p = PA[-1]; ax3.scatter(*p, s=40, marker='*', color='black', zorder=9, depthshade=False)
ax3.view_init(elev=24, azim=118)
style3d(ax3, [(-12, 14), (-12, 14), (-10, 4)], ([-10, 0, 10], [-10, 0, 10], [-10, -5, 0]))
leg = [Line2D([], [], color=MODE_D[m], lw=1.5) for m in ('stage', 'bridge', 'descent')] + \
      [Line2D([], [], marker='o', ls='', mfc='white', mec='black', ms=4), Line2D([], [], marker='^', ls='', color='black', ms=4),
       Line2D([], [], marker='s', ls='', color='black', ms=3.5), Line2D([], [], marker='*', ls='', color='black', ms=6)]
ax3.legend(leg, ['stage flight', 'entry transfer', 'terminal descent', 'decision', 'entry start', 'descent start', 'capture'],
           loc='upper left', bbox_to_anchor=(0.0, 1.02), ncol=2, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=0.8, labelspacing=0.25)
# (b) errors
sg = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[1], height_ratios=[0.09, 1, 1], hspace=0.28, wspace=0.42)
axb = fig.add_subplot(sg[0, :])
for m, a, b in ivA: axb.axvspan(a, b, color=MODE_D[m], lw=0)
axb.set_xlim(0, 180); axb.set_ylim(0, 1); axb.axis('off')
for m, a, b in ivA: axb.text((a + b) / 2, 0.5, MODE_N[m], ha='center', va='center', fontsize=6.5, color='white')
term = lambda key, s=1.0: np.array([x['terminal'][key] * s for x in trA])
spec = [(r'$e_{p}$ (m)', term('position_error_m'), 0.25, (1e-1, 1e2)),
        (r'$e_{v}$ (m/s)', term('speed_m_s'), 0.05, (1e-3, 1e0)),
        (r'$e_{\mathrm{att}}$ (deg)', term('attitude_error_rad', 180 / np.pi), 10.0, (1e0, 1e3)),
        (r'$e_{\omega}$ (rad/s)', term('angular_velocity_error_rad_s'), 0.02, (1e-4, 1e-1))]
for i, (lab, y, tol, yl) in enumerate(spec):
    ax = fig.add_subplot(sg[1 + i // 2, i % 2])
    ax.semilogy(tf, y, color='#1A1A1A', lw=0.8)
    ax.axhline(tol, color='#1A1A1A', lw=0.6, ls=(0, (3, 2)))
    for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
    ax.axvline(TA, color='#1A1A1A', lw=0.6)
    ax.set_xlim(0, 180); ax.set_xticks([0, 60, 120, 180]); ax.set_ylim(*yl)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6)); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(lab, labelpad=1)
    if i // 2 == 1: ax.set_xlabel('Time (s)', labelpad=1)
    else: ax.set_xticklabels([])
    print(lab, 'final', y[-1].round(4), 'min', y.min().round(4))
fig.text(0.195, 0.015, '(a)', ha='center', fontsize=8); fig.text(0.70, 0.015, '(b)', ha='center', fontsize=8)
save(fig, 'fig_res_caseA', TEXTW)

# ---- cell 5 ------------------------------------------------------------
def mode_bar(ax_parent, iv, xlim, h=0.075, gap=0.02, labels=True):
    """thin execution-mode bar directly above an axes, sharing its time axis"""
    pos = ax_parent.get_position()
    axb = ax_parent.figure.add_axes([pos.x0, pos.y1 + gap * pos.height, pos.width, h * pos.height])
    for m, a, b in iv: axb.axvspan(a, b, color=MODE_D[m], lw=0)
    axb.set_xlim(*xlim); axb.set_ylim(0, 1); axb.axis('off')
    if labels:
        for m, a, b in iv:
            if b - a > 30: axb.text((a + b) / 2, 0.5, MODE_N[m], ha='center', va='center', fontsize=6.5, color='white')
    return axb

# Methods:
# 1. Task A of the test set, ECC model of the first training run, truth simulation of the closed loop.
# 2. (a) Chaser position in the target body frame from the 2-s records, colored by the execution mode in force; markers at the four decisions, the start of the entry transfer and of the terminal descent, and the capture.
# 3. Target box, grapple rod, approach cone (35 deg half-angle from 1 m beyond the port) and operation sphere (6 m) drawn from the task geometry.
# 4. (b) The four capture errors at every 0.1-s control period on logarithmic axes, with the capture tolerances; vertical lines mark the mode switches and the capture; bars above the panels show the execution mode.
fig = plt.figure(figsize=(TEXTW, 2.8))
ax3 = fig.add_axes([-0.03, 0.02, 0.47, 0.98], projection='3d', computed_zorder=False)
draw_target(ax3)
for m, a, b in ivA:
    k = (tA >= a - 1e-6) & (tA <= b + 1e-6); ax3.plot(*PA[k].T, color=MODE_D[m], lw=1.5, zorder=5)
for t in dec_t:
    p = at_t(t, PA, tA); ax3.scatter(*p, s=14, marker='o', facecolor='white', edgecolor='black', lw=0.7, zorder=8, depthshade=False)
for t, mk in ((58.0, '^'), (116.0, 's')):
    p = at_t(t, PA, tA); ax3.scatter(*p, s=18, marker=mk, color='black', zorder=8, depthshade=False)
ax3.scatter(*PA[-1], s=40, marker='*', color='black', zorder=9, depthshade=False)
ax3.view_init(elev=24, azim=118)
style3d(ax3, [(-12, 14), (-12, 14), (-10, 4)], ([-10, 0, 10], [-10, 0, 10], [-10, -5, 0]))
ax3.legend(leg, ['stage flight', 'entry transfer', 'terminal descent', 'decision', 'entry start', 'descent start', 'capture'],
           loc='upper left', bbox_to_anchor=(0.06, 0.97), ncol=2, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=0.8, labelspacing=0.25)
x0, w, h, gx, gy, y0 = 0.535, 0.19, 0.335, 0.085, 0.10, 0.15
axs = []
for i, (lab, y, tol, yl) in enumerate(spec):
    r, c = divmod(i, 2)
    ax = fig.add_axes([x0 + c * (w + gx), y0 + (1 - r) * (h + gy), w, h]); axs.append(ax)
    ax.semilogy(tf, y, color='#1A1A1A', lw=0.8)
    ax.axhline(tol, color='#1A1A1A', lw=0.6, ls=(0, (3, 2)))
    for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
    ax.axvline(TA, color='#1A1A1A', lw=0.6)
    ax.set_xlim(0, 180); ax.set_xticks([0, 60, 120, 180])
    ax.set_ylim(*(yl if i != 3 else (1e-4, 1e0)))
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6)); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(lab, labelpad=1)
    if r == 1: ax.set_xlabel('Time (s)', labelpad=1)
    else: ax.set_xticklabels([])
for ax in axs[:2]: mode_bar(ax, ivA, (0, 180), labels=False)
fig.align_ylabels(axs[0::2]); fig.align_ylabels(axs[1::2])
fig.text(0.20, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(0.765, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
save(fig, 'fig_res_caseA', TEXTW)

# ---- cell 6 ------------------------------------------------------------
def fig7():
    fig = plt.figure(figsize=(TEXTW, 2.8))
    ax3 = fig.add_axes([-0.005, 0.03, 0.45, 0.97], projection='3d', computed_zorder=False)
    draw_target(ax3)
    for m, a, b in ivA:
        k = (tA >= a - 1e-6) & (tA <= b + 1e-6); ax3.plot(*PA[k].T, color=MODE_D[m], lw=1.5, zorder=5)
    for t in dec_t:
        p = at_t(t, PA, tA); ax3.scatter(*p, s=14, marker='o', facecolor='white', edgecolor='black', lw=0.7, zorder=8, depthshade=False)
    for t, mk in ((58.0, '^'), (116.0, 's')):
        p = at_t(t, PA, tA); ax3.scatter(*p, s=18, marker=mk, color='black', zorder=8, depthshade=False)
    ax3.scatter(*PA[-1], s=40, marker='*', color='black', zorder=9, depthshade=False)
    ax3.view_init(elev=24, azim=118)
    style3d(ax3, [(-12, 14), (-12, 14), (-10, 4)], ([-10, 0, 10], [-10, 0, 10], [-10, -5, 0]))
    ax3.legend(leg, ['stage flight', 'entry transfer', 'terminal descent', 'decision', 'entry start', 'descent start', 'capture'],
               loc='upper left', bbox_to_anchor=(0.05, 0.98), ncol=2, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=0.8, labelspacing=0.25)
    x0, w, h, gx, gy, y0 = 0.515, 0.19, 0.335, 0.09, 0.10, 0.15
    axs = []
    for i, (lab, y, tol, yl) in enumerate(spec):
        r, c = divmod(i, 2)
        ax = fig.add_axes([x0 + c * (w + gx), y0 + (1 - r) * (h + gy), w, h]); axs.append(ax)
        ax.semilogy(tf, y, color='#1A1A1A', lw=0.8)
        ax.axhline(tol, color='#1A1A1A', lw=0.6, ls=(0, (3, 2)))
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 60, 120, 180])
        ax.set_ylim(*(yl if i != 3 else (1e-4, 1e0)))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6)); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(lab, labelpad=1)
        if r == 1: ax.set_xlabel('Time (s)', labelpad=1)
        else: ax.set_xticklabels([])
    for ax in axs[:2]: mode_bar(ax, ivA, (0, 180), labels=False)
    fig.align_ylabels(axs[0::2]); fig.align_ylabels(axs[1::2])
    fig.text(0.215, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(0.755, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Task A of the test set, ECC model of the first training run, truth simulation of the closed loop.
# 2. (a) Chaser position in the target body frame from the 2-s records, colored by the execution mode in force; markers at the four decisions, the start of the entry transfer and of the terminal descent, and the capture.
# 3. Target box, grapple rod, approach cone (35 deg half-angle from 1 m beyond the port) and operation sphere (6 m) drawn from the task geometry.
# 4. (b) The four capture errors at every 0.1-s control period on logarithmic axes, with the capture tolerances; vertical lines mark the mode switches and the capture; bars above the panels show the execution mode.
save(fig7(), 'fig_res_caseA', TEXTW)

# ---- cell 7 ------------------------------------------------------------
mg = lambda k: np.array([np.nan if x['margins'].get(k) is None else x['margins'][k] for x in trA])
rad, axl, tot = mg('radial_envelope_margin_m_s'), mg('axial_envelope_margin_m_s'), mg('total_speed_margin_m_s')
print('radial defined until', tf[~np.isnan(rad)].max(), ' axial from', tf[~np.isnan(axl)].min(), ' total from', tf[~np.isnan(tot)].min())
print('radial min', np.nanmin(rad).round(4), 'axial min', np.nanmin(axl).round(4), 'total min', np.nanmin(tot).round(4))
F = np.array([x['force_n'] for x in trA]); G = np.array([x['torque_nm'] for x in trA])
for a, b in ((5, 55), (62, 112), (125, 160)):
    k = (tf > a) & (tf < b); print(a, b, 'max|F|', np.abs(F[k]).max(0).round(3), 'max|G|', np.abs(G[k]).max(0).round(4), 'p95|G|', np.percentile(np.abs(G[k]), 95, axis=0).round(4))
clr = mg('collision_clearance_m'); uni = mg('union_margin_m'); fov = 50 - mg('fov_margin_deg')
print('clr min', np.nanmin(clr).round(3), 'union min', np.nanmin(uni).round(3), 'view max', np.nanmax(fov).round(2))
psiA = np.array([r['port_los_deg'] for r in rowsA]); print('psi at 42,58,102,104', [psiA[np.argmin(abs(tA-t))].round(1) for t in (42,58,102,104)])

# ---- cell 8 ------------------------------------------------------------
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
rhoA = np.array([r['range'] for r in rowsA])
t_in = float(tf[~np.isnan(axl)].min())
def fig8():
    fig = plt.figure(figsize=(TEXTW, 2.75))
    x0, w, h, gy, y0 = 0.075, 0.37, 0.215, 0.045, 0.13
    A_ = [fig.add_axes([x0, y0 + (2 - r) * (h + gy), w, h]) for r in range(3)]
    a1, a2, a3 = A_
    a1.plot(tA, rhoA, color=CC[0], lw=0.9, label=r'range $\rho$')
    a1.plot(tf, clr, color=CC[1], lw=0.9, ls=CLS[1], label=r'clearance $d_{\mathrm{clr}}$')
    a1.plot(tf, uni, color=CC[2], lw=0.9, ls=CLS[2], label='corridor margin')
    a1.set_ylim(0, 16); a1.set_yticks([0, 5, 10, 15]); a1.set_ylabel('Distance (m)')
    a1.legend(loc='upper right', ncol=3, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=0.8, bbox_to_anchor=(1.0, 1.12))
    a2.plot(tA, psiA, color=CC[0], lw=0.9, label=r'$\psi$')
    a2.plot(tf, fov, color=CC[1], lw=0.9, ls=CLS[1], label=r'$\vartheta_{\mathrm{v}}$')
    a2.axhline(35, color=CC[0], lw=0.5, ls=(0, (1, 1.5))); a2.text(1, 37, r'$\bar\psi$', fontsize=7, va='bottom', ha='left')
    a2.axhline(50, color=CC[1], lw=0.5, ls=(0, (1, 1.5))); a2.text(179, 52, r'$\vartheta_{\mathrm{fov}}$', fontsize=7, va='bottom', ha='right', color=CC[1])
    a2.set_ylim(0, 180); a2.set_yticks([0, 60, 120, 180]); a2.set_ylabel('Angle (deg)')
    a2.legend(loc='upper right', ncol=2, frameon=False, fontsize=6.5, handlelength=1.6, bbox_to_anchor=(1.0, 1.0))
    a3.plot(tf, rad, color=CC[0], lw=0.9, label=r'radial $v_{\mathrm{mg}}$')
    a3.plot(tf, axl, color=CC[1], lw=0.9, ls=CLS[1], label='axial braking')
    a3.plot(tf, tot, color=CC[2], lw=0.9, ls=CLS[2], label='relative speed')
    a3.axvline(t_in, color=REF, lw=0.5, ls=(0, (2, 2)))
    a3.text(t_in - 2, 0.37, r'outside $\mathcal{K}_{\mathrm{m}}$', ha='right', va='top', fontsize=6.5)
    a3.text(t_in + 2, 0.37, r'inside', ha='left', va='top', fontsize=6.5)
    a3.set_ylim(0, 0.4); a3.set_yticks([0, 0.2, 0.4]); a3.set_ylabel('Margin (m/s)')
    a3.legend(loc='lower left', ncol=3, frameon=False, fontsize=6.5, handlelength=1.6, columnspacing=0.8, bbox_to_anchor=(0.0, -0.02))
    for ax in A_:
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    for ax in A_[:2]: ax.set_xticklabels([])
    a3.set_xlabel('Time (s)', labelpad=1)
    mode_bar(a1, ivA, (0, 180), labels=False, gap=0.18)
    fig.align_ylabels(A_)
    # (b) wrench
    x1, w1, h1 = 0.585, 0.405, 0.335
    b1 = fig.add_axes([x1, y0 + h1 + 0.085, w1, h1]); b2 = fig.add_axes([x1, y0, w1, h1])
    for j, lab in enumerate((r'$x_{\mathrm{C}}$', r'$y_{\mathrm{C}}$', r'$z_{\mathrm{C}}$')):
        b1.plot(tf, F[:, j], color=CC[j], ls=CLS[j], lw=0.7, label=lab, drawstyle='steps-post')
        b2.plot(tf, G[:, j], color=CC[j], ls=CLS[j], lw=0.7, drawstyle='steps-post')
    for ax, bound, yl, tk, lab in ((b1, 2.0, 2.4, [-2, -1, 0, 1, 2], 'Force (N)'), (b2, 0.6, 0.72, [-0.6, -0.3, 0, 0.3, 0.6], r'Torque (N$\cdot$m)')):
        for s in (-1, 1): ax.axhline(s * bound, color='#1A1A1A', lw=0.5, ls=(0, (3, 2)))
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180]); ax.set_ylim(-yl, yl); ax.set_yticks(tk); ax.set_ylabel(lab)
    b1.set_xticklabels([]); b2.set_xlabel('Time (s)', labelpad=1)
    b1.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=6.5, columnspacing=1.2)
    mode_bar(b1, ivA, (0, 180), labels=False, gap=0.17)
    ins = b2.inset_axes([0.06, 0.09, 0.30, 0.30])
    for j in range(3): ins.plot(tf, G[:, j], color=CC[j], ls=CLS[j], lw=0.6, drawstyle='steps-post')
    ins.set_xlim(20, 50); ins.set_ylim(-0.08, 0.08); ins.set_xticks([20, 35, 50]); ins.set_yticks([-0.05, 0, 0.05])
    ins.tick_params(labelsize=6, length=1.5, pad=1)
    for s in ins.spines.values(): s.set_linewidth(0.5); s.set_visible(True)
    b2.indicate_inset_zoom(ins, edgecolor='#555555', lw=0.5)
    fig.align_ylabels([b1, b2])
    fig.text(x0 + w / 2, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(x1 + w1 / 2, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Task A, ECC, truth simulation; range and port--line-of-sight angle from the 2-s records, all other quantities at every 0.1-s control period.
# 2. Clearance, corridor margin (distance from leaving the union of the region outside the operation sphere and the approach cone) and view angle (field-of-view bound minus its margin) from the per-period constraint audit; each margin is drawn only where its constraint applies.
# 3. Body-frame force and torque held over each control period, with the per-axis bounds; the inset enlarges the torque between 20 and 50 s.
# 4. Dashed vertical lines: mode switches and the entry into the mouth region; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 9 ------------------------------------------------------------
def fig8():
    fig = plt.figure(figsize=(TEXTW, 2.8))
    x0, w, h, gy, y0 = 0.07, 0.37, 0.215, 0.04, 0.155
    A_ = [fig.add_axes([x0, y0 + (2 - r) * (h + gy), w, h]) for r in range(3)]
    a1, a2, a3 = A_
    a1.plot(tA, rhoA, color=CC[0], lw=0.9); a1.plot(tf, clr, color=CC[1], lw=0.9, ls=CLS[1]); a1.plot(tf, uni, color=CC[2], lw=0.9, ls=CLS[2])
    a1.text(8, 15.3, r'range $\rho$', fontsize=7, va='bottom'); a1.text(8, 10.4, r'clearance $d_{\mathrm{clr}}$', fontsize=7, va='top', color=CC[1])
    a1.text(8, 6.4, 'corridor margin', fontsize=7, va='top', color='#6E6E6E')
    a1.set_ylim(0, 18); a1.set_yticks([0, 6, 12, 18]); a1.set_ylabel('Distance (m)')
    a2.plot(tA, psiA, color=CC[0], lw=0.9); a2.plot(tf, fov, color=CC[1], lw=0.9, ls=CLS[1])
    a2.axhline(35, color=CC[0], lw=0.5, ls=(0, (1, 1.5))); a2.text(178, 33, r'gate $\bar\psi$', fontsize=7, va='top', ha='right')
    a2.axhline(50, color=CC[1], lw=0.5, ls=(0, (1, 1.5))); a2.text(178, 52, r'bound $\vartheta_{\mathrm{fov}}$', fontsize=7, va='bottom', ha='right', color=CC[1])
    a2.text(43, 160, r'$\psi$', fontsize=7.5, ha='right'); a2.text(25, 8, r'$\vartheta_{\mathrm{v}}$', fontsize=7.5, color=CC[1])
    a2.set_ylim(0, 180); a2.set_yticks([0, 60, 120, 180]); a2.set_ylabel('Angle (deg)')
    a3.plot(tf, rad, color=CC[0], lw=0.9); a3.plot(tf, axl, color=CC[1], lw=0.9, ls=CLS[1]); a3.plot(tf, tot, color=CC[2], lw=0.9, ls=CLS[2])
    a3.axvline(t_in, color=REF, lw=0.5, ls=(0, (2, 2)))
    a3.text(4, 0.08, r'radial $v_{\mathrm{mg}}$', fontsize=7, va='bottom')
    a3.text(176, 0.075, 'axial', fontsize=7, va='bottom', ha='right', color=CC[1])
    a3.text(176, 0.27, 'relative speed', fontsize=7, va='top', ha='right', color='#6E6E6E')
    a3.text(t_in - 2, 0.49, r'outside $\mathcal{K}_{\mathrm{m}}$', ha='right', va='top', fontsize=7)
    a3.text(t_in + 2, 0.49, r'inside $\mathcal{K}_{\mathrm{m}}$', ha='left', va='top', fontsize=7)
    a3.set_ylim(0, 0.5); a3.set_yticks([0, 0.25, 0.5]); a3.set_ylabel('Margin (m/s)')
    for ax in A_:
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    for ax in A_[:2]: ax.set_xticklabels([])
    a3.set_xlabel('Time (s)', labelpad=1)
    mode_bar(a1, ivA, (0, 180), labels=False, gap=0.08)
    fig.align_ylabels(A_)
    x1, w1, h1 = 0.575, 0.41, 0.325
    b1 = fig.add_axes([x1, y0 + h1 + 0.105, w1, h1]); b2 = fig.add_axes([x1, y0, w1, h1])
    for j, lab in enumerate((r'$x_{\mathrm{C}}$', r'$y_{\mathrm{C}}$', r'$z_{\mathrm{C}}$')):
        b1.plot(tf, F[:, j], color=CC[j], ls=CLS[j], lw=0.7, label=lab, drawstyle='steps-post')
        b2.plot(tf, G[:, j], color=CC[j], ls=CLS[j], lw=0.7, drawstyle='steps-post')
    for ax, bound, yl, tk, lab in ((b1, 2.0, 2.4, [-2, -1, 0, 1, 2], 'Force (N)'), (b2, 0.6, 0.72, [-0.6, -0.3, 0, 0.3, 0.6], r'Torque (N$\cdot$m)')):
        for s in (-1, 1): ax.axhline(s * bound, color='#1A1A1A', lw=0.5, ls=(0, (3, 2)))
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180]); ax.set_ylim(-yl, yl); ax.set_yticks(tk); ax.set_ylabel(lab)
    b1.set_xticklabels([]); b2.set_xlabel('Time (s)', labelpad=1)
    b1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=7, columnspacing=1.5)
    mode_bar(b1, ivA, (0, 180), labels=False, gap=0.06)
    ins = b2.inset_axes([0.07, 0.07, 0.36, 0.34])
    for j in range(3): ins.plot(tf, G[:, j], color=CC[j], ls=CLS[j], lw=0.6, drawstyle='steps-post')
    ins.set_xlim(64, 110); ins.set_ylim(-0.08, 0.08); ins.set_xticks([70, 90, 110]); ins.set_yticks([-0.05, 0.05])
    ins.tick_params(labelsize=6.5, length=1.5, pad=1)
    for s in ins.spines.values(): s.set_linewidth(0.5); s.set_visible(True)
    ins.patch.set_facecolor('white')
    b2.indicate_inset_zoom(ins, edgecolor='#555555', lw=0.5)
    fig.align_ylabels([b1, b2])
    fig.text(x0 + w / 2, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(x1 + w1 / 2, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Task A, ECC, truth simulation; range and port--line-of-sight angle from the 2-s records, all other quantities at every 0.1-s control period.
# 2. Clearance, corridor margin (distance from leaving the union of the region outside the operation sphere and the approach cone) and view angle (field-of-view bound minus its margin) from the per-period constraint audit; each margin is drawn only where its constraint applies.
# 3. Body-frame force and torque held over each control period, with the per-axis bounds; the inset enlarges the torque between 64 and 110 s.
# 4. Dashed vertical lines: mode switches and the entry into the mouth region; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 10 ------------------------------------------------------------
_fig8_src = fig8
def fig8():
    fig = _fig8_src()
    a1, a2, a3 = fig.axes[0], fig.axes[1], fig.axes[2]
    for t in list(a1.texts): t.remove()
    a1.text(4, 15.6, r'range $\rho$', fontsize=7, va='bottom')
    a1.text(66, 8.6, r'clearance $d_{\mathrm{clr}}$', fontsize=7, va='top', color=CC[1])
    a1.text(100, 3.4, 'corridor margin', fontsize=7, va='top', color='#6E6E6E')
    for t in list(a2.texts): t.remove()
    a2.axhline(35, color=CC[0], lw=0.5, ls=(0, (1, 1.5)))
    a2.text(64, 33, r'gate $\bar\psi$', fontsize=7, va='top', ha='left')
    a2.text(178, 52, r'bound $\vartheta_{\mathrm{fov}}$', fontsize=7, va='bottom', ha='right', color=CC[1])
    a2.text(30, 150, r'$\psi$', fontsize=7.5, ha='right'); a2.text(25, 8, r'$\vartheta_{\mathrm{v}}$', fontsize=7.5, color=CC[1])
    for t in list(a3.texts):
        if t.get_text() == 'relative speed': t.set_position((176, 0.36)); t.set_va('bottom')
    b2 = fig.axes[-2] if False else [a for a in fig.axes if a.get_ylabel().startswith('Torque')][0]
    ins = b2.child_axes[0]
    ins.set_axes_locator(None); ins.set_position([0, 0, 1, 1])
    return fig
fig = fig8()
b2 = [a for a in fig.axes if a.get_ylabel().startswith('Torque')][0]
plt.close(fig)
print(len(b2.child_axes))

# ---- cell 11 ------------------------------------------------------------
def fig8():
    fig = plt.figure(figsize=(TEXTW, 2.8))
    x0, w, h, gy, y0 = 0.07, 0.37, 0.215, 0.04, 0.155
    A_ = [fig.add_axes([x0, y0 + (2 - r) * (h + gy), w, h]) for r in range(3)]
    a1, a2, a3 = A_
    a1.plot(tA, rhoA, color=CC[0], lw=0.9); a1.plot(tf, clr, color=CC[1], lw=0.9, ls=CLS[1]); a1.plot(tf, uni, color=CC[2], lw=0.9, ls=CLS[2])
    a1.text(4, 15.6, r'range $\rho$', fontsize=7, va='bottom')
    a1.text(66, 8.6, r'clearance $d_{\mathrm{clr}}$', fontsize=7, va='top', color=CC[1])
    a1.text(100, 3.4, 'corridor margin', fontsize=7, va='top', color='#6E6E6E')
    a1.set_ylim(0, 18); a1.set_yticks([0, 6, 12, 18]); a1.set_ylabel('Distance (m)')
    a2.plot(tA, psiA, color=CC[0], lw=0.9); a2.plot(tf, fov, color=CC[1], lw=0.9, ls=CLS[1])
    a2.axhline(35, color=CC[0], lw=0.5, ls=(0, (1, 1.5))); a2.text(64, 33, r'gate $\bar\psi$', fontsize=7, va='top', ha='left')
    a2.axhline(50, color=CC[1], lw=0.5, ls=(0, (1, 1.5))); a2.text(178, 52, r'bound $\vartheta_{\mathrm{fov}}$', fontsize=7, va='bottom', ha='right', color=CC[1])
    a2.text(30, 150, r'$\psi$', fontsize=7.5, ha='right'); a2.text(25, 8, r'$\vartheta_{\mathrm{v}}$', fontsize=7.5, color=CC[1])
    a2.set_ylim(0, 180); a2.set_yticks([0, 60, 120, 180]); a2.set_ylabel('Angle (deg)')
    a3.plot(tf, rad, color=CC[0], lw=0.9); a3.plot(tf, axl, color=CC[1], lw=0.9, ls=CLS[1]); a3.plot(tf, tot, color=CC[2], lw=0.9, ls=CLS[2])
    a3.axvline(t_in, color=REF, lw=0.5, ls=(0, (2, 2)))
    a3.text(4, 0.08, r'radial $v_{\mathrm{mg}}$', fontsize=7, va='bottom')
    a3.text(176, 0.075, 'axial', fontsize=7, va='bottom', ha='right', color=CC[1])
    a3.text(176, 0.36, 'relative speed', fontsize=7, va='bottom', ha='right', color='#6E6E6E')
    a3.text(t_in - 2, 0.49, r'outside $\mathcal{K}_{\mathrm{m}}$', ha='right', va='top', fontsize=7)
    a3.text(t_in + 2, 0.49, r'inside $\mathcal{K}_{\mathrm{m}}$', ha='left', va='top', fontsize=7)
    a3.set_ylim(0, 0.5); a3.set_yticks([0, 0.25, 0.5]); a3.set_ylabel('Margin (m/s)')
    for ax in A_:
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
    for ax in A_[:2]: ax.set_xticklabels([])
    a3.set_xlabel('Time (s)', labelpad=1)
    mode_bar(a1, ivA, (0, 180), labels=False, gap=0.08)
    fig.align_ylabels(A_)
    x1, w1, h1 = 0.575, 0.41, 0.325
    b1 = fig.add_axes([x1, y0 + h1 + 0.105, w1, h1]); b2 = fig.add_axes([x1, y0, w1, h1])
    for j, lab in enumerate((r'$x_{\mathrm{C}}$', r'$y_{\mathrm{C}}$', r'$z_{\mathrm{C}}$')):
        b1.plot(tf, F[:, j], color=CC[j], ls=CLS[j], lw=0.7, label=lab, drawstyle='steps-post')
        b2.plot(tf, G[:, j], color=CC[j], ls=CLS[j], lw=0.7, drawstyle='steps-post')
    for ax, bound, yl, tk, lab in ((b1, 2.0, 2.4, [-2, -1, 0, 1, 2], 'Force (N)'), (b2, 0.6, 0.72, [-0.6, -0.3, 0, 0.3, 0.6], r'Torque (N$\cdot$m)')):
        for s in (-1, 1): ax.axhline(s * bound, color='#1A1A1A', lw=0.5, ls=(0, (3, 2)))
        for t in (58.0, 116.0): ax.axvline(t, color=REF, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(TA, color='#1A1A1A', lw=0.6)
        ax.set_xlim(0, 180); ax.set_xticks([0, 30, 60, 90, 120, 150, 180]); ax.set_ylim(-yl, yl); ax.set_yticks(tk); ax.set_ylabel(lab)
    b1.set_xticklabels([]); b2.set_xlabel('Time (s)', labelpad=1)
    b1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False, fontsize=7, columnspacing=1.5)
    mode_bar(b1, ivA, (0, 180), labels=False, gap=0.06)
    ins = b2.inset_axes([0.70, 0.075, 0.285, 0.32])
    for j in range(3): ins.plot(tf, G[:, j], color=CC[j], ls=CLS[j], lw=0.6, drawstyle='steps-post')
    ins.set_xlim(64, 110); ins.set_ylim(-0.08, 0.08); ins.set_xticks([]); ins.set_yticks([])
    for s in ins.spines.values(): s.set_linewidth(0.5); s.set_visible(True)
    ins.patch.set_facecolor('white')
    ins.text(0.03, 0.95, r'64–110 s, $\pm$0.08 N$\cdot$m', transform=ins.transAxes, fontsize=6.5, va='top')
    b2.indicate_inset_zoom(ins, edgecolor='#555555', lw=0.5)
    fig.align_ylabels([b1, b2])
    fig.text(x0 + w / 2, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(x1 + w1 / 2, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Task A, ECC, truth simulation; range and port--line-of-sight angle from the 2-s records, all other quantities at every 0.1-s control period.
# 2. Clearance, corridor margin (distance from leaving the union of the region outside the operation sphere and the approach cone) and view angle (field-of-view bound minus its margin) from the per-period constraint audit; each margin is drawn only where its constraint applies.
# 3. Body-frame force and torque held over each control period, with the per-axis bounds; the inset enlarges the torque between 64 and 110 s.
# 4. Dashed vertical lines: mode switches and the entry into the mouth region; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 12 ------------------------------------------------------------
_f8 = fig8
def fig8():
    fig = _f8()
    a1, a2, a3 = fig.axes[0], fig.axes[1], fig.axes[2]
    for t in a1.texts:
        if t.get_text().startswith('clearance'): t.set_position((66, 8.2))
        if t.get_text().startswith('corridor'): t.set_position((20, 5.4))
    for t in a3.texts:
        if t.get_text() == 'relative speed': t.set_position((178, 0.27)); t.set_va('top')
    b2 = [a for a in fig.axes if a.get_ylabel().startswith('Torque')][0]
    for t in list(b2.child_axes[0].texts): t.remove()
    return fig
# Methods:
# 1. Task A, ECC, truth simulation; range and port--line-of-sight angle from the 2-s records, all other quantities at every 0.1-s control period.
# 2. Clearance, corridor margin (distance from leaving the union of the region outside the operation sphere and the approach cone) and view angle (field-of-view bound minus its margin) from the per-period constraint audit; each margin is drawn only where its constraint applies.
# 3. Body-frame force and torque held over each control period, with the per-axis bounds; the inset enlarges the torque between 64 and 110 s (range +-0.08 N m).
# 4. Dashed vertical lines: mode switches and the entry into the mouth region; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 13 ------------------------------------------------------------
decA = dA['decisions']; dB = trj['B']['decisions'][0]
latA = np.array([r['lat_err_deg'] for r in rowsA])
def fig9():
    fig = plt.figure(figsize=(TEXTW, 2.45))
    x0, w, y0 = 0.075, 0.40, 0.15
    hs = [0.30, 0.17, 0.25]; gap = 0.035
    ys = [y0 + hs[2] + gap + hs[1] + gap, y0 + hs[2] + gap, y0]
    a1, a2, a3 = [fig.add_axes([x0, ys[i], w, hs[i]]) for i in range(3)]
    tk = [x['t'] for x in decA] + [58.0]
    ap = [x['a'][0] for x in decA]; az = [x['a'][1] for x in decA]
    a1.step(tk, ap + [ap[-1]], where='post', color='#1A1A1A', lw=1.1, label=r'pace $a_{\mathrm{p}}$')
    a1.step(tk, az + [az[-1]], where='post', color=CC[1], lw=1.1, ls='--', label=r'along-sweep $a_{\mathrm{z}}$')
    a1.axhline(0, color='#CCCCCC', lw=0.5)
    a1.set_ylim(-1.1, 1.1); a1.set_yticks([-1, 0, 1]); a1.set_ylabel('Intent', labelpad=2)
    a1.legend(loc='lower center', bbox_to_anchor=(0.42, 0.98), ncol=2, frameon=False, fontsize=7, columnspacing=1.2)
    # predicted events of the proposals (intent held), relative to each decision
    for i, x in enumerate(decA):
        c = x['coord']; t0 = x['t']; yv = 3 - i
        if c['own_event']:
            a2.annotate('', xy=(t0 + c['own_t'], yv), xytext=(t0, yv), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=MC['ECC'], mutation_scale=6, shrinkA=0, shrinkB=0))
            a2.text(t0 + c['own_t'] + 1, yv, f"+{c['own_t']:.0f} s", fontsize=6.5, va='center', color=MC['ECC'])
        else:
            a2.plot([t0, t0 + c['own_t']], [yv, yv], color=REF, lw=0.7, ls=(0, (2, 1.5)))
            a2.plot(t0 + c['own_t'], yv, marker='x', color=REF, ms=3.5, mew=0.8)
            a2.text(t0 + c['own_t'] + 1.2, yv, 'none', fontsize=6.5, va='center', color='#6E6E6E')
        a2.plot(t0, yv, marker='o', ms=3, mfc='white', mec='black', mew=0.6)
    a2.set_ylim(-0.7, 3.7); a2.set_yticks([]); a2.set_ylabel('Predicted\nentry', labelpad=10)
    for s in ('left',): a2.spines[s].set_visible(False)
    a3.plot(tA, latA, color='#1A1A1A', lw=1.0)
    a3.axhspan(-35, 35, color=MODE_L['descent'], lw=0, alpha=0.8)
    a3.text(69, 33, r'$|\delta|\leq\bar\psi$', fontsize=7, ha='right', va='top')
    a3.set_ylim(-10, 50); a3.set_yticks([0, 20, 40]); a3.set_ylabel(r'$\delta$ (deg)', labelpad=2)
    for ax in (a1, a2, a3):
        ax.set_xlim(0, 70); ax.set_xticks([0, 16, 32, 48, 64])
        for t in (0, 16, 32, 48): ax.axvline(t, color='#DDDDDD', lw=0.5, zorder=0)
        ax.axvspan(58, 70, color='#F2F2F2', lw=0, zorder=0)
        ax.axvline(58, color=MODE_D['bridge'], lw=0.8)
    a1.set_xticklabels([]); a2.set_xticklabels([]); a2.tick_params(axis='x', length=0)
    a3.set_xlabel('Time (s)', labelpad=1)
    a1.text(58.8, 1.05, 'entry starts,\nno decisions', fontsize=6.5, va='top', color=MODE_D['bridge'])
    fig.align_ylabels([a1, a3])
    # (b) grid predictions
    def grid_panel(ax, dec, title, note):
        c = dec['coord']
        for cc in c['cands']:
            bx, bz = cc['b']
            if cc['event']:
                ax.plot(bx, bz, 'o', ms=6.5, color='#525252', zorder=3)
                ax.text(bx + 0.09, bz + 0.1, f"{cc['t']:.0f}", fontsize=6.5, ha='left', va='bottom', zorder=4)
            else:
                ax.plot(bx, bz, 'o', ms=6.5, mfc='white', mec='#525252', mew=0.8, zorder=3)
        pa = dec['a']
        ax.plot(*pa, marker='*', ms=9, color=MC['ECC'], mec='black', mew=0.4, zorder=5)
        ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec='#999999', lw=0.6, ls=(0, (3, 2))))
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45); ax.set_aspect('equal')
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_xlabel(r'Pace intent $a_{\mathrm{p}}$', labelpad=1)
        ax.set_title(title, fontsize=7.5, pad=3, loc='center')
        return pa
    w2, h2, xb = 0.205, 0.205 * TEXTW / 2.45, 0.565
    b1 = fig.add_axes([xb, y0, w2, h2]); b2 = fig.add_axes([xb + w2 + 0.035, y0, w2, h2])
    pa = grid_panel(b1, decA[-1], 'Task A at 48 s', '')
    b1.annotate('proposal\npredicts +10 s,\nkept', xy=pa, xytext=(0.15, -1.38), fontsize=6.5, va='bottom', ha='center', color=MC['ECC'],
                arrowprops=dict(arrowstyle='-', lw=0.5, color=MC['ECC'], shrinkA=0, shrinkB=3))
    b1.set_ylabel(r'Along-sweep intent $a_{\mathrm{z}}$', labelpad=1)
    pb = grid_panel(b2, dB, 'Task B at 0 s', '')
    b2.set_yticklabels([])
    b2.annotate('direct\nentry', xy=(1.43, 0.55), xytext=pb, fontsize=6.5, ha='right', va='center', color=MC['ECC'],
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color=MC['ECC'], mutation_scale=6, shrinkA=5, shrinkB=0, connectionstyle='arc3,rad=-0.25'))
    b2.text(1.43, 0.55, 'direct\nentry', fontsize=6.5, ha='left', va='center', color=MC['ECC'], clip_on=False)
    b2.text(-0.2, -1.33, 'no proposal or grid\nintent realizes an entry', fontsize=6.5, ha='center', va='bottom', color='#525252')
    hl = [Line2D([], [], marker='*', ls='', color=MC['ECC'], mec='black', mew=0.4, ms=8), Line2D([], [], marker='o', ls='', color='#525252', ms=5.5),
          Line2D([], [], marker='o', ls='', mfc='white', mec='#525252', ms=5.5)]
    fig.legend(hl, ['proposal', r'realizable (event time, s)', r'no event within $T_{\mathrm{pr}}$'], loc='lower center',
               bbox_to_anchor=(xb + w2 + 0.0175, y0 + h2 + 0.09), ncol=3, frameon=False, fontsize=7, columnspacing=0.8, handletextpad=0.3)
    fig.text(x0 + w / 2, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(xb + w2 + 0.0175, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Decision records of the ECC model of the first training run on Tasks A and B (test set).
# 2. (a) Task A: intents proposed at the four decisions (held until the next decision); for each proposal, the entry time predicted by the execution layer with that intent held (arrow) or no event within the 48-s prediction horizon (cross); latitude offset from the 2-s records with the entry gate band.
# 3. (b) Mode predictions of the nine grid intents at one decision: filled if an entry is predicted within the horizon and budget (label: predicted time in s), open otherwise; the star is the policy proposal.
# 4. Task A at 48 s: the proposal predicts an entry after 10 s and is executed unchanged; Task B at 0 s: nothing is predicted and the state is at the last window, so the direct entry is executed.
save(fig9(), 'fig_res_mech', TEXTW)

# ---- cell 14 ------------------------------------------------------------
def fig9():
    fig = plt.figure(figsize=(TEXTW, 2.5))
    x0, w, y0 = 0.075, 0.40, 0.17
    hs = [0.29, 0.16, 0.24]; gap = 0.035
    ys = [y0 + hs[2] + gap + hs[1] + gap, y0 + hs[2] + gap, y0]
    a1, a2, a3 = [fig.add_axes([x0, ys[i], w, hs[i]]) for i in range(3)]
    tk = [x['t'] for x in decA] + [58.0]
    ap = [x['a'][0] for x in decA]; az = [x['a'][1] for x in decA]
    a1.step(tk, ap + [ap[-1]], where='post', color='#1A1A1A', lw=1.1, label=r'pace $a_{\mathrm{p}}$')
    a1.step(tk, az + [az[-1]], where='post', color=CC[1], lw=1.1, ls='--', label=r'along-sweep $a_{\mathrm{z}}$')
    a1.axhline(0, color='#CCCCCC', lw=0.5)
    a1.set_ylim(-1.1, 1.1); a1.set_yticks([-1, 0, 1]); a1.set_ylabel('Intent', labelpad=2)
    a1.legend(loc='lower center', bbox_to_anchor=(0.42, 0.98), ncol=2, frameon=False, fontsize=7, columnspacing=1.2)
    for i, x in enumerate(decA):
        c = x['coord']; t0 = x['t']; yv = 3 - i
        if c['own_event']:
            a2.annotate('', xy=(t0 + c['own_t'], yv), xytext=(t0, yv), arrowprops=dict(arrowstyle='-|>', lw=0.7, color=MC['ECC'], mutation_scale=6, shrinkA=0, shrinkB=0))
            a2.text(t0 + c['own_t'] + 1, yv, f"+{c['own_t']:.0f} s", fontsize=6.5, va='center', color=MC['ECC'])
        else:
            a2.plot([t0, t0 + c['own_t']], [yv, yv], color=REF, lw=0.7, ls=(0, (2, 1.5)))
            a2.plot(t0 + c['own_t'], yv, marker='x', color=REF, ms=3.5, mew=0.8)
            a2.text(t0 + c['own_t'] + 1.2, yv, 'none', fontsize=6.5, va='center', color='#6E6E6E')
        a2.plot(t0, yv, marker='o', ms=3, mfc='white', mec='black', mew=0.6)
    a2.set_ylim(-0.7, 3.7); a2.set_yticks([]); a2.set_ylabel('Predicted\nentry', labelpad=10)
    a2.spines['left'].set_visible(False)
    a3.plot(tA, latA, color='#1A1A1A', lw=1.0)
    a3.axhline(35, color='#1A1A1A', lw=0.5, ls=(0, (1, 1.5))); a3.text(2, 36.5, r'gate $\bar\psi$', fontsize=7, va='bottom')
    a3.set_ylim(0, 50); a3.set_yticks([0, 20, 40]); a3.set_ylabel(r'$\delta$ (deg)', labelpad=2)
    for ax in (a1, a2, a3):
        ax.set_xlim(0, 70); ax.set_xticks([0, 16, 32, 48, 64])
        for t in (0, 16, 32, 48): ax.axvline(t, color='#DDDDDD', lw=0.5, zorder=0)
        ax.axvspan(58, 70, color='#F2F2F2', lw=0, zorder=0)
        ax.axvline(58, color=MODE_D['bridge'], lw=0.8)
    a1.set_xticklabels([]); a2.set_xticklabels([]); a2.tick_params(axis='x', length=0)
    a3.set_xlabel('Time (s)', labelpad=1)
    a1.text(58.8, 1.05, 'entry starts,\nno decisions', fontsize=6.5, va='top', color=MODE_D['bridge'])
    fig.align_ylabels([a1, a3])
    def grid_panel(ax, dec, title):
        c = dec['coord']
        for cc in c['cands']:
            bx, bz = cc['b']
            if cc['event']:
                ax.plot(bx, bz, 'o', ms=6.5, color='#525252', zorder=3)
                ax.text(bx + 0.09, bz + 0.1, f"{cc['t']:.0f}", fontsize=6.5, ha='left', va='bottom', zorder=4)
            else:
                ax.plot(bx, bz, 'o', ms=6.5, mfc='white', mec='#525252', mew=0.8, zorder=3)
        pa = dec['a']
        ax.plot(*pa, marker='*', ms=9, color=MC['ECC'], mec='black', mew=0.4, zorder=5)
        ax.add_patch(Rectangle((-1, -1), 2, 2, fill=False, ec='#999999', lw=0.6, ls=(0, (3, 2))))
        ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.45, 1.45); ax.set_aspect('equal')
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_xlabel(r'Pace intent $a_{\mathrm{p}}$', labelpad=1)
        ax.set_title(title, fontsize=7.5, pad=3, loc='center')
        return pa
    w2 = 0.195; h2 = w2 * TEXTW / 2.5; xb = 0.575
    b1 = fig.add_axes([xb, y0, w2, h2]); b2 = fig.add_axes([xb + w2 + 0.03, y0, w2, h2])
    pa = grid_panel(b1, decA[-1], 'Task A at 48 s')
    b1.annotate('proposal:\n+10 s, executed', xy=pa, xytext=(-0.5, -0.5), fontsize=6.5, va='center', ha='center', color=MC['ECC'],
                arrowprops=dict(arrowstyle='-', lw=0.5, color=MC['ECC'], shrinkA=2, shrinkB=4))
    b1.set_ylabel(r'Along-sweep intent $a_{\mathrm{z}}$', labelpad=1)
    pb = grid_panel(b2, dB, 'Task B at 0 s')
    b2.set_yticklabels([])
    b2.annotate('direct entry', xy=(0.55, 1.28), xytext=pb, fontsize=6.5, ha='center', va='center', color='none',
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color=MC['ECC'], mutation_scale=6, shrinkA=5, shrinkB=0, connectionstyle='arc3,rad=0.3'))
    b2.text(0.6, 1.28, 'direct entry', fontsize=6.5, ha='left', va='center', color=MC['ECC'])
    b2.text(0.0, -0.5, 'no entry\npredicted', fontsize=6.5, ha='center', va='center', color='#525252')
    hl = [Line2D([], [], marker='*', ls='', color=MC['ECC'], mec='black', mew=0.4, ms=8), Line2D([], [], marker='o', ls='', color='#525252', ms=5.5),
          Line2D([], [], marker='o', ls='', mfc='white', mec='#525252', ms=5.5)]
    fig.legend(hl, ['proposal', 'realizable (event time, s)', r'no event within $T_{\mathrm{pr}}$'], loc='lower center',
               bbox_to_anchor=(xb + w2 + 0.015, y0 + h2 + 0.085), ncol=3, frameon=False, fontsize=7, columnspacing=0.8, handletextpad=0.3)
    fig.text(x0 + w / 2, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(xb + w2 + 0.015, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Decision records of the ECC model of the first training run on Tasks A and B (test set).
# 2. (a) Task A: intents proposed at the four decisions (held until the next decision); for each proposal, the entry time predicted by the execution layer with that intent held (arrow) or no event within the 48-s prediction horizon (cross); latitude offset from the 2-s records with the entry gate.
# 3. (b) Mode predictions of the nine grid intents at one decision: filled if an entry is predicted within the horizon and budget (label: predicted time in s), open otherwise; the star is the policy proposal.
# 4. Task A at 48 s: the proposal predicts an entry after 10 s and is executed unchanged; Task B at 0 s: nothing is predicted and the state is at the last window, so the direct entry is executed.
save(fig9(), 'fig_res_mech', TEXTW)

# ---- cell 15 ------------------------------------------------------------
_f9 = fig9
def fig9():
    fig = _f9()
    a3 = fig.axes[2]
    for t in a3.texts:
        if 'gate' in t.get_text(): t.set_position((40, 36.5))
    b1, b2 = fig.axes[3], fig.axes[4]
    for t in b1.texts:
        if t.get_text().startswith('proposal'): t.set_position((-0.45, -0.3))
    for t in b2.texts:
        if t.get_text().startswith('no entry'): t.set_position((0.55, -0.62))
    return fig
# Methods:
# 1. Decision records of the ECC model of the first training run on Tasks A and B (test set).
# 2. (a) Task A: intents proposed at the four decisions (held until the next decision); for each proposal, the entry time predicted by the execution layer with that intent held (arrow) or no event within the 48-s prediction horizon (cross); latitude offset from the 2-s records with the entry gate.
# 3. (b) Mode predictions of the nine grid intents at one decision: filled if an entry is predicted within the horizon and budget (label: predicted time in s), open otherwise; the star is the policy proposal.
# 4. Task A at 48 s: the proposal predicts an entry after 10 s and is executed unchanged; Task B at 0 s: nothing is predicted and the state is at the last window, so the direct entry is executed.
save(fig9(), 'fig_res_mech', TEXTW)

# ---- cell 16 ------------------------------------------------------------
dBe, dBs = trj['B'], trj['B_sac']
PBe, PBs = pos_T(dBe['rows']), pos_T(dBs['rows'])
tBe = np.array([r['t'] for r in dBe['rows']]); tBs = np.array([r['t'] for r in dBs['rows']])
print('extent ECC', PBe.min(0).round(1), PBe.max(0).round(1), ' SAC', PBs.min(0).round(1), PBs.max(0).round(1))
TdB = dBe['mission']['deadline_s']; teB = TdB - 45.0; TB = dBe['time_s']
ivBe, ivBs = intervals(dBe['rows'], dBe['time_s']), intervals(dBs['rows'], dBs['time_s'])
epB = {k: (np.array([x['t'] for x in d['trace']]), np.array([x['terminal']['position_error_m'] for x in d['trace']])) for k, d in (('e', dBe), ('s', dBs))}
def fig10(azim=118, elev=24):
    fig = plt.figure(figsize=(TEXTW, 2.75))
    ax3 = fig.add_axes([-0.005, 0.03, 0.45, 0.97], projection='3d', computed_zorder=False)
    draw_target(ax3)
    ax3.plot(*PBs.T, color=MC['SAC'], lw=1.2, ls='--', zorder=5)
    ax3.plot(*PBe.T, color=MC['ECC'], lw=1.5, zorder=6)
    ax3.scatter(*PBe[0], s=16, marker='o', facecolor='white', edgecolor='black', lw=0.7, zorder=8, depthshade=False)
    ax3.scatter(*at_t(50.0, PBe, tBe), s=18, marker='s', color='black', zorder=8, depthshade=False)
    ax3.scatter(*PBe[-1], s=40, marker='*', color='black', zorder=9, depthshade=False)
    ax3.scatter(*PBs[-1], s=22, marker='x', color=MC['SAC'], lw=1.0, zorder=9, depthshade=False)
    ax3.view_init(elev=elev, azim=azim)
    style3d(ax3, [(-14, 14), (-14, 14), (-10, 6)], ([-10, 0, 10], [-10, 0, 10], [-10, -5, 0, 5]))
    hl = [Line2D([], [], color=MC['ECC'], lw=1.5), Line2D([], [], color=MC['SAC'], lw=1.2, ls='--'),
          Line2D([], [], marker='o', ls='', mfc='white', mec='black', ms=4), Line2D([], [], marker='s', ls='', color='black', ms=3.5),
          Line2D([], [], marker='*', ls='', color='black', ms=6), Line2D([], [], marker='x', ls='', color=MC['SAC'], ms=4.5, mew=1.0)]
    ax3.legend(hl, ['ECC', 'SAC–MPC', 'start', 'ECC descent start', 'ECC capture', 'SAC–MPC at deadline'], loc='upper left', bbox_to_anchor=(0.05, 0.98),
               ncol=2, frameon=False, fontsize=6.5, handlelength=1.4, columnspacing=0.8, labelspacing=0.25)
    x1, w1, y0 = 0.565, 0.415, 0.15
    hs = [0.075, 0.21, 0.21, 0.21]; gap = 0.03
    ytop = 0.93
    axs = []; y = ytop
    for i, hh in enumerate(hs):
        y -= hh; axs.append(fig.add_axes([x1, y, w1, hh])); y -= gap if i else 0.045
    am, a1, a2, a3 = axs
    for k, (iv, yy) in enumerate(((ivBe, 1), (ivBs, 0))):
        for m, a, b in iv: am.add_patch(Rectangle((a, yy + 0.18), b - a, 0.64, color=MODE_D[m], lw=0))
    am.set_xlim(0, 155); am.set_ylim(0, 2); am.set_yticks([0.5, 1.5]); am.set_yticklabels(['SAC–MPC', 'ECC'], fontsize=7)
    am.tick_params(axis='y', length=0); am.set_xticks([])
    for s in am.spines.values(): s.set_visible(False)
    am.legend([Patch(color=MODE_D[m]) for m in ('stage', 'bridge', 'descent')], [MODE_N[m] for m in ('stage', 'bridge', 'descent')],
              loc='lower center', bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=7, handlelength=1.2, columnspacing=1.0)
    a1.plot(*epB['s'], color=MC['SAC'], lw=1.0, ls='--'); a1.plot(*epB['e'], color=MC['ECC'], lw=1.2)
    a1.set_ylim(0, 15); a1.set_yticks([0, 5, 10, 15]); a1.set_ylabel(r'$e_{p}$ (m)')
    a2.plot(tBs, [r['port_los_deg'] for r in dBs['rows']], color=MC['SAC'], lw=1.0, ls='--')
    a2.plot(tBe, [r['port_los_deg'] for r in dBe['rows']], color=MC['ECC'], lw=1.2)
    a2.axhline(35, color='#1A1A1A', lw=0.5, ls=(0, (1, 1.5))); a2.text(153, 37, r'$\bar\psi$', fontsize=7, ha='right', va='bottom')
    a2.set_ylim(0, 180); a2.set_yticks([0, 60, 120, 180]); a2.set_ylabel(r'$\psi$ (deg)')
    a3.plot(tBs, [r['lat_err_deg'] for r in dBs['rows']], color=MC['SAC'], lw=1.0, ls='--')
    a3.plot(tBe, [r['lat_err_deg'] for r in dBe['rows']], color=MC['ECC'], lw=1.2)
    for s in (-1, 1): a3.axhline(s * 35, color='#1A1A1A', lw=0.5, ls=(0, (1, 1.5)))
    a3.text(153, 37, r'$\pm\bar\psi$', fontsize=7, ha='right', va='bottom')
    a3.set_ylim(-45, 75); a3.set_yticks([-30, 0, 30, 60]); a3.set_ylabel(r'$\delta$ (deg)')
    for ax in (am, a1, a2, a3):
        ax.axvline(TB, color='#1A1A1A', lw=0.6); ax.axvline(teB, color=REF, lw=0.6, ls=(0, (3, 2))); ax.axvline(TdB, color='#1A1A1A', lw=0.6, ls=(0, (1, 1.5)))
        ax.set_xlim(0, 155)
    for ax in (a1, a2, a3): ax.set_xticks([0, 30, 60, 90, 120, 150])
    for ax in (a1, a2): ax.set_xticklabels([])
    a3.set_xlabel('Time (s)', labelpad=1)
    for x, lab in ((TB, 'ECC capture'), (teB, r'$\bar t_{\mathrm{e}}$'), (TdB, r'$T_{\mathrm{d}}$')):
        a1.text(x + (-1.5 if x == TB else 1.5), 14.6, lab, fontsize=6.5, ha='right' if x == TB else 'left', va='top', color='#444444')
    a1.text(150, 8.3, '7.2 m', fontsize=6.5, ha='right', va='top', color=MC['SAC'])
    fig.align_ylabels([a1, a2, a3])
    fig.text(0.215, 0.0, '(a)', ha='center', va='bottom', fontsize=8); fig.text(x1 + w1 / 2, 0.0, '(b)', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Task B of the test set: ECC and SAC-MPC models of the first training run, truth simulations.
# 2. (a) Chaser positions in the target body frame from the 2-s records; same view and scale as for Task A.
# 3. (b) Execution modes from the 2-s records; distance to the capture point at every 0.1-s control period; port--line-of-sight angle and latitude offset from the 2-s records.
# 4. Vertical lines: capture by ECC (solid), latest entry arrival (dashed), deadline (dotted); horizontal dotted lines: entry gate.
save(fig10(), 'fig_res_caseB', TEXTW)

# ---- cell 17 ------------------------------------------------------------
_f10 = fig10
def fig10():
    fig = _f10()
    axs = fig.axes[1:]
    am, a1, a2, a3 = axs
    for ax in (am, a1, a2, a3):
        p = ax.get_position(); ax.set_position([p.x0, 0.06 + (p.y0 - 0.06) * 1.0 + 0.035, p.width, p.height * 0.95])
    for t in a1.texts:
        if t.get_text() == '7.2 m': t.set_position((149, 6.3)); t.set_va('top')
    for ax in (a2, a3):
        for t in ax.texts: t.set_position((147, t.get_position()[1]))
    return fig
# Methods:
# 1. Task B of the test set: ECC and SAC-MPC models of the first training run, truth simulations.
# 2. (a) Chaser positions in the target body frame from the 2-s records; same view and scale as for Task A.
# 3. (b) Execution modes from the 2-s records; distance to the capture point at every 0.1-s control period; port--line-of-sight angle and latitude offset from the 2-s records.
# 4. Vertical lines: capture by ECC (solid), latest entry arrival (dashed), deadline (dotted); horizontal dotted lines: entry gate.
save(fig10(), 'fig_res_caseB', TEXTW)

# ---- cell 18 ------------------------------------------------------------
mt = pd.read_csv(E + 'MAIN_TABLE.csv')
ARM = {'ECC': 'ECC', 'SAC': 'SAC_MPC', 'TD3': 'TD3_MPC', 'MPC': 'pure'}
ORDER = ['ECC', 'SAC', 'TD3', 'MPC']
def fig11():
    fig = plt.figure(figsize=(TEXTW, 2.15))
    y0, h = 0.21, 0.66
    a = fig.add_axes([0.06, y0, 0.25, h]); b = fig.add_axes([0.38, y0, 0.29, h]); c = fig.add_axes([0.745, y0, 0.245, h])
    xs = np.arange(4)
    for i, k in enumerate(ORDER):
        r = mt[(mt.arm == ARM[k]) & (mt.seed == 'pooled')].iloc[0]; n = r.n
        parts = [('capture', r.capture), ('timeout', r.timeout), ('fuel', r.resource_exhausted), ('unsafe', r.unsafe)]
        bot = 0
        for o, v in parts:
            hgt = 100 * v / n
            if hgt > 0: a.bar(i, hgt, bottom=bot, width=0.62, color=OC[o], lw=0)
            bot += hgt
        a.text(i, 100 * r.capture / n / 2, f'{100 * r.capture / n:.1f}', ha='center', va='center', color='white', fontsize=7)
        if k != 'MPC':
            sr = [100 * mt[(mt.arm == ARM[k]) & (mt.seed == s)].iloc[0].capture_rate for s in ('50', '51', '52')]
            a.plot([i + 0.2] * 3, sr, ls='', marker='o', ms=2.6, mfc='white', mec='black', mew=0.5, zorder=4)
        if 0 < r.unsafe < 10: a.text(i, 101, f'{int(r.unsafe)} unsafe', ha='center', va='bottom', fontsize=6.5)
        print(k, n, dict(parts))
    a.set_xticks(xs); a.set_xticklabels(['ECC', 'SAC–\nMPC', 'TD3–\nMPC', 'MPC']); a.set_xlim(-0.5, 3.5)
    a.set_ylim(0, 100); a.set_yticks([0, 25, 50, 75, 100]); a.set_ylabel('Share of tasks (%)')
    hl = [Patch(color=OC[o]) for o in ('capture', 'timeout', 'fuel', 'unsafe')] + [Line2D([], [], ls='', marker='o', ms=3, mfc='white', mec='black', mew=0.5)]
    a.legend(hl, ['capture', 'timeout', 'propellant exhausted', 'unsafe', 'training run'], loc='lower center', bbox_to_anchor=(0.5, 1.04), ncol=3,
             frameon=False, fontsize=6.5, handlelength=1.0, columnspacing=0.6, handletextpad=0.3)
    # (b) cumulative capture fraction over all tasks
    tgrid = np.linspace(0, 200, 801)
    for k in ORDER:
        sub_ = el[el.arm == ARM[k]]; N = len(sub_)
        tc_ = np.sort(sub_[sub_.event == 'success'].time_s.values)
        F_ = 100 * np.searchsorted(tc_, tgrid, side='right') / N
        b.plot(tgrid, F_, color=MC[k], ls=MLS[k], lw=1.3 if k == 'ECC' else 1.0, label=f'{MNAME[k]} ($n$={N})')
        print(k, 'N', N, 'captured', len(tc_), 'final', F_[-1].round(1), 'at 120 s', F_[np.searchsorted(tgrid, 120)].round(1))
    b.set_xlim(40, 200); b.set_xticks([40, 80, 120, 160, 200]); b.set_ylim(0, 100); b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel('Time (s)', labelpad=1); b.set_ylabel('Captured tasks (%)')
    b.legend(loc='upper left', frameon=False, fontsize=6.5, handlelength=1.8, labelspacing=0.25)
    # (c) velocity increment of captured tasks
    data, cols = [], []
    for k in ORDER:
        sub_ = el[(el.arm == ARM[k]) & (el.event == 'success')]; data.append(sub_.delta_v.values)
    bp = c.boxplot(data, positions=xs, widths=0.55, patch_artist=True, showfliers=True,
                   medianprops=dict(color='black', lw=1.0), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6),
                   flierprops=dict(marker='o', ms=1.6, mfc='#888888', mec='none'))
    for i, (box, k) in enumerate(zip(bp['boxes'], ORDER)):
        box.set_facecolor('white'); box.set_edgecolor(MC[k]); box.set_linewidth(1.0)
        for wkr in bp['whiskers'][2 * i: 2 * i + 2]: wkr.set_color(MC[k])
        for cp in bp['caps'][2 * i: 2 * i + 2]: cp.set_color(MC[k])
        c.text(i, 0.08, f'$n$={len(data[i])}', ha='center', va='bottom', fontsize=6.5)
        print(k, 'dv median', np.median(data[i]).round(3), 'n', len(data[i]))
    c.axhline(3.0, color='#1A1A1A', lw=0.6, ls=(0, (3, 2))); c.text(3.45, 3.02, r'budget $\bar B$', ha='right', va='bottom', fontsize=6.5)
    c.set_xticks(xs); c.set_xticklabels(['ECC', 'SAC–\nMPC', 'TD3–\nMPC', 'MPC']); c.set_xlim(-0.5, 3.5)
    c.set_ylim(0, 3.4); c.set_yticks([0, 1, 2, 3]); c.set_ylabel(r'$\Delta v$ of captured tasks (m/s)')
    for ax, l in ((a, 'a'), (b, 'b'), (c, 'c')):
        p = ax.get_position(); fig.text(p.x0 + p.width / 2, 0.0, f'({l})', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Test set: three training runs per learning method on the same 192 initial conditions (576 tasks), MPC once on the 192 (192 tasks).
# 2. (a) Outcome shares per method; the number is the capture rate; open dots are the capture rates of the individual training runs.
# 3. (b) Share of all tasks captured by each time (denominator: all tasks of the method, so that failures stay in it); deadlines differ between tasks, so the curve is descriptive, not a survival estimate.
# 4. (c) Velocity increment of the captured tasks: box = quartiles and median, whiskers to 1.5 interquartile ranges, points beyond; dashed line: budget.
save(fig11(), 'fig_res_outcome', TEXTW)

# ---- cell 19 ------------------------------------------------------------
mt['capture_rate'] = mt.capture / mt.n
# Methods:
# 1. Test set: three training runs per learning method on the same 192 initial conditions (576 tasks), MPC once on the 192 (192 tasks).
# 2. (a) Outcome shares per method; the number is the capture rate; open dots are the capture rates of the individual training runs (captures / 192).
# 3. (b) Share of all tasks captured by each time (denominator: all tasks of the method, so that failures stay in it); deadlines differ between tasks, so the curve is descriptive, not a survival estimate.
# 4. (c) Velocity increment of the captured tasks: box = quartiles and median, whiskers to 1.5 interquartile ranges, points beyond; dashed line: budget.
fig = fig11()
for k in ('ECC','SAC_MPC','TD3_MPC'): print(k, (100*mt[(mt.arm==k)&(mt.seed.isin(['50','51','52']))].capture_rate).round(1).tolist())
save(fig, 'fig_res_outcome', TEXTW)

# ---- cell 20 ------------------------------------------------------------
el['seed'] = el.seed.astype(str)
print(sorted(el.arm.unique()))
print('max capture time', el[el.event=='success'].time_s.max())
st = pd.read_csv(E + 'STRATIFIED.csv'); sc = pd.read_csv(E + 'SPIN_CURVE.csv')
print(st.head(12).to_string()); print(sc.to_string())

# ---- cell 21 ------------------------------------------------------------
def per_run(sub_, key, edges):
    out = {}
    b = pd.cut(sub_[key], edges, right=False)
    g = sub_.assign(b=b, cap=(sub_.event == 'success'))
    pooled = g.groupby('b', observed=True).cap.agg(['size', 'mean'])
    byrun = g.groupby(['b', 'seed'], observed=True).cap.mean().unstack()
    return pooled, byrun
DED = [140, 155, 170, 185, 200.001]
SPE = [1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3001]
fig12d = {}
for m, arms in (('ECC', ['ECC']), ('SAC', ['SAC_MPC'])):
    p, r = per_run(el[el.arm.isin(arms)], 'deadline_s', DED); fig12d[(m, 'dl')] = (p, r)
    print(m, 'deadline', p['size'].tolist(), (100 * p['mean']).round(1).tolist(), ' run min/max', (100 * r.min(1)).round(1).tolist(), (100 * r.max(1)).round(1).tolist())
for m, base in (('ECC', 'ECC'), ('SAC', 'SAC_MPC')):
    arms = [base, base + '+gen_spin_low', base + '+gen_spin_high']
    p, r = per_run(el[el.arm.isin(arms)], 'spin_deg_s', SPE); fig12d[(m, 'sp')] = (p, r)
    print(m, 'spin', p['size'].tolist(), (100 * p['mean']).round(1).tolist(), ' run min/max', (100 * r.min(1)).round(1).tolist(), (100 * r.max(1)).round(1).tolist())
for m, base in (('ECC', 'ECC'), ('SAC', 'SAC_MPC'), ('TD3', 'TD3_MPC')):
    for cond, arm in (('nom', base), ('nut', base + '+gen_nutation')):
        s_ = el[el.arm == arm]
        if len(s_) == 0: continue
        rr = s_.groupby('seed').apply(lambda d: (d.event == 'success').mean())
        fig12d[(m, cond)] = (len(s_), 100 * (s_.event == 'success').mean(), 100 * rr.values)
        print(m, cond, len(s_), round(100 * (s_.event == 'success').mean(), 1), (100 * rr).round(1).tolist(), 'unsafe', (s_.event == 'unsafe').sum())
print('spin ranges', {a: (el[el.arm == a].spin_deg_s.min().round(3), el[el.arm == a].spin_deg_s.max().round(3)) for a in ('ECC', 'ECC+gen_spin_low', 'ECC+gen_spin_high', 'ECC+gen_nutation')})

# ---- cell 22 ------------------------------------------------------------
OODC = '#EDEDED'
def fig12():
    fig = plt.figure(figsize=(TEXTW, 2.05))
    y0, h = 0.22, 0.60
    a = fig.add_axes([0.065, y0, 0.255, h]); b = fig.add_axes([0.39, y0, 0.33, h]); c = fig.add_axes([0.80, y0, 0.19, h])
    def lines(ax, key, xc, dx):
        for m, off in (('ECC', -dx), ('SAC', dx)):
            p, r = fig12d[(m, key)]
            yv = 100 * p['mean'].values; lo = 100 * r.min(axis=1).values; hi = 100 * r.max(axis=1).values
            xs_ = np.asarray(xc) + off
            ax.vlines(xs_, lo, hi, color=MC[m], lw=0.8)
            ax.plot(xs_, yv, color=MC[m], ls=MLS[m], marker=MMK[m], ms=3.8, mfc=MC[m] if m == 'ECC' else 'white', mec=MC[m], mew=0.9, lw=1.0, zorder=4)
    xc_d = [147.5, 162.5, 177.5, 192.5]
    lines(a, 'dl', xc_d, 0.9)
    a.set_xlim(140, 200); a.set_xticks([140, 155, 170, 185, 200]); a.set_xlabel(r'Deadline $T_{\mathrm{d}}$ (s)', labelpad=1)
    xc_s = [1.65, 1.95, 2.25, 2.55, 2.85, 3.15]
    b.axvspan(1.5, 2.1, color=OODC, lw=0, zorder=0); b.axvspan(2.7, 3.3, color=OODC, lw=0, zorder=0)
    lines(b, 'sp', xc_s, 0.018)
    b.set_xlim(1.5, 3.3); b.set_xticks([1.5, 1.8, 2.1, 2.4, 2.7, 3.0, 3.3]); b.set_xlabel(r'Spin rate $\Omega$ (deg/s)', labelpad=1)
    for ax in (a, b):
        ax.set_ylim(40, 100); ax.set_yticks([40, 60, 80, 100])
    a.set_ylabel('Capture rate (%)', labelpad=2)
    c.axvspan(0.5, 1.5, color=OODC, lw=0, zorder=0)
    for j, cond in enumerate(('nom', 'nut')):
        for m, off in (('ECC', -0.19), ('SAC', 0.19)):
            n_, v_, rr = fig12d[(m, cond)]
            if m == 'ECC': c.bar(j + off, v_, width=0.36, color=MC[m], lw=0, zorder=2)
            else: c.bar(j + off, v_, width=0.36, facecolor='white', edgecolor=MC[m], hatch='//////', lw=0.8, zorder=2)
            c.plot([j + off] * 3, rr, ls='', marker='o', ms=2.4, mfc='white', mec='black', mew=0.5, zorder=4)
            c.text(j + off, 101.5, f'{v_:.1f}', ha='center', va='bottom', fontsize=6.5)
    c.set_xlim(-0.5, 1.5); c.set_xticks([0, 1]); c.set_xticklabels([r'10–20$^{\circ}$', r'20–40$^{\circ}$'])
    c.set_xlabel('Spin-axis offset', labelpad=1)
    c.set_ylim(0, 100); c.set_yticks([0, 25, 50, 75, 100]); c.spines['top'].set_visible(False)
    c.set_clip_on(False)
    hl = [Line2D([], [], color=MC['ECC'], marker='o', ms=3.8, lw=1.0), Line2D([], [], color=MC['SAC'], ls='--', marker='s', mfc='white', ms=3.8, lw=1.0),
          Line2D([], [], color='#555555', lw=0.8, marker='|', ms=5), Line2D([], [], ls='', marker='o', ms=3, mfc='white', mec='black', mew=0.5), Patch(color=OODC)]
    fig.legend(hl, ['ECC', 'SAC–MPC', 'range over training runs', 'training run', 'out of distribution'], loc='lower center', bbox_to_anchor=(0.53, 0.89),
               ncol=5, frameon=False, fontsize=7, handlelength=1.8, columnspacing=1.2, handletextpad=0.4)
    for ax, l in ((a, 'a'), (b, 'b'), (c, 'c')):
        p = ax.get_position(); fig.text(p.x0 + p.width / 2, 0.0, f'({l})', ha='center', va='bottom', fontsize=8)
    return fig
# Methods:
# 1. Final models of the three training runs per method, evaluated on the 192 test initial conditions under the training distribution and under three shifted conditions (slower spin 1.5-2.1 deg/s, faster spin 2.7-3.3 deg/s, spin-axis offset 20-40 deg), one parameter changed at a time.
# 2. (a) Capture rate by deadline bin of the test set (tasks per bin as printed above), pooled over the three runs; vertical bars span the three per-run rates.
# 3. (b) Capture rate by spin-rate bin of 0.3 deg/s, pooling the test set with the slower- and faster-spin conditions (288 tasks per bin); lines connect discrete bins.
# 4. (c) Capture rate under the training spin-axis offset and the stronger nutation (576 tasks each); open dots: per-run rates.
# 5. Gray background: outside the training distribution.
save(fig12(), 'fig_res_cond', TEXTW)

# ---- cell 23 ------------------------------------------------------------
_f12 = fig12
def fig12():
    fig = _f12()
    for ax in fig.axes[:2]: ax.set_ylim(35, 100)
    return fig
# Methods:
# 1. Final models of the three training runs per method, evaluated on the 192 test initial conditions under the training distribution and under three shifted conditions (slower spin 1.5-2.1 deg/s, faster spin 2.7-3.3 deg/s, spin-axis offset 20-40 deg), one parameter changed at a time.
# 2. (a) Capture rate by deadline bin of the test set, pooled over the three runs; vertical bars span the three per-run rates.
# 3. (b) Capture rate by spin-rate bin of 0.3 deg/s, pooling the test set with the slower- and faster-spin conditions (288 tasks per bin); lines connect discrete bins.
# 4. (c) Capture rate under the training spin-axis offset and the stronger nutation (576 tasks each); open dots: per-run rates.
# 5. Gray background: outside the training distribution.
save(fig12(), 'fig_res_cond', TEXTW)

# ---- cell 24 ------------------------------------------------------------
print('fig7' in globals(), 'fig10' in globals())
def fix3d(fig):
    for ax in fig.axes:
        if ax.name == '3d':
            ax.xaxis.labelpad = 6; ax.yaxis.labelpad = 4
    return fig
_f7 = fig7
fig7 = lambda: fix3d(_f7())
_f10b = fig10
fig10 = lambda: fix3d(_f10b())
# Methods: fig_res_caseA.pdf
# 1. Task A of the test set: ECC model of the first training run, truth simulation.
# 2. (a) Chaser position in the target body frame from the 2-s records, coloured by execution mode; open circles: high-level decisions; markers: start of entry transfer and descent, capture.
# 3. (b) Terminal errors to the capture state (position, velocity, attitude, angular rate) at every 0.1-s control period on logarithmic axes; dashed lines: capture tolerances; dotted lines: mode switches; solid line: capture.
save(fig7(), 'fig_res_caseA', TEXTW)
# Methods: fig_res_caseB.pdf
# 1. Task B of the test set: ECC and SAC-MPC models of the first training run, truth simulations.
# 2. (a) Chaser positions in the target body frame from the 2-s records; same view and scale as for Task A.
# 3. (b) Execution modes from the 2-s records; distance to the capture point at every 0.1-s control period; port--line-of-sight angle and latitude offset from the 2-s records.
# 4. Vertical lines: capture by ECC (solid), latest entry arrival (dashed), deadline (dotted); horizontal dotted lines: entry gate.
save(fig10(), 'fig_res_caseB', TEXTW)

# ---- cell 25 ------------------------------------------------------------
_f10c = fig10
def fig10():
    fig = _f10c()
    am, a1 = fig.axes[1], fig.axes[2]
    for t in list(a1.texts):
        if t.get_text() in (r'$\bar t_{\mathrm{e}}$', r'$T_{\mathrm{d}}$'): t.remove()
    am.text(teB + 1.5, 1.5, r'$\bar t_{\mathrm{e}}$', fontsize=7, ha='left', va='center', color='#444444')
    am.text(TdB - 1.5, 1.5, r'$T_{\mathrm{d}}$', fontsize=7, ha='right', va='center', color='#444444')
    return fig
# Methods:
# 1. Task B of the test set: ECC and SAC-MPC models of the first training run, truth simulations.
# 2. (a) Chaser positions in the target body frame from the 2-s records; same view and scale as for Task A.
# 3. (b) Execution modes from the 2-s records; distance to the capture point at every 0.1-s control period; port--line-of-sight angle and latitude offset from the 2-s records.
# 4. Vertical lines: capture by ECC (solid), latest entry arrival (dashed), deadline (dotted); horizontal dotted lines: entry gate.
save(fig10(), 'fig_res_caseB', TEXTW)

# ---- cell 26 ------------------------------------------------------------
_f8b = fig8
def fig8():
    fig = _f8b()
    a1, a2, a3 = fig.axes[0], fig.axes[1], fig.axes[2]
    # distance panel: compact key in the empty upper-right region instead of labels on the curves
    hs, ls_ = [], []
    for t in list(a1.texts):
        s = t.get_text()
        if s.startswith('range') or s.startswith('clearance') or s.startswith('corridor'): t.remove()
    L = [l for l in a1.lines if len(l.get_xdata()) > 10]
    a1.legend(L[:3], [r'range $\rho$', r'clearance $d_{\mathrm{cl}}$', 'corridor margin'], loc='upper right', frameon=False, fontsize=6.5,
              handlelength=1.8, labelspacing=0.15, borderaxespad=0.1)
    for t in list(a2.texts):
        s = t.get_text()
        if 'fov' in s: t.set_text(r'$\vartheta_{\mathrm{fov}}$'); t.set_position((179, 53)); t.set_ha('right'); t.set_va('bottom')
        elif 'gate' in s: t.set_text(r'$\bar\psi$'); t.set_position((179, 32)); t.set_ha('right'); t.set_va('top')
        elif 'vartheta' in s: t.set_position((30, 6)); t.set_ha('center'); t.set_va('bottom')
    for t in a3.texts:
        if t.get_text() == 'relative speed': t.set_position((178, 0.37)); t.set_ha('right'); t.set_va('bottom')
    print([t.get_text() for t in a1.texts + a2.texts + a3.texts], [l.get_label() for l in L[:3]], [len(l.get_xdata()) for l in L])
    return fig
# Methods:
# 1. Task A of the test set: ECC model of the first training run, truth simulation.
# 2. (a) Range, clearance to the target envelope and corridor margin; port--line-of-sight angle psi and boresight--port angle with their bounds; radial approach-speed margin outside the mating cone and axial and relative-speed margins inside it, all from the 0.1-s control periods.
# 3. (b) Commanded force and torque per chaser axis at every control period with their bounds; the inset magnifies the torque during the entry transfer.
# 4. Mode bars and dotted lines: mode switches; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 27 ------------------------------------------------------------
_f8c = fig8
def fig8():
    fig = _f8c()
    for t in fig.axes[2].texts:
        if t.get_text() == 'relative speed': t.set_position((178, 0.29)); t.set_va('top')
    return fig
# Methods:
# 1. Task A of the test set: ECC model of the first training run, truth simulation.
# 2. (a) Range, clearance to the target envelope and corridor margin; port--line-of-sight angle psi and boresight--port angle with their bounds; radial approach-speed margin outside the mating cone and axial and relative-speed margins inside it, all from the 0.1-s control periods (range from the 2-s records).
# 3. (b) Commanded force and torque per chaser axis at every control period with their bounds; the inset magnifies the torque during the entry transfer.
# 4. Mode bars and dotted lines: mode switches; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 28 ------------------------------------------------------------
_f8d = fig8
def fig8():
    fig = _f8d()
    for t in fig.axes[2].texts:
        if t.get_text() == 'relative speed': t.set_position((178, 0.205)); t.set_va('top')
    return fig
# Methods:
# 1. Task A of the test set: ECC model of the first training run, truth simulation.
# 2. (a) Range, clearance to the target envelope and corridor margin; port--line-of-sight angle psi and boresight--port angle with their bounds; radial approach-speed margin outside the mating cone and axial and relative-speed margins inside it, all from the 0.1-s control periods (range from the 2-s records).
# 3. (b) Commanded force and torque per chaser axis at every control period with their bounds; the inset magnifies the torque during the entry transfer.
# 4. Mode bars and dotted lines: mode switches; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- cell 29 ------------------------------------------------------------
_f8e = fig8
def fig8():
    fig = _f8e()
    for t in fig.axes[2].texts:
        if t.get_text() == 'axial': print('axial at', t.get_position(), t.get_va()); t.set_position((178, 0.075)); t.set_va('center'); t.set_ha('right')
        if t.get_text() == 'relative speed': t.set_position((178, 0.215)); t.set_va('top')
    return fig
# Methods:
# 1. Task A of the test set: ECC model of the first training run, truth simulation.
# 2. (a) Range, clearance to the target envelope and corridor margin; port--line-of-sight angle psi and boresight--port angle with their bounds; radial approach-speed margin outside the mating cone and axial and relative-speed margins inside it, all from the 0.1-s control periods (range from the 2-s records).
# 3. (b) Commanded force and torque per chaser axis at every control period with their bounds; the inset magnifies the torque during the entry transfer.
# 4. Mode bars and dotted lines: mode switches; solid line: capture.
save(fig8(), 'fig_res_caseA_con', TEXTW)

# ---- final cell: shorter Figs. 7 and 10 (page budget) ------------------------------------------------
def shorter(fn, k):
    def g():
        fig = fn(); w, h = fig.get_size_inches(); fig.set_size_inches(w, h * k); return fig
    return g
fig7s, fig10s = shorter(fig7, 0.9), shorter(fig10, 0.94)
save(fig7s(), 'fig_res_caseA', TEXTW)
save(fig10s(), 'fig_res_caseB', TEXTW)

# ---- final cell 2: compact Figs. 8, 9, 11 and 12 (page budget) -------------------------------------
def fig8c():
    fig = shorter(fig8, 0.93)()
    a1, a2 = fig.axes[0], fig.axes[1]
    for t in list(a2.texts):
        if t.get_text() in (r'$\bar\psi$', r'$\vartheta_{\mathrm{fov}}$'): t.remove()
    leg = a1.get_legend(); leg.set_bbox_to_anchor((1.0, 1.06)); leg._loc = 1
    return fig
def fig9c():
    fig = shorter(fig9, 0.9)()
    a1, a2, a3 = fig.axes[0], fig.axes[1], fig.axes[2]
    x0, w = a1.get_position().x0, a1.get_position().width
    y0, gap = 0.20, 0.035
    h3, h2, h1 = 0.22, 0.20, 0.25
    a3.set_position([x0, y0, w, h3]); a2.set_position([x0, y0 + h3 + gap, w, h2]); a1.set_position([x0, y0 + h3 + h2 + 2 * gap, w, h1])
    for ax in fig.axes[3:5]:
        p = ax.get_position(); ax.set_position([p.x0, y0, p.width, p.height])
    return fig
save(fig8c(), 'fig_res_caseA_con', TEXTW)
save(fig9c(), 'fig_res_mech', TEXTW)
save(shorter(fig11, 0.9)(), 'fig_res_outcome', TEXTW)
save(shorter(fig12, 0.9)(), 'fig_res_cond', TEXTW)

for p in pathlib.Path(OUT).glob('*.pdf'):
    shutil.copy(str(p), str(DEST / p.name)); print('written', DEST / p.name)
