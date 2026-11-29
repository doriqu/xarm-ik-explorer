"""
DOFBOT IK Explorer -- interactive comparison of the analytical and numerical
inverse-kinematics solvers.

    python3 visualizer_compare.py                      # interactive window
    python3 visualizer_compare.py --screenshot out.png --target 100 -100 300
    python3 visualizer_compare.py --screenshot out.png --fk 60 70 110 40 90

Interactive shortcuts:  Enter = solve (IK mode)  ·  S = save screenshot  ·  R = reset
"""
import os
import sys
import time

import numpy as np

# ── Command line (parsed before pyplot so that headless mode can pick Agg) ──
def _arg_values(flag, n):
    if flag not in sys.argv:
        return None
    i = sys.argv.index(flag)
    return sys.argv[i + 1:i + 1 + n]

SCREENSHOT = (_arg_values('--screenshot', 1) or [None])[0]
CLI_TARGET = _arg_values('--target', 3)
CLI_PHI = _arg_values('--phi', 1)
CLI_FK = _arg_values('--fk', 5)

import matplotlib
if SCREENSHOT:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import arm_ik_algebrique as ALG
import ik_numerical as NUM

HERE = os.path.dirname(os.path.abspath(__file__))
SCREENSHOT_PATH = os.path.join(HERE, 'docs', 'assets', 'visualizer_screenshot.png')

# ═══════════════════════════════════════════════════════════════════════════
# THEME
# ═══════════════════════════════════════════════════════════════════════════
BG        = '#0B0F14'   # window
HEADER    = '#0F141B'   # header / footer bands
CARD      = '#121821'   # card surface
CARD_EDGE = '#222B37'   # card border
FIELD     = '#0D1218'   # input fields, slider tracks
GRID      = '#1F2833'   # 3D grid and separators
TEXT      = '#E6EDF3'   # primary text
TEXT2     = '#9AA7B4'   # secondary text
TEXT3     = '#5F6E7D'   # tertiary text / captions

C_ALG  = '#2DD4BF'      # analytical solver  (teal)
C_NUM  = '#60A5FA'      # numerical solver   (blue)
C_TGT  = '#F5B942'      # target             (amber)
C_OK   = '#3FB950'
C_FAIL = '#F85149'
C_BASE = '#3A4654'

SANS = ['Lato', 'DejaVu Sans']
MONO = 'DejaVu Sans Mono'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': SANS,
    'text.color': TEXT,
    # free the keys used by the app from matplotlib's default shortcuts
    'keymap.save': [], 'keymap.home': ['home'], 'keymap.back': ['left'],
    'keymap.forward': ['right'], 'keymap.pan': [], 'keymap.zoom': [],
    'keymap.grid': [], 'keymap.grid_minor': [], 'keymap.xscale': [],
    'keymap.yscale': [], 'keymap.quit': ['ctrl+w', 'cmd+w'],
})

# ═══════════════════════════════════════════════════════════════════════════
# ROBOT
# ═══════════════════════════════════════════════════════════════════════════
HOME   = [90, 90, 90, 0, 90]
JOINTS = ['J1  Base', 'J2  Shoulder', 'J3  Elbow', 'J4  Wrist', 'J5  Gripper']
LIMITS = [(0, 180), (0, 180), (0, 180), (0, 180), (0, 270)]
L1, L2, L3, L4, L5, L6 = 66.05, 41.45, 82.85, 82.85, 73.85, 90.0
L56 = L5 + L6
LC = L3 + L4
REACH = L3 + L4 + L56           # max horizontal reach from the J1 axis
N_ANIM = 24

# ═══════════════════════════════════════════════════════════════════════════
# STATE
# ═══════════════════════════════════════════════════════════════════════════
state = dict(
    mode='FK',
    alg=np.array(HOME, float), num=np.array(HOME, float),
    target=None, phi_req=0.0,
    res=dict(st_a='idle', st_n='idle', err_a=None, err_n=None,
             t_a=None, t_n=None, method_a=None, phi_used=None),
)
artists_a, artists_n = [], []

# ═══════════════════════════════════════════════════════════════════════════
# KINEMATICS HELPERS
# ═══════════════════════════════════════════════════════════════════════════
def chain_points(servos):
    """Positions of base, J1..J5 and tool tip, from the DH model."""
    _, _, fr = NUM.fk(servos)
    return np.array([[0, 0, 0]] + [fr[k][:3, 3] for k in
                                   ('T01', 'T02', 'T03', 'T04', 'T05', 'T06')])

def wrist_pitch(servos):
    """Tool pitch above the horizontal, measured outwards (towards the tool tip side).

    For a mirrored configuration this is the requested pitch, not the in-plane
    angle 180 - phi used internally by the mirror construction."""
    tip, T06, _ = NUM.fk(servos)
    axis = T06[:3, 2]
    r = np.hypot(tip[0], tip[1])
    if r > 1e-6:
        out = tip[:2] / r
    else:
        a = np.radians(servos[0])
        out = np.array([np.cos(a), np.sin(a)])
    return float(np.degrees(np.arctan2(axis[2], axis[:2] @ out)))

def manipulability(servos):
    return NUM.manipulabilite(servos) / LC**3

# ═══════════════════════════════════════════════════════════════════════════
# FIGURE AND LAYOUT HELPERS
# ═══════════════════════════════════════════════════════════════════════════
FIG_W, FIG_H = 13.6, 7.2
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor=BG)
try:
    fig.canvas.manager.set_window_title('DOFBOT IK Explorer')
except AttributeError:
    pass
ASPECT = FIG_W / FIG_H

def band(x, y, w, h, color):
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle='square,pad=0',
                                  transform=fig.transFigure, fc=color, ec='none',
                                  zorder=-2))

def card(x, y, w, h, title, right=None):
    fig.add_artist(FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0,rounding_size=0.006',
        mutation_aspect=ASPECT, transform=fig.transFigure,
        fc=CARD, ec=CARD_EDGE, lw=0.9, zorder=-1))
    fig.text(x + 0.012, y + h - 0.028, title.upper(), color=TEXT2,
             fontsize=7.6, fontweight='bold', va='center')
    if right:
        fig.text(x + w - 0.012, y + h - 0.028, right, color=TEXT3,
                 fontsize=7.2, va='center', ha='right')

def hline(x0, x1, y, color=GRID, lw=0.7):
    fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure,
                          color=color, lw=lw))

def style_box(ax, edge=CARD_EDGE):
    for s in ax.spines.values():
        s.set_color(edge)
        s.set_linewidth(0.9)

# ── Grid ────────────────────────────────────────────────────────────────────
M = 0.012
LEFT_X0, LEFT_X1 = M, 0.672
SIDE_X0, SIDE_X1 = 0.684, 1 - M
TOP, BOTTOM = 0.918, 0.058
GAP = 0.012

# ── Header ──────────────────────────────────────────────────────────────────
band(0, 0.932, 1, 0.068, HEADER)
hline(0, 1, 0.932, CARD_EDGE, 0.8)
fig.text(M + 0.002, 0.973, 'DOFBOT IK Explorer', fontsize=15, fontweight='bold',
         color=TEXT, va='center')
fig.text(M + 0.002, 0.946, 'Analytical vs numerical inverse kinematics  ·  5-DOF serial arm',
         fontsize=8.6, color=TEXT2, va='center')
mode_badge = fig.text(1 - M - 0.002, 0.959, '', fontsize=8.4, fontweight='bold',
                      ha='right', va='center', color=BG,
                      bbox=dict(boxstyle='round,pad=0.45', fc=C_ALG, ec='none'))

# ── Footer ──────────────────────────────────────────────────────────────────
band(0, 0, 1, 0.044, HEADER)
hline(0, 1, 0.044, CARD_EDGE, 0.8)
fx = M + 0.002
for label, color, marker in [('Analytical solver', C_ALG, 'o'),
                             ('Numerical solver', C_NUM, 'o'),
                             ('Target', C_TGT, '*')]:
    fig.add_artist(Line2D([fx + 0.004], [0.022], marker=marker, ms=8 if marker == '*' else 6,
                          color=color, transform=fig.transFigure, lw=0))
    fig.text(fx + 0.012, 0.022, label, fontsize=7.8, color=TEXT2, va='center')
    fx += 0.012 + len(label) * 0.0052 + 0.022
fig.text(1 - M - 0.002, 0.022,
         'Enter  solve      S  save screenshot      R  reset      drag a 3D view to rotate',
         fontsize=7.6, color=TEXT3, ha='right', va='center')

# ═══════════════════════════════════════════════════════════════════════════
# 3D VIEWS
# ═══════════════════════════════════════════════════════════════════════════
VIEW_Y0 = 0.300
VIEW_W = (LEFT_X1 - LEFT_X0 - GAP) / 2
VIEW_H = TOP - VIEW_Y0

def init_view(x, title, subtitle, color):
    card(x, VIEW_Y0, VIEW_W, VIEW_H, '')
    fig.add_artist(Line2D([x + 0.014], [TOP - 0.028], marker='o', ms=7, color=color,
                          transform=fig.transFigure, lw=0))
    fig.text(x + 0.024, TOP - 0.028, title, fontsize=10, fontweight='bold',
             color=TEXT, va='center')
    fig.text(x + VIEW_W - 0.012, TOP - 0.028, subtitle, fontsize=7.6,
             color=TEXT3, va='center', ha='right')

    ax = fig.add_axes([x + 0.004, VIEW_Y0 + 0.040, VIEW_W - 0.008, VIEW_H - 0.082],
                      projection='3d')
    ax.set_facecolor(CARD)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.06, 0.08, 0.105, 1.0))
        axis.pane.set_edgecolor(GRID)
        axis._axinfo['grid'].update(color=GRID, linewidth=0.6)
        axis._axinfo['tick'].update(inward_factor=0, outward_factor=0.2)
        axis.line.set_color(GRID)
    ax.tick_params(colors=TEXT3, labelsize=6.2, pad=0)
    ax.set_xlabel('X (mm)', fontsize=7, color=TEXT3, labelpad=-6)
    ax.set_ylabel('Y (mm)', fontsize=7, color=TEXT3, labelpad=-6)
    ax.text(340, 340, 500, 'Z (mm)', fontsize=7, color=TEXT3, ha='center', va='bottom')
    ax.set_xlim(-340, 340); ax.set_ylim(-340, 340); ax.set_zlim(0, 450)
    ax.set_xticks([-300, 0, 300]); ax.set_yticks([-300, 0, 300]); ax.set_zticks([0, 200, 400])
    try:
        ax.set_box_aspect((1, 1, 0.66), zoom=1.16)
    except TypeError:
        ax.set_box_aspect((1, 1, 0.66))
    ax.view_init(elev=22, azim=-55)

    # static scene: workspace circle, axes on the floor, base plate
    th = np.linspace(0, 2 * np.pi, 120)
    ax.plot(REACH * np.cos(th), REACH * np.sin(th), 0, color=color, lw=0.7,
            alpha=0.35, ls=(0, (4, 3)))
    ax.plot([-350, 350], [0, 0], 0, color=GRID, lw=0.8)
    ax.plot([0, 0], [-350, 350], 0, color=GRID, lw=0.8)
    plate = [[60 * np.cos(a), 60 * np.sin(a), 0] for a in th]
    poly = Poly3DCollection([plate], fc=C_BASE, ec='none', alpha=0.55)
    ax.add_collection3d(poly)

    readout = fig.text(x + 0.014, VIEW_Y0 + 0.022, '', fontsize=7.8, family=MONO,
                       color=TEXT2, va='center')
    pitch = fig.text(x + VIEW_W - 0.012, VIEW_Y0 + 0.022, '', fontsize=7.8,
                     family=MONO, color=TEXT2, va='center', ha='right')
    return ax, readout, pitch

ax_a, read_a, pitch_a = init_view(LEFT_X0, 'Analytical solver',
                                  'closed form  ·  law of cosines + mirror', C_ALG)
ax_n, read_n, pitch_n = init_view(LEFT_X0 + VIEW_W + GAP, 'Numerical solver',
                                  'damped least squares  ·  Jacobian', C_NUM)

def cylinder(p0, p1, r, n=14):
    v = p1 - p0
    L = np.linalg.norm(v)
    if L < 1e-6:
        return []
    v = v / L
    ref = np.array([1, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1, 0])
    u = np.cross(v, ref); u /= np.linalg.norm(u)
    w = np.cross(v, u)
    ring = [r * (np.cos(a) * u + np.sin(a) * w)
            for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    return [[p0 + ring[i], p0 + ring[(i + 1) % n], p1 + ring[(i + 1) % n], p1 + ring[i]]
            for i in range(n)]

def draw_arm(ax, servos, color, store):
    pts = chain_points(servos)
    # shadow on the floor
    store += ax.plot(pts[:, 0], pts[:, 1], np.zeros(len(pts)), color='black',
                     lw=3.2, alpha=0.45, solid_capstyle='round')
    # base column (ground -> J2) in neutral grey, arm links in the solver colour
    for i in range(len(pts) - 1):
        faces = cylinder(pts[i], pts[i + 1], 9 if i < 2 else 6)
        if faces:
            col = Poly3DCollection(faces, lw=0, alpha=0.95,
                                   fc=C_BASE if i < 2 else color)
            ax.add_collection3d(col)
            store.append(col)
    store.append(ax.scatter(*pts[2:-1].T, s=38, c=BG, edgecolors=color,
                            linewidths=1.4, depthshade=False))
    store.append(ax.scatter(*pts[-1], s=70, c=color, edgecolors='white',
                            linewidths=0.8, depthshade=False))
    return pts[-1]

def draw_target(ax, store):
    x, y, z = state['target']
    store += ax.plot([x, x], [y, y], [0, z], color=C_TGT, lw=0.9, ls=(0, (3, 3)), alpha=0.8)
    store.append(ax.scatter(x, y, 0, s=14, c=C_TGT, alpha=0.6, depthshade=False))
    store.append(ax.scatter(x, y, z, s=190, c=C_TGT, marker='*', edgecolors=BG,
                            linewidths=0.6, depthshade=False))

# ═══════════════════════════════════════════════════════════════════════════
# CONTROL CARD
# ═══════════════════════════════════════════════════════════════════════════
CTRL_Y0 = 0.528
CTRL_H = TOP - CTRL_Y0
SW = SIDE_X1 - SIDE_X0
card(SIDE_X0, CTRL_Y0, SW, CTRL_H, 'Control')

IN_X0, IN_X1 = SIDE_X0 + 0.012, SIDE_X1 - 0.012
IN_W = IN_X1 - IN_X0

# segmented mode switch
SEG_Y = TOP - 0.092
ax_seg_fk = fig.add_axes([IN_X0, SEG_Y, IN_W / 2, 0.042])
ax_seg_ik = fig.add_axes([IN_X0 + IN_W / 2, SEG_Y, IN_W / 2, 0.042])
btn_fk = widgets.Button(ax_seg_fk, 'Forward kinematics', color=FIELD, hovercolor=GRID)
btn_ik = widgets.Button(ax_seg_ik, 'Inverse kinematics', color=FIELD, hovercolor=GRID)
for b in (btn_fk, btn_ik):
    b.label.set_fontsize(8.6)
    style_box(b.ax)

# ── FK section: five sliders ──
fk_artists = []
sliders = []
SL_TOP = SEG_Y - 0.050
SL_STEP = 0.0425
for i in range(5):
    y = SL_TOP - i * SL_STEP
    lbl = fig.text(IN_X0, y + 0.011, JOINTS[i], fontsize=8, color=TEXT2, va='center')
    ax_s = fig.add_axes([IN_X0 + 0.074, y, IN_W - 0.074 - 0.046, 0.022], facecolor=CARD)
    sl = widgets.Slider(ax_s, '', LIMITS[i][0], LIMITS[i][1], valinit=HOME[i], valstep=0.5,
                        color=C_ALG, track_color=FIELD, initcolor='none',
                        handle_style=dict(facecolor=TEXT, edgecolor=C_ALG, size=9))
    sl.valtext.set_visible(False)
    val = fig.text(IN_X1, y + 0.011, '', fontsize=8, family=MONO, color=TEXT,
                   va='center', ha='right')
    sliders.append((sl, val))
    fk_artists += [lbl, ax_s, val]
fk_hint = fig.text(IN_X0, CTRL_Y0 + 0.038, 'Drag the sliders: both arms follow\nthe same servo commands.',
                   fontsize=7.4, color=TEXT3, va='center', linespacing=1.4)
fk_artists.append(fk_hint)

# ── IK section: target fields and solve button ──
ik_artists = []
fields = {}
FIELD_Y = SEG_Y - 0.100
FW = (IN_W - 3 * 0.008) / 4
for k, (key, label, init) in enumerate([('x', 'X  (mm)', '100'), ('y', 'Y  (mm)', '-100'),
                                        ('z', 'Z  (mm)', '300'), ('phi', 'Pitch φ  (°)', '0')]):
    fx0 = IN_X0 + k * (FW + 0.008)
    lbl = fig.text(fx0, FIELD_Y + 0.056, label, fontsize=7.6, color=TEXT2, va='center')
    ax_f = fig.add_axes([fx0, FIELD_Y, FW, 0.040])
    tb = widgets.TextBox(ax_f, '', initial=init, color=FIELD, hovercolor=GRID,
                         textalignment='center')
    tb.text_disp.set_color(TEXT)
    tb.text_disp.set_fontsize(10)
    tb.text_disp.set_fontfamily(MONO)
    tb.cursor.set_color(C_TGT)
    style_box(ax_f)
    fields[key] = tb
    ik_artists += [lbl, ax_f]

ik_hint = fig.text(IN_X0, FIELD_Y - 0.024,
                   'φ: wrist pitch asked from the analytical solver (the numerical one picks its own).',
                   fontsize=7.2, color=TEXT3, va='center')
ik_artists.append(ik_hint)

PRESETS = [('Front', (0, 200, 250)), ('Side', (150, 100, 300)),
           ('Behind  Y<0', (100, -100, 300)), ('Unreachable', (300, 300, 100))]
PRE_Y = FIELD_Y - 0.120
ik_artists.append(fig.text(IN_X0, PRE_Y + 0.054, 'Example targets', fontsize=7.6,
                           color=TEXT2, va='center'))
preset_buttons = []
for k, (name, xyz) in enumerate(PRESETS):
    ax_p = fig.add_axes([IN_X0 + k * (FW + 0.008), PRE_Y + 0.004, FW, 0.034])
    b = widgets.Button(ax_p, name, color=FIELD, hovercolor=GRID)
    b.label.set_color(TEXT2); b.label.set_fontsize(7.6)
    style_box(ax_p)
    preset_buttons.append((b, xyz))
    ik_artists.append(ax_p)

BTN_Y = CTRL_Y0 + 0.016
ax_go = fig.add_axes([IN_X0, BTN_Y, IN_W * 0.64, 0.044])
ax_rst = fig.add_axes([IN_X0 + IN_W * 0.64 + 0.008, BTN_Y, IN_W * 0.36 - 0.008, 0.044])
btn_go = widgets.Button(ax_go, 'Solve with both solvers', color=C_TGT, hovercolor='#FFCB66')
btn_go.label.set_color(BG); btn_go.label.set_fontweight('bold'); btn_go.label.set_fontsize(9)
btn_rst = widgets.Button(ax_rst, 'Reset to HOME', color=FIELD, hovercolor=GRID)
btn_rst.label.set_color(TEXT2); btn_rst.label.set_fontsize(8.6)
style_box(ax_go, C_TGT); style_box(ax_rst)
ik_artists.append(ax_go)

# ═══════════════════════════════════════════════════════════════════════════
# RESULTS CARD
# ═══════════════════════════════════════════════════════════════════════════
RES_Y0 = BOTTOM
RES_H = CTRL_Y0 - GAP - RES_Y0
card(SIDE_X0, RES_Y0, SW, RES_H, 'Results')
res_top = RES_Y0 + RES_H

target_txt = fig.text(IN_X0, res_top - 0.062, '', fontsize=8.2, color=TEXT2, va='center')
target_val = fig.text(IN_X1, res_top - 0.062, '', fontsize=8.2, family=MONO,
                      color=C_TGT, va='center', ha='right')
hline(IN_X0, IN_X1, res_top - 0.083, CARD_EDGE, 0.8)

COL_A = IN_X0 + IN_W * 0.68
COL_N = IN_X1
HDR_Y = res_top - 0.104
fig.text(IN_X0, HDR_Y, 'Metric', fontsize=7.6, color=TEXT3, va='center')
for col, name, color in ((COL_A, 'Analytical', C_ALG), (COL_N, 'Numerical', C_NUM)):
    fig.text(col, HDR_Y, name, fontsize=8, fontweight='bold', color=color,
             va='center', ha='right')

ROWS = [('status', 'Status'), ('err', 'Position error  (mm)'), ('time', 'Solve time  (ms)'),
        ('x', 'Tool X  (mm)'), ('y', 'Tool Y  (mm)'), ('z', 'Tool Z  (mm)'),
        ('phi', 'Wrist pitch φ  (°)'), ('manip', 'Manipulability'), ('method', 'Method')]
ROW_STEP = 0.0335
cells = {}
for r, (key, label) in enumerate(ROWS):
    y = HDR_Y - 0.032 - r * ROW_STEP
    fig.text(IN_X0, y, label, fontsize=8.2, color=TEXT2, va='center')
    for side, col in (('a', COL_A), ('n', COL_N)):
        cells[key + '_' + side] = fig.text(col, y, '', fontsize=8.4, family=MONO,
                                           color=TEXT, va='center', ha='right')
    if r < len(ROWS) - 1:
        hline(IN_X0, IN_X1, y - ROW_STEP / 2, GRID, 0.6)
fig.text(IN_X0, RES_Y0 + 0.020,
         'Error = distance between the target and the forward kinematics of the\n'
         'returned servo vector (model consistency, not a physical measurement).',
         fontsize=6.9, color=TEXT3, va='center', linespacing=1.35)

# ═══════════════════════════════════════════════════════════════════════════
# JOINT ANGLES CARD
# ═══════════════════════════════════════════════════════════════════════════
BOT_H = VIEW_Y0 - GAP - BOTTOM
JW = 0.385
card(LEFT_X0, BOTTOM, JW, BOT_H, 'Servo commands', 'degrees  ·  shaded band = servo range')
ax_bars = fig.add_axes([LEFT_X0 + 0.066, BOTTOM + 0.030, JW - 0.104, BOT_H - 0.076],
                       facecolor=CARD)
for s in ax_bars.spines.values():
    s.set_visible(False)
ax_bars.set_xlim(0, 270)
ax_bars.set_ylim(4.6, -0.6)
ax_bars.set_xticks([0, 90, 180, 270])
ax_bars.tick_params(axis='x', colors=TEXT3, labelsize=6.8, length=0, pad=2)
ax_bars.set_yticks(range(5))
ax_bars.set_yticklabels([j.split()[0] + '  ' + j.split()[1] for j in JOINTS],
                        fontsize=7.4, color=TEXT2)
ax_bars.tick_params(axis='y', length=0, pad=6)
ax_bars.grid(axis='x', color=GRID, lw=0.6)
ax_bars.set_axisbelow(True)
for i, (lo, hi) in enumerate(LIMITS):
    ax_bars.barh(i, hi - lo, left=lo, height=0.78, color=FIELD, zorder=0)
bars_a = ax_bars.barh(np.arange(5) - 0.18, HOME, height=0.32, color=C_ALG, zorder=2)
bars_n = ax_bars.barh(np.arange(5) + 0.18, HOME, height=0.32, color=C_NUM, zorder=2)
bar_vals = [(fig.text(LEFT_X0 + JW - 0.046, 0, '', fontsize=7, family=MONO, color=C_ALG,
                      ha='right', va='center'),
             fig.text(LEFT_X0 + JW - 0.010, 0, '', fontsize=7, family=MONO, color=C_NUM,
                      ha='right', va='center')) for _ in range(5)]

def place_bar_values():
    """Align the value labels (ALG / NUM) with each joint row."""
    fig.canvas.draw_idle()
    inv = fig.transFigure.inverted()
    for i, pair in enumerate(bar_vals):
        _, y = inv.transform(ax_bars.transData.transform((0, i)))
        for t in pair:
            t.set_y(y)

# ═══════════════════════════════════════════════════════════════════════════
# EVENT LOG CARD
# ═══════════════════════════════════════════════════════════════════════════
LOG_X0 = LEFT_X0 + JW + GAP
LOG_W = LEFT_X1 - LOG_X0
card(LOG_X0, BOTTOM, LOG_W, BOT_H, 'Event log')
N_LOG = 6
log_lines = [fig.text(LOG_X0 + 0.012, BOTTOM + BOT_H - 0.058 - i * 0.028, '',
                      fontsize=7.3, family=MONO, color=TEXT2, va='center')
             for i in range(N_LOG)]
log_buffer = []
TAG_COLORS = {'SYS': TEXT3, 'ALG': C_ALG, 'NUM': C_NUM, 'IK': C_TGT, 'ERR': C_FAIL, 'IO': TEXT2}
LOG_CHARS = int((LOG_W - 0.024) * FIG_W / 0.0635)

def log(tag, msg):
    line = '{} {:<3} {}'.format(time.strftime('%H:%M:%S'), tag, msg)
    log_buffer.append((line[:LOG_CHARS], TAG_COLORS.get(tag, TEXT2)))
    del log_buffer[:-N_LOG]
    for t, (s, c) in zip(log_lines, log_buffer + [('', TEXT2)] * N_LOG):
        t.set_text(s)
        t.set_color(c)

# ═══════════════════════════════════════════════════════════════════════════
# RENDERING
# ═══════════════════════════════════════════════════════════════════════════
def fmt(v, d=2):
    return '—' if v is None else '{:.{}f}'.format(v, d)

def set_status(cell, status):
    styles = {'ok': ('SOLVED', C_OK), 'fail': ('NO SOLUTION', C_FAIL),
              'fk': ('FORWARD', TEXT2), 'idle': ('READY', TEXT3)}
    text, color = styles[status]
    cell.set_text(text)
    cell.set_color(color)
    cell.set_fontfamily(SANS)
    cell.set_fontweight('bold')
    cell.set_fontsize(7.6)
    cell.set_bbox(dict(boxstyle='round,pad=0.32', fc=color + '22', ec=color + '66', lw=0.7))

def draw_scene(sa, sn):
    for store in (artists_a, artists_n):
        for a in store:
            a.remove()
        store.clear()
    tip_a = draw_arm(ax_a, sa, C_ALG, artists_a)
    tip_n = draw_arm(ax_n, sn, C_NUM, artists_n)
    if state['target'] is not None:
        draw_target(ax_a, artists_a)
        draw_target(ax_n, artists_n)
    return tip_a, tip_n

def update_panels(sa, sn, tip_a, tip_n):
    for txt, tip in ((read_a, tip_a), (read_n, tip_n)):
        txt.set_text('tool  x {:7.1f}   y {:7.1f}   z {:7.1f}  mm'.format(*tip))
    pitch_a.set_text('φ {:6.1f}°'.format(wrist_pitch(sa)))
    pitch_n.set_text('φ {:6.1f}°'.format(wrist_pitch(sn)))

    r = state['res']
    if state['target'] is None:
        target_txt.set_text('Target')
        target_val.set_text('none  (forward kinematics)' if state['mode'] == 'FK' else 'enter X, Y, Z')
        target_val.set_color(TEXT3)
    else:
        target_txt.set_text('Target  (X, Y, Z)  mm')
        target_val.set_text('{:.1f},  {:.1f},  {:.1f}'.format(*state['target']))
        target_val.set_color(C_TGT)

    set_status(cells['status_a'], r['st_a'])
    set_status(cells['status_n'], r['st_n'])
    for side, err in (('a', r['err_a']), ('n', r['err_n'])):
        c = cells['err_' + side]
        c.set_text(fmt(err, 3))
        c.set_color(TEXT if err is None or err < 1 else C_TGT)
    cells['time_a'].set_text(fmt(r['t_a'], 2))
    cells['time_n'].set_text(fmt(r['t_n'], 1))
    for k, idx in (('x', 0), ('y', 1), ('z', 2)):
        cells[k + '_a'].set_text('{:.2f}'.format(tip_a[idx]))
        cells[k + '_n'].set_text('{:.2f}'.format(tip_n[idx]))
    phi_a = '{:.1f}'.format(wrist_pitch(sa))
    if r['phi_used'] is not None and abs(r['phi_used'] - state['phi_req']) > 1e-9:
        phi_a = '{:.1f} (asked {:.0f})'.format(wrist_pitch(sa), state['phi_req'])
    cells['phi_a'].set_text(phi_a)
    cells['phi_n'].set_text('{:.1f}'.format(wrist_pitch(sn)))
    cells['manip_a'].set_text('{:.3f}'.format(manipulability(sa)))
    cells['manip_n'].set_text('{:.3f}'.format(manipulability(sn)))
    if state['mode'] == 'FK' or r['st_a'] == 'idle':
        cells['method_a'].set_text('forward model' if state['mode'] == 'FK' else '—')
        cells['method_n'].set_text('forward model' if state['mode'] == 'FK' else '—')
    else:
        cells['method_a'].set_text(r['method_a'] or '—')
        cells['method_n'].set_text('DLS + restarts' if r['st_n'] == 'ok' else '—')

    for i in range(5):
        bars_a[i].set_width(sa[i])
        bars_n[i].set_width(sn[i])
        bar_vals[i][0].set_text('{:.1f}'.format(sa[i]))
        bar_vals[i][1].set_text('{:.1f}'.format(sn[i]))
    for i, (sl, val) in enumerate(sliders):
        val.set_text('{:.1f}°'.format(sl.val))

def redraw(sa=None, sn=None):
    sa = state['alg'] if sa is None else sa
    sn = state['num'] if sn is None else sn
    tip_a, tip_n = draw_scene(sa, sn)
    update_panels(sa, sn, tip_a, tip_n)
    fig.canvas.draw_idle()

# ═══════════════════════════════════════════════════════════════════════════
# MODE SWITCH
# ═══════════════════════════════════════════════════════════════════════════
def set_mode(mode):
    state['mode'] = mode
    fk = mode == 'FK'
    for a in fk_artists:
        a.set_visible(fk)
    for a in ik_artists:
        a.set_visible(not fk)
    for sl, _ in sliders:
        sl.set_active(fk)
    for tb in fields.values():
        tb.set_active(not fk)
    btn_go.set_active(not fk)
    for b, _ in preset_buttons:
        b.set_active(not fk)

    for btn, active, color in ((btn_fk, fk, C_ALG), (btn_ik, not fk, C_TGT)):
        btn.color = color + '26' if active else FIELD
        btn.ax.set_facecolor(btn.color)
        btn.label.set_color(TEXT if active else TEXT3)
        btn.label.set_fontweight('bold' if active else 'normal')
        style_box(btn.ax, color if active else CARD_EDGE)
    mode_badge.set_text('FORWARD KINEMATICS' if fk else 'INVERSE KINEMATICS')
    mode_badge.get_bbox_patch().set_facecolor(C_ALG if fk else C_TGT)

    if fk:
        state['target'] = None
        state['res'].update(st_a='fk', st_n='fk', err_a=None, err_n=None, t_a=None,
                            t_n=None, method_a=None, phi_used=None)
        servos = np.array([sl.val for sl, _ in sliders], float)
        state['alg'], state['num'] = servos.copy(), servos.copy()
    else:
        state['res'].update(st_a='idle', st_n='idle', err_a=None, err_n=None,
                            t_a=None, t_n=None, method_a=None, phi_used=None)
    redraw()

# ═══════════════════════════════════════════════════════════════════════════
# ACTIONS
# ═══════════════════════════════════════════════════════════════════════════
_syncing = [False]

def on_slider(_):
    if _syncing[0] or state['mode'] != 'FK':
        return
    servos = np.array([sl.val for sl, _ in sliders], float)
    state['alg'], state['num'] = servos.copy(), servos.copy()
    redraw()

def solve(_=None, animate=True):
    if state['mode'] != 'IK':
        return
    try:
        X, Y, Z = (float(fields[k].text.replace(',', '.')) for k in ('x', 'y', 'z'))
        phi = float(fields['phi'].text.replace(',', '.') or 0)
    except ValueError:
        log('ERR', 'invalid input (numbers only)')
        fig.canvas.draw_idle()
        return
    state['target'] = [X, Y, Z]
    state['phi_req'] = phi
    log('IK', 'target ({:.0f}, {:.0f}, {:.0f}) mm  φ {:.0f}°'.format(X, Y, Z, phi))

    t0 = time.perf_counter()
    res_a, phi_used = ALG.ik_auto_full(X, Y, Z, phi_deg=phi, theta5_servo_deg=state['alg'][4])
    t_a = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    res_n = NUM.ik(X, Y, Z, theta5_servo_deg=state['num'][4],
                   angles_depart=list(state['num']), verbose=False)
    t_n = (time.perf_counter() - t0) * 1000

    tgt = np.array([X, Y, Z])
    err_a = None if res_a is None else float(np.linalg.norm(tgt - ALG.fk(res_a)[0]))
    err_n = None if res_n is None else float(np.linalg.norm(tgt - NUM.fk(res_n)[0]))
    method = None
    if res_a is not None:
        method = 'mirror' if Y < 0 else 'direct'
        if abs(phi_used - phi) > 1e-9:
            method += ' + φ adjusted'
        log('ALG', '{:.2f} ms, err {:.3f} mm, {}'.format(t_a, err_a,
                                                        method.replace(' + φ adjusted', ', φ adj.')))
    else:
        log('ALG', 'no solution ({:.2f} ms)'.format(t_a))
    if res_n is not None:
        log('NUM', '{:.1f} ms, err {:.2f} mm'.format(t_n, err_n))
    else:
        log('NUM', 'no solution ({:.1f} ms)'.format(t_n))
    if res_a is None and res_n is None:
        log('SYS', 'outside the workspace, arms not moved')

    state['res'].update(st_a='ok' if res_a is not None else 'fail',
                        st_n='ok' if res_n is not None else 'fail',
                        err_a=err_a, err_n=err_n, t_a=t_a, t_n=t_n,
                        method_a=method, phi_used=phi_used)

    sa0, sn0 = state['alg'].copy(), state['num'].copy()
    sa1 = np.array(res_a, float) if res_a is not None else sa0
    sn1 = np.array(res_n, float) if res_n is not None else sn0
    if animate and (res_a is not None or res_n is not None):
        for k in range(1, N_ANIM + 1):
            s = 0.5 - 0.5 * np.cos(np.pi * k / N_ANIM)          # ease in-out
            draw_scene(sa0 + s * (sa1 - sa0), sn0 + s * (sn1 - sn0))
            plt.pause(0.012)
    state['alg'], state['num'] = sa1, sn1
    redraw()

def reset(_=None):
    _syncing[0] = True
    for (sl, _v), h in zip(sliders, HOME):
        sl.set_val(h)
    _syncing[0] = False
    state['alg'], state['num'] = np.array(HOME, float), np.array(HOME, float)
    state['target'] = None
    st = 'fk' if state['mode'] == 'FK' else 'idle'
    state['res'].update(st_a=st, st_n=st, err_a=None, err_n=None, t_a=None, t_n=None,
                        method_a=None, phi_used=None)
    log('SYS', 'reset to HOME')
    redraw()

def save_screenshot(path=SCREENSHOT_PATH):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=BG)
    print('screenshot saved:', os.path.relpath(path, HERE))   # terminal only, keeps the log clean

def on_key(event):
    typing = any(tb.capturekeystrokes for tb in fields.values())
    if event.key == 'enter' and state['mode'] == 'IK':
        solve()
    elif typing:
        return
    elif event.key in ('s', 'S'):
        save_screenshot()
    elif event.key in ('r', 'R'):
        reset()

btn_fk.on_clicked(lambda _: set_mode('FK'))
btn_ik.on_clicked(lambda _: set_mode('IK'))
for sl, _ in sliders:
    sl.on_changed(on_slider)
btn_go.on_clicked(solve)

def make_preset(xyz):
    def go(_):
        for key, v in zip(('x', 'y', 'z'), xyz):
            fields[key].set_val(str(v))
        solve()
    return go
for b, xyz in preset_buttons:
    b.on_clicked(make_preset(xyz))
btn_rst.on_clicked(reset)
fig.canvas.mpl_connect('key_press_event', on_key)

# ═══════════════════════════════════════════════════════════════════════════
# START
# ═══════════════════════════════════════════════════════════════════════════
log('SYS', 'DOFBOT IK Explorer ready')
log('SYS', 'HOME -> tool (0, 163.9, 273.2) mm')
place_bar_values()

if CLI_FK:
    _syncing[0] = True
    for (sl, _), v in zip(sliders, CLI_FK):
        sl.set_val(float(v))
    _syncing[0] = False
set_mode('FK')

if CLI_TARGET:
    for key, v in zip(('x', 'y', 'z'), CLI_TARGET):
        fields[key].set_val(v)
    if CLI_PHI:
        fields['phi'].set_val(CLI_PHI[0])
    set_mode('IK')
    solve(animate=False)

if SCREENSHOT:
    fig.canvas.draw()
    place_bar_values()
    fig.savefig(SCREENSHOT, dpi=200, facecolor=BG)
    print('saved', SCREENSHOT)
else:
    plt.show()
