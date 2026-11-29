"""
Reproducible benchmark for the technical report (docs/dofbot_ik_explorer_report.pdf).

Every number quoted in the report's validation and comparison sections is
produced by this script:

    python3 benchmark.py            # full run (a few minutes)
    python3 benchmark.py --quick    # skips the tolerance sweep

Errors are model-consistency errors (distance between a target and the DH
forward kinematics of the returned servo vector), not measurements on the
physical robot. Timings depend on the machine and are indicative only.
"""
import sys
import time

import numpy as np

import arm_ik_algebrique as analytical
import ik_numerical as numerical


SEED = 42
N_TARGETS = 300
SEP = "=" * 70


def header(title):
    print("\n" + SEP + "\n  " + title + "\n" + SEP)


def random_servos(rng):
    """Random in-limit servo vector for J1-J4, J5 fixed at 90 deg."""
    return np.array([rng.uniform(0, 180) for _ in range(4)] + [90.0])


def fk_error(target, servos):
    return np.linalg.norm(np.asarray(target) - analytical.fk(servos)[0])


def stats(values):
    v = np.asarray(values)
    return np.median(v), np.percentile(v, 95), np.max(v)


# ─────────────────────────────────────────────────────────────
# 1. Forward kinematics: DH model vs planar geometric model
# ─────────────────────────────────────────────────────────────
def check_forward_models(n=20000):
    header("1. FORWARD KINEMATICS - DH vs planar model ({} vectors)".format(n))
    for label, s in [("HOME", [90, 90, 90, 0, 90]),
                     ("Vertical", [0, 90, 90, 90, 90]),
                     ("Negative X", [180, 90, 90, 0, 90])]:
        print("  {:<11} {} -> {}".format(label, s, np.round(analytical.fk(s)[0], 2)))

    rng = np.random.default_rng(SEED)
    max_pos, max_pitch = 0.0, 0.0
    for _ in range(n):
        s = random_servos(rng)
        p_dh, T06 = analytical.fk(s)
        max_pos = max(max_pos, np.linalg.norm(p_dh - analytical.fk_geometrique(s)))
        # Tool pitch from the DH model: angle of the tool axis (z of T06)
        # above the horizontal, measured in the arm plane (azimuth s1).
        z = T06[:3, 2]
        u = np.array([np.cos(np.radians(s[0])), np.sin(np.radians(s[0]))])
        pitch_dh = np.degrees(np.arctan2(z[2], z[:2] @ u))
        pitch_geo = s[1] + (s[2] - 90) + (s[3] - 90)          # th2' + th3' + th4'
        diff = (pitch_dh - pitch_geo + 180) % 360 - 180
        max_pitch = max(max_pitch, abs(diff))
    print("  max |position DH - planar|  = {:.1e} mm".format(max_pos))
    print("  max |pitch DH - closure|    = {:.1e} deg".format(max_pitch))


# ─────────────────────────────────────────────────────────────
# 2. Analytical vs numerical on reachable targets
# ─────────────────────────────────────────────────────────────
def reachable_targets():
    rng = np.random.default_rng(SEED)
    targets = []
    while len(targets) < N_TARGETS:
        target = numerical.fk(random_servos(rng))[0]
        if target[2] > 0:
            targets.append(target)
    return targets


def compare_solvers(targets):
    header("2. ANALYTICAL vs NUMERICAL - {} reachable targets".format(len(targets)))
    res = {name: {"ok": 0, "behind_ok": 0, "err": [], "t": []}
           for name in ("analytical", "numerical")}
    behind = 0
    phi_changed = 0
    mirror_errors = []

    for target in targets:
        x, y, z = target
        behind += y < 0

        t0 = time.perf_counter()
        r, phi_used = analytical.ik_auto_full(x, y, z, phi_deg=0)
        res["analytical"]["t"].append((time.perf_counter() - t0) * 1000)
        if r is not None:
            e = fk_error(target, r)
            res["analytical"]["ok"] += 1
            res["analytical"]["behind_ok"] += y < 0
            res["analytical"]["err"].append(e)
            phi_changed += phi_used != 0
            if y < 0:
                mirror_errors.append(e)

        t0 = time.perf_counter()
        r = numerical.ik(x, y, z, theta5_servo_deg=90, verbose=False)
        res["numerical"]["t"].append((time.perf_counter() - t0) * 1000)
        if r is not None:
            res["numerical"]["ok"] += 1
            res["numerical"]["behind_ok"] += y < 0
            res["numerical"]["err"].append(fk_error(target, r))

    print("  targets: {}   behind the robot (Y < 0): {}".format(len(targets), behind))
    for name, d in res.items():
        print("\n  {}:".format(name.capitalize()))
        print("    solved            : {} / {}".format(d["ok"], len(targets)))
        print("    Y < 0 solved      : {} / {}".format(d["behind_ok"], behind))
        print("    FK error median   : {:.3f} mm".format(np.median(d["err"])))
        print("    FK error max      : {:.3f} mm".format(np.max(d["err"])))
        print("    time median/p95/max : {:.2f} / {:.2f} / {:.2f} ms".format(*stats(d["t"])))
    print("\n  analytical: phi_out != phi_in for {} / {} targets".format(
        phi_changed, res["analytical"]["ok"]))
    print("  analytical: max FK error on mirrored (Y < 0) targets = {:.3f} mm".format(
        max(mirror_errors)))


# ─────────────────────────────────────────────────────────────
# 3. Effect of the numerical tolerance
# ─────────────────────────────────────────────────────────────
def tolerance_sweep(targets, tolerances=(10.0, 1.0, 0.1, 0.01)):
    n = len(targets)
    header("3. NUMERICAL TOLERANCE SWEEP - {} targets".format(n))
    original = numerical.TOL
    print("  {:>8} {:>10} {:>12} {:>10} {:>12} {:>10}".format(
        "TOL(mm)", "solved", "median(mm)", "max(mm)", "median(ms)", "p95(ms)"))
    try:
        for tol in tolerances:
            numerical.TOL = tol
            errs, times, ok = [], [], 0
            for target in targets:
                t0 = time.perf_counter()
                r = numerical.ik(*target, theta5_servo_deg=90, verbose=False)
                times.append((time.perf_counter() - t0) * 1000)
                if r is not None:
                    ok += 1
                    errs.append(fk_error(target, r))
            print("  {:>8} {:>6}/{:<3} {:>12.3f} {:>10.3f} {:>12.1f} {:>10.1f}".format(
                tol, ok, n, np.median(errs), np.max(errs),
                np.median(times), np.percentile(times, 95)))
    finally:
        numerical.TOL = original


# ─────────────────────────────────────────────────────────────
# 4. Workspace coverage on points of unknown reachability
# ─────────────────────────────────────────────────────────────
def workspace_coverage(n=300):
    header("4. WORKSPACE COVERAGE - {} random points in a box".format(n))
    rng = np.random.default_rng(SEED)
    pts = np.column_stack([rng.uniform(-250, 250, n),
                           rng.uniform(-250, 250, n),
                           rng.uniform(0, 480, n)])
    ana, num, both, num_only_err = 0, 0, 0, []
    for p in pts:
        ra, _ = analytical.ik_auto_full(*p, phi_deg=0)
        rn = numerical.ik(*p, theta5_servo_deg=90, verbose=False)
        ana += ra is not None
        num += rn is not None
        both += ra is not None and rn is not None
        if rn is not None and ra is None:
            num_only_err.append(fk_error(p, rn))
    print("  box: X,Y in [-250, 250] mm, Z in [0, 480] mm")
    print("  solved by analytical      : {}".format(ana))
    print("  solved by numerical       : {}".format(num))
    print("  solved by both            : {}".format(both))
    print("  analytical only           : {}".format(ana - both))
    print("  numerical only            : {}".format(len(num_only_err)))
    if num_only_err:
        print("  numerical-only FK errors  : {:.1f} to {:.1f} mm".format(
            min(num_only_err), max(num_only_err)))


# ─────────────────────────────────────────────────────────────
# 5. Warm start on a sequential motion
# ─────────────────────────────────────────────────────────────
def warm_start():
    header("5. NUMERICAL WARM START - sequential motion")
    sequence = [(50, 150, 280), (100, 120, 300), (120, 80, 320)]
    previous = np.array([90, 90, 90, 0, 90], dtype=float)
    for i, target in enumerate(sequence, 1):
        r = numerical.ik(*target, angles_depart=previous, verbose=False)
        print("  move {}  target {}  FK error {:.2f} mm  largest servo change {:.1f} deg".format(
            i, list(target), fk_error(target, r), np.max(np.abs(r[:4] - previous[:4]))))
        previous = r


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    check_forward_models()
    targets = reachable_targets()
    compare_solvers(targets)
    if not quick:
        tolerance_sweep(targets)
    workspace_coverage()
    warm_start()
