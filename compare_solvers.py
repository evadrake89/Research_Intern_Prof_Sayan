#!/usr/bin/env python3
"""
compare_solvers.py
------------------
Runs both the Python (float64 RK4) and C (fixed-point RK4) oscillator
solvers with the same parameters and produces overlapping plots so you can
visually and numerically compare their accuracy.

Usage:
    python compare_solvers.py [OPTIONS]

Options (all optional – defaults match the originals):
    --m          float  Mass                          (default: 1.0)
    --k          float  Spring constant               (default: 4.0)
    --c          float  Damping coefficient           (default: 1.0)
    --omega      float  Forcing angular frequency     (default: 5.0)
    --a          float  Forcing amplitude             (default: 10.0)
    --sim_time   float  Simulation duration (s)       (default: 40.0)
    --dt         float  Time step (s)                 (default: 0.01)
    --x0         float  Initial position              (default: 10.0)
    --v0         float  Initial velocity              (default: 0.0)
    --frac_bits  int    Fractional bits for C solver  (default: 16)
                          8  → Q8.8   (int16_t, scale=256)
                         16  → Q16.16 (int32_t, scale=65536)  ← default
                         32  → Q32.32 (int64_t, scale=2^32)
    --c_src      str    Path to RK4_solver_1.c        (default: ./RK4_solver_1.c)
    --csv        str    CSV output path from C binary (default: ./oscillator_data.csv)
    --phase_start float Start time for phase-space window (default: 30.0)
    --phase_end   float End   time for phase-space window (default: 40.0)
    --no-error         Skip the error subplot
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import csv

# ──────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Compare Python (float64) vs C (fixed-point) RK4 solvers."
    )
    p.add_argument("--m",           type=float, default=1.0)
    p.add_argument("--k",           type=float, default=4.0)
    p.add_argument("--c",           type=float, default=1.0)
    p.add_argument("--omega",       type=float, default=5.0)
    p.add_argument("--a",           type=float, default=10.0)
    p.add_argument("--sim_time",    type=float, default=40.0)
    p.add_argument("--dt",          type=float, default=0.01)
    p.add_argument("--x0",          type=float, default=10.0,
                   help="Initial position (default: 10.0)")
    p.add_argument("--v0",          type=float, default=0.0,
                   help="Initial velocity (default: 0.0)")
    p.add_argument("--frac_bits",   type=int,   default=16,
                   choices=[8, 16, 32],
                   help="Fractional bits for C solver: 8→Q8.8, 16→Q16.16 (default), 32→Q32.32")
    p.add_argument("--c_src",       type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "RK4_solver_1.c"),
                   help="Path to the C source file")
    p.add_argument("--csv",         type=str,
                   default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "oscillator_data.csv"),
                   help="CSV output file path written by the C binary")
    p.add_argument("--phase_start", type=float, default=30.0,
                   help="Start time for phase-space window (default: 30.0)")
    p.add_argument("--phase_end",   type=float, default=40.0,
                   help="End   time for phase-space window (default: 40.0)")
    p.add_argument("--no-error",    action="store_true",
                   help="Skip the absolute-error subplot")
    return p.parse_args()

# ──────────────────────────────────────────────────────────────────────────────
# Python RK4 solver (pure float64)
# ──────────────────────────────────────────────────────────────────────────────
def run_python_solver(m, k, c, omega, a, sim_time, dt, x0, v0):
    """Run the float64 RK4 and return (t_log, x_log, v_log) as numpy arrays."""

    def dynamics(t, state):
        x_prime = state[1]
        v_prime = (a / m) * np.sin(omega * t) - (k / m) * state[0] - (c / m) * state[1]
        return np.array([x_prime, v_prime])

    state = np.array([x0, v0], dtype=np.float64)
    time  = 0.0

    t_log, x_log, v_log = [], [], []

    while time <= sim_time:
        t_log.append(time)
        x_log.append(state[0])
        v_log.append(state[1])

        k1 = dynamics(time,          state)
        k2 = dynamics(time + dt / 2, state + k1 * dt / 2)
        k3 = dynamics(time + dt / 2, state + k2 * dt / 2)
        k4 = dynamics(time + dt,     state + k3 * dt)

        state = state + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        time  = round(time + dt, 12)   # avoid float drift

    return np.array(t_log), np.array(x_log), np.array(v_log)

# ──────────────────────────────────────────────────────────────────────────────
# Patch C source with new parameters and compile + run
# ──────────────────────────────────────────────────────────────────────────────
def patch_and_compile_c(c_src_path, csv_path, m, k, c_val, omega, a,
                         sim_time, dt, x0, v0, frac_bits=16):
    """
    Read the C source, substitute the global constant definitions, write to a
    temp file, compile it, and run the binary.  Returns the path to the CSV.
    """
    with open(c_src_path, "r") as fh:
        src = fh.read()

    # ── helper that turns a Python float into a FLOAT_TO_FIXED(...) literal ──
    def fixed_literal(value):
        return f"FLOAT_TO_FIXED({value:.10f}f)"

    # Regex replacements for each global variable definition
    # Matches: fixed_t <name> = FLOAT_TO_FIXED(...);
    def replace_var(name, value, text):
        pattern = rf"(fixed_t\s+{re.escape(name)}\s*=\s*)FLOAT_TO_FIXED\([^)]*\)(\s*;)"
        replacement = rf"\g<1>{fixed_literal(value)}\2"
        new_text, count = re.subn(pattern, replacement, text)
        if count == 0:
            print(f"[WARN] Could not patch variable '{name}' in C source – "
                  "it may still use the hard-coded value.")
        return new_text

    src = replace_var("m",        m,        src)
    src = replace_var("k",        k,        src)
    src = replace_var("c",        c_val,    src)
    src = replace_var("omega",    omega,    src)
    src = replace_var("a",        a,        src)
    src = replace_var("dt",       dt,       src)
    src = replace_var("sim_time", sim_time, src)
    src = replace_var("x_0",      x0,       src)
    src = replace_var("v_0",      v0,       src)

    # Patch the CSV output path so the binary writes to our expected location
    abs_csv = os.path.abspath(csv_path)
    src = re.sub(r'fopen\("[^"]*"',
                 f'fopen("{abs_csv}"',
                 src)

    # Write patched source to a temp file next to the original
    tmp_dir   = tempfile.mkdtemp()
    tmp_src   = os.path.join(tmp_dir, "rk4_patched.c")
    tmp_bin   = os.path.join(tmp_dir, "rk4_patched")

    with open(tmp_src, "w") as fh:
        fh.write(src)

    print(f"[INFO] Compiling patched C source: {tmp_src}  (FRAC_BITS={frac_bits})")
    compile_cmd = ["gcc", f"-DFRAC_BITS={frac_bits}", "-O2", "-o", tmp_bin, tmp_src, "-lm"]
    result = subprocess.run(compile_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("[ERROR] Compilation failed:\n", result.stderr)
        sys.exit(1)
    print("[INFO] Compilation successful.")

    print(f"[INFO] Running C binary ...")
    run_result = subprocess.run([tmp_bin], capture_output=True, text=True)
    if run_result.returncode != 0:
        print("[ERROR] C binary failed:\n", run_result.stderr)
        sys.exit(1)
    print(f"[INFO] C binary finished. CSV written to: {abs_csv}")

    return abs_csv

# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────
COLORS = {
    "py_x":  "#2196F3",   # blue
    "c_x":   "#FF5722",   # deep orange
    "py_v":  "#4CAF50",   # green
    "c_v":   "#E91E63",   # pink
    "err_x": "#9C27B0",   # purple
    "err_v": "#FF9800",   # amber
    "py_ph": "#00BCD4",   # cyan
    "c_ph":  "#F44336",   # red
}

def style_ax(ax, title, xlabel, ylabel):
    """Legacy stub kept for any external callers; now unused internally."""
    ax.set_facecolor("#161b22")
    ax.set_title(title,  color="white", fontsize=12, pad=6)
    ax.set_xlabel(xlabel, color="#e6edf3", fontsize=11)
    ax.set_ylabel(ylabel, color="#e6edf3", fontsize=11)
    ax.tick_params(colors="#c9d1d9", labelsize=10)
    for spine in ax.spines.values():
        spine.set_color("#484f58")
    ax.grid(True, color="#30363d", linestyle="--", linewidth=0.7)
    ax.legend(fontsize=10, facecolor="#21262d", edgecolor="#484f58",
              labelcolor="white", framealpha=0.9)


def make_plots(py_t, py_x, py_v,
               c_t, c_x, c_v,
               params_str, fmt_name="Q16.16"):


    # ── Phase-space window: last 25 % of simulation time ─────────────────────
    t_max       = py_t[-1]
    phase_start = t_max * 0.75
    mask_py     = py_t >= phase_start
    mask_c      = c_t  >= phase_start

    c_label  = f"C ({fmt_name})"
    py_label = "Python (float64)"

    # ── Color / font constants ────────────────────────────────────────────────
    LABEL_COLOR = "#e6edf3"   # near-white — axis labels
    TICK_COLOR  = "#c9d1d9"   # light grey — tick numbers
    TITLE_COLOR = "#ffffff"   # pure white — subplot titles
    GRID_COLOR  = "#30363d"   # dark grey  — grid lines

    # ── Shared axis style helper ──────────────────────────────────────────────
    def style(ax, title, xlabel, ylabel):
        ax.set_facecolor("#161b22")
        ax.set_title(title,  color=TITLE_COLOR, fontsize=13,
                     fontweight="bold", pad=8)
        ax.set_xlabel(xlabel, color=LABEL_COLOR, fontsize=11, labelpad=6)
        ax.set_ylabel(ylabel, color=LABEL_COLOR, fontsize=11, labelpad=6)
        ax.tick_params(axis="both", colors=TICK_COLOR,
                       labelsize=10, length=4, width=1)
        for spine in ax.spines.values():
            spine.set_color("#484f58")
        ax.grid(True, color=GRID_COLOR, linestyle="--",
                linewidth=0.7, alpha=0.8)
        ax.legend(fontsize=10, facecolor="#21262d", edgecolor="#484f58",
                  labelcolor=TITLE_COLOR, framealpha=0.9)

    # ── Y-zoom: ± (peak × 1.15) so divergence fills the panel ───────────────
    def zoom_ylim(ax, *series):
        combined = np.concatenate([np.asarray(s) for s in series])
        peak = np.max(np.abs(combined))
        if peak > 0:
            ax.set_ylim(-peak * 1.15, peak * 1.15)

    # ── Build figure: 3 rows ─────────────────────────────────────────────────
    fig = plt.figure(figsize=(15, 14))
    fig.patch.set_facecolor("#0d1117")
    gs   = gridspec.GridSpec(3, 1, figure=fig)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]

    # ── 1. Position ──────────────────────────────────────────────────────────
    axes[0].plot(py_t, py_x, color=COLORS["py_x"], lw=1.8, label=py_label)
    axes[0].plot(c_t,  c_x,  color=COLORS["c_x"],  lw=1.3,
                 label=c_label, linestyle="--", alpha=0.9)
    zoom_ylim(axes[0], py_x, c_x)
    style(axes[0], "Position  x(t)", "Time (s)", "Position (m)")

    # ── 2. Velocity ──────────────────────────────────────────────────────────
    axes[1].plot(py_t, py_v, color=COLORS["py_v"], lw=1.8, label=py_label)
    axes[1].plot(c_t,  c_v,  color=COLORS["c_v"],  lw=1.3,
                 label=c_label, linestyle="--", alpha=0.9)
    zoom_ylim(axes[1], py_v, c_v)
    style(axes[1], "Velocity  v(t)", "Time (s)", "Velocity (m/s)")

    # ── 3. Phase space (last 25 % of simulation time) ─────────────────────────
    axes[2].plot(py_x[mask_py], py_v[mask_py], color=COLORS["py_ph"], lw=1.8,
                 label=f"{py_label}  [last 25% of T]")
    axes[2].plot(c_x[mask_c],   c_v[mask_c],  color=COLORS["c_ph"],  lw=1.3,
                 label=f"{c_label}  [last 25% of T]", linestyle="--", alpha=0.9)
    zoom_ylim(axes[2],
              py_x[mask_py], c_x[mask_c],
              py_v[mask_py], c_v[mask_c])
    style(axes[2],
          f"Phase Space  v vs x   (t \u2265 {phase_start:.1f} s)",
          "Position (m)", "Velocity (m/s)")


    # ── Title banner ───────────────────────────────────────────────────────
    fig.suptitle(
        f"RK4 Solver Comparison   (Python float64  vs  C {fmt_name})\n{params_str}",
        color="white", fontsize=11, fontfamily="monospace", fontweight="bold"
    )

    # top=0.88 reserves 12% of figure height for the 2-line suptitle
    # left=0.10 / right=0.97 give the y-axis labels room to breathe
    plt.subplots_adjust(top=0.88, bottom=0.07, hspace=0.55,
                        left=0.10, right=0.97)
    plt.show()

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    fmt_name   = f"Q{args.frac_bits}.{args.frac_bits}"
    params_str = (
        f"fmt={fmt_name}  m={args.m}  k={args.k}  c={args.c}  omega={args.omega}  "
        f"a={args.a}  dt={args.dt}  T={args.sim_time}s  "
        f"x0={args.x0}  v0={args.v0}"
    )
    print("=" * 60)
    print(f"  RK4 Solver Comparison  [{fmt_name}]")
    print("=" * 60)
    print(f"  Parameters: {params_str}")
    print("=" * 60)

    # ── Step 1: Python solver ─────────────────────────────────────────────────
    print("\n[1/3] Running Python float64 RK4 solver ...")
    py_t, py_x, py_v = run_python_solver(
        args.m, args.k, args.c, args.omega, args.a,
        args.sim_time, args.dt, args.x0, args.v0
    )
    print(f"      Done - {len(py_t)} time steps.")

    # ── Step 2: Patch, compile & run C solver ─────────────────────────────────
    print(f"\n[2/3] Building and running C {fmt_name} fixed-point RK4 solver ...")
    csv_path = patch_and_compile_c(
        args.c_src, args.csv,
        args.m, args.k, args.c, args.omega, args.a,
        args.sim_time, args.dt, args.x0, args.v0,
        frac_bits=args.frac_bits
    )

    c_t_list, c_x_list, c_v_list = [], [], []
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            c_t_list.append(float(row["Time"]))
            c_x_list.append(float(row["Position"]))
            c_v_list.append(float(row["Velocity"]))
    c_t = np.array(c_t_list)
    c_x = np.array(c_x_list)
    c_v = np.array(c_v_list)
    print(f"      Loaded {len(c_t)} rows from CSV.")

    # ── Step 3: Plot ───────────────────────────────────────────────────────────
    print("\n[3/3] Generating comparison plots ...")
    make_plots(
        py_t, py_x, py_v,
        c_t,  c_x,  c_v,
        params_str=params_str,
        fmt_name=fmt_name,
    )

if __name__ == "__main__":
    main()
