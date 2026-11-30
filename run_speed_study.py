"""
run_speed_study.py
==================
Parametric study of the natural gamma-ray logging speed.

One Geant4 run gives the log of the tool standing still (``GammaGeometry.run``,
borehole and fill included). ``gamma_logging.log_at_speed`` then records it
with a moving tool for every speed and every acquisition scenario: counts per
sample, dead time, Poisson noise and the software filter.

Each log is computed twice:
  * with counting noise    -> precision (noise in thick beds);
  * without counting noise -> resolution (thin-bed peaks, boundary shift and
                              width), the systematic effect of the motion and
                              the filter alone.

Outputs (in OUTPUT_DIR, default results/)
-----------------------------------------
* ``speed_study_static.csv``  -- stationary Geant4 log (reused on the next run;
  delete it, or set RERUN_GEANT4, after changing the model or the tool).
* ``speed_study_logs.csv``    -- every recorded log (scenario, speed, noise).
* ``speed_study_metrics.csv`` -- one row per scenario and speed.
* ``speed_study_logs.png``    -- the recorded logs of MAIN_SCENARIO per speed.
* ``speed_study_metrics.png`` -- noise, thin-bed peaks, boundary shift and
  width against speed.

Usage
-----
    GEANT4_DIR=... GAMMALOG_EXE=... python run_speed_study.py

Edit the SETTINGS block for your model, tool and software.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geometry_class.gamma_geometry import GammaGeometry, GammaMedium
from geometry_class.gamma_logging import Acquisition, log_at_speed
from geometry_class.petrophysics import LITHOLOGIES

# ---------------------------------------------------------------------------
# SETTINGS  -- edit here
# ---------------------------------------------------------------------------
OUTPUT_DIR = "results"
RERUN_GEANT4 = False

# Earth model: (top, bottom, lithology from the database). Thick beds give the
# noise and the boundary; the thin clay beds test the resolution.
UNITS = [
    (0.0, 4.0, "Silty sand"),
    (4.0, 7.0, "Clay"),           # thick bed
    (7.0, 9.0, "Silty sand"),
    (9.0, 9.5, "Clay"),           # thin bed, 0.5 m
    (9.5, 11.0, "Silty sand"),
    (11.0, 11.2, "Clay"),         # thin bed, 0.2 m
    (11.2, 15.0, "Gravel"),
]
BOREHOLE_LENGTH = 15.0
BOREHOLE_DIAMETER = 0.15
BACKFILL = GammaMedium("water")

# Tool: Century 9012 (datasheet): NaI 2.2 x 10.2 cm, 41 mm probe, 128.9 cm
# long, sensor offset 101 cm (taken from the top: crystal 0.28 m above the bottom)
TOOL = dict(crystal_diameter=0.022, crystal_length=0.102, tool_diameter=0.041,
            housing_thickness=0.003, housing_below=0.28, housing_above=1.01)
STATION_STEP = 0.05          # Geant4 station spacing (m)
EVENTS = 150_000             # Monte Carlo events per station and nuclide group

# Logging speeds (m/min); Century 9012 recommends 9 m/min (30 ft/min)
SPEEDS = [1.5, 3, 6, 9, 12, 18, 30]

# Acquisition software: common settings, then one scenario per filter
COMMON = dict(sampling="depth", sample_step=0.01, direction="up", dead_time=5e-6)
SCENARIOS = {
    "No filter (1 cm samples)": dict(filter="none"),
    "Running average, 10 cm": dict(filter="running_average", filter_samples=10),
    "Time constant 1 s": dict(filter="time_constant", time_constant=1.0),
}
MAIN_SCENARIO = "Running average, 10 cm"

# Where the metrics are measured (m)
PLATEAUS = {"Silty sand": (1.0, 3.5), "Clay": (4.7, 6.3), "Gravel": (11.8, 13.0)}   # above the filter warm-up at the log bottom
# thin bed: top, bottom, background window (stationary log), peak search window
THIN_BEDS = {"0.5 m clay": (9.0, 9.5, (7.5, 8.5), (8.0, 10.5)),
             "0.2 m clay": (11.0, 11.2, (10.0, 10.7), (10.0, 12.2))}
# boundary: depth, clay plateau, sand plateau (stationary log), search interval
BOUNDARY = (7.0, (5.5, 6.5), (7.5, 8.5), (4.5, 8.8))

COLORS = ["#257de0", "#f47230", "#00b894"]   # categorical slots 1-3
MARKERS = ["o", "s", "^"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


# ---------------------------------------------------------------------------
def stationary_log(path):
    if os.path.isfile(path) and not RERUN_GEANT4:
        print(f"Stationary log: {path} (set RERUN_GEANT4 to recompute)")
        return pd.read_csv(path), float(open(path + ".cal").read())
    layers = []
    for top, bottom, lith in UNITS:
        p = LITHOLOGIES[lith]
        layers.append((top, bottom, GammaMedium(p["gamma_material"], K=p["K"], U=p["U"], Th=p["Th"])))
    gr = GammaGeometry(layers=layers, borehole_length=BOREHOLE_LENGTH, borehole_diameter=BOREHOLE_DIAMETER,
                       backfill=BACKFILL, measuring_spacing=STATION_STEP, events=EVENTS, **TOOL)
    cal = gr.calibrate()["cps_per_api"]
    log = gr.run()
    log.to_csv(path, index=False)
    open(path + ".cal", "w").write(f"{cal:.9g}\n")
    return log, cal


def window(log, a, b, col="cps"):
    d = log[(log.depth >= a) & (log.depth <= b)]
    return d[col].to_numpy(), d


def crossing(log, z_lo, z_hi, level, col):
    """Depth (interpolated) where ``col`` crosses ``level`` between z_lo and z_hi."""
    d = log[(log.depth >= z_lo) & (log.depth <= z_hi)].sort_values("depth")
    z, y = d.depth.to_numpy(), d[col].to_numpy() - level
    i = np.where(np.sign(y[:-1]) != np.sign(y[1:]))[0]
    if not len(i):
        return np.nan
    j = i[0]
    return z[j] - y[j] * (z[j + 1] - z[j]) / (y[j + 1] - y[j])


def boundary_metrics(log, col, static):
    """Depth of the 50 % point and 10-90 % width of the clay-sand boundary.
    The plateau levels come from the stationary log: the filters keep the
    levels, and a lagged log may not have reached them inside the windows."""
    zb, wc, ws, (z0, z1) = BOUNDARY
    hi, lo = window(static, *wc, "GR_api")[0].mean(), window(static, *ws, "GR_api")[0].mean()
    pts = {f: crossing(log, z0, z1, lo + f * (hi - lo), col) for f in (0.1, 0.5, 0.9)}
    return pts[0.5], abs(pts[0.1] - pts[0.9])


def thin_bed_peak(log, col, bed, static):
    """Peak above the background of the stationary log, searched in a window
    wide enough to catch a peak shifted by the filter."""
    top, bottom, base, (z0, z1) = THIN_BEDS[bed]
    background = window(static, *base, "GR_api")[0].mean()
    # 0 = no peak above the background: the bed is not seen
    return max(window(log, z0, z1, col)[0].max() - background, 0.0)


def run_study(static, cal):
    logs, rows = [], []
    s_mid, s_width = boundary_metrics(static, "GR_api", static)
    s_peaks = {b: thin_bed_peak(static, "GR_api", b, static) for b in THIN_BEDS}
    for si, (name, scen) in enumerate(SCENARIOS.items()):
        for vi, v in enumerate(SPEEDS):
            acq = Acquisition(speed=v, seed=1000 * si + vi, **COMMON, **scen)
            noisy = log_at_speed(static, acq, cps_per_api=cal)
            clean = log_at_speed(static, acq, cps_per_api=cal, counting_noise=False)
            row = dict(scenario=name, speed=v, sample_time_s=acq.sample_time,
                       counts_per_m_sand=window(static, *PLATEAUS["Silty sand"])[0].mean() * 60.0 / v)
            for unit, (a, b) in PLATEAUS.items():
                y, d = window(noisy, a, b, "GR_api")
                row[f"noise_{unit}_%"] = 100 * y.std() / y.mean()
                # 1-sigma noise of one sample over the noise-free level (a noisy
                # sample can be zero, so it cannot be the denominator)
                row[f"noise_pred_{unit}_%"] = 100 * d.GR_err.mean() / d.GR_static.mean()
            mid, width = boundary_metrics(clean, "GR_api", static)
            row.update(boundary_shift_m=mid - s_mid, boundary_width_m=width, static_boundary_width_m=s_width)
            for bed in THIN_BEDS:
                row[f"peak_{bed}_%"] = 100 * thin_bed_peak(clean, "GR_api", bed, static) / s_peaks[bed]
            rows.append(row)
            for case, d in (("noisy", noisy), ("noise-free", clean)):
                logs.append(d[["depth", "GR_api", "GR_err", "GR_static", "GR_true"]]
                            .assign(scenario=name, speed=v, case=case))
    return pd.DataFrame(rows), pd.concat(logs, ignore_index=True)


# ---------------------------------------------------------------------------
def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def plot_logs(logs, path):
    d0 = logs[(logs.scenario == MAIN_SCENARIO)]
    fig, axes = plt.subplots(1, len(SPEEDS), figsize=(2.0 * len(SPEEDS) + 1, 8.5), sharey=True, sharex=True)
    for ax, v in zip(axes, SPEEDS):
        noisy = d0[(d0.speed == v) & (d0.case == "noisy")]
        clean = d0[(d0.speed == v) & (d0.case == "noise-free")]
        ax.plot(noisy.GR_true, noisy.depth, color=INK, lw=1.2, ls="--", drawstyle="steps-mid",
                label="True (16K+8U+4Th)")
        ax.plot(noisy.GR_api, noisy.depth, color=COLORS[0], lw=0.5, alpha=0.55, label="Recorded")
        ax.plot(clean.GR_static, clean.depth, color=MUTED, lw=1.2, label="Tool standing still")
        ax.plot(clean.GR_api, clean.depth, color=COLORS[1], lw=1.6, label="Recorded, no counting noise")
        ax.set_title(f"{v:g} m/min", fontsize=10, color=INK)
        ax.set_xlabel("GR (API)", fontsize=8, color=INK)
        style(ax)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Depth (m)", color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"Recorded gamma-ray logs against logging speed  ·  {MAIN_SCENARIO}, logging up",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_metrics(m, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    ax = axes[0, 0]
    for i, name in enumerate(SCENARIOS):
        d = m[m.scenario == name]
        for unit, ls in (("Gravel", "-"), ("Clay", ":")):
            ax.plot(d.speed, d[f"noise_pred_{unit}_%"], color=COLORS[i], ls=ls, lw=2, marker=MARKERS[i], ms=6,
                    label=f"{name}, {unit.lower()}")
    ax.set_title("Precision: counting noise in thick beds", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Noise, 1 sigma (% of reading)", color=INK)
    ax = axes[0, 1]
    for i, name in enumerate(SCENARIOS):
        d = m[m.scenario == name]
        for bed, ls in zip(THIN_BEDS, ("-", ":")):
            ax.plot(d.speed, d[f"peak_{bed}_%"], color=COLORS[i], ls=ls, lw=2, marker=MARKERS[i], ms=6,
                    label=f"{name}, {bed}")
    ax.axhline(100, color=MUTED, lw=1)
    ax.set_title("Resolution: thin-bed peak (100 % = tool standing still)", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Peak above background (%)", color=INK)
    ax = axes[1, 0]
    for i, name in enumerate(SCENARIOS):
        d = m[m.scenario == name]
        ax.plot(d.speed, d.boundary_shift_m * 100, color=COLORS[i], lw=2, marker=MARKERS[i], ms=6, label=name)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_title("Depth shift of the 7 m boundary (negative = shallower)", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Shift (cm)", color=INK)
    ax = axes[1, 1]
    for i, name in enumerate(SCENARIOS):
        d = m[m.scenario == name]
        ax.plot(d.speed, d.boundary_width_m * 100, color=COLORS[i], lw=2, marker=MARKERS[i], ms=6, label=name)
    ax.axhline(m.static_boundary_width_m.iloc[0] * 100, color=MUTED, lw=1)
    ax.annotate("tool standing still", (SPEEDS[-1], m.static_boundary_width_m.iloc[0] * 100),
                textcoords="offset points", xytext=(0, 4), ha="right", fontsize=8, color=MUTED)
    ax.set_title("Width of the 7 m boundary (10-90 %)", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Width (cm)", color=INK)
    for ax in axes.flat:
        style(ax)
        ax.set_xlabel("Logging speed (m/min)", color=INK)
        ax.set_xlim(0, max(SPEEDS) * 1.03)
    axes[0, 0].legend(fontsize=7.5, frameon=False)
    axes[0, 1].legend(fontsize=7.5, frameon=False)
    axes[1, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Gamma-ray logging speed study  ·  Century 9012 (NaI 22 × 102 mm), "
                 f"{BOREHOLE_DIAMETER * 100:g} cm water-filled hole, 1 cm depth samples",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    static, cal = stationary_log(os.path.join(OUTPUT_DIR, "speed_study_static.csv"))
    print(f"Calibration: {cal:.3g} cps/API")
    metrics, logs = run_study(static, cal)
    metrics.to_csv(os.path.join(OUTPUT_DIR, "speed_study_metrics.csv"), index=False)
    logs.to_csv(os.path.join(OUTPUT_DIR, "speed_study_logs.csv"), index=False)
    plot_logs(logs, os.path.join(OUTPUT_DIR, "speed_study_logs.png"))
    plot_metrics(metrics, os.path.join(OUTPUT_DIR, "speed_study_metrics.png"))
    cols = ["scenario", "speed", "noise_pred_Silty sand_%", "noise_Silty sand_%", "noise_pred_Gravel_%",
            "peak_0.5 m clay_%",
            "peak_0.2 m clay_%", "boundary_shift_m", "boundary_width_m"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(metrics[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
