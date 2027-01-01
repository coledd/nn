# Neural Network library
# Copyright (c) 2019-2026 Cole Design and Development, LLC
# https://coledd.com
# SPDX-License-Identifier: Apache-2.0
#
# Figures for examples/anomaly_detection/README.md. The results charts plot
# the numbers the README reports. The real-bearing figure (ims.svg) needs
# the IMS dataset (../predictive_maintenance/README.md, section 5.4) and a
# trained autoencoder, and is made only with --ims: it runs
# `NN_SEED=1 ./ims` on two bearings of test 3, with and without refreshing.
#
#   python3 tools/docs/anomaly_detection.py [--ims DATA_DIR MODEL]

import os
import subprocess
import sys

import numpy as np

import style
from banner import banner
from style import INK, INK_2, MUTED, SERIES, plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "examples", "anomaly_detection"))
OUT = os.path.join(ROOT, "figures")

FAULTS = ["Imbalance", "Misalignment", "Looseness", "Bearing, outer race", "Bearing, inner race", "Gear tooth",
          "Lubrication"]
FROZEN_C, AE_C, PM_C, TREND_C, ISO_C = SERIES[0], SERIES[2], MUTED, SERIES[6], SERIES[1]
TREND_NAME = "Trend alarm (2× own level)"
ISO_NAME = "ISO 10816 alarm (2.8 mm/s)"
F = None  # most of the machines failed before the alarm fired

# Fault severity at the first warning, median of 20 machines: NN_SEED=1
# ./test --refresh 36 --per-day 36 (README, section 5.2), quadratic and
# --exponential.
SEVERITY = {
    "frozen": [0.262, 0.039, 0.017, 0.084, 0.091, 0.091, 0.107],
    "ae": [F, F, F, F, F, F, F],
    "pm": [0.040, 0.024, 0.017, 0.044, 0.045, 0.042, 0.035],
    "trend": [0.192, 0.320, 0.239, 0.837, 0.835, 0.837, 0.838],
    "iso": [0.439, 0.709, 0.472, F, 0.932, F, 0.961],
}
SEVERITY_EXP = {
    "frozen": [0.265, 0.038, 0.017, 0.083, 0.090, 0.088, 0.097],
    "ae": [F, F, F, F, 0.948, 0.799, F],
    "pm": [0.037, 0.022, 0.015, 0.043, 0.044, 0.041, 0.021],
    "trend": [0.194, 0.308, 0.233, 0.837, 0.839, 0.844, 0.850],
    "iso": [0.427, 0.739, 0.515, F, 0.949, F, F],
}

# Section 5.3: one snapshot a day, no refreshing, on the same machines
# (NN_SEED=1 ./test --only FAULT): the autoencoder, predictive maintenance's
# classifier, and the same classifier trained without that fault
# (NN_SEED=1 ./train_classifier FAULT).
HOLDOUT = {
    "ae": [0.107, 0.021, 0.014, 0.055, 0.071, 0.062, 0.054],
    "pm": [0.068, 0.035, 0.026, 0.051, 0.060, 0.057, 0.042],
    "pm_without": [F, F, 0.139, 0.073, 0.087, 0.092, 0.152],
}


def make_banner():
    banner(os.path.join(OUT, "banner.svg"), 9, "Industrial IoT · simulated and real data",
           "Anomaly Detection",
           ["Learning one machine's normal vibration on the sensor",
            "itself, and flagging any change, with no fault data."],
           [("20/20", "machines warned,", "every fault"),
            ("0", "false alarms in", "5,777 healthy days"),
            ("2.5 s", "on-device", "commissioning")],
           ["Autoencoder", "Fine-tuned on the device", "No fault data", "STM32U585 + IIS3DWB", "IMS real bearings"])


def detection_severity():
    """Dots: how far each fault had developed when each alarm fired, at the
    device's real snapshot rate."""
    fig, ax = plt.subplots(figsize=(11, 5.4))
    y = np.arange(len(FAULTS))
    missed = 1.12
    ax.axvspan(1.04, 1.2, color=style.NEUTRAL_MID, lw=0)
    detectors = [("frozen", "Frozen z-score (no fault data)", FROZEN_C),
                 ("ae", "Refreshed autoencoder (no fault data)", AE_C),
                 ("pm", "Classifier trained on these faults", PM_C),
                 ("trend", TREND_NAME, TREND_C), ("iso", ISO_NAME, ISO_C)]
    offsets = np.linspace(-0.24, 0.24, len(detectors))
    for (key, name, color), dy in zip(detectors, offsets):
        xs = [v if v is not None else missed for v in SEVERITY[key]]
        xe = [v if v is not None else missed for v in SEVERITY_EXP[key]]
        ax.scatter(xs, y + dy, s=46, color=color, zorder=3, label=name)
        ax.scatter(xe, y + dy, s=34, facecolor=style.SURFACE, edgecolor=color, lw=1.4, zorder=3)
    for i, v in enumerate(SEVERITY["frozen"]):
        ax.text(v + 0.02, i + offsets[0], f"{v * 100:.0f}%", va="center", fontsize=8.5, color=INK_2)
    ax.scatter([], [], s=34, facecolor=style.SURFACE, edgecolor=INK_2, lw=1.4,
               label="Hollow: exponential fault growth")
    ax.set_yticks(y, FAULTS)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, missed],
                  ["0\nno fault", "0.25", "0.5", "0.75", "1\nfailure", "failed\nfirst"])
    ax.set_xlabel("fault severity when the alarm first warned (median of 20 machines)")
    ax.grid(axis="y", visible=False)
    style.bottom_legend(fig, ax, 3)
    style.save(fig, os.path.join(OUT, "detection.svg"))


def holdout():
    """Bars: the autoencoder against a classifier that has, and one that
    hasn't, seen the fault."""
    fig, ax = plt.subplots(figsize=(11, 5.0))
    y = np.arange(len(FAULTS))
    h = 0.25
    missed = 0.22
    for k, (key, name, color) in enumerate([("ae", "Autoencoder (no fault data)", AE_C),
                                             ("pm", "Classifier trained on all seven faults", PM_C),
                                             ("pm_without", "The same classifier, trained without this fault",
                                              style.RED)]):
        ys = y + (k - 1) * (h + 0.02)
        vals = [v if v is not None else missed for v in HOLDOUT[key]]
        bars = ax.barh(ys, vals, height=h, color=color)
        bars[-1].set_label(name)  # the legend's swatch: a plain bar, even if the first one is hatched
        for yi, v, b in zip(ys, HOLDOUT[key], bars):
            if v is None:
                b.set_hatch("//")
                b.set_facecolor(style.SURFACE)
                b.set_edgecolor(color)
            ax.text((v if v is not None else missed) + 0.003, yi, "never warned" if v is None else f"{v:.3f}",
                    va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, FAULTS)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.26)
    ax.set_xlabel("fault severity when the alarm first warned (median of 20 machines; lower is earlier)")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    style.bottom_legend(fig, ax, 3)
    style.save(fig, os.path.join(OUT, "holdout.svg"))


def ims_trace(exe, model, data_dir, bearing, refresh):
    args = [exe] + (["--refresh", "36"] if refresh else []) + [model, data_dir, "3", str(bearing)]
    out = subprocess.run(args, check=True, capture_output=True, text=True, env=dict(os.environ, NN_SEED="1")).stdout
    rows = []
    for line in out.splitlines():
        f = line.split()
        if len(f) < 8 or not f[0].isdigit() or not f[1].endswith("h"):
            continue
        # snapshot, hours, velocity, "mm/s", AE ratio, group words..., z ratio, frozen ratio, alerts...
        nums = [w for w in f[4:] if w.replace(".", "", 1).isdigit()]
        rows.append((float(f[1][:-1]), float(nums[0]), float(nums[1]), float(nums[2])))
    return np.array(rows)


def ims_figure(data_dir, model):
    """Test 3: a healthy bearing whose vibration drifts, and the bearing
    that failed, with and without refreshing."""
    subprocess.run(["make", "-s", "-C", ROOT, "ims"], check=True)
    exe = os.path.join(ROOT, "ims")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.0), sharex=True)
    for ax, bearing, title in [(axes[0], 4, "Test 3, bearing 4: never failed, but its vibration drifted"),
                               (axes[1], 3, "Test 3, bearing 3: outer-race failure")]:
        plain = ims_trace(exe, model, data_dir, bearing, False)
        fresh = ims_trace(exe, model, data_dir, bearing, True)
        ax.axhline(1.0, color=INK, lw=1.0, ls="--")
        ax.plot(-plain[:, 0], plain[:, 1], color=MUTED, lw=0.9, label="Autoencoder, never refreshed")
        ax.plot(-fresh[:, 0], fresh[:, 1], color=AE_C, lw=0.9, label="Autoencoder, refreshed daily")
        ax.plot(-fresh[:, 0], fresh[:, 3], color=FROZEN_C, lw=0.9, label="Frozen z-score (4× margin)")
        ax.set_yscale("log")
        ax.set_ylim(0.1, 100)
        ax.set_ylabel("score / threshold")
        ax.set_title(title, loc="left")
        ax.text(-plain[0, 0], 1.12, "threshold", fontsize=8.5, color=INK_2, va="bottom")
    axes[1].set_xlabel("hours before the end of the test")
    axes[1].set_xlim(-plain[0, 0], 0)
    ticks = list(range(-1000, 1, 200))
    axes[1].set_xticks(ticks, [str(-t) for t in ticks])
    style.bottom_legend(fig, axes[1], 3)
    style.save(fig, os.path.join(OUT, "ims.svg"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    style.setup()
    make_banner()
    detection_severity()
    holdout()
    args = sys.argv[1:]
    if "--ims" in args:
        i = args.index("--ims")
        ims_figure(os.path.abspath(args[i + 1]), os.path.abspath(args[i + 2]))
    print("wrote", sorted(os.listdir(OUT)))
