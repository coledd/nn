# Neural Network library
# Copyright (c) 2019-2026 Cole Design and Development, LLC
# https://coledd.com
# SPDX-License-Identifier: Apache-2.0
#
# Figures for examples/fall_detection/README.md. The accelerometer streams
# come from the example's own generator (fall_data.c, compiled here into a
# small harness with a fixed seed); the charts plot the results the README
# reports.
#
#   python3 tools/docs/fall_detection.py [--uci uci_chest.txt]
#
# The real-recordings figure (real.svg) needs the UCI dataset, converted
# by the example's prepare_uci.py (README, appendix A), and is made only
# with --uci.

import os
import subprocess
import tempfile

import numpy as np

import style
from banner import banner
from style import INK, INK_2, MUTED, SERIES, plt

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "fall_detection")
OUT = os.path.join(ROOT, "figures")
MODELS = ["RNN", "GRU", "LSTM"]

# Measured with the shipped code: train_<arch>, then test (50 normal + 50
# fall sequences), both with NN_SEED=1..20, one run per seed in that order.
# Every run detected all 50 falls with no false alarms, so only epochs and
# per-timestep accuracy vary.
RUNS = {
    "RNN": {"epochs": [32, 32, 24, 20, 60, 95, 122, 500, 41, 40, 500, 62, 72, 33, 88, 133, 19, 246, 77, 500],
            "accuracy": [99.44, 100.00, 100.00, 99.31, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00,
                         100.00, 100.00, 100.00, 99.99, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00]},
    "GRU": {"epochs": [112, 227, 112, 40, 79, 144, 500, 192, 139, 48, 438, 62, 95, 129, 139, 57, 117, 68, 120, 195],
            "accuracy": [100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 99.69,
                         100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00, 100.00]},
    "LSTM": {"epochs": [57, 98, 39, 18, 67, 134, 23, 20, 95, 49, 97, 37, 24, 31, 140, 155, 66, 41, 25, 138],
             "accuracy": [99.24, 99.99, 99.97, 98.67, 100.00, 100.00, 99.17, 99.93, 100.00, 99.98,
                          100.00, 99.85, 98.65, 99.89, 99.99, 100.00, 99.96, 100.00, 98.89, 100.00]},
}

# Real recordings (UCI chest sensor), LSTM, NN_SEED=1: the share of each
# activity's recordings that raised an alert. "synthetic": train_lstm's
# model, run through replay. "real": crossval run, each subject scored by
# the model trained without them.
ACTIVITIES = [
    (801, "walking forward"), (802, "walking backward"), (803, "jogging"), (804, "squatting, standing up"),
    (805, "bending 90 degrees"), (806, "picking something up"), (807, "walking with a limp"),
    (808, "stumbling, recovering"), (809, "tripping, walking on"), (810, "coughing or sneezing"),
    (811, "sitting down hard: chair"), (812, "sitting down hard: sofa"), (813, "squatting as if to sit"),
    (814, "sitting down hard: bed"), (815, "lying down on a bed"), (816, "rising from a bed"),
    (901, "forward"), (902, "forward, arms out"), (903, "forward, onto the knees"), (904, "forward, knees, lying"),
    (905, "forward, quick recovery"), (906, "forward, slow recovery"), (907, "forward, ending on right side"),
    (908, "forward, ending on left side"), (909, "backward, ending sitting"), (910, "backward, ending lying"),
    (911, "backward, ending on right side"), (912, "backward, ending on left side"), (913, "sideways, right"),
    (914, "sideways, right, recovering"), (915, "sideways, left"), (916, "sideways, left, recovering"),
    (917, "rolling out of bed"), (918, "off a podium"), (919, "fainting"), (920, "fainting, sliding down a wall"),
]
ALERTED = {
    "synthetic": {801: 14.1, 802: 6.5, 803: 20.7, 804: 100.0, 805: 5.4, 806: 75.0, 807: 6.5, 808: 20.7, 809: 16.3,
                  810: 1.1, 811: 100.0, 812: 100.0, 813: 100.0, 814: 100.0, 815: 100.0, 816: 100.0, 901: 100.0,
                  902: 100.0, 903: 31.9, 904: 100.0, 905: 100.0, 906: 100.0, 907: 100.0, 908: 100.0, 909: 100.0,
                  910: 100.0, 911: 100.0, 912: 100.0, 913: 100.0, 914: 100.0, 915: 100.0, 916: 100.0, 917: 100.0,
                  918: 100.0, 919: 100.0, 920: 100.0},
    "real": {801: 4.3, 802: 1.1, 803: 9.8, 804: 7.8, 805: 3.3, 806: 2.2, 807: 4.3, 808: 7.6, 809: 5.4, 810: 4.3,
             811: 1.1, 812: 8.6, 813: 3.3, 814: 7.5, 815: 11.8, 816: 21.5, 901: 96.7, 902: 93.5, 903: 81.3,
             904: 92.3, 905: 83.5, 906: 92.2, 907: 93.5, 908: 90.1, 909: 98.9, 910: 96.7, 911: 97.8, 912: 96.7,
             913: 94.6, 914: 90.1, 915: 97.8, 916: 92.2, 917: 64.1, 918: 95.7, 919: 97.8, 920: 88.0},
}

HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include "fall_data.h"
int main(void) {
  float w[SEQUENCE_LEN][NUM_AXES], l[SEQUENCE_LEN];
  srand(7);
  generate_normal_sequence(w, l);
  for (int t = 0; t < SEQUENCE_LEN; t++) printf("0 %f %f %f %f\n", w[t][0], w[t][1], w[t][2], l[t]);
  generate_fall_sequence(w, l);
  for (int t = 0; t < SEQUENCE_LEN; t++) printf("1 %f %f %f %f\n", w[t][0], w[t][1], w[t][2], l[t]);
  return 0;
}
"""


def sequences():
    """One normal and one fall sequence from fall_data.c."""
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = os.path.join(tmp, "dump.c"), os.path.join(tmp, "dump")
        open(src, "w").write(HARNESS)
        subprocess.run(["cc", "-O2", "-I", ROOT, src, os.path.join(ROOT, "fall_data.c"), "-lm", "-o", exe], check=True)
        rows = np.loadtxt(subprocess.run([exe], capture_output=True, text=True, check=True).stdout.splitlines())
    return rows[rows[:, 0] == 0][:, 1:], rows[rows[:, 0] == 1][:, 1:]


def make_banner():
    banner(os.path.join(OUT, "banner.svg"), 3, "Wearables · simulated data",
           "Fall Detection",
           ["Watching a live accelerometer stream for the free-fall,",
            "impact and stillness of a fall, with three recurrent layers."],
           [("100%", "falls detected,", "all 60 runs"),
            ("0", "false alarms,", "all 60 runs"),
            ("337", "parameters,", "smallest model")],
           ["3-axis accelerometer", "Synthetic data", "RNN · GRU · LSTM", "150-step windows", "Per-timestep labels"])


def stream_figure():
    normal, fall = sequences()
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True)
    t = np.arange(normal.shape[0])
    for ax, seq, title in [(axes[0], normal, "Normal activity"), (axes[1], fall, "Fall")]:
        mag = np.linalg.norm(seq[:, :3], axis=1)
        onset = np.argmax(seq[:, 3] > 0.5) if seq[:, 3].max() > 0.5 else None
        if onset is not None:
            ax.axvspan(onset, t[-1] + 0.5, color=SERIES[7], alpha=0.07, lw=0)
        for k, name in enumerate(["x", "y", "z"]):
            ax.plot(t, seq[:, k], color=SERIES[k], lw=1.2, label=f"{name} axis")
        ax.plot(t, mag, color=INK, lw=2, label="|a|, magnitude")
        ax.set_ylim(-2.2, 4.6)
        ax.set_yticks([-2, 0, 2, 4], ["−2 g", "0 g", "2 g", "4 g"])
        ax.set_title(title, loc="left")
        if onset is not None:
            dip = onset + np.argmin(mag[onset:onset + 10])
            peak = onset + np.argmax(mag[onset:onset + 12])
            ax.annotate("free fall: |a| near 0 g", (dip, mag[dip]), xytext=(dip - 38, -1.7), fontsize=9.5,
                        color=INK_2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
            ax.annotate("impact", (peak, mag[peak]), xytext=(peak - 28, 3.7), fontsize=9.5, color=INK_2,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
            ax.annotate("stillness at a new\norientation", (peak + 12, mag[peak + 12]), xytext=(peak + 5, 2.4),
                        fontsize=9.5, color=INK_2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axes[1].set_xlabel("timestep")
    axes[1].set_xlim(0, t[-1])
    fig.subplots_adjust(hspace=0.3)
    style.bottom_legend(fig, axes[1], 4)
    style.save(fig, os.path.join(OUT, "stream.svg"))


def runs_figure():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    rng = np.random.default_rng(1)
    panels = [("epochs", "Training epochs before early stopping"),
              ("accuracy", "Per-timestep test accuracy")]
    for ax, (key, title) in zip(axes, panels):
        for i, m in enumerate(MODELS):
            ys = np.array(RUNS[m][key], float)
            xs = i + rng.uniform(-0.14, 0.14, len(ys))
            ax.scatter(xs, ys, s=36, color=SERIES[i], edgecolor=style.SURFACE, linewidth=1.5, zorder=3)
            ax.plot([i - 0.24, i + 0.24], [np.median(ys)] * 2, color=INK, lw=2, zorder=4)
        ax.set_xticks(range(3), MODELS)
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(title, loc="left")
    axes[0].set_yscale("log")
    axes[0].set_ylim(10, 700)
    axes[0].set_yticks([10, 20, 50, 100, 200, 500], ["10", "20", "50", "100", "200", "500"])
    axes[0].minorticks_off()
    axes[0].annotate("500-epoch cap", (0.0, 500), xytext=(0.16, 560), fontsize=8.5, color=INK_2, va="center")
    axes[1].set_ylim(98.5, 100.1)
    axes[1].set_yticks([98.5, 99.0, 99.5, 100.0])
    axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.1f}%")
    fig.subplots_adjust(wspace=0.25)
    style.save(fig, os.path.join(OUT, "runs.svg"))


def activities_figure():
    """Per activity, how often each model alerted on real recordings."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 7.2))
    series = [("synthetic", "Trained on synthetic data", MUTED), ("real", "Trained on real recordings", SERIES[0])]
    groups = [(axes[0], [a for a in ACTIVITIES if a[0] < 900], "Daily activities: % that raised an alert",
               "lower is better"),
              (axes[1], [a for a in ACTIVITIES if a[0] >= 900], "Falls: % detected", "higher is better")]
    for ax, acts, title, note in groups:
        y = np.arange(len(acts))[::-1]
        for k, (key, label, color) in enumerate(series):
            ax.barh(y + (0.2 if k == 0 else -0.2), [ALERTED[key][a] for a, _ in acts], height=0.38, color=color,
                    label=label)
        ax.set_yticks(y, [name for _, name in acts], fontsize=8.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_title(title, loc="left")
        ax.text(1.0, -0.06, note, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK_2)
        ax.set_ylim(-0.7, len(acts) - 0.3)
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(wspace=0.62, bottom=0.1)
    style.save(fig, os.path.join(OUT, "activities.svg"))


def read_recording(path, subject, activity, trial):
    """One recording's samples from prepare_uci.py's output."""
    want = f"recording {subject} {activity} {trial} "
    with open(path) as f:
        for line in f:
            if line.startswith(want):
                n = int(line.split()[-1])
                return np.array([[float(v) for v in next(f).split()] for _ in range(n)])
    raise SystemExit(f"{path}: no recording {subject} {activity} {trial}")


def real_figure(path):
    """The synthetic fall next to a real one, and a real jog: why the
    synthetic test was too easy."""
    seqs = sequences()
    synthetic = np.linalg.norm(seqs[1][:, :3], axis=1)
    fall = np.linalg.norm(read_recording(path, "101", 901, 1), axis=1)
    jog = np.linalg.norm(read_recording(path, "101", 803, 1), axis=1)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    panels = [(synthetic, "Synthetic fall (fall_data.c)", SERIES[0], None),
              (fall, "Real fall: forward, onto the floor", SERIES[1], 25.0),
              (jog, "Real jogging: not a fall", MUTED, 25.0)]
    for ax, (mag, title, color, rate) in zip(axes, panels):
        if rate is None:
            x = np.arange(len(mag))
            ax.set_xlabel("timestep")
        else:
            # The 8 seconds around the largest jolt.
            peak = int(np.argmax(mag))
            lo = max(0, peak - 5 * int(rate))
            mag = mag[lo:lo + 8 * int(rate)]
            x = np.arange(len(mag)) / rate
            ax.set_xlabel("seconds")
        ax.plot(x, mag, color=color, lw=1.6)
        ax.axhline(1.0, color=INK_2, lw=0.8, ls=":")
        low = mag.min()
        ax.axhline(low, color=INK_2, lw=0.8, ls="--")
        ax.text(x[-1], low - 0.08, f"lowest {low:.2f} g", ha="right", va="top", fontsize=8.5, color=INK_2)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("|acceleration|, g")
    axes[0].set_ylim(-0.4, 5.2)
    fig.subplots_adjust(wspace=0.08)
    style.save(fig, os.path.join(OUT, "real.svg"))


if __name__ == "__main__":
    import sys
    os.makedirs(OUT, exist_ok=True)
    style.setup()
    make_banner()
    stream_figure()
    runs_figure()
    activities_figure()
    if "--uci" in sys.argv:
        real_figure(os.path.abspath(sys.argv[sys.argv.index("--uci") + 1]))
    print("wrote", sorted(os.listdir(OUT)))
