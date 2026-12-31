# Neural Network library
# Copyright (c) 2019-2026 Cole Design and Development, LLC
# https://coledd.com
# SPDX-License-Identifier: Apache-2.0
#
# Figures for examples/heart_rhythm/README.md. The ECG figure reads record
# 223 of the MIT-BIH Arrhythmia Database (run make in the example first, or
# link the extracted database there as `dataset`); the results chart plots
# the numbers the README reports.
#
#   python3 tools/docs/heart_rhythm.py

import os

import numpy as np

import style
from banner import banner
from style import INK_2, MUTED, REST_GRAY, SERIES, plt

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "heart_rhythm")
OUT = os.path.join(ROOT, "figures")
DATA = os.path.join(ROOT, "dataset")

CLASSES = ["N", "S", "V", "F"]
CLASS_COLORS = {"N": REST_GRAY, "S": SERIES[0], "V": SERIES[1], "F": SERIES[2]}
# WFDB beat codes to AAMI classes (mitdb.c's aami_class()).
AAMI = {1: "N", 2: "N", 3: "N", 11: "N", 34: "N", 4: "S", 7: "S", 8: "S", 9: "S", 5: "V", 10: "V", 6: "F"}

# Section 5: sensitivity and positive predictivity (%) on DS2 after each
# record's first 5 minutes, NN_SEED=s ./test --adapt on the seed-s model,
# seeds 1-5: [shared Se, shared +P, fine-tuned Se, fine-tuned +P].
RESULTS = {
    "S": [[41.57, 27.31, 91.41, 54.31], [38.52, 22.39, 90.98, 54.31], [81.08, 36.36, 90.17, 54.51],
          [79.28, 39.03, 92.47, 54.15], [65.34, 33.09, 93.40, 52.76]],
    "V": [[90.13, 84.29, 95.49, 90.89], [89.61, 83.16, 93.78, 92.50], [88.75, 87.38, 94.86, 89.27],
          [87.37, 87.34, 95.64, 92.54], [91.92, 86.81, 93.70, 93.29]],
    "F": [[23.96, 30.26, 64.58, 52.84], [29.51, 25.99, 67.01, 58.66], [27.78, 25.64, 59.38, 60.00],
          [18.06, 16.61, 62.50, 43.90], [30.56, 14.57, 57.64, 41.92]],
}


def make_banner():
    banner(os.path.join(OUT, "banner.svg"), 11, "Embedded health · real patient data",
           "Heart Rhythm Monitor",
           ["Labelling every heartbeat of a single-lead ECG,",
            "fine-tuned to each wearer on the device."],
           [("95%", "of V beats caught,", "fine-tuned on-device"),
            ("91%", "of S beats caught,", "up from 42%"),
            ("5.2 ms", "per beat on", "the STM32U585")],
           ["1-D CNN", "MIT-BIH Arrhythmia Database", "AAMI EC57", "STM32U585", "On-device fine-tuning"])


def read_record(rec):
    """The MLII lead (millivolts) and the AAMI-class beats of one record."""
    lines = open(os.path.join(DATA, f"{rec}.hea")).read().split("\n")
    lead = next(i for i, l in enumerate(lines[1:3]) if l.split()[-1] == "MLII")
    raw = np.fromfile(os.path.join(DATA, f"{rec}.dat"), dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    if lead == 0:
        v = raw[:, 0] | ((raw[:, 1] & 0x0F) << 8)
    else:
        v = raw[:, 2] | ((raw[:, 1] & 0xF0) << 4)
    v = np.where(v & 0x800, v - 0x1000, v)
    mv = (v - 1024) / 200.0
    b = np.fromfile(os.path.join(DATA, f"{rec}.atr"), dtype=np.uint8)
    t, i, beats = 0, 0, []
    while i + 1 < len(b):
        w = int(b[i]) | int(b[i + 1]) << 8
        i += 2
        code, step = w >> 10, w & 0x3FF
        if code == 0 and step == 0:
            break
        if code == 59:
            t += (int(b[i]) | int(b[i + 1]) << 8) << 16 | (int(b[i + 2]) | int(b[i + 3]) << 8)
            i += 4
        elif code == 63:
            i += (step + 1) & ~1
        elif code < 59:
            t += step
            if code in AAMI:
                beats.append((t, AAMI[code]))
    return mv, beats


def running_median(x, n):
    pad = np.pad(x, n // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, n), axis=1)


def clean(mv):
    """The monitor's front end, offline: halve the rate, then subtract the
    600 ms median of the 200 ms median."""
    x = mv[: len(mv) // 2 * 2].reshape(-1, 2).mean(axis=1)
    return x - running_median(running_median(x, 37), 109)


def ecg_figure():
    """Record 223: a strip with the cardiologists' labels, and the wearer's
    usual beat against an S and a V beat, with their differences."""
    mv, beats = read_record("223")
    start, seconds = 55.85, 9.0
    s0, s1 = int(start * 360), int((start + seconds) * 360)
    x = clean(mv[: 130 * 360])
    t = np.arange(len(x)) / 180.0
    fig = plt.figure(figsize=(11, 6.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.45, wspace=0.18)
    ax = fig.add_subplot(grid[0, :])
    k0, k1 = s0 // 2, s1 // 2
    ax.plot(t[k0:k1] - start, x[k0:k1], color=INK_2, lw=1.0)
    top = x[k0:k1].max()
    for s, c in beats:
        if s0 <= s < s1:
            ax.text(s / 360.0 - start, top + 0.25, c, ha="center", fontsize=11, fontweight=600, color=CLASS_COLORS[c] if c != "N" else MUTED)
    ax.set_xlim(0, seconds)
    ax.set_ylim(x[k0:k1].min() - 0.2, top + 0.6)
    ax.set_xlabel("seconds")
    ax.set_ylabel("mV (baseline removed)")
    ax.set_title("Record 223, lead MLII, labelled beat by beat by two cardiologists", loc="left")

    # The usual beat: the mean of the first 2 minutes' normal beats.
    before, after = 45, 81
    win = lambda s: x[s // 2 - before: s // 2 + after]
    normal = [win(s) for s, c in beats if c == "N" and 360 < s < 120 * 360]
    usual = np.mean(normal, axis=0)
    example = {c: next(win(s) for s, cc in beats if cc == c and s0 <= s < s1) for c in ("S", "V")}
    w = (np.arange(-before, after)) / 180.0 * 1000.0
    a1 = fig.add_subplot(grid[1, 0])
    a1.plot(w, usual, color=REST_GRAY, lw=3, label="usual beat (template)")
    for c in ("S", "V"):
        a1.plot(w, example[c], color=CLASS_COLORS[c], lw=1.4, label=f"{c} beat")
    a1.set_title("The beat's shape", loc="left")
    a1.set_xlabel("ms from the R peak")
    a1.set_ylabel("mV")
    a1.legend(frameon=False, fontsize=9, loc="upper right")
    a2 = fig.add_subplot(grid[1, 1], sharey=a1)
    for c in ("S", "V"):
        a2.plot(w, example[c] - usual, color=CLASS_COLORS[c], lw=1.4, label=f"{c} beat − template")
    a2.axhline(0, color=MUTED, lw=0.8)
    a2.set_title("Its difference from the usual beat", loc="left")
    a2.set_xlabel("ms from the R peak")
    a2.legend(frameon=False, fontsize=9, loc="upper right")
    style.save(fig, os.path.join(OUT, "ecg.svg"))


def results_chart():
    """Bars: sensitivity and positive predictivity per ectopic class, shared
    model against fine-tuned (seed 1; whiskers: seeds 1-5)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, j, title in [(axes[0], 0, "Sensitivity: the class's beats it caught"),
                         (axes[1], 1, "Positive predictivity: its calls that were right")]:
        x = np.arange(3)
        for k, (offset, name, color) in enumerate([(-0.19, "Shared model (seed 1; whiskers: seeds 1–5)", MUTED), (0.19, "Fine-tuned on the wearer's first 5 minutes", SERIES[0])]):
            vals = np.array([[r[2 * k + j] for r in RESULTS[c]] for c in ("S", "V", "F")])
            mid = vals[:, 0]
            ax.bar(x + offset, mid, width=0.36, color=color, label=name)
            ax.errorbar(x + offset, mid, yerr=[mid - vals.min(axis=1), vals.max(axis=1) - mid], fmt="none",
                        ecolor=INK_2, elinewidth=1, capsize=3)
            for xi, v in zip(x + offset, mid):
                ax.text(xi, 2, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color="white" if k else INK_2)
        ax.set_xticks(x, ["S (supraventricular)", "V (ventricular)", "F (fusion)"])
        ax.set_ylim(0, 100)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("% (DS2, minutes 5–30)")
    style.bottom_legend(fig, axes[0], 2)
    style.save(fig, os.path.join(OUT, "results.svg"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    style.setup()
    make_banner()
    ecg_figure()
    results_chart()
    print("wrote", sorted(os.listdir(OUT)))
