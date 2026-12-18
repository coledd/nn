# Neural Network library
# Copyright (c) 2019-2026 Cole Design and Development, LLC
# https://coledd.com
# SPDX-License-Identifier: Apache-2.0
#
# Figures for examples/predictive_maintenance/README.md. The vibration
# figures come from the example's own simulator and feature extractor: a
# small C harness (below) is compiled against machine_sim.c,
# vibration_features.c and health_monitor.c and dumps what they compute.
# The results charts plot the numbers the README reports.
#
#   python3 tools/docs/predictive_maintenance.py [model.txt] [--ims DATA_DIR]
#
# The life-of-a-machine figure needs a trained model: the one given, or
# else the README's (NN_SEED=1 ./train), trained in a temporary directory.
# The real-bearing figure (ims.svg) needs the IMS dataset (README, section
# 5.4) and is made only with --ims: it runs `NN_SEED=1 ./ims crossval`.

import os
import subprocess
import sys
import tempfile

import numpy as np

import style
from banner import banner
from style import INK, INK_2, MUTED, SERIES, plt

RED_C = style.RED

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "examples", "predictive_maintenance"))
LIB = os.path.abspath(os.path.join(ROOT, "..", ".."))
OUT = os.path.join(ROOT, "figures")

CONDITIONS = ["HEALTHY", "IMBALANCE", "MISALIGNMENT", "LOOSENESS", "BEARING_OUTER", "BEARING_INNER", "GEAR_TOOTH",
              "LUBRICATION"]
LABELS = ["Healthy", "Imbalance", "Misalignment", "Looseness", "Bearing, outer race", "Bearing, inner race",
          "Gear tooth", "Lubrication"]

HARNESS = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "machine_sim.h"
#include "nn.h"

static float samples[VF_SNAPSHOT_SAMPLES];
static vibration_features_t vf;
static health_monitor_t hm;

/* One snapshot through the feature extractor; writes the frame-averaged
   vibration and envelope power spectra (one line each). */
static void spectra(FILE *f, const machine_t *m, machine_condition_t c, float severity)
{
  float fp[VF_FINGERPRINT_LEN];
  machine_snapshot(m, c, severity, samples);
  vibration_features_init(&vf);
  for (int i = 0; i < VF_FRAMES_PER_SNAPSHOT; i++)
    vibration_features_add_frame(&vf, samples + i * VF_FRAME_LEN);
  for (int k = 0; k < VF_NUM_BINS; k++) fprintf(f, "%g ", vf.spectrum[k] / VF_FRAMES_PER_SNAPSHOT);
  fprintf(f, "\n");
  for (int k = 0; k < VF_NUM_BINS; k++) fprintf(f, "%g ", vf.envelope[k] / VF_FRAMES_PER_SNAPSHOT);
  fprintf(f, "\n");
  vibration_features_finish(&vf, fp);
}

int main(int argc, char **argv)
{
  srand(7);
  machine_t m;
  machine_create(&m);
  char path[512];

  /* Raw acceleration, the first frame of one snapshot per condition. */
  snprintf(path, sizeof(path), "%s/raw.txt", argv[1]);
  FILE *f = fopen(path, "w");
  for (int c = 0; c < CONDITION_COUNT; c++) {
    machine_snapshot(&m, (machine_condition_t)c, 0.5f, samples);
    for (int n = 0; n < VF_FRAME_LEN; n++) fprintf(f, "%g ", samples[n]);
    fprintf(f, "\n");
  }
  fclose(f);

  /* Spectra: healthy, outer-race bearing defect, lubrication, at 0.5. */
  snprintf(path, sizeof(path), "%s/spectra.txt", argv[1]);
  f = fopen(path, "w");
  spectra(f, &m, CONDITION_HEALTHY, 0.0f);
  spectra(f, &m, CONDITION_BEARING_OUTER_RACE, 0.5f);
  spectra(f, &m, CONDITION_LUBRICATION, 0.5f);
  fclose(f);

  /* Fingerprint change from this machine's commissioning baseline, per
     condition at severity 0.5, averaged over 4 snapshots; plus band edges
     and the ISO 10816 velocity. */
  snprintf(path, sizeof(path), "%s/delta.txt", argv[1]);
  f = fopen(path, "w");
  health_monitor_init(&hm, HM_INPUTS_WITH_BASELINE);
  machine_commission(&hm, &m);
  for (int c = 0; c < CONDITION_COUNT; c++) {
    float sum[VF_FINGERPRINT_LEN] = {0}, vel = 0;
    for (int r = 0; r < 4; r++) {
      health_report_t rep;
      machine_observe(&hm, NULL, &m, (machine_condition_t)c, 0.5f, &rep);
      for (int i = 0; i < VF_FINGERPRINT_LEN; i++) sum[i] += rep.model_input[VF_FINGERPRINT_LEN + i] / 4;
      vel += rep.velocity_rms / 4;
    }
    fprintf(f, "%g ", vel);
    for (int i = 0; i < VF_FINGERPRINT_LEN; i++) fprintf(f, "%g ", sum[i]);
    fprintf(f, "\n");
  }
  float bin_hz = VF_SAMPLE_RATE / VF_FRAME_LEN;
  for (int b = 0; b <= VF_SPECTRUM_BANDS; b++) fprintf(f, "%g ", hm.vf.spectrum_edges[b] * bin_hz);
  fprintf(f, "\n");
  for (int b = 0; b <= VF_ENVELOPE_BANDS; b++) fprintf(f, "%g ", hm.vf.envelope_edges[b] * bin_hz);
  fprintf(f, "\n");
  fclose(f);

  /* With a model: follow machines to failure day by day, exactly as
     `monitor <model> <condition> <seed>` does (onset day 25, failure day
     120, quadratic growth). One line per day: severity, ISO velocity,
     model's condition, confidence, alert. */
  if (argc < 3)
    return 0;
  nn_t *nn = nn_load_model(argv[2]);
  if (!nn) { fprintf(stderr, "can't load %s\n", argv[2]); return 1; }
  for (int i = 3; i + 1 < argc; i += 2) {
    machine_condition_t c = (machine_condition_t)atoi(argv[i]);
    srand((unsigned)atoi(argv[i + 1]));
    machine_t mm;
    machine_create(&mm);
    health_monitor_init(&hm, (int)nn->width[0]);
    machine_commission(&hm, &mm);
    snprintf(path, sizeof(path), "%s/life_%d.txt", argv[1], c);
    f = fopen(path, "w");
    for (int day = 1; day <= 120; day++) {
      float sev = fault_severity_on_day(day, 25, 120, FAULT_GROWTH_QUADRATIC);
      health_report_t rep;
      machine_observe(&hm, nn, &mm, c, sev, &rep);
      fprintf(f, "%d %g %g %d %g %d\n", day, sev, rep.velocity_rms, (int)rep.condition, rep.confidence, (int)rep.alert);
    }
    fclose(f);
  }
  nn_free(nn);
  return 0;
}
'''


# The machines the life-of-a-machine figure follows: (condition, seed), as
# `monitor model.txt <condition> <seed>` replays them. Seed 42's inner-race
# run is the one README appendix B prints.
LIFE_MACHINES = [(1, 42), (5, 42)]


def seed1_model(tmp):
    """The README's model: `NN_SEED=1 ./train`, which tools/check_examples
    checks is bit-for-bit reproducible."""
    subprocess.run(["make", "-s", "-C", ROOT, "train"], check=True)
    path = os.path.join(tmp, "model.txt")
    subprocess.run([os.path.join(ROOT, "train"), path], cwd=tmp, check=True, stdout=subprocess.DEVNULL,
                   env=dict(os.environ, NN_SEED="1"))
    return path


def run_harness(tmp, model):
    src = os.path.join(tmp, "harness.c")
    exe = os.path.join(tmp, "harness")
    open(src, "w").write(HARNESS)
    subprocess.run(["cc", "-O2", "-I" + ROOT, "-I" + LIB, src,
                    os.path.join(ROOT, "machine_sim.c"), os.path.join(ROOT, "vibration_features.c"),
                    os.path.join(ROOT, "health_monitor.c"), os.path.join(LIB, "fft.c"), os.path.join(LIB, "nn.c"),
                    "-lm", "-o", exe], check=True)
    args = [exe, tmp, model] + [str(v) for cs in LIFE_MACHINES for v in cs]
    subprocess.run(args, check=True)


def make_banner():
    banner(os.path.join(OUT, "banner.svg"), 7, "Industrial IoT · simulated data",
           "Predictive Maintenance",
           ["Naming the fault developing in a motor and gearbox",
            "from its vibration, months before it fails."],
           [("71–81", "days' median", "warning"),
            ("0", "false alarms in", "5,858 healthy days"),
            ("4.8K", "parameters,", "5.1 KB int8 model")],
           ["Vibration analysis", "FFT + envelope spectrum", "7 fault types", "STM32U585 + IIS3DWB", "FC network"])


def raw_traces(tmp):
    raw = np.loadtxt(os.path.join(tmp, "raw.txt"))
    fs = 26667.0 / 4.0
    n = int(0.25 * fs)
    t = np.arange(n) / fs * 1000
    shown = [0, 1, 4, 7]
    fig, axes = plt.subplots(len(shown), 1, figsize=(11, 5.2), sharex=True)
    scale = max(np.abs(raw[c, :n]).max() for c in shown) * 1.05
    for ax, c in zip(axes, shown):
        ax.plot(t, raw[c, :n], color=INK_2, lw=0.6)
        ax.set_ylim(-scale, scale)
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(ax is axes[-1])
        ax.set_ylabel(LABELS[c], rotation=0, ha="right", va="center", color=INK, fontsize=10)
    axes[-1].set_xlabel("milliseconds")
    axes[-1].set_xlim(0, t[-1])
    fig.subplots_adjust(hspace=0.15)
    style.save(fig, os.path.join(OUT, "raw.svg"))
    return scale


def spectra(tmp):
    lines = np.loadtxt(os.path.join(tmp, "spectra.txt"))
    fs = 26667.0 / 4.0
    f = np.arange(lines.shape[1]) * fs / 4096
    names = [("Healthy", MUTED), ("Bearing, outer race (severity 0.5)", SERIES[0]),
             ("Lubrication (severity 0.5)", SERIES[1])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    band = (f >= 8) & (f <= 500)
    for i, (name, color) in enumerate(names):
        spec, env = lines[2 * i], lines[2 * i + 1]
        db = 10 * np.log10(spec / lines[0].max() + 1e-12)
        axes[0].plot(f, db, color=color, lw=1.0 if i == 0 else 1.2, label=name, alpha=0.95)
        # Each envelope spectrum relative to its own median level: what
        # matters is lines standing out of the floor, not the floor itself.
        envdb = 10 * np.log10(env / np.median(env[band]) + 1e-12)
        axes[1].plot(f[band], envdb[band], color=color, lw=1.0 if i == 0 else 1.4, label=name, alpha=0.95)
    axes[0].set_xscale("log")
    axes[0].set_xlim(8, 3300)
    axes[0].set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1k", "3k"])
    axes[0].set_ylim(-70, 5)
    axes[0].set_ylabel("power, dB relative to the healthy peak")
    axes[0].set_xlabel("frequency, Hz")
    axes[0].set_title("Vibration spectrum", loc="left")
    axes[0].axvspan(1000, 3200, color=style.GRID, alpha=0.5, lw=0)
    axes[0].text(1780, 3, "envelope band", ha="center", va="top", fontsize=8.5, color=MUTED)
    # The outer-race defect frequency, found in the data: the strongest
    # envelope line between 60 and 120 Hz.
    env_b = lines[3]
    win = (f > 60) & (f < 120)
    bpfo = f[win][np.argmax(env_b[win])]
    top = 10 * np.log10(env_b / np.median(env_b[band]))
    for k in (1, 2, 3):
        j = np.argmin(np.abs(f - k * bpfo))
        lab = f"defect frequency {bpfo:.0f} Hz" if k == 1 else f"{k}×"
        axes[1].annotate(lab, (f[j], top[j]), xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=INK_2)
    axes[1].set_xlim(0, 500)
    axes[1].set_ylim(-10, 32)
    axes[1].set_ylabel("dB above the spectrum's median")
    axes[1].set_xlabel("frequency, Hz")
    axes[1].set_title("Envelope spectrum (1–3.2 kHz band)", loc="left")
    fig.subplots_adjust(wspace=0.22)
    style.bottom_legend(fig, axes[0], 3)
    style.save(fig, os.path.join(OUT, "spectra.svg"))


def fingerprint_change(tmp):
    rows = open(os.path.join(tmp, "delta.txt")).read().strip().split("\n")
    data = np.array([[float(v) for v in r.split()] for r in rows[:8]])
    vel, delta = data[:, 0], data[:, 1:]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list(
        "div", [style.BLUE_RAMP[8], style.NEUTRAL_MID, style.RED_RAMP[3], style.RED_RAMP[7]])
    fig, ax = plt.subplots(figsize=(11, 4.0))
    im = ax.imshow(delta, cmap=cmap, vmin=-1, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(8), [f"{l}  ({v:.2f} mm/s)" for l, v in zip(LABELS, vel)], fontsize=9.5)
    ticks = [0, 12, 24, 36, 47, 48, 55, 63]
    ax.set_xticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(47.5, color=style.SURFACE, lw=4)
    ax.text(23.5, 8.0, "vibration spectrum: 48 bands, 8 Hz – 3.2 kHz (log-spaced)", ha="center", va="top",
            fontsize=9, color=INK_2)
    ax.text(55.5, 8.0, "envelope spectrum:\n16 bands, 8–500 Hz", ha="center", va="top", fontsize=9, color=INK_2)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.015)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5, colors=INK_2)
    cb.set_label("change in log10 energy", fontsize=9, color=INK_2)
    del ticks
    style.save(fig, os.path.join(OUT, "fingerprint.svg"))


FAULTS = ["Imbalance", "Misalignment", "Looseness", "Bearing, outer race", "Bearing, inner race", "Gear tooth",
          "Lubrication"]
MODEL_C, TREND_C, ISO_C = SERIES[0], SERIES[6], SERIES[1]
TREND_NAME = "Trend alarm (2× own level)"
ISO_NAME = "ISO 10816 alarm (2.8 mm/s)"

# `NN_SEED=1 ./test model.txt` and `NN_SEED=1 ./test --exponential model.txt`
# (README appendix B). Warning: median days, over the machines each alarm
# warned on, and how many of 20 that was. Severity: median over all 20 at
# the first warning; None = most failed before it warned.
WARN = {"model": [72, 78, 81, 72, 71, 72, 74], "trend": [49, 36, 40, 6, 6, 6, 6],
        "iso": [21, 17, 27, 2, 3, 2, 2]}
WARNED = {"model": [20] * 7, "trend": [20] * 7, "iso": [16, 15, 16, 9, 8, 5, 7]}
SEVERITY = {"model": [0.068, 0.034, 0.029, 0.060, 0.069, 0.064, 0.058],
            "trend": [0.250, 0.408, 0.353, 0.884, 0.892, 0.879, 0.877],
            "iso": [0.707, 0.755, 0.629, None, None, None, None]}
SEVERITY_EXP = {"model": [0.059, 0.030, 0.021, 0.052, 0.063, 0.059, 0.053],
                "trend": [0.260, 0.444, 0.347, 0.948, 0.952, 0.950, 0.951],
                "iso": [0.751, 0.868, 0.705, None, None, None, None]}
CONFUSION = [[215, 1, 0, 0, 0, 0, 0, 0], [1, 184, 0, 0, 0, 0, 0, 0], [0, 0, 189, 0, 0, 0, 0, 0],
             [1, 0, 0, 207, 0, 0, 0, 0], [0, 0, 0, 0, 188, 0, 0, 0], [2, 0, 0, 0, 0, 212, 0, 0],
             [0, 0, 0, 0, 0, 0, 201, 0], [0, 0, 0, 0, 0, 1, 0, 198]]


def warning_time():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(FAULTS))
    h = 0.25
    for k, (key, name, color) in enumerate([("model", "Model", MODEL_C), ("trend", TREND_NAME, TREND_C),
                                             ("iso", ISO_NAME, ISO_C)]):
        ys = y + (k - 1) * (h + 0.02)
        ax.barh(ys, WARN[key], height=h, color=color, label=name)
        for yi, v, w in zip(ys, WARN[key], WARNED[key]):
            note = "" if w == 20 else f"  (warned {w} of 20)"
            ax.text(v + 1, yi, f"{v}{note}", va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, FAULTS)
    ax.invert_yaxis()
    ax.set_xlim(0, 95)
    ax.set_xlabel("median warning before failure, days")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    style.bottom_legend(fig, ax, 3)
    style.save(fig, os.path.join(OUT, "warning.svg"))


def detection_severity():
    """Dumbbells: how far each fault had developed when each alarm fired."""
    fig, ax = plt.subplots(figsize=(11, 5.0))
    y = np.arange(len(FAULTS))
    missed = 1.12
    ax.axvspan(1.04, 1.2, color=style.NEUTRAL_MID, lw=0)
    for i in y:
        pts = [v if v is not None else missed for v in (SEVERITY["model"][i], SEVERITY["iso"][i])]
        ax.plot(pts, [i, i], color=style.GRID, lw=2, zorder=1)
    for key, name, color in [("model", "Model", MODEL_C), ("trend", TREND_NAME, TREND_C), ("iso", ISO_NAME, ISO_C)]:
        xs = [v if v is not None else missed for v in SEVERITY[key]]
        xe = [v if v is not None else missed for v in SEVERITY_EXP[key]]
        ax.scatter(xs, y - 0.12, s=60, color=color, zorder=3, label=name)
        ax.scatter(xe, y + 0.12, s=46, facecolor=style.SURFACE, edgecolor=color, lw=1.5, zorder=3)
    for i, v in enumerate(SEVERITY["model"]):
        ax.text(v + 0.02, i - 0.12, f"{v * 100:.0f}%", va="center", fontsize=8.5, color=INK_2)
    ax.scatter([], [], s=46, facecolor=style.SURFACE, edgecolor=INK_2, lw=1.5, label="Hollow: the same, with exponential fault growth")
    ax.set_yticks(y, FAULTS)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, missed],
                  ["0\nno fault", "0.25", "0.5", "0.75", "1\nfailure", "failed\nfirst"])
    ax.set_xlabel("fault severity when the alarm first warned (median of 20 machines)")
    ax.grid(axis="y", visible=False)
    style.bottom_legend(fig, ax, 4)
    style.save(fig, os.path.join(OUT, "detection.svg"))


def confusion():
    m = np.array(CONFUSION)
    off = m.astype(float).copy()
    np.fill_diagonal(off, np.nan)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", [style.SURFACE] + style.RED_RAMP[1:7])
    cmap.set_bad(style.BLUE_RAMP[1])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.imshow(off, cmap=cmap, vmin=0, vmax=4)
    for a in range(8):
        for p in range(8):
            v = m[a, p]
            if a == p or v:
                ax.text(p, a, f"{v}", ha="center", va="center", fontsize=9, color=INK if a != p else INK_2)
    short = ["Healthy", "Imbalance", "Misalign.", "Looseness", "Outer race", "Inner race", "Gear tooth", "Lubrication"]
    ax.set_xticks(range(8), short, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(8), short, fontsize=9)
    ax.set_xlabel("model says")
    ax.set_ylabel("actual condition")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 8), minor=True)
    ax.set_yticks(np.arange(-0.5, 8), minor=True)
    ax.grid(which="minor", color=style.SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    style.save(fig, os.path.join(OUT, "confusion.svg"))


def first_streak(flags, start=0, streak=3):
    run = 0
    for d in range(start, len(flags)):
        run = run + 1 if flags[d] else 0
        if run >= streak:
            return d
    return None


def life(tmp):
    """One machine per panel, from installation to failure: what the ISO
    velocity, a trend alarm and the model each said, day by day."""
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(11, 7.6))
    gs = fig.add_gridspec(5, 1, height_ratios=[5, 0.45, 1.4, 5, 0.45], hspace=0.08)
    panels = [(fig.add_subplot(gs[0]), fig.add_subplot(gs[1])), (fig.add_subplot(gs[3]), fig.add_subplot(gs[4]))]
    for (ax, strip), (c, seed) in zip(panels, LIFE_MACHINES):
        d = np.loadtxt(os.path.join(tmp, f"life_{c}.txt"))
        day, sev, vel, cond, alert = d[:, 0], d[:, 1], d[:, 2], d[:, 3].astype(int), d[:, 5].astype(int)
        ref = vel[:7].mean()
        trend_day = first_streak(vel >= 2 * ref, start=7)
        iso_day = first_streak(vel >= 2.8)
        model_day = int(np.argmax(alert)) if alert.any() else None
        top = 4.5
        sx = ax.twinx()
        # Behind everything: the model's alert period, then the severity.
        if model_day is not None:
            sx.axvspan(day[model_day] - 0.5, 120.5, color=style.BLUE_RAMP[0], lw=0)
        sx.fill_between(day, sev, color=style.GRID, lw=0, step="mid")
        sx.set_ylim(0, 1.05)
        sx.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
        sx.set_ylabel("fault severity", color=MUTED)
        sx.tick_params(colors=MUTED)
        sx.grid(False)
        for sp in sx.spines.values():
            sp.set_visible(False)
        ax.set_zorder(sx.get_zorder() + 1)
        ax.patch.set_visible(False)
        ax.plot(day, vel, color=INK, lw=1.4)
        ax.axhline(2.8, color=ISO_C, ls="--", lw=1.2)
        ax.text(1.5, 2.8 + 0.08, "ISO alarm, 2.8 mm/s", color=INK_2, fontsize=8.5, va="bottom")
        ax.plot([7.5, 120.5], [2 * ref] * 2, color=TREND_C, ls="--", lw=1.2)
        ax.text(1.5, 2 * ref + 0.08, f"trend alarm, 2× its first week ({2 * ref:.2f} mm/s)", color=INK_2,
                fontsize=8.5, va="bottom")
        marks = [(model_day, MODEL_C, "Model alert"), (trend_day, TREND_C, "Trend alarm"), (iso_day, ISO_C, "ISO alarm")]
        for k, (md, color, name) in enumerate(marks):
            ty = top - 0.3 - 0.32 * k
            ax.plot(3, ty, "o", color=color, ms=6)
            if md is None:
                ax.text(5, ty, f"{name}: never", va="center", fontsize=9, color=INK)
                continue
            ax.plot(day[md], vel[md], "o", color=color, ms=7, zorder=4)
            ax.text(5, ty, f"{name}: day {int(day[md])}, {120 - int(day[md])} days before failure", va="center",
                    fontsize=9, color=INK)
        ax.set_xlim(0.5, 120.5)
        ax.set_ylim(0, top)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_ylabel("ISO velocity, mm/s")
        ax.tick_params(labelbottom=False)
        ax.set_title(f"{LABELS[c]}: develops from day 25, fails on day 120", loc="left")
        # What the model said each day: healthy, the right fault, or another.
        colors = [MUTED if k == 0 else (MODEL_C if k == c else RED_C) for k in cond]
        for start, length, color in style.runs(colors):
            strip.broken_barh([(day[start] - 0.5, length)], (0, 1), color=color, lw=0)
        strip.set_xlim(0.5, 120.5)
        strip.set_ylim(0, 1)
        strip.set_yticks([0.5], ["model says"], fontsize=8.5)
        strip.grid(False)
        for sp in strip.spines.values():
            sp.set_visible(False)
        strip.tick_params(axis="y", length=0)
        strip.set_xticks(range(0, 121, 20))
    panels[-1][1].set_xlabel("day")
    handles = [Patch(color=MUTED, label="Model says healthy"), Patch(color=MODEL_C, label="Model names the fault"),
               Patch(color=RED_C, label="Model names another fault"), Patch(color=style.BLUE_RAMP[0], label="Model alert raised"),
               Patch(color=style.GRID, label="Fault severity")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02), handlelength=1.4)
    style.save(fig, os.path.join(OUT, "life.svg"))


def baseline_value():
    labels = ["Accuracy,\nseverity 0.05–0.10", "Accuracy,\nseverity 0.10–0.20", "Accuracy,\noverall",
              "Diagnosis right\nat first alert"]
    with_b = [94.3, 100.0, 99.62, 134 / 140 * 100]
    without = [61.4, 87.0, 95.81, 130 / 140 * 100]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [2.4, 1]})
    ax = axes[0]
    x = np.arange(len(labels))
    w = 0.22
    for k, (vals, name, color) in enumerate([(with_b, "With baseline (128 inputs)", SERIES[0]),
                                             (without, "Present fingerprint only (64 inputs)", SERIES[2])]):
        xs = x + (k - 0.5) * (w + 0.02)
        ax.bar(xs, vals, width=w, color=color, label=name)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=9, color=INK_2)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_title("Snapshot accuracy and diagnosis", loc="left")
    ax2 = axes[1]
    for k, (v, color) in enumerate([(0, SERIES[0]), (8, SERIES[2])]):
        ax2.bar(k, v, width=0.3, color=color)
        ax2.text(k, v + 0.3, f"{v}", ha="center", fontsize=9, color=INK_2)
    ax2.set_xticks([0, 1], ["with\nbaseline", "present\nonly"], fontsize=9)
    ax2.set_ylim(0, 11)
    ax2.set_yticks([0, 3, 6, 9])
    ax2.set_title("Machines falsely alarmed (of 160)", loc="left")
    fig.subplots_adjust(wspace=0.25)
    style.bottom_legend(fig, ax, 2)
    style.save(fig, os.path.join(OUT, "baseline.svg"))


def ims_timeline(text):
    """Parses `ims score <model> <dir> <test> <bearing>` output."""
    rows = []
    for line in text.splitlines():
        f = line.split()
        if not f or not f[0].isdigit() or "commissioning" in line:
            continue
        k = 5 if f[4] in ("ISO", "TREND") else 4
        rows.append((float(f[1][:-1]), float(f[2]), f[k], "ALERT" in line))
    return rows


IMS_CONDITIONS = {"BEARING_OUTER": "Outer race"}


def ims_figure(data_dir):
    """The two outer-race failures' last week, as the model and the two
    traditional alarms saw them."""
    from matplotlib.patches import Patch
    subprocess.run(["make", "-s", "-C", ROOT, "ims"], check=True)
    exe = os.path.join(ROOT, "ims")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([exe, "crossval", data_dir, os.path.join(tmp, "cv")], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, NN_SEED="1"))
        runs = []
        for test, bearing in [(2, 1), (3, 3)]:
            out = subprocess.run([exe, "score", os.path.join(tmp, f"cv_test{test}.txt"), data_dir, str(test),
                                  str(bearing)], check=True, capture_output=True, text=True).stdout
            runs.append((test, bearing, ims_timeline(out)))
    fig = plt.figure(figsize=(11, 6.6))
    gs = fig.add_gridspec(5, 1, height_ratios=[4, 0.45, 1.3, 4, 0.45], hspace=0.08)
    panels = [(fig.add_subplot(gs[0]), fig.add_subplot(gs[1])), (fig.add_subplot(gs[3]), fig.add_subplot(gs[4]))]
    window = 168
    for (ax, strip), (test, bearing, rows) in zip(panels, runs):
        hours = np.array([r[0] for r in rows])
        vel = np.array([r[1] for r in rows])
        cond = [r[2] for r in rows]
        alert = np.array([r[3] for r in rows])
        ref = vel[:7].mean()  # the trend alarm's reference: the 7 snapshots after the baseline
        show = hours <= window
        # The first alert of the run of alerts that lasts to the end.
        last_quiet = np.where(~alert)[0]
        sustained = last_quiet[-1] + 1 if len(last_quiet) and last_quiet[-1] + 1 < len(rows) else None
        x = -hours[show]
        if sustained is not None:
            ax.axvspan(-hours[sustained], 0, color=style.BLUE_RAMP[0], lw=0)
        ax.plot(x, vel[show], color=INK, lw=1.3)
        ax.axhline(2.8, color=ISO_C, ls="--", lw=1.2)
        ax.text(-window + 2, 2.8 - 0.08, "ISO alarm, 2.8 mm/s: never fired", color=INK_2, fontsize=8.5, va="top")
        ax.axhline(2 * ref, color=TREND_C, ls="--", lw=1.2)
        trend = [i for i in range(2, len(rows)) if all(vel[j] >= 2 * ref for j in range(i - 2, i + 1)) and i >= 11]
        tlabel = f"trend alarm, 2× its early level ({2 * ref:.2f} mm/s): "
        tlabel += f"fired {hours[trend[0]]:.1f} h before the end" if trend else "never fired"
        ax.text(-window + 2, 2 * ref + 0.08, tlabel, color=INK_2, fontsize=8.5, va="bottom")
        if sustained is not None:
            h = hours[sustained]
            ax.plot(-h, vel[sustained], "o", color=MODEL_C, ms=7, zorder=4)
            ax.text(-h - 1.5, 2.15, f"Model alert, held to the end:\n{h:.0f} hours before the end", ha="right",
                    fontsize=9, color=INK)
        ax.set_xlim(-window, 0)
        ax.set_ylim(0, 3.1)
        ax.set_ylabel("ISO velocity, mm/s")
        ax.tick_params(labelbottom=False)
        ax.set_title(f"Test {test}, bearing {bearing}: outer-race failure, last 7 days", loc="left")
        colors = [MUTED if c == "HEALTHY" else (MODEL_C if c == "BEARING_OUTER" else RED_C) for c in cond]
        xs = -hours
        for start, length, color in style.runs(colors):
            lo = xs[start]
            hi = xs[start + length] if start + length < len(xs) else 0
            strip.broken_barh([(lo, hi - lo)], (0, 1), color=color, lw=0)
        strip.set_xlim(-window, 0)
        strip.set_ylim(0, 1)
        strip.set_yticks([0.5], ["model says"], fontsize=8.5)
        strip.grid(False)
        for sp in strip.spines.values():
            sp.set_visible(False)
        strip.tick_params(axis="y", length=0)
        strip.set_xticks(range(-168, 1, 24), [str(-v) for v in range(-168, 1, 24)])
    panels[-1][1].set_xlabel("hours before the end of the test")
    handles = [Patch(color=MUTED, label="Model says healthy"), Patch(color=MODEL_C, label="Model says outer race"),
               Patch(color=RED_C, label="Model says another fault"), Patch(color=style.BLUE_RAMP[0], label="Model alert held")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03), handlelength=1.4)
    style.save(fig, os.path.join(OUT, "ims.svg"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    style.setup()
    make_banner()
    with tempfile.TemporaryDirectory() as tmp:
        # A model for the life-of-a-machine figure: the one given, or the
        # README's seed-1 model, trained here.
        args = sys.argv[1:]
        ims_dir = None
        if "--ims" in args:
            i = args.index("--ims")
            ims_dir = os.path.abspath(args[i + 1])
            del args[i:i + 2]
        model = os.path.abspath(args[0]) if args else seed1_model(tmp)
        run_harness(tmp, model)
        raw_traces(tmp)
        spectra(tmp)
        fingerprint_change(tmp)
        life(tmp)
    warning_time()
    detection_severity()
    confusion()
    baseline_value()
    if ims_dir:
        ims_figure(ims_dir)
    print("wrote", sorted(os.listdir(OUT)))
