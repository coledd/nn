# Neural Network library
# Copyright (c) 2019-2026 Cole Design and Development, LLC
# https://coledd.com
# SPDX-License-Identifier: Apache-2.0
#
# Figures for examples/battery_state_of_charge/README.md. The temperature
# chart plots the numbers the README reports. The drive-cycle figure
# (trace.svg) needs the LG 18650HG2 dataset and a trained model, and is
# made only with --trace: it runs `NN_SEED=1 ./test --trace` and plots one
# test cycle from it.
#
#   python3 tools/docs/battery_state_of_charge.py [--trace DATA_DIR MODEL]

import csv
import os
import subprocess
import sys
import tempfile

import numpy as np

import style
from banner import banner
from style import INK_2, MUTED, SERIES, plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "examples", "battery_state_of_charge"))
OUT = os.path.join(ROOT, "figures")

NET_C, EKF_C, CC_C = SERIES[0], SERIES[1], MUTED
TEMPERATURES = [-20, -10, 0, 10, 25, 40]

# Field A RMSE (%) on the test cycles by temperature (README, section 5.2):
# NN_SEED=1 ./test on the seed-1 to seed-5 models; the EKF and coulomb
# counting don't depend on the network's seed.
NETWORK = {1: [1.37, 1.14, 0.85, 0.90, 0.91, 0.95],
           2: [1.53, 1.27, 0.89, 0.80, 0.72, 0.79],
           3: [1.37, 1.40, 0.99, 0.74, 0.83, 0.82],
           4: [1.75, 1.30, 0.88, 0.88, 0.94, 1.03],
           5: [1.72, 1.31, 1.07, 0.97, 0.92, 1.34]}
EKF = [3.98, 2.62, 1.73, 1.25, 1.07, 0.95]
COULOMB = [0.93, 1.69, 1.47, 1.77, 2.42, 1.85]
# Section 5.5: seed 1 trained without that temperature (./train --without T).
WITHOUT = {-20: 2.50, 10: 1.15, 40: 2.86}


def make_banner():
    banner(os.path.join(OUT, "banner.svg"), 10, "Energy · real cell data",
           "Battery State of Charge",
           ["Estimating a lithium-ion cell's remaining charge from",
            "its voltage, current and temperature, once a second."],
           [("1.0%", "RMSE with a cheap", "current sensor"),
            ("11 s", "to recover", "after a reset"),
            ("196 µs", "per second", "on the STM32U585")],
           ["GRU", "Backpropagation through time", "Regression", "STM32U585", "LG 18650HG2 drive cycles"])


def by_temperature():
    """Bars: field A RMSE at each temperature, the network (seed 1, with the
    range over seeds 1-5) against the EKF and coulomb counting."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    x = np.arange(len(TEMPERATURES))
    w = 0.26
    seeds = np.array(list(NETWORK.values()))
    net = np.array(NETWORK[1])
    ax.bar(x - w, net, width=w, color=NET_C, label="Network (seed 1; whiskers: seeds 1–5)")
    ax.errorbar(x - w, net, yerr=[net - seeds.min(axis=0), seeds.max(axis=0) - net], fmt="none", ecolor=INK_2,
                elinewidth=1, capsize=3)
    ax.bar(x, EKF, width=w, color=EKF_C, label="Extended Kalman filter")
    ax.bar(x + w, COULOMB, width=w, color=CC_C, label="Coulomb counting")
    held = [TEMPERATURES.index(t) for t in WITHOUT]
    ax.scatter([x[i] - w for i in held], [WITHOUT[TEMPERATURES[i]] for i in held], marker="D", s=40,
               facecolor=style.SURFACE, edgecolor=NET_C, linewidth=1.6, zorder=3,
               label="Network trained without that temperature")
    for xi, v in zip(x, EKF):
        ax.text(xi, v + 0.05, f"{v:.2f}", ha="center", fontsize=8.5, color=INK_2)
    ax.set_xticks(x, [f"{t} °C" for t in TEMPERATURES])
    ax.set_ylabel("state-of-charge RMSE (%)")
    ax.set_ylim(0, 4.4)
    style.bottom_legend(fig, ax, 2)
    style.save(fig, os.path.join(OUT, "temperature.svg"))


def read_trace(path, ambient, cycle):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["ambient"]) != ambient or r["cycle"] != cycle:
                continue
            rows.setdefault((r["condition"], r["method"]), []).append(
                (int(r["second"]), float(r["soc"]), float(r["estimate"])))
    return {k: np.array(v) for k, v in rows.items()}


def trace_figure(data_dir, model):
    """One test cycle (0 degC UDDS), field A and field B: each estimator's
    error, second by second."""
    subprocess.run(["make", "-s", "-C", ROOT, "test"], check=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "trace.csv")
        subprocess.run([os.path.join(ROOT, "test"), "--trace", path, model, data_dir], check=True,
                       capture_output=True, env=dict(os.environ, NN_SEED="1"))
        t = read_trace(path, 0, "UDDS")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), sharex=True)
    for ax, condition, title in [
            (axes[0], "field A", "From rest at full charge, with a current sensor 1% and 50 mA off at most"),
            (axes[1], "field B", "Joining the same discharge partway through, as after a reset")]:
        for method, name, color in [("coulomb", "Coulomb counting", CC_C), ("EKF", "Extended Kalman filter", EKF_C),
                                    ("network", "Network", NET_C)]:
            r = t[(condition, method)]
            ax.plot(r[:, 0] / 3600.0, 100.0 * (r[:, 2] - r[:, 1]), color=color, lw=1.1, label=name)
        ax.axhline(0.0, color=INK_2, lw=0.8)
        ax.set_ylim(-12, 12)
        ax.set_ylabel("estimate − true (% of charge)")
        ax.set_title(title, loc="left")
    axes[1].set_xlabel("hours into the 0 °C UDDS discharge")
    axes[1].set_xlim(0, t[("field A", "network")][-1, 0] / 3600.0)
    style.bottom_legend(fig, axes[1], 3)
    style.save(fig, os.path.join(OUT, "trace.svg"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    style.setup()
    make_banner()
    by_temperature()
    args = sys.argv[1:]
    if "--trace" in args:
        i = args.index("--trace")
        trace_figure(os.path.abspath(args[i + 1]), os.path.abspath(args[i + 2]))
    print("wrote", sorted(os.listdir(OUT)))
