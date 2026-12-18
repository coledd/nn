/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MACHINE_SIM_H
#define MACHINE_SIM_H

// Desktop-only vibration simulator, shared by train.c, test.c and
// monitor.c, standing in for an accelerometer bolted to a real machine:
// a 4-pole induction motor on 50Hz mains driving a gearbox (pinion on the
// motor shaft) through 6206 deep-groove ball bearings. It synthesizes raw
// acceleration samples, in g, at VF_SAMPLE_RATE -- exactly what the
// firmware would read from the IIS3DWB after decimation -- so everything
// downstream (vibration_features.[ch], health_monitor.[ch], the model) is
// exercised on the same kind of input it would see on the target.
//
// See train.c's top-of-file comment for why this example simulates its
// data rather than downloading a dataset.
//
// Compiled with MACHINE_IMS_RIG defined (the Makefile's machine_sim_ims.o,
// for train_ims and test_ims), it simulates a different machine instead:
// the bearing test rig of the IMS run-to-failure dataset (see ims.c). It's
// a separate build, not a run-time option, so the default build is the
// same code to the bit as before and the published model still reproduces
// (tools/check_examples; under -Ofast, even code the default never runs
// changes how the compiler rounds the code it does).

#include "health_monitor.h"

#ifdef MACHINE_IMS_RIG
#define MACHINE_DESCRIPTION "IMS bearing test rig: 2000rpm belt-driven shaft, Rexnord ZA-2115 bearings, no gearbox"
#define MACHINE_HAS_GEARBOX 0
#define MACHINE_EXTRA_TONES 4
#else
#define MACHINE_DESCRIPTION "4-pole induction motor on 50Hz mains driving a gearbox, 6206 bearings"
#define MACHINE_HAS_GEARBOX 1
#endif
// Whether this build's machine can develop `c`: without a gearbox, there's
// no CONDITION_GEAR_TOOTH.
#define MACHINE_HAS_CONDITION(c) (MACHINE_HAS_GEARBOX || (c) != CONDITION_GEAR_TOOTH)

// One physical machine, as built and installed: everything about it that
// differs from its siblings off the same production line but stays fixed
// for its whole life. machine_create() randomizes these within realistic
// ranges, so no two simulated machines look alike -- the reason a
// per-machine baseline (see health_monitor.h) is worth having.
typedef struct {
  float slip;               // nominal induction-motor slip at typical load (shaft runs at 25Hz * (1 - slip))
  float amp_1x;             // residual imbalance: 1x running-speed amplitude, g
  float amp_2x;             // residual misalignment: 2x amplitude, g
  float phase_1x, phase_2x;
  float amp_line;           // 2x line-frequency (100Hz) electromagnetic vibration, g
  float amp_mesh;           // gear-mesh tone amplitude, g
  float resonance_hz[2];    // structural resonances excited by impacts and friction
  float resonance_damping[2];
  float resonance_mix;      // how strongly resonance 2 responds relative to resonance 1
  float resonance_noise;    // healthy broadband RMS level in the resonance region, g
  float noise;              // white sensor/process noise RMS, g
  float gain;               // sensor mounting gain (stud vs. magnet vs. adhesive, location)
  float defect_phase;       // shaft angle at which a damaged gear tooth meshes, in revolutions
#ifdef MACHINE_IMS_RIG
  float extra_hz[MACHINE_EXTRA_TONES];  // structural tones not tied to running speed (amplitude 0 if unused)
  float extra_amp[MACHINE_EXTRA_TONES];
  float background_hz, background_damping, background_level; // a third, lower resonance in the healthy floor
  float motor_ratio;        // drive motor speed / shaft speed: the belt's pulley ratio
  float amp_motor;          // the motor's own 1x, as seen at the bearing, g
#endif
} machine_t;

// Builds a new, randomly-varied machine using rand().
void machine_create(machine_t *m);

// Synthesizes VF_SNAPSHOT_SAMPLES acceleration samples (in g) into `out`
// for machine `m` in `condition`, at `severity` from 0 (no fault; ignored
// for CONDITION_HEALTHY) to 1 (on the point of failure). The operating
// point -- load (and so running speed), signal phases, noise -- is
// re-randomized every call, the way two snapshots of a real machine taken
// on different days never match exactly.
void machine_snapshot(const machine_t *m, machine_condition_t condition, float severity, float *out);

// Takes one snapshot of `m` (machine_snapshot()) and runs it through `hm`
// one frame at a time, exactly as firmware would feed the accelerometer's
// frames in, then ends the snapshot with health_monitor_end_snapshot(hm,
// nn, report). Not reentrant (uses one static sample buffer).
void machine_observe(health_monitor_t *hm, nn_t *nn, const machine_t *m, machine_condition_t condition, float severity, health_report_t *report);

// Runs `hm`'s whole commissioning phase against `m` while it's healthy.
void machine_commission(health_monitor_t *hm, const machine_t *m);

// How a fault grows from onset to failure in a simulated run to failure.
// Both start slowly and accelerate, the way wear does once damage starts;
// exponential spends longer near zero and crowds most of the growth into
// the last weeks, the shape of the classic P-F curve. How many days of
// warning any alarm gives depends on this choice; the severity it fires at
// doesn't.
typedef enum {
  FAULT_GROWTH_QUADRATIC,  // x^2
  FAULT_GROWTH_EXPONENTIAL // (e^(5x) - 1) / (e^5 - 1): severity 0.08 halfway, 0.37 at 80%
} fault_growth_t;

// Fault severity on `day` of a simulated run to failure: 0 up to
// `onset_day`, then growing as `growth` to 1 at `failure_day` (x is the
// fraction of the time from onset to failure that has passed).
float fault_severity_on_day(int day, int onset_day, int failure_day, fault_growth_t growth);

// Uniform random float in [lo, hi), from rand().
float sim_uniform(float lo, float hi);

#endif /* MACHINE_SIM_H */
