/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The industry's standard state-of-charge estimator, for comparison: an
// extended Kalman filter on a one-RC equivalent circuit.
//
// The circuit: the open-circuit voltage (cell_ocv(), from the C/20 test) in
// series with a resistance R0, and a resistance R1 in parallel with a
// capacitance, whose voltage v1 relaxes with time constant tau:
//
//   V = OCV(SOC, T) + R0 * I + v1,  v1' = (R1 * I - v1) / tau
//
// with I negative discharging. Its parameters are fitted per temperature to
// the same training cycles the networks train on (ecm_fit()), and
// interpolated in the cell's measured temperature.
//
// The filter's state is (SOC, v1). Each second it predicts SOC by counting
// the measured current, as coulomb counting does, then corrects it by how
// far the measured voltage is from what the circuit predicts at that SOC.
// How much it trusts each is set by its noise levels (ekf_t's q_soc, q_v1
// and r), which test.c chooses on the validation cycles.

#ifndef EKF_H
#define EKF_H

#include "cell_data.h"

typedef struct {
  float r0[CELL_TEMPERATURES];  // ohm
  float r1[CELL_TEMPERATURES];  // ohm
  float tau[CELL_TEMPERATURES]; // s
} ecm_t;

typedef struct {
  float soc, v1;
  float p[2][2];    // state covariance
  float q_soc, q_v1; // process noise per second (variances)
  float r;          // voltage measurement noise (variance, V^2)
} ekf_t;

// Fits R0, R1 and tau at each temperature to the training cycles (least
// squares for the resistances, a search over tau). Prints them.
void ecm_fit(const cell_data_t *data, const cell_ocv_t *ocv, ecm_t *ecm);

// Starts the filter at `soc`, with standard deviation `soc_sd`.
void ekf_init(ekf_t *f, float soc, float soc_sd, float q_soc, float q_v1, float r);

// One second: measured voltage (V), current (A) and temperature (degC).
// Returns the new estimate of the state of charge.
float ekf_step(ekf_t *f, const ecm_t *ecm, const cell_ocv_t *ocv, float voltage, float current, float temperature);

#endif
