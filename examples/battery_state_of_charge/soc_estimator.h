/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The on-device half: the state-of-charge estimate a battery-management
// chip runs once a second.
//
// Each second it takes the cell's terminal voltage, current and case
// temperature (what such a chip measures anyway), scales them to around
// -1..1, and steps a GRU network one timestep. The GRU's hidden state is
// the estimator's memory: everything it has seen of this discharge, kept in
// 32 numbers, from which a small output layer reads the state of charge.
// There's no coulomb counter and no starting value: a freshly reset
// estimator knows nothing, and converges from what the voltage does under
// load.
//
//   soc_estimator_t e;
//   soc_estimator_init(&e, model);        // nn_load_model*() of train.c's
//   every second:
//     float soc = soc_estimator_step(&e, voltage, current, temperature);
//
// The network, from soc_estimator_new():
//
//   Input 3 (voltage, current, temperature, scaled)
//   GRU 32
//   FC 16, GELU
//   Output 1, linear: the state of charge, 0..1

#ifndef SOC_ESTIMATOR_H
#define SOC_ESTIMATOR_H

#include "nn.h"

#define SOC_INPUTS 3
#define SOC_GRU_WIDTH 32
#define SOC_FC_WIDTH 16

// The scaling: (value - offset) / scale.
#define SOC_VOLTAGE_OFFSET 3.7f // V
#define SOC_VOLTAGE_SCALE 0.5f
#define SOC_CURRENT_SCALE 9.0f // A: 3C on the 3 Ah cell
#define SOC_TEMPERATURE_OFFSET 10.0f // degC
#define SOC_TEMPERATURE_SCALE 30.0f

typedef struct {
  nn_t *nn;
} soc_estimator_t;

// A new, untrained network of the shape above (desktop training).
nn_t *soc_estimator_new(void);

// Scales one second's measurements into the network's input.
void soc_estimator_inputs(float voltage, float current, float temperature, float input[SOC_INPUTS]);

// Starts the estimator on a model, with its memory cleared.
void soc_estimator_init(soc_estimator_t *e, nn_t *model);
// Clears its memory, as after a reset.
void soc_estimator_reset(soc_estimator_t *e);
// One second: voltage (V), current (A, negative discharging), case
// temperature (degC). Returns the state of charge, clamped to 0..1.
float soc_estimator_step(soc_estimator_t *e, float voltage, float current, float temperature);

#endif
