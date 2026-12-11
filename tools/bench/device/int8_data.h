/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// What make_int8_data.c generates into int8_data.c, for int8_bench.c.

#ifndef INT8_DATA_H
#define INT8_DATA_H

#include <stdint.h>
#include "int8_fc.h"

#define INT8_SAMPLES 4   // inputs the board checks its outputs on
#define INT8_INPUTS 784  // at most
#define INT8_OUTPUTS 10

// The model as nn.c's inplace files, float and quantized.
extern const uint8_t int8_model_float[], int8_model_quantized[];
extern const unsigned int8_model_float_size, int8_model_quantized_size;
// The model as int8_fc.h's arrays.
extern const i8_model_t int8_model;
// The desktop's outputs: [float, quantized, symmetric, asymmetric][sample][output].
extern const float int8_expected[4][INT8_SAMPLES][INT8_OUTPUTS];

#endif
