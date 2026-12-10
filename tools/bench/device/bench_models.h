/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The device benchmark's models, as inplace-format byte arrays in flash,
// written by make_models (models.c), with the inputs both sides feed them
// and the outputs the desktop predicts from those.

#ifndef BENCH_MODELS_H
#define BENCH_MODELS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#define BENCH_SEQUENCE 16 // timesteps per recurrent sequence
#define BENCH_SAMPLES 16  // distinct inputs cycled through
#define BENCH_MAX_OUT 10

typedef struct {
  const char *name;        // "fc", "fc quantized", ...
  const uint8_t *data;     // the inplace file
  uint32_t size;
  bool recurrent;          // inputs are timesteps of a sequence
  int inputs, outputs;
  // What the desktop predicts for input 0 (for a recurrent model, after
  // inputs 0 to BENCH_SEQUENCE - 1 from a reset state).
  float expected[BENCH_MAX_OUT];
} bench_model_t;

extern const bench_model_t bench_models[];
extern const int bench_model_count;

// Input i of sample k, the same on both sides.
static inline float bench_input(int k, int i)
{
  return 0.5f + 0.5f * sinf(0.37f * (float)i + 1.9f * (float)k);
}

#endif
