/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The trained example models bench_examples.c times, as make_example_models
// writes them into example_models.c: each one's inplace file, a few rows of
// its test set, and the outputs the desktop predicts for them.

#ifndef EXAMPLE_MODELS_H
#define EXAMPLE_MODELS_H

#include <stdint.h>

typedef struct {
  const char *name;
  const uint8_t *data;   // the inplace file
  uint32_t size;
  const float *inputs;   // rows * frames * frame_inputs
  const float *expected; // rows * outputs: after each row's last frame
  int rows;
  int frame_inputs;      // inputs per nn_predict() call
  int frames;            // calls per row: 1, or a recurrent model's sequence length
  int outputs;
} example_model_t;

extern const example_model_t example_models[];
extern const int example_model_count;

#endif
