/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef MODEL_DATA_H
#define MODEL_DATA_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

// The fall detector, in the inplace format (model_data.c, made by
// embed_model), and the check the firmware runs at boot: the output after
// MODEL_CHECK_STEPS samples of model_check_input(), as the desktop
// computed it.
extern const uint8_t model_data[];
extern const size_t model_size;
extern const float model_check_expected;

#define MODEL_CHECK_STEPS 64

// A fixed, made-up sequence: a slow swing with a jolt in the middle.
static inline void model_check_input(int t, float x[3])
{
  x[0] = 0.3f * sinf(0.2f * (float)t);
  x[1] = 0.2f * cosf(0.13f * (float)t);
  x[2] = 1.0f + (t == 32 ? 2.5f : 0.0f) - 0.1f * sinf(0.07f * (float)t);
}

#endif
