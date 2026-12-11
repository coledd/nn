/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// See int8_fc.h.

#include <math.h>
#include <string.h>
#include "int8_fc.h"

#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
#include <arm_acle.h>
#define I8_SMLAD 1
#endif

// Rounds v (within -512..512, which covers every use here) to the
// nearest integer, halves up, with one conversion: offset to be positive,
// where truncating rounds down. The C library's lrintf() is a call on the
// Cortex-M, at about 40 cycles.
static inline int round_int(float v)
{
  return (int)(v + 512.5f) - 512;
}

// Quantizes n inputs into q; returns their scale, and their zero point in
// *zp.
static float quantize(const float *x, int n, i8_mode_t mode, uint8_t *q, int *zp)
{
  if (mode == I8_SYMMETRIC) {
    float max = 0.0f;
    for (int k = 0; k < n; k++)
      max = fmaxf(max, fabsf(x[k]));
    const float inv = max > 0.0f ? 127.0f / max : 0.0f;
    for (int k = 0; k < n; k++)
      q[k] = (uint8_t)(int8_t)round_int(x[k] * inv);
    *zp = 0;
    return max / 127.0f;
  }
  // The range always includes 0, so a zero input is exact.
  float lo = 0.0f, hi = 0.0f;
  for (int k = 0; k < n; k++) {
    lo = fminf(lo, x[k]);
    hi = fmaxf(hi, x[k]);
  }
  if (hi <= lo) { // all zero
    memset(q, 0, (size_t)n);
    *zp = 0;
    return 0.0f;
  }
  const float scale = (hi - lo) / 255.0f, inv = 255.0f / (hi - lo);
  const int z = round_int(-lo * inv);
  for (int k = 0; k < n; k++) {
    int v = round_int(x[k] * inv) + z;
    q[k] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
  }
  *zp = z;
  return scale;
}

// The sum of q[k] * w[k], q signed (symmetric) or unsigned (asymmetric).
static int32_t dot(const uint8_t *q, const int8_t *w, int n, int is_unsigned)
{
  int32_t s0 = 0, s1 = 0;
  int k = 0;
#ifdef I8_SMLAD
  // Four at a time: SXTB16 (or UXTB16) widens bytes 0 and 2 of a word to
  // two halfwords, and of the word rotated by 8, bytes 1 and 3; SMLAD
  // multiplies both pairs and adds them. Inputs and weights are split
  // alike, so the pairs line up.
  if (is_unsigned) {
    for (; k + 8 <= n; k += 8) {
      uint32_t a, b, c, d;
      memcpy(&a, q + k, 4);
      memcpy(&b, w + k, 4);
      memcpy(&c, q + k + 4, 4);
      memcpy(&d, w + k + 4, 4);
      s0 = __smlad(__uxtb16(a), __sxtb16(b), s0);
      s0 = __smlad(__uxtb16(__ror(a, 8)), __sxtb16(__ror(b, 8)), s0);
      s1 = __smlad(__uxtb16(c), __sxtb16(d), s1);
      s1 = __smlad(__uxtb16(__ror(c, 8)), __sxtb16(__ror(d, 8)), s1);
    }
  } else {
    for (; k + 8 <= n; k += 8) {
      uint32_t a, b, c, d;
      memcpy(&a, q + k, 4);
      memcpy(&b, w + k, 4);
      memcpy(&c, q + k + 4, 4);
      memcpy(&d, w + k + 4, 4);
      s0 = __smlad(__sxtb16(a), __sxtb16(b), s0);
      s0 = __smlad(__sxtb16(__ror(a, 8)), __sxtb16(__ror(b, 8)), s0);
      s1 = __smlad(__sxtb16(c), __sxtb16(d), s1);
      s1 = __smlad(__sxtb16(__ror(c, 8)), __sxtb16(__ror(d, 8)), s1);
    }
  }
#endif
  if (is_unsigned)
    for (; k < n; k++)
      s0 += (int32_t)q[k] * w[k];
  else
    for (; k < n; k++)
      s0 += (int32_t)(int8_t)q[k] * w[k];
  return s0 + s1;
}

// As nn.c's activation_function_gelu().
static float gelu(float a)
{
  return a * 0.5f * (1.0f + erff(a * 0.70710678118654752440f));
}

const float *i8_predict(const i8_model_t *m, i8_mode_t mode, const float *in, float *a, float *b,
                        uint8_t *q)
{
  const float *x = in;
  float *y = a;
  for (int l = 0; l < m->layers; l++) {
    const i8_layer_t *L = &m->layer[l];
    int zp;
    const float x_scale = quantize(x, L->inputs, mode, q, &zp);
    for (int j = 0; j < L->outputs; j++) {
      int32_t acc = dot(q, L->weights + (size_t)j * L->inputs, L->inputs, mode == I8_ASYMMETRIC);
      acc -= zp * L->row_sum[j]; // sum((q - zp) * w)
      y[j] = (float)acc * (x_scale * L->scale[j]) + L->bias[j];
    }
    if (L->activation == I8_GELU) {
      for (int j = 0; j < L->outputs; j++)
        y[j] = gelu(y[j]);
    } else if (L->activation == I8_SOFTMAX) {
      // As nn.c: subtract the largest first, so expf() can't overflow.
      float max = y[0], sum = 0.0f;
      for (int j = 1; j < L->outputs; j++)
        max = fmaxf(max, y[j]);
      for (int j = 0; j < L->outputs; j++)
        sum += (y[j] = expf(y[j] - max));
      for (int j = 0; j < L->outputs; j++)
        y[j] /= sum;
    }
    x = y;
    y = y == a ? b : a;
  }
  return x;
}
