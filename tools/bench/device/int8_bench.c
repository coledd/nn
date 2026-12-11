/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// int8_fc.h's prototype on the board, against nn.c: one fully-connected
// MNIST model, its weights in flash, predicted four ways -- nn.c's float
// and quantized models, and the prototype's int8 x int8 with symmetric and
// asymmetric activations. Each first checks it predicts what the desktop
// did, then gives the fastest of several timed runs, in cycles and
// microseconds per call. Accuracy is measured on the desktop, on the whole
// test set: make int8-accuracy. See README.md.

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "bench_models.h"
#include "board.h"
#include "int8_data.h"
#include "nn.h"

#define RUNS 5
#define CALLS 8         // per timed run
#define TOLERANCE 1e-3f // how far from the desktop's outputs the board may predict

static float inputs[INT8_SAMPLES][INT8_INPUTS];
static volatile float sink;

typedef struct {
  const char *name;
  nn_t *nn;           // nn.c's, or NULL for the prototype
  i8_mode_t mode;     // the prototype's
} variant_t;

static float *buf_a, *buf_b;
static uint8_t *buf_q;

static const float *predict(const variant_t *v, const float *in)
{
  return v->nn ? nn_predict(v->nn, (float *)in) : i8_predict(&int8_model, v->mode, in, buf_a, buf_b, buf_q);
}

int main(void)
{
  const uint32_t hz = board_init();
  const int n_in = int8_model.layer[0].inputs;
  for (int k = 0; k < INT8_SAMPLES; k++)
    for (int i = 0; i < n_in; i++)
      inputs[k][i] = bench_input(k, i);
  buf_a = malloc((size_t)int8_model.widest * sizeof(float));
  buf_b = malloc((size_t)int8_model.widest * sizeof(float));
  buf_q = malloc((size_t)int8_model.widest);
  nn_t *fp = nn_load_model_inplace(int8_model_float, int8_model_float_size);
  nn_t *qn = nn_load_model_inplace(int8_model_quantized, int8_model_quantized_size);
  const variant_t variants[4] = {
    {"float (nn.c)", fp, I8_SYMMETRIC},
    {"int8 weights (nn.c quantized)", qn, I8_SYMMETRIC},
    {"int8 x int8, symmetric", NULL, I8_SYMMETRIC},
    {"int8 x int8, asymmetric", NULL, I8_ASYMMETRIC},
  };
  printf("\n# int8 x int8 prototype: %s\n", board_name());
  printf("# %s, %s; the MNIST FC model, weights in flash\n", __VERSION__, BENCH_CFLAGS);
  printf("%-32s %12s %10s %9s  %s\n", "model", "cycles/call", "us/call", "speedup", "outputs");
  if (!fp || !qn || !buf_a || !buf_b || !buf_q) {
    printf("couldn't load the models (out of memory?)\n# done: failed\n");
    return 1;
  }
  // Check and time each, then print: each line's speedup is over nn.c's
  // quantized model.
  uint32_t best[4];
  float worst[4];
  for (int v = 0; v < 4; v++) {
    worst[v] = 0.0f;
    for (int k = 0; k < INT8_SAMPLES; k++) {
      const float *o = predict(&variants[v], inputs[k]);
      for (int j = 0; j < INT8_OUTPUTS; j++)
        worst[v] = fmaxf(worst[v], fabsf(o[j] - int8_expected[v][k][j]));
    }
    best[v] = UINT32_MAX;
    for (int r = 0; r < RUNS; r++) {
      const uint32_t start = board_cycles();
      float acc = 0.0f;
      for (int c = 0; c < CALLS; c++)
        acc += predict(&variants[v], inputs[c % INT8_SAMPLES])[c % INT8_OUTPUTS];
      const uint32_t cycles = (board_cycles() - start) / CALLS;
      sink = acc;
      if (cycles < best[v])
        best[v] = cycles;
    }
  }
  int failures = 0;
  for (int v = 0; v < 4; v++) {
    char result[64];
    if (worst[v] <= TOLERANCE) {
      snprintf(result, sizeof(result), "ok");
    } else {
      snprintf(result, sizeof(result), "MISMATCH: off by %g", (double)worst[v]);
      failures++;
    }
    printf("%-32s", variants[v].name);
    if (best[v] && hz) {
      const uint64_t tenths = (uint64_t)best[v] * 10000000u / hz;
      const uint32_t speedup = (uint32_t)((uint64_t)best[1] * 100 / best[v]); // in hundredths
      printf(" %12lu %8lu.%lu %6lu.%02lux  %s\n", (unsigned long)best[v], (unsigned long)(tenths / 10),
             (unsigned long)(tenths % 10), (unsigned long)(speedup / 100), (unsigned long)(speedup % 100), result);
    } else {
      printf(" %12s %10s %9s  %s\n", "-", "-", "-", result);
    }
  }
  printf("# done: %d of 4 %s\n", failures, failures == 1 ? "failed its check" : "failed their checks");
  return failures != 0;
}
