/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// How accurate int8_fc.h's prototype is, on the desktop: a fully-connected
// MNIST model scored on a test set as float, as nn.c's quantized model
// (int8 weights, float activations), and with its activations quantized
// too, symmetric and asymmetric. Also how often each predicts a different
// digit than nn.c's quantized model does, and by how much its outputs
// differ from that model's.
//
//   int8_fc_accuracy MODEL TEST_CSV

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "data_prep.h"
#include "int8_from_nn.h"

static int argmax(const float *v, int n)
{
  int best = 0;
  for (int j = 1; j < n; j++)
    if (v[j] > v[best])
      best = j;
  return best;
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    fprintf(stderr, "usage: %s MODEL TEST_CSV\n", argv[0]);
    return 1;
  }
  nn_t *fp = nn_load_model(argv[1]), *qn = nn_load_model(argv[1]);
  if (!fp || !qn) {
    fprintf(stderr, "couldn't load %s\n", argv[1]);
    return 1;
  }
  if (!qn->quantized && nn_quantize(qn) != NN_ERROR_NONE) {
    fprintf(stderr, "couldn't quantize %s\n", argv[1]);
    return 1;
  }
  i8_model_t m;
  if (i8_from_nn(qn, &m) != 0)
    return 1;
  const int inputs = (int)qn->width[0], outputs = (int)qn->width[qn->depth - 1];
  data_t *data = data_load(argv[2], inputs, outputs);
  if (!data) {
    fprintf(stderr, "couldn't load %s\n", argv[2]);
    return 1;
  }
  float *a = malloc((size_t)m.widest * sizeof(float)), *b = malloc((size_t)m.widest * sizeof(float));
  uint8_t *q = malloc((size_t)m.widest);
  float *ref = malloc((size_t)outputs * sizeof(float));
  // 0: float, 1: nn.c quantized, 2: symmetric, 3: asymmetric
  int correct[4] = {0}, differ[4] = {0};
  double worst[4] = {0};
  for (int i = 0; i < data->num_rows; i++) {
    const int label = argmax(data->target[i], outputs);
    const float *out = nn_predict(qn, data->input[i]);
    for (int j = 0; j < outputs; j++)
      ref[j] = out[j];
    const int ref_digit = argmax(ref, outputs);
    for (int v = 0; v < 4; v++) {
      if (v == 0 && fp->quantized)
        continue; // the file was already quantized: there's no float model
      const float *o = v == 0 ? nn_predict(fp, data->input[i])
                       : v == 1 ? ref
                                : i8_predict(&m, v == 2 ? I8_SYMMETRIC : I8_ASYMMETRIC, data->input[i], a, b, q);
      const int digit = argmax(o, outputs);
      correct[v] += digit == label;
      differ[v] += digit != ref_digit;
      for (int j = 0; j < outputs; j++)
        worst[v] = fmax(worst[v], fabs((double)o[j] - ref[j]));
    }
  }
  static const char *names[] = {"float (nn.c)", "int8 weights (nn.c quantized)",
                                "int8 x int8, symmetric", "int8 x int8, asymmetric"};
  printf("%-32s %9s %16s %14s\n", "model", "accuracy", "digits changed", "largest change");
  for (int v = 0; v < 4; v++) {
    if (v == 0 && fp->quantized)
      continue;
    printf("%-32s %8.2f%% %16d %14.6f\n", names[v], 100.0 * correct[v] / data->num_rows, differ[v], worst[v]);
  }
  printf("(%d digits; changes are from nn.c's quantized model's predictions and outputs)\n", data->num_rows);
  return 0;
}
