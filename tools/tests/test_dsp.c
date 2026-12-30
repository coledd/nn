/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Quantized inference on a Cortex-M33, in QEMU, built twice: with the Arm
// DSP extension, where nn.c's quantized CNN layers take two pixels by two
// output channels at a time (NN_CONV_PAIRS) and its FC and recurrent
// layers four rows at a time (NN_ROW_QUADS), and without it (+nodsp),
// where they take one at a time. Both give the same integer sums, so
// the same outputs; `make test` runs both builds, at -Os and at -O2, and
// checks that they print the same lines. (Not at -Ofast: there each
// build's compiler orders the float scaling after the sums its own way,
// so equal sums can round differently in the last bit.)
//
// Each model is built the same way in both (srand() with a fixed seed,
// so the same weights from newlib's rand()), quantized, and run over a
// few timesteps. Every layer's outputs, after every step, are hashed:
// one line per model and step. The shapes put each path's leftovers to
// work: odd numbers of pixels, channels and rows, rows not a multiple of
// 4 long, and layers on both sides of the widths where the 4-row paths
// start.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nn.h"

#define STEPS 4

static void add(nn_t *nn, layer_type_t type, int width, int activation, void *config)
{
  if (nn_add_layer(nn, type, width, activation, config) != NN_ERROR_NONE) {
    printf("could not build a test model\n");
    exit(2);
  }
}

// FC layers 8 rows and wider (four rows at a time) and narrower (one at
// a time), with inputs not a multiple of 4.
static nn_t *fc_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 13, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 10, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  add(nn, LAYER_TYPE_FC, 8, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_FC, 7, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_FC, 33, ACTIVATION_FUNCTION_TYPE_SILU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

// CNN layers with odd and even output widths and channel counts,
// receptive fields of 9 (not a multiple of 4), 8 and 75, padding, and
// stride 2.
static nn_t *cnn_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 9 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t c1 = {9, 7, 1, 5, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &c1);
  cnn_t c2 = {9, 7, 5, 3, 5, 5, 1, 1, 2, 2, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &c2);
  cnn_t c3 = {9, 7, 3, 6, 3, 3, 2, 2, 0, 0, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &c3);
  cnn_t c4 = {4, 3, 6, 4, 2, 2, 1, 1, 0, 0, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &c4);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

// Rectangular CNN layers: a 1-D stack over a row of 30 samples of 2
// channels (1x5 and 1x3 kernels, whose width nn.c makes a constant, and
// 1x7, which it doesn't; stride 2 along the row), then 2-D kernels 3x5
// and 5x3, the second with stride 2 down and 1 along and padding only
// above and below.
static nn_t *cnn_rect_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 30, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t c1 = {1, 30, 2, 5, 1, 5, 1, 1, 0, 2, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &c1);
  cnn_t c2 = {1, 30, 5, 4, 1, 3, 1, 2, 0, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &c2);
  cnn_t c3 = {1, 15, 4, 3, 1, 7, 1, 1, 0, 3, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &c3);
  cnn_t c4 = {3, 15, 1, 4, 3, 5, 1, 1, 1, 2, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &c4);
  cnn_t c5 = {3, 15, 4, 3, 5, 3, 2, 1, 2, 0, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &c5);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

// RNN, LSTM, and GRU, on inputs 8 and wider and narrower, so their
// weights on the inputs and on the previous state each take both paths.
static nn_t *recurrent_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 11, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_RNN, 9, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_LSTM, 6, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_GRU, 10, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_LSTM, 13, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_GRU, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_RNN, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static const struct {
  const char *name;
  nn_t *(*build)(void);
} models[] = {{"fc", fc_model}, {"cnn", cnn_model}, {"cnn rect", cnn_rect_model}, {"recurrent", recurrent_model}};

// FNV-1a over n floats' bits.
static uint32_t hash_floats(uint32_t h, const float *v, uint32_t n)
{
  const unsigned char *b = (const unsigned char *)v;
  for (uint32_t i = 0; i < n * sizeof(float); i++)
    h = (h ^ b[i]) * 16777619u;
  return h;
}

int main(void)
{
  // Which build this is, so `make test` can tell the two apart.
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
  printf("dsp 1\n");
#else
  printf("dsp 0\n");
#endif
  for (unsigned m = 0; m < sizeof(models) / sizeof(models[0]); m++) {
    srand(1 + m);
    nn_t *nn = models[m].build();
    if (nn_quantize(nn) != NN_ERROR_NONE) {
      printf("%s: nn_quantize() failed\n", models[m].name);
      return 1;
    }
    const uint32_t in_w = nn->width[0];
    float *in = malloc(in_w * sizeof(float));
    if (!in)
      return 1;
    nn_reset_state(nn);
    for (int s = 0; s < STEPS; s++) {
      // Inputs in [-2, 2), from a small integer generator, the same on
      // every build.
      uint32_t x = 12345u + 977u * (uint32_t)s + 31u * m;
      for (uint32_t i = 0; i < in_w; i++) {
        x = x * 1103515245u + 12345u;
        in[i] = (float)((x >> 8) & 0xFFFF) / 16384.0f - 2.0f;
      }
      if (!nn_predict(nn, in)) {
        printf("%s: nn_predict() failed\n", models[m].name);
        return 1;
      }
      uint32_t h = 2166136261u;
      for (uint32_t L = 1; L < nn->depth; L++)
        h = hash_floats(h, nn->neuron[L], nn->width[L]);
      printf("%s step %d: %08lx\n", models[m].name, s, (unsigned long)h);
    }
    free(in);
    nn_free(nn);
  }
  return 0;
}
