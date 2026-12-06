/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Writes the fuzzers' starting corpus: small, valid models covering every
// layer type, in float and quantized form, each saved in all three file
// formats. Starting from real models lets the fuzzer reach deep into each
// loader instead of spending its time rediscovering the file headers.
// Usage: make_seeds <ascii-dir> <binary-dir> <inplace-dir>

#include <stdio.h>
#include <stdlib.h>
#include "nn.h"

static nn_t *fc_model(void)
{
  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  nn_add_layer(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  dropout_t dropout = {0.2f};
  nn_add_layer(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &dropout);
  nn_add_layer(nn, LAYER_TYPE_FC, 4, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

static nn_t *cnn_model(void)
{
  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 36, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {6, 6, 1, 2, 3, 1, 1, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  pool_t pool = {6, 6, 2, 2, 2, POOLING_TYPE_MAX, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  cnn_t cnn2 = {3, 3, 2, 2, 2, 1, 0, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &cnn2);
  pool_t pool2 = {2, 2, 2, 2, 1, POOLING_TYPE_AVG, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool2);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static nn_t *recurrent_model(void)
{
  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  nn_add_layer(nn, LAYER_TYPE_RNN, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  nn_add_layer(nn, LAYER_TYPE_LSTM, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  nn_add_layer(nn, LAYER_TYPE_GRU, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static int save_all(nn_t *nn, const char *name, char **dirs)
{
  char path[4096];
  int err = 0;
  snprintf(path, sizeof(path), "%s/%s.txt", dirs[0], name);
  err |= nn_save_model_ascii(nn, path);
  snprintf(path, sizeof(path), "%s/%s.bin", dirs[1], name);
  err |= nn_save_model_binary(nn, path);
  snprintf(path, sizeof(path), "%s/%s.inplace", dirs[2], name);
  err |= nn_save_model_inplace(nn, path);
  return err;
}

int main(int argc, char *argv[])
{
  if (argc != 4) {
    fprintf(stderr, "Usage: %s <ascii-dir> <binary-dir> <inplace-dir>\n", argv[0]);
    return 1;
  }
  char **dirs = argv + 1;
  nn_t *(*builders[])(void) = {fc_model, cnn_model, recurrent_model};
  const char *names[] = {"fc", "cnn", "recurrent"};
  int err = 0;
  for (int i = 0; i < 3; i++) {
    char name[64];
    nn_t *nn = builders[i]();
    if (!nn || nn->depth == 0) {
      fprintf(stderr, "Failed to build the %s model\n", names[i]);
      return 1;
    }
    snprintf(name, sizeof(name), "%s_float", names[i]);
    err |= save_all(nn, name, dirs);
    if (nn_quantize(nn) != NN_ERROR_NONE) {
      fprintf(stderr, "Failed to quantize the %s model\n", names[i]);
      nn_free(nn);
      return 1;
    }
    snprintf(name, sizeof(name), "%s_quantized", names[i]);
    err |= save_all(nn, name, dirs);
    nn_free(nn);
  }
  if (err) {
    fprintf(stderr, "Failed to save a seed model\n");
    return 1;
  }
  return 0;
}
