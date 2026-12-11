/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "nn.h"

// Activation function names must exactly match the enum in nn.h
static const char *activation_names[] = {
    "NONE",      "LINEAR",  "RELU",         "LEAKY_RELU", "ELU",
    "THRESHOLD", "SIGMOID", "SIGMOID_FAST", "TANH",       "TANH_FAST",
    "GELU",      "SILU",    "SOFTMAX"};

static const char *layer_types[] = {
    [LAYER_TYPE_NONE] = "NONE",       [LAYER_TYPE_FC] = "FC",
    [LAYER_TYPE_CNN] = "CNN",         [LAYER_TYPE_POOL] = "POOL",
    [LAYER_TYPE_LSTM] = "LSTM",       [LAYER_TYPE_GRU] = "GRU",
    [LAYER_TYPE_RNN] = "RNN",         [LAYER_TYPE_INPUT] = "INPUT",
    [LAYER_TYPE_OUTPUT] = "OUTPUT",   [LAYER_TYPE_DROPOUT] = "DROPOUT"};

int main(int argc, char *argv[]) {
  if (argc != 2) {
    fprintf(stderr, "Usage: %s <model-file>\n", argv[0]);
    fprintf(stderr, "  <model-file> : Path to a saved neural-net model (e.g., model.txt)\n");
    return 1;
  }
  const char *model_path = argv[1];
  nn_model_format_t format = nn_model_format(model_path);
  const char *format_name;
  switch (format) {
    case NN_MODEL_FORMAT_ASCII:   format_name = "ASCII"; break;
    case NN_MODEL_FORMAT_BINARY:  format_name = "Binary"; break;
    case NN_MODEL_FORMAT_INPLACE: format_name = "Binary (in-place / zero-copy)"; break;
    default:                      format_name = "Unknown"; break;
  }

  nn_t *network = nn_load_model(model_path);
  if (!network) {
    fprintf(stderr, "Failed to load model: %s\n", model_path);
    return 1;
  }
  printf("Model Format:\t%s\n", format_name);
  printf("Model Version:\t%u.%u.%u.%u\n", (unsigned)network->version_major,
         (unsigned)network->version_minor, (unsigned)network->version_patch,
         (unsigned)network->version_build);
  uint32_t lib_ver = nn_version();
  unsigned lib_major = (lib_ver >> 24) & 0xFF;
  unsigned lib_minor = (lib_ver >> 16) & 0xFF;
  unsigned lib_patch = (lib_ver >> 8) & 0xFF;
  unsigned lib_build = lib_ver & 0xFF;
  printf("NN Lib Version:\t%u.%u.%u.%u\n", lib_major, lib_minor, lib_patch, lib_build);
  if (network->quantized) {
    printf("Model Type:\tQuantized (fixed-point int8)\n");
  } else {
    printf("Model Type:\tFloating-point\n");
  }
  printf("Layer\tType\tWidth\tActivation\n");
  for (int i = 0; i < (int)network->depth; i++) {
    const char *act_name = "UNKNOWN";
    uint8_t act_code = network->activation[i];
    if (act_code < (sizeof(activation_names) / sizeof(activation_names[0]))) {
      act_name = activation_names[act_code];
    }
    const char *type_name = "UNKNOWN";
    uint8_t type_code = network->layer_type[i];
    if (type_code < (sizeof(layer_types) / sizeof(layer_types[0])) && layer_types[type_code]) {
      type_name = layer_types[type_code];
    }
    printf("%d\t%s\t%u\t%s\n", i, type_name, network->width[i], act_name);
  }
  nn_free(network);
  return 0;
}
