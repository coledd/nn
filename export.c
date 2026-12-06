/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nn.h"

int main(int argc, char *argv[])
{
  if (argc != 3 && argc != 4) {
    fprintf(stderr, "Usage: %s <input_model> <output_model> [--inplace]\n", argv[0]);
    fprintf(stderr, "  input_model:  path to an ascii, binary, or inplace neural network model\n");
    fprintf(stderr, "  output_model: path to the binary model to create\n");
    fprintf(stderr, "  --inplace:    write the zero-copy \"inplace\" format (magic NNP1,\n");
    fprintf(stderr, "                see nn_load_model_inplace() in nn.h) instead of the\n");
    fprintf(stderr, "                regular binary format (magic NNB1)\n");
    return 1;
  }
  bool inplace_out = false;
  if (argc == 4) {
    if (strcmp(argv[3], "--inplace") != 0) {
      fprintf(stderr, "Unknown option: %s\n", argv[3]);
      return 1;
    }
    inplace_out = true;
  }
  const char *model_path = argv[1];

  // Accept any of the three input formats.
  nn_t *network = nn_load_model(model_path);
  if (!network) {
    fprintf(stderr, "Failed to load model: %s\n", model_path);
    return 1;
  }
  nn_error_t err = inplace_out ? nn_save_model_inplace(network, argv[2]) : nn_save_model_binary(network, argv[2]);
  if (err != NN_ERROR_NONE) {
    fprintf(stderr, "Failed to save model: %s\n", argv[2]);
    nn_free(network);
    return 1;
  }
  nn_free(network);
  return 0;
}
