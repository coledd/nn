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

int main(int argc, char *argv[])
{
  if (argc != 3) {
    fprintf(stderr, "Usage: %s <input_model> <output_ascii_model>\n", argv[0]);
    fprintf(stderr, "  input_model:  path to an ascii, binary, or inplace neural network model\n");
    fprintf(stderr, "  output_model: path to the ascii model to create\n");
    return 1;
  }
  const char *model_path = argv[1];

  nn_t *network = nn_load_model(model_path);
  if (!network) {
    fprintf(stderr, "Failed to load model: %s\n", model_path);
    return 1;
  }
  if (nn_save_model_ascii(network, argv[2]) != NN_ERROR_NONE) {
    fprintf(stderr, "Failed to save model: %s\n", argv[2]);
    nn_free(network);
    return 1;
  }
  nn_free(network);
  return 0;
}
