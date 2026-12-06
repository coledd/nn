/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

 /*
 * Converts a quantized neural net model into a floating-point neural network.
 */

#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "nn.h"

int main(int argc, char *argv[])
{
  if (argc != 3) {
    fprintf(stderr, "Usage: %s <input_model> <output_model>\n", argv[0]);
    fprintf(stderr, "  input_model:  path to the quantized neural network model (ascii, binary, or inplace)\n");
    fprintf(stderr, "  output_model: path where to save the dequantized model, in the same format as input_model\n");
    return 1;
  }
  const char *input_model = argv[1];
  const char *output_model = argv[2];

  // Load the quantized network in whichever format it's in, noting the
  // format to save the result in. nn_load_model() gives a mutable model even
  // for an inplace file.
  nn_model_format_t format = nn_model_format(input_model);
  nn_t *network = nn_load_model(input_model);
  if (!network) {
    fprintf(stderr, "Failed to load input model: %s\n", input_model);
    return 1;
  }
  // Dequantize the network
  if (!network->quantized) {
    fprintf(stderr, "Network has not been quantized\n");
    nn_free(network);
    return 1;
  }
  if (nn_dequantize(network) != 0) {
    fprintf(stderr, "Failed to dequantize network\n");
    nn_free(network);
    return 1;
  }
  // Save the dequantized network in the same format the input model was in.
  nn_error_t save_err;
  switch (format) {
    case NN_MODEL_FORMAT_ASCII:   save_err = nn_save_model_ascii(network, output_model); break;
    case NN_MODEL_FORMAT_BINARY:  save_err = nn_save_model_binary(network, output_model); break;
    case NN_MODEL_FORMAT_INPLACE: save_err = nn_save_model_inplace(network, output_model); break;
    default:                      save_err = NN_ERROR_INVALID_ARGUMENT; break;
  }
  if (save_err != NN_ERROR_NONE) {
    fprintf(stderr, "Failed to save dequantized model: %s\n", output_model);
    nn_free(network);
    return 1;
  }
  printf("Successfully dequantized model\n");
  printf("  Input:  %s\n", input_model);
  printf("  Output: %s\n", output_model);
  nn_free(network);
  return 0;
}
