/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// For the desktop programs only: an int8_fc.h model from a quantized
// nn_t's own weights, row scales, and biases.

#ifndef INT8_FROM_NN_H
#define INT8_FROM_NN_H

#include <stdio.h>
#include <stdlib.h>
#include "int8_fc.h"
#include "nn.h"

// Fills m from nn, which must be quantized and fully connected, with
// GELU, NONE, or SOFTMAX activations. Returns 0, or -1 with a message.
// The arrays it allocates last as long as the program.
static int i8_from_nn(const nn_t *nn, i8_model_t *m)
{
  if (!nn->quantized) {
    fprintf(stderr, "i8_from_nn: the model isn't quantized\n");
    return -1;
  }
  i8_layer_t *layer = calloc(nn->depth - 1, sizeof(*layer));
  m->layers = (int)nn->depth - 1;
  m->layer = layer;
  m->widest = (int)nn->width[0];
  for (int l = 1; l < (int)nn->depth; l++) {
    i8_layer_t *L = &layer[l - 1];
    if (nn->layer_type[l] != LAYER_TYPE_FC && nn->layer_type[l] != LAYER_TYPE_OUTPUT) {
      fprintf(stderr, "i8_from_nn: layer %d isn't fully connected\n", l);
      return -1;
    }
    switch (nn->activation[l]) {
      case ACTIVATION_FUNCTION_TYPE_NONE: L->activation = I8_NONE; break;
      case ACTIVATION_FUNCTION_TYPE_GELU: L->activation = I8_GELU; break;
      case ACTIVATION_FUNCTION_TYPE_SOFTMAX: L->activation = I8_SOFTMAX; break;
      default:
        fprintf(stderr, "i8_from_nn: layer %d's activation isn't GELU or softmax\n", l);
        return -1;
    }
    L->inputs = (int)nn->width[l - 1];
    L->outputs = (int)nn->width[l];
    if (L->outputs > m->widest)
      m->widest = L->outputs;
    L->weights = nn->weight_quantized[l];
    L->scale = nn->weight_scale[l];
    float *bias = malloc((size_t)L->outputs * sizeof(float));
    int32_t *row_sum = malloc((size_t)L->outputs * sizeof(int32_t));
    for (int j = 0; j < L->outputs; j++) {
      // As nn.c's quantized FC layer computes the bias.
      bias[j] = (float)nn->bias_quantized[l][j] * nn->bias_scale[l];
      row_sum[j] = 0;
      for (int k = 0; k < L->inputs; k++)
        row_sum[j] += L->weights[(size_t)j * L->inputs + k];
    }
    L->bias = bias;
    L->row_sum = row_sum;
  }
  return 0;
}

#endif
