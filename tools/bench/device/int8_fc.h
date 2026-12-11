/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// A prototype, not part of the library: prediction for a fully-connected
// model with its activations quantized to 8 bits as well as its weights,
// so each dot product is int8 x int8 -- which a Cortex-M33's SMLAD does
// two at a time, where nn.c's quantized models convert every weight to
// float. Its weights, row scales, and biases are a quantized nn_t's
// (nn_quantize()); what's new is quantizing each layer's inputs, once per
// call, with one scale for the layer:
//
//   I8_SYMMETRIC   int8, -127..127, zero at 0: x ~ q * scale
//   I8_ASYMMETRIC  uint8, 0..255, zero at a zero point: x ~ (q - zp) * scale,
//                  so inputs that are never (or barely) negative, like
//                  pixels and GELU outputs, get all 256 levels
//
// The sum of q * w is exact in int32; it's then scaled back to float for
// the bias and the activation, which stay float.

#ifndef INT8_FC_H
#define INT8_FC_H

#include <stdint.h>

typedef enum { I8_SYMMETRIC, I8_ASYMMETRIC } i8_mode_t;
typedef enum { I8_NONE, I8_GELU, I8_SOFTMAX } i8_activation_t;

typedef struct {
  int inputs, outputs;
  const int8_t *weights;   // outputs rows of inputs weights
  const float *scale;      // each row's weight scale
  const float *bias;       // each row's bias, in float
  const int32_t *row_sum;  // each row's sum of weights, for I8_ASYMMETRIC's zero point
  i8_activation_t activation;
} i8_layer_t;

typedef struct {
  int layers; // not counting the input layer
  const i8_layer_t *layer;
  int widest; // the widest layer, inputs included: what i8_predict()'s buffers need
} i8_model_t;

// Predicts outputs for `in`. `a` and `b` hold `widest` floats each, and
// `q` `widest` bytes; the result is in one of `a` or `b`.
const float *i8_predict(const i8_model_t *m, i8_mode_t mode, const float *in, float *a, float *b,
                        uint8_t *q);

#endif
