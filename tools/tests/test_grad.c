/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Gradients: what training computes, against finite differences.
//
// One plain SGD step changes every weight and bias by rate * -dE/dw, where
// E is the error nn_error() reports (half the squared error summed over the
// outputs, or cross-entropy for a softmax output). So each parameter's
// change, divided by the rate, is the library's gradient. Each is compared
// with a central difference of nn_error(), perturbing that one parameter by
// +-h. nn.c is built with its usual -Ofast, in float, so the two agree to a
// relative tolerance, not exactly.
//
// 1. Every layer type that trains (FC with every activation, softmax with
//    cross-entropy, CNN with padding and stride, MIN, MAX and AVG
//    POOL of several sizes and strides, RNN, LSTM, GRU) on one sample, starting from a reset state,
//    including each layer's gradient into the layer below: a strided CNN
//    over another, and every pair of recurrent layers, one over the other.
// 2. Full backpropagation through time: with nn_set_bptt_depth() and
//    nn_set_batch_size() both set to a sequence's length, the one update
//    at its end must be the gradient of the whole sequence's error,
//    averaged over its timesteps, for RNN, LSTM, and GRU. And truncated
//    BPTT, a depth shorter than the sequence, where each timestep's
//    gradient reaches back only depth - 1 timesteps: it must be the
//    gradient of each timestep's error as computed from the true hidden
//    state depth timesteps earlier, held fixed.
// 3. Mini-batches: a batch of the same sample twice must update exactly as
//    one sample does, and so must one sample flushed with nn_train_flush().
// 4. Gradient clipping: with nn_set_gradient_clip() below an update's
//    length, the update must be the unclipped one scaled to that length;
//    above it, the unclipped one exactly. One sample at a time (including
//    a timestep with BPTT history) and mini-batched, over CNN, FC and the
//    three recurrent layers.

#include <math.h>
#include "nn.h"
#include "test.h"

#define H 5e-3f       // finite-difference step
#define REL_TOL 0.02f // relative tolerance
#define ABS_TOL 2e-4f // floor, for gradients near 0
#define MAX_STEPS 4   // timesteps in a sequence

static void add(nn_t *nn, layer_type_t type, int width, int activation, void *config)
{
  if (nn_add_layer(nn, type, width, activation, config) != NN_ERROR_NONE) {
    printf("could not build a test model (layer type %d, activation %d)\n", (int)type, activation);
    exit(2);
  }
}

// Layer L's weight and bias counts, as nn.c's nn_layer_shape() has them.
static void shape(const nn_t *nn, int L, size_t *weights, size_t *biases)
{
  const size_t w = nn->width[L], prev = nn->width[L - 1];
  switch (nn->layer_type[L]) {
    case LAYER_TYPE_CNN: {
      const cnn_t *c = nn->config[L];
      *weights = (size_t)c->out_channels * c->in_channels * c->kernel_h * c->kernel_w;
      *biases = c->out_channels;
      break;
    }
    case LAYER_TYPE_RNN:
      *weights = w * (prev + w);
      *biases = w;
      break;
    case LAYER_TYPE_LSTM:
      *weights = 4 * w * (prev + w);
      *biases = 4 * w;
      break;
    case LAYER_TYPE_GRU:
      *weights = 3 * w * (prev + w);
      *biases = 3 * w;
      break;
    case LAYER_TYPE_POOL:
    case LAYER_TYPE_DROPOUT:
      *weights = *biases = 0;
      break;
    default:
      *weights = w * prev;
      *biases = w;
  }
}

// Layer L's weights per row: the previous layer's width, plus, for a
// recurrent layer, its own (the previous layer's units come first).
static size_t row_len(const nn_t *nn, int L)
{
  const layer_type_t t = nn->layer_type[L];
  const bool recurrent = t == LAYER_TYPE_RNN || t == LAYER_TYPE_LSTM || t == LAYER_TYPE_GRU;
  return nn->width[L - 1] + (recurrent ? nn->width[L] : 0);
}

// A sequence of `steps` inputs and targets for nn, fixed by `seed`.
typedef struct {
  int steps;
  float in[MAX_STEPS][128], target[MAX_STEPS][8];
} sequence_t;

static sequence_t make_sequence(const nn_t *nn, int steps, int seed, bool one_hot)
{
  sequence_t s;
  memset(&s, 0, sizeof(s));
  s.steps = steps;
  const int in_w = (int)nn->width[0], out_w = (int)nn->width[nn->depth - 1];
  if (steps > MAX_STEPS || in_w > (int)(sizeof(s.in[0]) / sizeof(float)) ||
      out_w > (int)(sizeof(s.target[0]) / sizeof(float))) {
    printf("a test model is too big for sequence_t\n");
    exit(2);
  }
  for (int t = 0; t < steps; t++) {
    for (int i = 0; i < in_w; i++)
      s.in[t][i] = 0.8f * sinf(1.7f * (float)(i + 1) + 2.3f * (float)(t + seed));
    for (int j = 0; j < out_w; j++)
      s.target[t][j] = one_hot ? (j == (t + seed) % out_w ? 1.0f : 0.0f) : 0.5f + 0.4f * cosf((float)(3 * j + t + seed));
  }
  return s;
}

// The sequence's total error, from a reset state.
static double sequence_error(nn_t *nn, sequence_t *s)
{
  nn_reset_state(nn);
  double e = 0.0;
  for (int t = 0; t < s->steps; t++)
    e += nn_error(nn, s->in[t], s->target[t]);
  return e;
}

// Every parameter of every layer, as one flat list of pointers, so each
// can be perturbed in turn.
typedef struct {
  float *p;
  int layer;
  bool bias;
  float *m1, *m2; // its optimizer moments, or NULL where it has none
} param_t;

static int list_params(nn_t *nn, param_t *out, int max)
{
  int n = 0;
  for (int L = 1; L < (int)nn->depth; L++) {
    size_t nw, nb;
    shape(nn, L, &nw, &nb);
    float *wm1 = nn->weight_moment1 ? nn->weight_moment1[L] : NULL;
    float *wm2 = nn->weight_moment2 ? nn->weight_moment2[L] : NULL;
    float *bm1 = nn->bias_moment1 ? nn->bias_moment1[L] : NULL;
    float *bm2 = nn->bias_moment2 ? nn->bias_moment2[L] : NULL;
    for (size_t i = 0; i < nw && n < max; i++)
      out[n++] = (param_t){&nn->weight[L][i], L, false, wm1 ? wm1 + i : NULL, wm2 ? wm2 + i : NULL};
    for (size_t i = 0; i < nb && n < max; i++)
      out[n++] = (param_t){&nn->bias[L][i], L, true, bm1 ? bm1 + i : NULL, bm2 ? bm2 + i : NULL};
  }
  return n;
}

#define MAX_PARAMS 4096

// The worst agreement seen, per layer and kind (weights, biases), between
// the library's gradients and finite differences.
static struct {
  bool seen;
  float excess; // > 1 fails
  int at;
  float lib, fd;
} worst[16][2];

static void worst_reset(void)
{
  memset(worst, 0, sizeof(worst));
}

static void worst_add(int layer, bool bias, int at, float lib, float fd)
{
  const float tol = ABS_TOL + REL_TOL * fmaxf(fabsf(fd), fabsf(lib));
  const float excess = fabsf(fd - lib) / tol;
  if (layer < 16 && (!worst[layer][bias].seen || excess > worst[layer][bias].excess)) {
    worst[layer][bias].seen = true;
    worst[layer][bias].excess = excess;
    worst[layer][bias].at = at;
    worst[layer][bias].lib = lib;
    worst[layer][bias].fd = fd;
  }
}

// One check per layer and kind, named after nn's layers.
static void worst_report(const char *what, const nn_t *nn)
{
  for (int L = 1; L < (int)nn->depth && L < 16; L++)
    for (int k = 0; k < 2; k++)
      if (worst[L][k].seen)
        CHECK(worst[L][k].excess <= 1.0f,
              "%s: layer %d (type %d) %s: parameter %d's gradient is %g, finite differences say %g", what, L,
              (int)nn->layer_type[L], k ? "bias" : "weight", worst[L][k].at, (double)worst[L][k].lib,
              (double)worst[L][k].fd);
}

// The finite-difference gradient of the sequence's error with respect to
// *p, averaged over its timesteps.
static float fd_gradient(nn_t *nn, sequence_t *s, float *p)
{
  const float saved = *p;
  *p = saved + H;
  const double up = sequence_error(nn, s);
  *p = saved - H;
  const double down = sequence_error(nn, s);
  *p = saved;
  return (float)((up - down) / (2.0 * H) / s->steps);
}

// Trains nn on the sequence as one update (batch_size == steps, bptt_depth
// == steps), stores each of its n parameters' update in lib[] (rate 1, so
// -dE/dw, averaged over the batch), and puts the weights back. If masks
// isn't NULL, also copies each DROPOUT layer's mask (the multiplier each
// unit got: 0, or 1/(1 - rate)) to masks[layer], and checks it stayed the
// same for the whole sequence.
#define MAX_WIDTH 256
static bool train_update(const char *what, nn_t *nn, sequence_t *s, param_t *params, int n, float *lib,
                         float (*masks)[MAX_WIDTH])
{
  static float before[MAX_PARAMS];
  for (int i = 0; i < n; i++)
    before[i] = *params[i].p;
  if (s->steps > 1) {
    CHECK(nn_set_batch_size(nn, s->steps) == NN_ERROR_NONE && nn_set_bptt_depth(nn, s->steps) == NN_ERROR_NONE,
          "%s: couldn't set the batch size and BPTT depth", what);
  }
  nn_reset_state(nn);
  bool trained = true, held = true;
  for (int t = 0; t < s->steps; t++) {
    trained = trained && nn_train_checked(nn, s->in[t], s->target[t], 1.0f, NULL) == NN_ERROR_NONE;
    for (int L = 1; masks && L < (int)nn->depth && L < 16; L++) {
      if (nn->layer_type[L] != LAYER_TYPE_DROPOUT)
        continue;
      const size_t bytes = nn->width[L] * sizeof(float);
      if (t == 0)
        memcpy(masks[L], nn->dropout_scale[L], bytes);
      else
        held = held && memcmp(masks[L], nn->dropout_scale[L], bytes) == 0;
    }
  }
  CHECK(trained && nn->batch_count == 0, "%s: training failed, or left a partial batch", what);
  if (masks)
    CHECK(held, "%s: the dropout mask changed within a sequence", what);
  for (int i = 0; i < n; i++) {
    lib[i] = -(*params[i].p - before[i]);
    *params[i].p = before[i];
  }
  return trained;
}

// Trains nn on the sequence as one update, and compares each parameter's
// update with the finite-difference gradient of the sequence's error.
static void check_gradients(const char *what, nn_t *nn, sequence_t *s)
{
  static param_t params[MAX_PARAMS];
  static float lib[MAX_PARAMS];
  const int n = list_params(nn, params, MAX_PARAMS);
  if (n >= MAX_PARAMS) {
    CHECK(0, "%s: too many parameters", what);
    return;
  }
  train_update(what, nn, s, params, n, lib, NULL);
  worst_reset();
  for (int i = 0; i < n; i++)
    worst_add(params[i].layer, params[i].bias, i, lib[i], fd_gradient(nn, s, params[i].p));
  worst_report(what, nn);
}

static const char *activation_names[] = {"none",    "linear",       "relu", "leaky_relu", "elu",  "threshold",
                                         "sigmoid", "sigmoid_fast", "tanh", "tanh_fast",  "gelu", "silu"};

static void check_activations(void)
{
  for (int a = ACTIVATION_FUNCTION_TYPE_LINEAR; a <= ACTIVATION_FUNCTION_TYPE_SILU; a++) {
    srand(1);
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, LAYER_TYPE_FC, 5, a, NULL);
    add(nn, LAYER_TYPE_FC, 4, a, NULL);
    add(nn, LAYER_TYPE_OUTPUT, 2, a, NULL);
    sequence_t s = make_sequence(nn, 1, 1, false);
    char what[64];
    snprintf(what, sizeof(what), "FC, %s", activation_names[a]);
    check_gradients(what, nn, &s);
    nn_free(nn);
  }
  // Softmax output, with cross-entropy.
  srand(1);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 4, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  sequence_t s = make_sequence(nn, 1, 1, true);
  check_gradients("softmax", nn, &s);
  nn_free(nn);
}

static void check_cnn(void)
{
  for (int pt = 0; pt < 3; pt++) {
    srand(1);
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 2 * 7 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    // Padding with stride 2, then neither. 5 output channels each: nn.c's
    // row loops take them 4 at a time, then 1 (see NN_CONV_ROWS).
    cnn_t c1 = {7, 7, 2, 5, 3, 3, 2, 2, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c1);
    cnn_t c2 = {4, 4, 5, 5, 2, 2, 1, 1, 0, 0, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SIGMOID, &c2);
    pool_t p = {3, 3, 5, 2, 2, 1, 1, pt == 2 ? POOLING_TYPE_MIN : pt ? POOLING_TYPE_AVG : POOLING_TYPE_MAX, 0, 0};
    add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p);
    add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    sequence_t s = make_sequence(nn, 1, 1, false);
    check_gradients(pt == 2 ? "CNN, MIN POOL" : pt ? "CNN, AVG POOL" : "CNN, MAX POOL", nn, &s);
    nn_free(nn);
  }
  // Each pooling type over a CNN's 7x7 output, 2x2 with stride 2 (nn.c's
  // own loop for that) and 1, 3x3 with stride 2, and rectangular: 1x3
  // with stride 1x2 and 3x2 with stride 2x1. Window height and width, then
  // stride down and along.
  static const int pool_shapes[][4] = {{2, 2, 2, 2}, {2, 2, 1, 1}, {3, 3, 2, 2}, {1, 3, 1, 2}, {3, 2, 2, 1}};
  static const pooling_type_t pool_types[3] = {POOLING_TYPE_MIN, POOLING_TYPE_MAX, POOLING_TYPE_AVG};
  static const char *pool_names[3] = {"MIN", "MAX", "AVG"};
  for (int si = 0; si < (int)(sizeof(pool_shapes) / sizeof(pool_shapes[0])); si++)
    for (int ti = 0; ti < 3; ti++) {
      srand(1);
      nn_t *nn = nn_init();
      add(nn, LAYER_TYPE_INPUT, 2 * 7 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
      cnn_t c = {7, 7, 2, 3, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
      add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c);
      pool_t p = {7,      7, 3, (uint8_t)pool_shapes[si][0], (uint8_t)pool_shapes[si][1], (uint8_t)pool_shapes[si][2],
                  (uint8_t)pool_shapes[si][3], pool_types[ti], 0, 0};
      add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p);
      add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
      sequence_t s = make_sequence(nn, 1, 1, false);
      char what[64];
      snprintf(what, sizeof(what), "CNN, %s POOL %dx%d, stride %dx%d", pool_names[ti], pool_shapes[si][0],
               pool_shapes[si][1], pool_shapes[si][2], pool_shapes[si][3]);
      check_gradients(what, nn, &s);
      nn_free(nn);
    }
  // Stride 2 over another CNN, unpadded and padded, so its gradient into
  // that layer is checked too: a desktop build computes it with its own
  // loop for a stride other than 1 (see nn_conv_backward() in nn.c).
  for (int pad = 0; pad < 2; pad++) {
    srand(1);
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 2 * 7 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    cnn_t c1 = {7, 7, 2, 5, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c1);
    cnn_t c2 = {7, 7, 5, 5, 3, 3, 2, 2, (uint8_t)pad, (uint8_t)pad, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SIGMOID, &c2);
    add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    sequence_t s = make_sequence(nn, 1, 1, false);
    check_gradients(pad ? "CNN, stride 2 over another, padded" : "CNN, stride 2 over another", nn, &s);
    nn_free(nn);
  }
}

// Rectangular CNN layers. A 1-D stack over a row of 20 samples: 1x3 and
// 1x5 kernels with stride 1 and padding to keep the width (on a desktop,
// on the padded plane, a kernel row at a time; see check_cnn_padded()),
// then 1x7 with stride 2 (the row loops), and a 1x2 MAX pool. Then a 2-D
// one: a 3x5 kernel with stride 1, padded 1 and 2, a 2x3 kernel with
// stride 2 down and 1 along, padded only above and below, and a 2x3 AVG
// pool with stride 2x1.
static void check_cnn_rect(void)
{
  srand(1);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 20, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t c1 = {1, 20, 2, 5, 1, 3, 1, 1, 0, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c1);
  cnn_t c2 = {1, 20, 5, 5, 1, 5, 1, 1, 0, 2, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c2);
  cnn_t c3 = {1, 20, 5, 3, 1, 7, 1, 2, 0, 3, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SIGMOID, &c3);
  pool_t p = {1, 10, 3, 1, 2, 1, 2, POOLING_TYPE_MAX, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  sequence_t s = make_sequence(nn, 1, 1, false);
  check_gradients("CNN 1-D: 1x3, 1x5, 1x7 stride 2, 1x2 MAX POOL", nn, &s);
  nn_free(nn);

  srand(1);
  nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 6 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t r1 = {6, 7, 2, 5, 3, 5, 1, 1, 1, 2, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &r1);
  cnn_t r2 = {6, 7, 5, 3, 2, 3, 2, 1, 1, 0, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SIGMOID, &r2);
  pool_t ap = {4, 5, 3, 2, 3, 2, 1, POOLING_TYPE_AVG, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &ap);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  s = make_sequence(nn, 1, 1, false);
  check_gradients("CNN rectangular: 3x5, 2x3 stride 2x1, 2x3 AVG POOL", nn, &s);
  nn_free(nn);
}

// Stride-1 CNN layers with padding and 3x3 and 5x5 kernels, the
// examples' kind. On a desktop, nn.c trains them on a padded plane
// (see nn_conv_grid() in nn.c), the forward pass a kernel row at a time
// for these two kernel sizes, and each layer's input gradient, which
// trains the layers before it, is cut back out of the padded plane. A
// layer between two others checks its gradient from the next and to the
// last. Padding of half the kernel (the size kept), less than half
// (smaller), and more (larger); 5 and 3 output channels, which nn.c's
// loops take 4 at a time and then 1 at a time; inputs not square.
static void check_cnn_padded(void)
{
  srand(1);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 6 * 5, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t c1 = {6, 5, 2, 5, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c1);
  cnn_t c2 = {6, 5, 5, 3, 5, 5, 1, 1, 2, 2, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SIGMOID, &c2);
  cnn_t c3 = {6, 5, 3, 5, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c3);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  sequence_t s = make_sequence(nn, 1, 1, false);
  check_gradients("CNN, stride 1, 3x3 and 5x5 kernels, size kept", nn, &s);
  nn_free(nn);

  srand(2);
  nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 1 * 7 * 6, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t d1 = {7, 6, 1, 4, 5, 5, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &d1);
  cnn_t d2 = {5, 4, 4, 5, 3, 3, 1, 1, 2, 2, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &d2);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  s = make_sequence(nn, 1, 1, false);
  check_gradients("CNN, stride 1, padding less and more than half the kernel", nn, &s);
  nn_free(nn);
}

// The tests below use models of at most a few hundred parameters, and
// arrays this size: MAX_PARAMS of each wouldn't fit a microcontroller's
// RAM alongside the rest.
#define MAX_SMALL_PARAMS 600

// Truncated BPTT's reference: the sequence's error with *p set to value,
// where each timestep t's error is computed by running the recurrent layer
// (layer 1, reading the input) from the hidden state it had, with *p
// unperturbed, just before timestep t - depth + 1. So *p's effect reaches
// back only depth timesteps, as truncated BPTT's gradient does.
#define MAX_HIDDEN 16
static double truncated_error(nn_t *nn, sequence_t *s, int depth, float *p, float value)
{
  const size_t bytes = nn->width[1] * sizeof(float);
  const bool lstm = nn->layer_type[1] == LAYER_TYPE_LSTM;
  static float h[MAX_STEPS][MAX_HIDDEN], c[MAX_STEPS][MAX_HIDDEN];
  nn_reset_state(nn);
  for (int t = 0; t < s->steps; t++) {
    nn_error(nn, s->in[t], s->target[t]);
    memcpy(h[t], nn->neuron[1], bytes);
    if (lstm)
      memcpy(c[t], nn->lstm_cell[1], bytes);
  }
  const float saved = *p;
  *p = value;
  double e = 0.0;
  for (int t = 0; t < s->steps; t++) {
    const int start = t - depth + 1;
    nn_reset_state(nn);
    if (start > 0) {
      memcpy(nn->neuron[1], h[start - 1], bytes);
      if (lstm)
        memcpy(nn->lstm_cell[1], c[start - 1], bytes);
    }
    for (int k = start > 0 ? start : 0; k < t; k++)
      nn_error(nn, s->in[k], s->target[k]);
    e += nn_error(nn, s->in[t], s->target[t]);
  }
  *p = saved;
  return e;
}

// Truncated BPTT: one update over a whole sequence (batch_size == steps),
// backpropagating depth timesteps, against truncated_error()'s finite
// differences.
static void check_truncated(const char *what, nn_t *nn, sequence_t *s, int depth)
{
  static param_t params[MAX_SMALL_PARAMS];
  static float before[MAX_SMALL_PARAMS], lib[MAX_SMALL_PARAMS];
  const int n = list_params(nn, params, MAX_SMALL_PARAMS);
  CHECK(n < MAX_SMALL_PARAMS && nn->width[1] <= MAX_HIDDEN && nn_set_batch_size(nn, s->steps) == NN_ERROR_NONE &&
            nn_set_bptt_depth(nn, depth) == NN_ERROR_NONE,
        "%s: couldn't set up the model", what);
  for (int i = 0; i < n; i++)
    before[i] = *params[i].p;
  nn_reset_state(nn);
  for (int t = 0; t < s->steps; t++)
    nn_train(nn, s->in[t], s->target[t], 1.0f);
  for (int i = 0; i < n; i++) {
    lib[i] = -(*params[i].p - before[i]);
    *params[i].p = before[i];
  }
  worst_reset();
  for (int i = 0; i < n; i++) {
    const float v = *params[i].p;
    const double up = truncated_error(nn, s, depth, params[i].p, v + H);
    const double down = truncated_error(nn, s, depth, params[i].p, v - H);
    worst_add(params[i].layer, params[i].bias, i, lib[i], (float)((up - down) / (2.0 * H) / s->steps));
  }
  worst_report(what, nn);
}

static void check_recurrent(void)
{
  const layer_type_t types[3] = {LAYER_TYPE_RNN, LAYER_TYPE_LSTM, LAYER_TYPE_GRU};
  const char *names[3] = {"RNN", "LSTM", "GRU"};
  // All three stacked, on one timestep from a reset state.
  srand(1);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_RNN, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_LSTM, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_GRU, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  sequence_t s = make_sequence(nn, 1, 1, false);
  check_gradients("RNN, LSTM, GRU, one timestep", nn, &s);
  nn_free(nn);
  // Every pair, one over the other, so each type's gradient into each
  // type below it is checked. One timestep: over more, the gradient
  // through time stops at a recurrent layer's own input, so the lower
  // layer's isn't the true one (see nn_set_bptt_depth() in README.md).
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++) {
      srand(1);
      nn = nn_init();
      add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
      add(nn, types[a], 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
      add(nn, types[b], 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
      add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
      s = make_sequence(nn, 1, 1, false);
      char what[64];
      snprintf(what, sizeof(what), "%s over %s, one timestep", names[b], names[a]);
      check_gradients(what, nn, &s);
      nn_free(nn);
    }
  // Each alone, reading the input directly, over a whole sequence.
  for (int t = 0; t < 3; t++) {
    srand(1);
    nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, types[t], 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
    add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    s = make_sequence(nn, MAX_STEPS, 2, false);
    char what[64];
    snprintf(what, sizeof(what), "%s, full BPTT over %d timesteps", names[t], MAX_STEPS);
    check_gradients(what, nn, &s);
    nn_free(nn);
  }
  // Each alone again, with BPTT truncated short of the sequence, so its
  // history wraps around.
  for (int t = 0; t < 3; t++)
    for (int depth = 2; depth <= 3; depth++) {
      srand(1);
      nn = nn_init();
      add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
      add(nn, types[t], 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
      add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
      s = make_sequence(nn, MAX_STEPS, 2, false);
      char what[64];
      snprintf(what, sizeof(what), "%s, BPTT truncated to %d of %d timesteps", names[t], depth, MAX_STEPS);
      check_truncated(what, nn, &s, depth);
      nn_free(nn);
    }
}

// DROPOUT. Its masks are random, so finite differences of nn (whose
// nn_error() runs DROPOUT as a pass-through) can't check it. Instead,
// train nn one update, recording the mask each DROPOUT layer used; then
// build a twin without the DROPOUT layers, in which the layer after each
// one has that mask built into its weights (column k times unit k's
// multiplier). The twin computes deterministically what nn computed
// during the update, so its finite differences are the true gradients of
// that update: the same for every parameter, except that a weight on a
// dropped-out unit's column scales by the unit's multiplier (0, or
// 1/(1 - rate)), by the chain rule.
static nn_t *dropout_twin(nn_t *nn, float (*masks)[MAX_WIDTH])
{
  nn_t *twin = nn_init();
  for (int L = 0; L < (int)nn->depth; L++)
    if (nn->layer_type[L] != LAYER_TYPE_DROPOUT)
      add(twin, nn->layer_type[L], (int)nn->width[L], nn->activation[L], NULL);
  for (int L = 1, T = 1; L < (int)nn->depth; L++) {
    if (nn->layer_type[L] == LAYER_TYPE_DROPOUT)
      continue;
    size_t nw, nb;
    shape(nn, L, &nw, &nb);
    const size_t prev = nn->width[L - 1];
    for (size_t i = 0; i < nw; i++) {
      const size_t col = i % row_len(nn, L);
      const bool masked = nn->layer_type[L - 1] == LAYER_TYPE_DROPOUT && col < prev;
      twin->weight[T][i] = nn->weight[L][i] * (masked ? masks[L - 1][col] : 1.0f);
    }
    memcpy(twin->bias[T], nn->bias[L], nb * sizeof(float));
    T++;
  }
  return twin;
}

static void check_dropout_gradients(const char *what, nn_t *nn, sequence_t *s)
{
  static param_t params[MAX_PARAMS], twin_params[MAX_PARAMS];
  static float lib[MAX_PARAMS], masks[16][MAX_WIDTH];
  const int n = list_params(nn, params, MAX_PARAMS);
  if (n >= MAX_PARAMS) {
    CHECK(0, "%s: too many parameters", what);
    return;
  }
  if (!train_update(what, nn, s, params, n, lib, masks))
    return;
  // A mask that kept or dropped every unit would leave half of it unchecked.
  for (int L = 1; L < (int)nn->depth; L++) {
    if (nn->layer_type[L] != LAYER_TYPE_DROPOUT)
      continue;
    int dropped = 0;
    for (int j = 0; j < (int)nn->width[L]; j++)
      dropped += masks[L][j] == 0.0f;
    CHECK(dropped > 0 && dropped < (int)nn->width[L], "%s: layer %d's mask dropped %d of %d units; pick another seed",
          what, L, dropped, (int)nn->width[L]);
  }
  nn_t *twin = dropout_twin(nn, masks);
  CHECK(list_params(twin, twin_params, MAX_PARAMS) == n, "%s: the twin has a different number of parameters", what);
  worst_reset();
  for (int i = 0; i < n; i++) {
    const int L = params[i].layer;
    float factor = 1.0f;
    if (!params[i].bias && nn->layer_type[L - 1] == LAYER_TYPE_DROPOUT) {
      const size_t col = (size_t)(params[i].p - nn->weight[L]) % row_len(nn, L);
      if (col < nn->width[L - 1])
        factor = masks[L - 1][col];
    }
    worst_add(L, params[i].bias, i, lib[i], factor * fd_gradient(twin, s, twin_params[i].p));
  }
  worst_report(what, nn);
  nn_free(twin);
}

static void check_dropout(void)
{
  const dropout_t d = {0.4f};
  // Feedforward: between two FC layers.
  srand(3);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 6, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (void *)&d);
  add(nn, LAYER_TYPE_FC, 4, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  sequence_t s = make_sequence(nn, 1, 1, false);
  check_dropout_gradients("DROPOUT between FC layers", nn, &s);
  nn_free(nn);

  // Recurrent: on the inputs of an RNN and of the output layer after it,
  // with full BPTT, where one mask holds for the whole sequence.
  const layer_type_t types[3] = {LAYER_TYPE_RNN, LAYER_TYPE_LSTM, LAYER_TYPE_GRU};
  const char *names[3] = {"RNN", "LSTM", "GRU"};
  for (int t = 0; t < 3; t++) {
    srand(5);
    nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (void *)&d);
    add(nn, types[t], 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
    add(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (void *)&d);
    add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    s = make_sequence(nn, MAX_STEPS, 2, false);
    char what[64];
    snprintf(what, sizeof(what), "DROPOUT around the %s, full BPTT", names[t]);
    check_dropout_gradients(what, nn, &s);
    nn_free(nn);
  }

  // The masks themselves: over many draws, close to the rate dropped, the
  // rest scaled by 1/(1 - rate); a fresh mask for every sample of a
  // feedforward network; and no dropout at all in nn_predict().
  const dropout_t d3 = {0.3f};
  srand(7);
  nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 200, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (void *)&d3);
  add(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  float in[200], target[1] = {0.5f}, previous[200];
  for (int i = 0; i < 200; i++)
    in[i] = 0.01f * (float)(i % 17);
  int dropped = 0, bad_scale = 0, same_mask = 0;
  const int samples = 50;
  for (int k = 0; k < samples; k++) {
    nn_train_checked(nn, in, target, 0.01f, NULL);
    for (int j = 0; j < 200; j++) {
      const float m = nn->dropout_scale[1][j];
      dropped += m == 0.0f;
      bad_scale += m != 0.0f && fabsf(m - 1.0f / 0.7f) > 1e-6f;
    }
    if (k > 0)
      same_mask += memcmp(previous, nn->dropout_scale[1], sizeof(previous)) == 0;
    memcpy(previous, nn->dropout_scale[1], sizeof(previous));
  }
  const float fraction = (float)dropped / (float)(samples * 200);
  CHECK(fabsf(fraction - 0.3f) < 0.02f, "DROPOUT at 0.3 dropped %.3f of its units", (double)fraction);
  CHECK(bad_scale == 0, "DROPOUT at 0.3 scaled %d kept units by something other than 1/0.7", bad_scale);
  CHECK(same_mask == 0, "DROPOUT reused a feedforward network's mask for %d of %d samples", same_mask, samples - 1);
  // nn_predict() equals a twin without the DROPOUT layer, unscaled.
  float ones[16][MAX_WIDTH];
  for (int j = 0; j < MAX_WIDTH; j++)
    ones[1][j] = 1.0f;
  nn_t *plain = dropout_twin(nn, ones);
  float *a = nn_predict(nn, in), out_a = a[0];
  float *b = nn_predict(plain, in), out_b = b[0];
  CHECK(out_a == out_b, "nn_predict() with a DROPOUT layer gave %g, without it %g", (double)out_a, (double)out_b);
  nn_free(plain);
  nn_free(nn);
}

// Optimizers. Each update, an SGD twin with the model's current weights
// trains on the same samples at rate 2^20, which makes its change the
// gradient the model's optimizer is about to receive, times 2^20 (so
// rounding against the weight loses almost nothing of it). Then the model
// trains, and its moments must match a reference Momentum or Adam run in
// double on those gradients, and each weight's change must be the one its
// own (float) moments call for.
#define GRAD_RATE 1048576.0f
#define OPT_RATE 0.05f
#define UPDATES 8

typedef struct {
  const char *name;
  nn_t *(*build)(void);
  int batch;     // batch size (and BPTT depth, for a recurrent model)
  int samples;   // per update: batch, or fewer, flushed
  bool recurrent;
} opt_case_t;

static nn_t *opt_fc(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_FC, 4, ACTIVATION_FUNCTION_TYPE_SILU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static nn_t *opt_cnn(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 7 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t c = {7, 7, 2, 3, 3, 3, 2, 2, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c);
  pool_t p = {4, 4, 3, 2, 2, 2, 2, POOLING_TYPE_MAX, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static nn_t *opt_recurrent(layer_type_t type)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, type, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}
static nn_t *opt_rnn(void) { return opt_recurrent(LAYER_TYPE_RNN); }
static nn_t *opt_lstm(void) { return opt_recurrent(LAYER_TYPE_LSTM); }
static nn_t *opt_gru(void) { return opt_recurrent(LAYER_TYPE_GRU); }

static bool train_samples(nn_t *nn, sequence_t *s, int batch, float rate)
{
  nn_reset_state(nn);
  bool ok = true;
  for (int t = 0; t < s->steps; t++)
    ok = ok && nn_train_checked(nn, s->in[t], s->target[t], rate, NULL) == NN_ERROR_NONE;
  if (ok && s->steps < batch)
    ok = nn_train_flush(nn, rate) == NN_ERROR_NONE;
  return ok && nn->batch_count == 0;
}

static float ulp(float x)
{
  x = fabsf(x);
  return nextafterf(x, INFINITY) - x;
}

static bool all_moments_zero(const param_t *params, int n)
{
  for (int i = 0; i < n; i++)
    if ((params[i].m1 && *params[i].m1 != 0.0f) || (params[i].m2 && *params[i].m2 != 0.0f))
      return false;
  return true;
}

// The worst of one comparison over a whole run.
typedef struct {
  float excess; // > 1 fails
  int step, at;
  double lib, ref;
} opt_worst_t;

static void opt_note(opt_worst_t *w, double lib, double ref, double tol, int step, int at)
{
  const float excess = (float)(fabs(lib - ref) / tol);
  if (excess > w->excess || !(excess == excess))
    *w = (opt_worst_t){excess, step, at, lib, ref};
}

static void opt_report(const char *what, const char *quantity, const opt_worst_t *w)
{
  CHECK(w->excess <= 1.0f, "%s: %s of parameter %d at update %d is %.9g, should be %.9g", what, quantity, w->at, w->step,
        w->lib, w->ref);
}

static void check_optimizer(const opt_case_t *c, nn_optimizer_t optimizer)
{
  const bool adam = optimizer == NN_OPTIMIZER_ADAM;
  const float beta1 = 0.9f, beta2 = 0.999f, epsilon = 1e-8f;
  char what[96];
  snprintf(what, sizeof(what), "%s, %s", adam ? "Adam" : "Momentum", c->name);
  srand(1);
  nn_t *nn = c->build();
  srand(1);
  nn_t *twin = c->build();
  bool ok = nn_set_optimizer(nn, optimizer, beta1, adam ? beta2 : 0.0f, adam ? epsilon : 0.0f) == NN_ERROR_NONE;
  if (c->batch > 1) {
    ok = ok && nn_set_batch_size(nn, c->batch) == NN_ERROR_NONE && nn_set_batch_size(twin, c->batch) == NN_ERROR_NONE;
    if (c->recurrent)
      ok = ok && nn_set_bptt_depth(nn, c->batch) == NN_ERROR_NONE && nn_set_bptt_depth(twin, c->batch) == NN_ERROR_NONE;
  }
  CHECK(ok, "%s: couldn't set the model up", what);
  static param_t params[MAX_PARAMS], twin_params[MAX_PARAMS];
  static double m[MAX_PARAMS], v[MAX_PARAMS], m_scale[MAX_PARAMS], old[MAX_PARAMS];
  const int n = list_params(nn, params, MAX_PARAMS);
  CHECK(n < MAX_PARAMS && list_params(twin, twin_params, MAX_PARAMS) == n, "%s: parameter lists differ", what);
  bool have_moments = true;
  for (int i = 0; i < n; i++)
    have_moments = have_moments && params[i].m1 && (params[i].m2 != NULL) == adam;
  CHECK(have_moments, "%s: the moments aren't allocated as expected", what);
  if (!ok || !have_moments) {
    nn_free(twin);
    nn_free(nn);
    return;
  }
  memset(m, 0, sizeof(m));
  memset(v, 0, sizeof(v));
  memset(m_scale, 0, sizeof(m_scale));
  opt_worst_t w_m1 = {0}, w_m2 = {0}, w_p = {0};
  int t = 0; // updates since the optimizer was set
  bool trained = true, counted = true, reset = true;
  for (int step = 1; step <= UPDATES; step++) {
    if (step == UPDATES / 2 + 1) {
      // Setting the optimizer again (for Adam, by way of another) must
      // start over: zero moments, and Adam's step count back to 0.
      if (adam)
        nn_set_optimizer(nn, NN_OPTIMIZER_MOMENTUM, beta1, 0.0f, 0.0f);
      nn_set_optimizer(nn, optimizer, beta1, adam ? beta2 : 0.0f, adam ? epsilon : 0.0f);
      list_params(nn, params, MAX_PARAMS); // the buffers may have moved
      reset = reset && nn->adam_step == 0 && all_moments_zero(params, n);
      memset(m, 0, sizeof(m));
      memset(v, 0, sizeof(v));
      memset(m_scale, 0, sizeof(m_scale));
      t = 0;
    }
    sequence_t s = make_sequence(nn, c->samples, step, false);
    for (int i = 0; i < n; i++)
      old[i] = *twin_params[i].p = *params[i].p;
    trained = trained && train_samples(twin, &s, c->batch, GRAD_RATE) && train_samples(nn, &s, c->batch, OPT_RATE);
    t++;
    if (adam)
      counted = counted && nn->adam_step == (uint32_t)t;
    const double bc1 = 1.0 - pow(beta1, t), bc2 = 1.0 - pow(beta2, t);
    for (int i = 0; i < n; i++) {
      const double g = ((double)*twin_params[i].p - old[i]) / GRAD_RATE;
      // The reference moments. m_scale bounds m's rounding, which
      // cancellation can make large next to m itself.
      if (adam) {
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        m_scale[i] = beta1 * m_scale[i] + (1.0 - beta1) * fabs(g);
      } else {
        m[i] = beta1 * m[i] + g;
        m_scale[i] = beta1 * m_scale[i] + fabs(g);
      }
      const double m1 = *params[i].m1;
      opt_note(&w_m1, m1, m[i], 1e-5 * m_scale[i] + 1e-30, step, i);
      // v's tolerance is looser: under -Ofast's associative math, clang
      // regroups beta2 * v + (1 - beta2) * g * g so that it subtracts
      // nearly equal terms, losing up to about 6e-5 of v (v is at least
      // 0.001 * g * g), harmlessly. gcc stays within float rounding.
      if (adam)
        opt_note(&w_m2, *params[i].m2, v[i], 2e-4 * v[i] + 1e-30, step, i);
      // The change its own moments call for.
      const double change =
          adam ? OPT_RATE * (m1 / bc1) / (sqrt(*params[i].m2 / bc2) + epsilon) : OPT_RATE * m1;
      opt_note(&w_p, *params[i].p, old[i] + change, 2.0 * ulp((float)old[i]) + 1e-5 * fabs(change) + 1e-30, step, i);
    }
  }
  CHECK(trained, "%s: training failed, or left a partial batch", what);
  opt_report(what, "the first moment", &w_m1);
  if (adam) {
    opt_report(what, "the second moment", &w_m2);
    CHECK(counted, "%s: Adam's step count didn't advance once per update", what);
  }
  opt_report(what, "the updated value", &w_p);
  CHECK(reset, "%s: setting the optimizer again didn't start it over", what);
  nn_free(twin);
  nn_free(nn);
}

static void check_optimizers(void)
{
  const opt_case_t cases[] = {
      {"FC", opt_fc, 1, 1, false},
      {"FC, batches of 3", opt_fc, 3, 3, false},
      {"FC, 2 samples of a batch of 3, flushed", opt_fc, 3, 2, false},
      {"CNN and POOL", opt_cnn, 1, 1, false},
      {"RNN, full BPTT", opt_rnn, MAX_STEPS, MAX_STEPS, true},
      {"LSTM, full BPTT", opt_lstm, MAX_STEPS, MAX_STEPS, true},
      {"GRU, full BPTT", opt_gru, MAX_STEPS, MAX_STEPS, true},
  };
  for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
    check_optimizer(&cases[k], NN_OPTIMIZER_MOMENTUM);
    check_optimizer(&cases[k], NN_OPTIMIZER_ADAM);
  }
}

// Every weight and bias of nn, as one buffer, for comparing two models.
static float *all_params(nn_t *nn, int *n)
{
  static param_t params[MAX_PARAMS];
  *n = list_params(nn, params, MAX_PARAMS);
  float *v = malloc(*n * sizeof(float));
  for (int i = 0; i < *n; i++)
    v[i] = *params[i].p;
  return v;
}

static void check_batches(void)
{
  float in[3] = {0.3f, -0.6f, 0.9f}, target[2] = {0.2f, 0.7f};
  nn_t *m[3];
  for (int i = 0; i < 3; i++) {
    srand(1);
    m[i] = nn_init();
    add(m[i], LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(m[i], LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
    add(m[i], LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  }
  // m[0]: one sample. m[1]: the same sample twice, as a batch of two.
  // m[2]: one sample of a batch of three, flushed.
  bool ok = nn_train_checked(m[0], in, target, 0.5f, NULL) == NN_ERROR_NONE &&
            nn_set_batch_size(m[1], 2) == NN_ERROR_NONE && nn_train_checked(m[1], in, target, 0.5f, NULL) == NN_ERROR_NONE &&
            nn_train_checked(m[1], in, target, 0.5f, NULL) == NN_ERROR_NONE && nn_set_batch_size(m[2], 3) == NN_ERROR_NONE &&
            nn_train_checked(m[2], in, target, 0.5f, NULL) == NN_ERROR_NONE && nn_train_flush(m[2], 0.5f) == NN_ERROR_NONE;
  CHECK(ok && m[1]->batch_count == 0 && m[2]->batch_count == 0, "batches: training failed");
  int n[3];
  float *v[3];
  for (int i = 0; i < 3; i++)
    v[i] = all_params(m[i], &n[i]);
  CHECK(n[0] == n[1] && memcmp(v[0], v[1], n[0] * sizeof(float)) == 0,
        "batches: a batch of the same sample twice updated differently from one sample");
  CHECK(n[0] == n[2] && memcmp(v[0], v[2], n[0] * sizeof(float)) == 0,
        "batches: one sample flushed from a batch of three updated differently from one sample");
  for (int i = 0; i < 3; i++) {
    free(v[i]);
    nn_free(m[i]);
  }
}

// The update nn_train() makes for the last of `steps` timesteps of s, from
// a reset state and the weights in before[], with the clip limit set to
// clip for that last timestep only (and to 0 for the ones before it).
// Fills update[], puts the weights back, and returns the update's length.
static double last_update(nn_t *nn, sequence_t *s, int steps, param_t *params, int n, const float *before,
                          float clip, float *update)
{
  static float start[MAX_SMALL_PARAMS];
  for (int i = 0; i < n; i++)
    *params[i].p = before[i];
  nn_reset_state(nn);
  nn_set_gradient_clip(nn, 0.0f);
  for (int t = 0; t < steps - 1; t++)
    nn_train(nn, s->in[t], s->target[t], 1.0f);
  for (int i = 0; i < n; i++)
    start[i] = *params[i].p;
  nn_set_gradient_clip(nn, clip);
  nn_train(nn, s->in[steps - 1], s->target[steps - 1], 1.0f);
  double norm2 = 0.0;
  for (int i = 0; i < n; i++) {
    update[i] = *params[i].p - start[i];
    norm2 += (double)update[i] * update[i];
    *params[i].p = before[i];
  }
  nn_set_gradient_clip(nn, 0.0f);
  return sqrt(norm2);
}

// Clipping's checks on one model (see 4 above), training steps timesteps
// one at a time (update after the last), or, if batched, as one batch.
static void check_clip_model(const char *what, nn_t *nn, sequence_t *s, int steps, bool batched)
{
  static param_t params[MAX_SMALL_PARAMS];
  static float before[MAX_SMALL_PARAMS], plain[MAX_SMALL_PARAMS], clipped[MAX_SMALL_PARAMS];
  const int n = list_params(nn, params, MAX_SMALL_PARAMS);
  CHECK(n < MAX_SMALL_PARAMS, "%s: too many parameters", what);
  for (int i = 0; i < n; i++)
    before[i] = *params[i].p;
  double len;
  if (batched) {
    // One batch of all the steps: last_update() with steps 1 would apply
    // nothing, so train the batch directly, each time from the same start.
    CHECK(nn_set_batch_size(nn, steps) == NN_ERROR_NONE, "%s: couldn't set the batch size", what);
    float *outs[2] = {plain, clipped};
    len = 0.0;
    for (int pass = 0; pass < 2; pass++) {
      for (int i = 0; i < n; i++)
        *params[i].p = before[i];
      nn_set_gradient_clip(nn, pass ? (float)(0.5 * len) : 0.0f);
      nn_reset_state(nn);
      for (int t = 0; t < steps; t++)
        nn_train(nn, s->in[t], s->target[t], 1.0f);
      double norm2 = 0.0;
      for (int i = 0; i < n; i++) {
        outs[pass][i] = *params[i].p - before[i];
        norm2 += (double)outs[pass][i] * outs[pass][i];
        *params[i].p = before[i];
      }
      if (!pass)
        len = sqrt(norm2);
    }
    nn_set_gradient_clip(nn, 0.0f);
  } else {
    len = last_update(nn, s, steps, params, n, before, 0.0f, plain);
    last_update(nn, s, steps, params, n, before, (float)(0.5 * len), clipped);
  }
  CHECK(len > 1e-3, "%s: the test's update is too small to clip (%g)", what, len);
  float worst = 0.0f;
  for (int i = 0; i < n; i++)
    worst = fmaxf(worst, fabsf(clipped[i] - 0.5f * plain[i]) / (1e-6f + 1e-3f * fabsf(plain[i])));
  CHECK(worst <= 1.0f, "%s: clipped to half its length, the update isn't half the unclipped one", what);
  // A limit above the update's length changes nothing, bit for bit.
  if (!batched) {
    last_update(nn, s, steps, params, n, before, (float)(2.0 * len), clipped);
    CHECK(memcmp(clipped, plain, (size_t)n * sizeof(float)) == 0, "%s: a limit above the update changed it", what);
  }
}

static void check_clipping(void)
{
  // CNN, then FC, then the three recurrent layers stacked.
  srand(1);
  cnn_t conv = {4, 4, 1, 5, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 16, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &conv);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  sequence_t s = make_sequence(nn, 2, 3, false);
  check_clip_model("clipping, CNN and FC, one sample", nn, &s, 1, false);
  check_clip_model("clipping, CNN and FC, a batch of 2", nn, &s, 2, true);
  nn_free(nn);
  srand(1);
  nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_GRU, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_LSTM, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_RNN, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  s = make_sequence(nn, MAX_STEPS, 3, false);
  check_clip_model("clipping, GRU, LSTM and RNN, one timestep", nn, &s, 1, false);
  nn_set_bptt_depth(nn, 3);
  check_clip_model("clipping, GRU, LSTM and RNN, BPTT depth 3, timestep 4", nn, &s, MAX_STEPS, false);
  check_clip_model("clipping, GRU, LSTM and RNN, BPTT depth 3, a batch of 4", nn, &s, MAX_STEPS, true);
  nn_free(nn);
}

int main(int argc, char *argv[])
{
  (void)argc;
  check_activations();
  check_cnn();
  check_cnn_padded();
  check_cnn_rect();
  check_recurrent();
  check_dropout();
  check_batches();
  check_optimizers();
  check_clipping();
  return test_finish(argv[0]);
}
