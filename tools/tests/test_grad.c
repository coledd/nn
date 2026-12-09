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
//    cross-entropy, CNN with padding and stride, MAX and AVG
//    POOL, RNN, LSTM, GRU) on one sample, starting from a reset state.
// 2. Full backpropagation through time: with nn_set_bptt_depth() and
//    nn_set_batch_size() both set to a sequence's length, the one update
//    at its end must be the gradient of the whole sequence's error,
//    averaged over its timesteps, for RNN, LSTM, and GRU.
// 3. Mini-batches: a batch of the same sample twice must update exactly as
//    one sample does, and so must one sample flushed with nn_train_flush().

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
      *weights = (size_t)c->out_channels * c->in_channels * c->kernel_size * c->kernel_size;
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

// A sequence of `steps` inputs and targets for nn, fixed by `seed`.
typedef struct {
  int steps;
  float in[MAX_STEPS][64], target[MAX_STEPS][8];
} sequence_t;

static sequence_t make_sequence(const nn_t *nn, int steps, int seed, bool one_hot)
{
  sequence_t s;
  memset(&s, 0, sizeof(s));
  s.steps = steps;
  const int in_w = (int)nn->width[0], out_w = (int)nn->width[nn->depth - 1];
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
} param_t;

static int list_params(nn_t *nn, param_t *out, int max)
{
  int n = 0;
  for (int L = 1; L < (int)nn->depth; L++) {
    size_t nw, nb;
    shape(nn, L, &nw, &nb);
    for (size_t i = 0; i < nw && n < max; i++)
      out[n++] = (param_t){&nn->weight[L][i], L, false};
    for (size_t i = 0; i < nb && n < max; i++)
      out[n++] = (param_t){&nn->bias[L][i], L, true};
  }
  return n;
}

#define MAX_PARAMS 4096

// Trains nn on the sequence as one update (batch_size == steps, bptt_depth
// == steps), reads the update, and puts the weights back. Then compares
// each parameter's update with the finite-difference gradient of the
// sequence's error, averaged over its timesteps.
static void check_gradients(const char *what, nn_t *nn, sequence_t *s)
{
  static param_t params[MAX_PARAMS];
  static float before[MAX_PARAMS], lib[MAX_PARAMS];
  const int n = list_params(nn, params, MAX_PARAMS);
  if (n >= MAX_PARAMS) {
    CHECK(0, "%s: too many parameters", what);
    return;
  }
  for (int i = 0; i < n; i++)
    before[i] = *params[i].p;
  if (s->steps > 1) {
    CHECK(nn_set_batch_size(nn, s->steps) == NN_ERROR_NONE && nn_set_bptt_depth(nn, s->steps) == NN_ERROR_NONE,
          "%s: couldn't set the batch size and BPTT depth", what);
  }
  nn_reset_state(nn);
  bool trained = true;
  for (int t = 0; t < s->steps; t++)
    trained = trained && nn_train_checked(nn, s->in[t], s->target[t], 1.0f, NULL) == NN_ERROR_NONE;
  CHECK(trained && nn->batch_count == 0, "%s: training failed, or left a partial batch", what);
  for (int i = 0; i < n; i++) {
    lib[i] = -(*params[i].p - before[i]); // rate 1: the update is -dE/dw (averaged over the batch)
    *params[i].p = before[i];
  }

  // Worst agreement per layer and kind (weights, biases).
  float worst[16][2] = {{0}};
  int worst_at[16][2];
  float worst_lib[16][2], worst_fd[16][2];
  bool seen[16][2] = {{false}};
  for (int i = 0; i < n; i++) {
    const float saved = *params[i].p;
    *params[i].p = saved + H;
    const double up = sequence_error(nn, s);
    *params[i].p = saved - H;
    const double down = sequence_error(nn, s);
    *params[i].p = saved;
    const float fd = (float)((up - down) / (2.0 * H) / s->steps);
    const float tol = ABS_TOL + REL_TOL * fmaxf(fabsf(fd), fabsf(lib[i]));
    const float excess = fabsf(fd - lib[i]) / tol; // > 1 fails
    const int L = params[i].layer, k = params[i].bias;
    if (!seen[L][k] || excess > worst[L][k]) {
      seen[L][k] = true;
      worst[L][k] = excess;
      worst_at[L][k] = i;
      worst_lib[L][k] = lib[i];
      worst_fd[L][k] = fd;
    }
  }
  for (int L = 1; L < (int)nn->depth && L < 16; L++)
    for (int k = 0; k < 2; k++)
      if (seen[L][k])
        CHECK(worst[L][k] <= 1.0f, "%s: layer %d (type %d) %s: parameter %d's gradient is %g, finite differences say %g",
              what, L, (int)nn->layer_type[L], k ? "bias" : "weight", worst_at[L][k], (double)worst_lib[L][k],
              (double)worst_fd[L][k]);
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
  for (int pt = 0; pt < 2; pt++) {
    srand(1);
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 2 * 7 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    // Padding with stride 2, then neither. (Dilation isn't implemented:
    // nn_add_layer() takes only 1.)
    cnn_t c1 = {7, 7, 2, 3, 3, 2, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c1);
    cnn_t c2 = {4, 4, 3, 2, 2, 1, 0, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SIGMOID, &c2);
    pool_t p = {3, 3, 2, 2, 1, pt ? POOLING_TYPE_AVG : POOLING_TYPE_MAX, 0, 0};
    add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p);
    add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    sequence_t s = make_sequence(nn, 1, 1, false);
    check_gradients(pt ? "CNN, AVG POOL" : "CNN, MAX POOL", nn, &s);
    nn_free(nn);
  }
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

int main(int argc, char *argv[])
{
  (void)argc;
  check_activations();
  check_cnn();
  check_recurrent();
  check_batches();
  return test_finish(argv[0]);
}
