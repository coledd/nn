/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Running out of memory in nn_set_optimizer().
//
// Momentum and Adam allocate buffers for every layer with weights. Each of
// those allocations is made to fail in turn, on an FC, a CNN, and a
// recurrent model. Every time, nn_set_optimizer() must return
// NN_ERROR_OUT_OF_MEMORY with the model switched to SGD and no optimizer
// buffers left, and the model must then train exactly as a model that
// never left SGD does. Once memory is back, the same call must succeed.
//
// Running out of memory in nn_remove_neuron(), too: with Momentum or Adam,
// it allocates fresh optimizer buffers for the layers it reshapes, before
// changing anything. Each of those allocations is made to fail in turn;
// it must return NN_ERROR_OUT_OF_MEMORY with the model exactly as it was
// (weights, biases, widths, and optimizer buffers), and succeed on retry.
//
// calloc() is replaced with -Wl,--wrap=calloc, which needs nn.c compiled
// without -flto (see the Makefile).

#include <math.h>
#include "nn.h"
#include "test.h"

void *__real_calloc(size_t n, size_t size);

// calloc_fail_at: 0 leaves calloc() alone; -1 counts its calls in
// calloc_calls; k > 0 also makes the k-th call fail.
static int calloc_calls, calloc_fail_at;

void *__wrap_calloc(size_t n, size_t size)
{
  if (calloc_fail_at != 0 && ++calloc_calls == calloc_fail_at)
    return NULL;
  return __real_calloc(n, size);
}

static void add(nn_t *nn, layer_type_t type, int width, int activation, void *config)
{
  if (nn_add_layer(nn, type, width, activation, config) != 0) {
    fprintf(stderr, "nn_add_layer(type %d) failed\n", (int)type);
    exit(2);
  }
}

static nn_t *fc_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  dropout_t dropout = {0.2f};
  add(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &dropout);
  add(nn, LAYER_TYPE_FC, 4, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

static nn_t *cnn_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 36, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {6, 6, 1, 2, 3, 3, 1, 1, 1, 1, NN_INIT_XAVIER, NN_INIT_ZEROS, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  pool_t pool = {6, 6, 2, 2, 2, 2, 2, POOLING_TYPE_MAX, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static nn_t *recurrent_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_RNN, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_LSTM, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_GRU, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static const struct {
  const char *name;
  nn_t *(*build)(void);
} models[] = {{"fc", fc_model}, {"cnn", cnn_model}, {"recurrent", recurrent_model}};

static const struct {
  const char *name;
  nn_optimizer_t optimizer;
} optimizers[] = {{"momentum", NN_OPTIMIZER_MOMENTUM}, {"adam", NN_OPTIMIZER_ADAM}};

#define MAX_IN 36
#define MAX_OUT 3

// The model as it comes from its builder, always with the same weights.
static nn_t *build(int m)
{
  srand(1);
  return models[m].build();
}

// Trains three steps (the same seed, for dropout), then returns the
// outputs for one input.
static void train_and_predict(nn_t *nn, float *out)
{
  float in[MAX_IN], target[MAX_OUT] = {1.0f, 0.0f, 1.0f};
  for (int i = 0; i < MAX_IN; i++)
    in[i] = sinf(1.3f * (float)i);
  srand(5);
  nn_reset_state(nn);
  for (int step = 0; step < 3; step++)
    CHECK(nn_train_checked(nn, in, target, 0.05f, NULL) == NN_ERROR_NONE, "training step %d failed", step);
  nn_reset_state(nn);
  const float *p = nn_predict(nn, in);
  memset(out, 0, MAX_OUT * sizeof(float));
  if (p)
    memcpy(out, p, nn->width[nn->depth - 1] * sizeof(float));
}

static bool no_optimizer_buffers(const nn_t *nn)
{
  for (int l = 1; l < (int)nn->depth; l++)
    if (nn->weight_moment1[l] || nn->weight_moment2[l] || nn->bias_moment1[l] || nn->bias_moment2[l])
      return false;
  return true;
}

// An FC model's layers, as copies: widths, weights, biases, and which
// optimizer buffers it has.
typedef struct {
  uint32_t width[4];
  float *weight[4], *bias[4], *moments[4][4];
} fc_state_t;

static nn_t *all_fc_model(void)
{
  srand(1);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 6, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static fc_state_t fc_state(const nn_t *nn)
{
  fc_state_t st;
  memset(&st, 0, sizeof(st));
  for (int l = 0; l < 4; l++) {
    st.width[l] = nn->width[l];
    if (l == 0)
      continue;
    size_t nw = (size_t)nn->width[l] * nn->width[l - 1];
    st.weight[l] = malloc(nw * sizeof(float));
    st.bias[l] = malloc(nn->width[l] * sizeof(float));
    memcpy(st.weight[l], nn->weight[l], nw * sizeof(float));
    memcpy(st.bias[l], nn->bias[l], nn->width[l] * sizeof(float));
    st.moments[l][0] = nn->weight_moment1[l];
    st.moments[l][1] = nn->weight_moment2[l];
    st.moments[l][2] = nn->bias_moment1[l];
    st.moments[l][3] = nn->bias_moment2[l];
  }
  return st;
}

static bool same_state(const fc_state_t *a, const fc_state_t *b)
{
  for (int l = 0; l < 4; l++) {
    if (a->width[l] != b->width[l])
      return false;
    if (l == 0)
      continue;
    if (memcmp(a->weight[l], b->weight[l], (size_t)a->width[l] * a->width[l - 1] * sizeof(float)) != 0 ||
        memcmp(a->bias[l], b->bias[l], a->width[l] * sizeof(float)) != 0 ||
        memcmp(a->moments[l], b->moments[l], sizeof(a->moments[l])) != 0)
      return false;
  }
  return true;
}

static void free_state(fc_state_t *st)
{
  for (int l = 1; l < 4; l++) {
    free(st->weight[l]);
    free(st->bias[l]);
  }
}

static void check_remove_neuron(void)
{
  const int layers[2] = {2, 3}; // a hidden layer (two layers reshaped), the output layer (one)
  for (int o = 0; o < (int)(sizeof(optimizers) / sizeof(optimizers[0])); o++) {
    for (int li = 0; li < 2; li++) {
      const char *oname = optimizers[o].name;
      const int layer = layers[li];
      nn_t *nn = all_fc_model();
      CHECK(nn_set_optimizer(nn, optimizers[o].optimizer, 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE,
            "remove, %s: nn_set_optimizer() failed", oname);
      calloc_calls = 0;
      calloc_fail_at = -1;
      CHECK(nn_remove_neuron(nn, layer, 1) == NN_ERROR_NONE, "remove, %s, layer %d: failed with memory to spare",
            oname, layer);
      calloc_fail_at = 0;
      const int total = calloc_calls;
      nn_free(nn);
      CHECK(total > 0, "remove, %s, layer %d: allocated nothing", oname, layer);
      for (int k = 1; k <= total; k++) {
        nn = all_fc_model();
        nn_set_optimizer(nn, optimizers[o].optimizer, 0.9f, 0.999f, 1e-8f);
        fc_state_t before = fc_state(nn);
        calloc_calls = 0;
        calloc_fail_at = k;
        nn_error_t e = nn_remove_neuron(nn, layer, 1);
        calloc_fail_at = 0;
        fc_state_t after = fc_state(nn);
        CHECK(e == NN_ERROR_OUT_OF_MEMORY && same_state(&before, &after),
              "remove, %s, layer %d, calloc %d of %d failing: returned %d%s", oname, layer, k, total, (int)e,
              same_state(&before, &after) ? "" : ", and changed the model");
        CHECK(nn_remove_neuron(nn, layer, 1) == NN_ERROR_NONE && nn->width[layer] == before.width[layer] - 1,
              "remove, %s, layer %d, calloc %d of %d failing: retry failed", oname, layer, k, total);
        free_state(&before);
        free_state(&after);
        nn_free(nn);
      }
    }
  }
}

int main(int argc, char *argv[])
{
  (void)argc;
  for (int m = 0; m < (int)(sizeof(models) / sizeof(models[0])); m++) {
    // What a model that never left SGD ends up predicting.
    nn_t *ref = build(m);
    float want[MAX_OUT];
    train_and_predict(ref, want);
    nn_free(ref);

    for (int o = 0; o < (int)(sizeof(optimizers) / sizeof(optimizers[0])); o++) {
      const char *mname = models[m].name, *oname = optimizers[o].name;
      // How many callocs a successful call makes.
      nn_t *nn = build(m);
      calloc_calls = 0;
      calloc_fail_at = -1; // count, but never fail
      CHECK(nn_set_optimizer(nn, optimizers[o].optimizer, 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE,
            "%s, %s: nn_set_optimizer() failed with memory to spare", mname, oname);
      calloc_fail_at = 0;
      const int total = calloc_calls;
      nn_free(nn);
      CHECK(total > 0, "%s, %s: nn_set_optimizer() allocated nothing", mname, oname);

      for (int k = 1; k <= total; k++) {
        nn = build(m);
        calloc_calls = 0;
        calloc_fail_at = k;
        nn_error_t e = nn_set_optimizer(nn, optimizers[o].optimizer, 0.9f, 0.999f, 1e-8f);
        calloc_fail_at = 0;
        CHECK(e == NN_ERROR_OUT_OF_MEMORY, "%s, %s, calloc %d of %d failing: returned %d", mname, oname, k, total,
              (int)e);
        CHECK(nn->optimizer == NN_OPTIMIZER_SGD && no_optimizer_buffers(nn),
              "%s, %s, calloc %d of %d failing: left optimizer %d, %s", mname, oname, k, total, (int)nn->optimizer,
              no_optimizer_buffers(nn) ? "no buffers" : "with buffers");
        float got[MAX_OUT];
        train_and_predict(nn, got);
        CHECK(memcmp(got, want, sizeof(got)) == 0, "%s, %s, calloc %d of %d failing: trains differently from SGD",
              mname, oname, k, total);
        CHECK(nn_set_optimizer(nn, optimizers[o].optimizer, 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE &&
                  nn->optimizer == optimizers[o].optimizer,
              "%s, %s, calloc %d of %d failing: retry failed", mname, oname, k, total);
        nn_free(nn);
      }
    }
  }
  check_remove_neuron();
  return test_finish(argv[0]);
}
