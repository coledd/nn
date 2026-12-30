/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs on the desktop: builds the device benchmark's models (the shapes
// of tools/bench's, with random weights -- a model's speed doesn't depend
// on what it learned), saves each float and quantized in the inplace
// format, and writes them to stdout as models.c, with the outputs each
// predicts here for the device to check its own against.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bench_models.h"
#include "nn.h"

static void add(nn_t *nn, layer_type_t type, int width, int activation, void *config)
{
  if (nn_add_layer(nn, type, width, activation, config) != NN_ERROR_NONE) {
    fprintf(stderr, "make_models: could not build a model\n");
    exit(1);
  }
}

// character_recognition/train_fc.c's network.
static nn_t *fc_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 784, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 128, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_FC, 64, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 10, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

// character_recognition/train_cnn.c's network, without its DROPOUT layer.
static nn_t *cnn_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 784, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t c1 = {.in_h = 28, .in_w = 28, .in_channels = 1, .out_channels = 8,
              .kernel_h = 5, .kernel_w = 5, .stride_h = 1, .stride_w = 1, .padding_h = 2, .padding_w = 2,
              .weight_init = NN_INIT_XAVIER, .bias_init = NN_INIT_ZEROS};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &c1);
  pool_t p1 = {.in_h = 28, .in_w = 28, .channels = 8, .pool_h = 2, .pool_w = 2,
               .stride_h = 2, .stride_w = 2, .pooling_type = POOLING_TYPE_MAX};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p1);
  cnn_t c2 = {.in_h = 14, .in_w = 14, .in_channels = 8, .out_channels = 16,
              .kernel_h = 5, .kernel_w = 5, .stride_h = 1, .stride_w = 1, .padding_h = 2, .padding_w = 2,
              .weight_init = NN_INIT_XAVIER, .bias_init = NN_INIT_ZEROS};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &c2);
  pool_t p2 = {.in_h = 14, .in_w = 14, .channels = 16, .pool_h = 2, .pool_w = 2,
               .stride_h = 2, .stride_w = 2, .pooling_type = POOLING_TYPE_MAX};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p2);
  add(nn, LAYER_TYPE_FC, 120, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_FC, 20, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 10, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

// wake_word_detection/train_gru.c's shape, with each recurrent layer type.
static nn_t *recurrent_model(layer_type_t type)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 20, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, type, 32, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}
static nn_t *rnn_model(void) { return recurrent_model(LAYER_TYPE_RNN); }
static nn_t *lstm_model(void) { return recurrent_model(LAYER_TYPE_LSTM); }
static nn_t *gru_model(void) { return recurrent_model(LAYER_TYPE_GRU); }

static const struct {
  const char *name;
  nn_t *(*build)(void);
  bool recurrent;
} models[] = {
    {"fc", fc_model, false},     {"cnn", cnn_model, false}, {"rnn", rnn_model, true},
    {"lstm", lstm_model, true}, {"gru", gru_model, true},
};

int main(int argc, char *argv[])
{
  const char *tmp = argc > 1 ? argv[1] : "make_models.tmp";
  printf("// Written by make_models: the device benchmark's models. Don't edit.\n\n");
  printf("#include \"bench_models.h\"\n");
  char entries[4096] = "";
  for (size_t m = 0; m < sizeof(models) / sizeof(models[0]); m++) {
    for (int q = 0; q <= 1; q++) {
      srand(1);
      nn_t *nn = models[m].build();
      if (q && nn_quantize(nn) != NN_ERROR_NONE) {
        fprintf(stderr, "make_models: couldn't quantize %s\n", models[m].name);
        return 1;
      }
      // The outputs to expect.
      const int in_w = (int)nn->width[0], out_w = (int)nn->width[nn->depth - 1];
      float *in = malloc((size_t)in_w * sizeof(float)), expected[BENCH_MAX_OUT] = {0};
      nn_reset_state(nn);
      const int steps = models[m].recurrent ? BENCH_SEQUENCE : 1;
      for (int t = 0; t < steps; t++) {
        for (int i = 0; i < in_w; i++)
          in[i] = bench_input(t, i);
        const float *out = nn_predict(nn, in);
        for (int j = 0; j < out_w && j < BENCH_MAX_OUT; j++)
          expected[j] = out[j];
      }
      free(in);
      // The inplace file, as an array.
      if (nn_save_model_inplace(nn, tmp) != NN_ERROR_NONE) {
        fprintf(stderr, "make_models: couldn't save %s\n", tmp);
        return 1;
      }
      nn_free(nn);
      FILE *f = fopen(tmp, "rb");
      if (!f) {
        fprintf(stderr, "make_models: couldn't read %s\n", tmp);
        return 1;
      }
      char var[64];
      snprintf(var, sizeof(var), "%s_%s", models[m].name, q ? "quantized" : "float");
      printf("\nstatic const uint8_t %s[] __attribute__((aligned(16))) = {", var);
      int c, n = 0;
      while ((c = fgetc(f)) != EOF)
        printf("%s0x%02x", n++ % 16 ? ", " : (n > 1 ? ",\n  " : "\n  "), c);
      printf("\n};\n");
      fclose(f);
      remove(tmp);
      char entry[512];
      int len = snprintf(entry, sizeof(entry), "  {\"%s%s\", %s, sizeof(%s), %s, %d, %d, {", models[m].name,
                         q ? " quantized" : "", var, var, models[m].recurrent ? "true" : "false", in_w, out_w);
      for (int j = 0; j < out_w; j++)
        len += snprintf(entry + len, sizeof(entry) - len, "%s%.9gf", j ? ", " : "", (double)expected[j]);
      snprintf(entry + len, sizeof(entry) - len, "}},\n");
      strncat(entries, entry, sizeof(entries) - strlen(entries) - 1);
    }
  }
  printf("\nconst bench_model_t bench_models[] = {\n%s};\n", entries);
  printf("const int bench_model_count = (int)(sizeof(bench_models) / sizeof(bench_models[0]));\n");
  return 0;
}
