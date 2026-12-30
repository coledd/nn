/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// How fast nn_predict() and nn_train() run, on models shaped like the
// examples'. Each figure is the time per call of the fastest of several
// short timed runs: anything else running on the machine -- other
// processes, interrupts, a core clocking down -- can only add time, so
// the fastest run is the steadiest estimate of the code's own cost. The
// spread beside it is how much slower the median run was, a measure of
// how noisy the machine was; a change between two runs has to beat it to
// mean anything.
//
//   ./bench                  print the table
//   ./bench --save FILE      also save it, as a baseline
//   ./bench --compare FILE   print each figure's change from a baseline,
//                            flagging changes bigger than the noise
//   ./bench --filter TEXT    only the benchmark named TEXT, or if none is,
//                            those whose names contain it
//   ./bench --calls N        no timing: just N calls of each benchmark, for
//                            counting instructions with perf stat, which
//                            other load on the machine doesn't change (the
//                            difference between N and 2N calls is the
//                            cost of N, without the setup)
//
// Timings are this machine's: compare runs from the same machine, idle,
// and the same compiler.

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nn.h"

#define RUNS 21            // timed runs per benchmark
#define RUN_SECONDS 0.015  // roughly how long each run takes
#define SAMPLES 16         // distinct inputs cycled through
#define SEQUENCE 16        // timesteps per recurrent sequence (and BPTT depth)
#define MAX_RESULTS 64

static volatile float sink; // where outputs go, so no call can be optimized away

static double now(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static void add(nn_t *nn, layer_type_t type, int width, int activation, void *config)
{
  if (nn_add_layer(nn, type, width, activation, config) != NN_ERROR_NONE) {
    fprintf(stderr, "bench: could not build a model\n");
    exit(2);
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

// character_recognition/train_cnn.c's network, without its DROPOUT layer
// (which nn_predict() skips, and whose random masks would only add noise
// to training's timings).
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

// wake_word_detection/train_gru.c's shape (20 mel bins, 32 hidden units),
// with each recurrent layer type.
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

typedef enum { PREDICT, PREDICT_QUANTIZED, TRAIN } mode_t_;

typedef struct {
  const char *name;
  nn_t *(*build)(void);
  mode_t_ mode;
  nn_optimizer_t optimizer;
  int batch;      // nn_set_batch_size()
  int bptt;       // nn_set_bptt_depth()
  bool recurrent; // inputs are timesteps of a sequence, reset every SEQUENCE
} bench_t;

static const bench_t benches[] = {
    {"fc predict", fc_model, PREDICT, NN_OPTIMIZER_SGD, 1, 1, false},
    {"fc predict quantized", fc_model, PREDICT_QUANTIZED, NN_OPTIMIZER_SGD, 1, 1, false},
    {"fc train sgd", fc_model, TRAIN, NN_OPTIMIZER_SGD, 1, 1, false},
    {"fc train momentum", fc_model, TRAIN, NN_OPTIMIZER_MOMENTUM, 1, 1, false},
    {"fc train adam", fc_model, TRAIN, NN_OPTIMIZER_ADAM, 1, 1, false},
    {"fc train sgd batch 32", fc_model, TRAIN, NN_OPTIMIZER_SGD, 32, 1, false},
    {"fc train adam batch 32", fc_model, TRAIN, NN_OPTIMIZER_ADAM, 32, 1, false},
    {"cnn predict", cnn_model, PREDICT, NN_OPTIMIZER_SGD, 1, 1, false},
    {"cnn predict quantized", cnn_model, PREDICT_QUANTIZED, NN_OPTIMIZER_SGD, 1, 1, false},
    {"cnn train sgd", cnn_model, TRAIN, NN_OPTIMIZER_SGD, 1, 1, false},
    {"cnn train adam", cnn_model, TRAIN, NN_OPTIMIZER_ADAM, 1, 1, false},
    {"cnn train adam batch 32", cnn_model, TRAIN, NN_OPTIMIZER_ADAM, 32, 1, false},
    {"rnn predict", rnn_model, PREDICT, NN_OPTIMIZER_SGD, 1, 1, true},
    {"rnn predict quantized", rnn_model, PREDICT_QUANTIZED, NN_OPTIMIZER_SGD, 1, 1, true},
    {"rnn train adam", rnn_model, TRAIN, NN_OPTIMIZER_ADAM, 1, 1, true},
    {"rnn train adam bptt 16", rnn_model, TRAIN, NN_OPTIMIZER_ADAM, SEQUENCE, SEQUENCE, true},
    {"lstm predict", lstm_model, PREDICT, NN_OPTIMIZER_SGD, 1, 1, true},
    {"lstm predict quantized", lstm_model, PREDICT_QUANTIZED, NN_OPTIMIZER_SGD, 1, 1, true},
    {"lstm train adam", lstm_model, TRAIN, NN_OPTIMIZER_ADAM, 1, 1, true},
    {"lstm train adam bptt 16", lstm_model, TRAIN, NN_OPTIMIZER_ADAM, SEQUENCE, SEQUENCE, true},
    {"gru predict", gru_model, PREDICT, NN_OPTIMIZER_SGD, 1, 1, true},
    {"gru predict quantized", gru_model, PREDICT_QUANTIZED, NN_OPTIMIZER_SGD, 1, 1, true},
    {"gru train adam", gru_model, TRAIN, NN_OPTIMIZER_ADAM, 1, 1, true},
    {"gru train adam bptt 16", gru_model, TRAIN, NN_OPTIMIZER_ADAM, SEQUENCE, SEQUENCE, true},
};
#define NUM_BENCHES (int)(sizeof(benches) / sizeof(benches[0]))

typedef struct {
  char name[64];
  double ns, spread; // fastest run's ns per call; how much slower the median run was, as a fraction
} result_t;

static float inputs[SAMPLES][784], targets[SAMPLES][10];

// Runs `calls` calls of the benchmark's operation.
static void run(const bench_t *b, nn_t *nn, long calls)
{
  const int out_w = (int)nn->width[nn->depth - 1];
  float acc = 0.0f;
  for (long i = 0; i < calls; i++) {
    const int k = (int)(i % SAMPLES);
    if (b->recurrent && i % SEQUENCE == 0)
      nn_reset_state(nn);
    if (b->mode == TRAIN) {
      float loss;
      nn_train_checked(nn, inputs[k], targets[k], 0.001f, &loss);
      acc += loss;
    } else {
      const float *out = nn_predict(nn, inputs[k]);
      acc += out[i % out_w];
    }
  }
  sink += acc;
}

// Whether benchmark i is one --filter selects.
static bool selected(int i, const char *filter)
{
  if (!filter)
    return true;
  for (int j = 0; j < NUM_BENCHES; j++)
    if (strcmp(benches[j].name, filter) == 0)
      return i == j;
  return strstr(benches[i].name, filter) != NULL;
}

static int compare_doubles(const void *a, const void *b)
{
  const double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static result_t measure(const bench_t *b, long fixed_calls)
{
  srand(1);
  nn_t *nn = b->build();
  bool ok = true;
  if (b->mode == PREDICT_QUANTIZED)
    ok = nn_quantize(nn) == NN_ERROR_NONE;
  if (b->mode == TRAIN) {
    ok = nn_set_optimizer(nn, b->optimizer, 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE &&
         nn_set_batch_size(nn, b->batch) == NN_ERROR_NONE && nn_set_bptt_depth(nn, b->bptt) == NN_ERROR_NONE;
  }
  if (!ok) {
    fprintf(stderr, "bench: couldn't set up %s\n", b->name);
    exit(2);
  }
  if (fixed_calls > 0) {
    run(b, nn, fixed_calls);
    nn_free(nn);
    return (result_t){.ns = 0.0};
  }
  // Warm up, and find how many calls take about RUN_SECONDS. A multiple
  // of SEQUENCE and of the batch, so every run does whole sequences and
  // batches.
  const long unit = SEQUENCE * (b->batch > 1 ? b->batch : 1);
  long calls = unit;
  for (;;) {
    const double t0 = now();
    run(b, nn, calls);
    const double dt = now() - t0;
    if (dt >= RUN_SECONDS / 4) {
      calls = (long)((double)calls * RUN_SECONDS / dt / (double)unit + 1) * unit;
      break;
    }
    calls *= 4;
  }
  double ns[RUNS];
  for (int r = 0; r < RUNS; r++) {
    const double t0 = now();
    run(b, nn, calls);
    ns[r] = (now() - t0) * 1e9 / (double)calls;
  }
  nn_free(nn);
  qsort(ns, RUNS, sizeof(double), compare_doubles);
  result_t res;
  snprintf(res.name, sizeof(res.name), "%s", b->name);
  res.ns = ns[0];
  res.spread = ns[RUNS / 2] / ns[0] - 1.0;
  return res;
}

// A baseline saved with --save: one "name<TAB>ns<TAB>spread" line each.
static int load_baseline(const char *path, result_t *out)
{
  FILE *f = fopen(path, "r");
  if (!f) {
    fprintf(stderr, "bench: can't read %s\n", path);
    exit(2);
  }
  char line[256];
  int n = 0;
  while (n < MAX_RESULTS && fgets(line, sizeof(line), f)) {
    if (line[0] == '#')
      continue;
    char *tab1 = strchr(line, '\t'), *tab2 = tab1 ? strchr(tab1 + 1, '\t') : NULL;
    if (!tab2)
      continue;
    *tab1 = '\0';
    snprintf(out[n].name, sizeof(out[n].name), "%s", line);
    out[n].ns = strtod(tab1 + 1, NULL);
    out[n].spread = strtod(tab2 + 1, NULL);
    n++;
  }
  fclose(f);
  return n;
}

static const char *cpu_name(void)
{
  static char name[128] = "unknown CPU";
  FILE *f = fopen("/proc/cpuinfo", "r");
  if (!f)
    return name;
  char line[256];
  while (fgets(line, sizeof(line), f)) {
    if (strncmp(line, "model name", 10) == 0) {
      const char *colon = strchr(line, ':');
      if (colon) {
        snprintf(name, sizeof(name), "%s", colon + 2);
        name[strcspn(name, "\n")] = '\0';
      }
      break;
    }
  }
  fclose(f);
  return name;
}

static void usage(void)
{
  fprintf(stderr, "usage: bench [--save FILE] [--compare FILE] [--filter TEXT] [--calls N]\n");
  exit(2);
}

int main(int argc, char *argv[])
{
  const char *save = NULL, *compare = NULL, *filter = NULL;
  long fixed_calls = 0;
  for (int i = 1; i < argc; i++) {
    if (i + 1 >= argc)
      usage();
    if (strcmp(argv[i], "--save") == 0)
      save = argv[++i];
    else if (strcmp(argv[i], "--compare") == 0)
      compare = argv[++i];
    else if (strcmp(argv[i], "--filter") == 0)
      filter = argv[++i];
    else if (strcmp(argv[i], "--calls") == 0 && (fixed_calls = strtol(argv[i + 1], NULL, 10)) > 0)
      i++;
    else
      usage();
  }
  static result_t base[MAX_RESULTS];
  const int n_base = compare ? load_baseline(compare, base) : 0;
  for (int k = 0; k < SAMPLES; k++) {
    for (int i = 0; i < 784; i++)
      inputs[k][i] = 0.5f + 0.5f * sinf(0.37f * (float)i + 1.9f * (float)k);
    for (int j = 0; j < 10; j++)
      targets[k][j] = j == k % 10 ? 1.0f : 0.0f;
  }
  if (fixed_calls > 0) {
    for (int i = 0; i < NUM_BENCHES; i++)
      if (selected(i, filter))
        measure(&benches[i], fixed_calls);
    return 0;
  }
  char header[256];
  snprintf(header, sizeof(header), "# %s, %s", cpu_name(), __VERSION__);
  printf("%s\n", header);
  if (compare)
    printf("%-26s %12s %8s %12s %9s\n", "benchmark", "ns/call", "spread", "baseline", "change");
  else
    printf("%-26s %12s %8s\n", "benchmark", "ns/call", "spread");
  static result_t results[MAX_RESULTS];
  int n = 0, slower = 0, faster = 0;
  for (int i = 0; i < NUM_BENCHES; i++) {
    if (!selected(i, filter))
      continue;
    const result_t r = results[n++] = measure(&benches[i], 0);
    printf("%-26s %12.0f %7.1f%%", r.name, r.ns, 100.0 * r.spread);
    for (int j = 0; compare && j < n_base; j++) {
      if (strcmp(base[j].name, r.name) != 0)
        continue;
      // A change counts once it's well outside both runs' noise, and
      // at least 3%.
      const double change = r.ns / base[j].ns - 1.0;
      const double noise = fmax(0.03, 2.0 * (r.spread + base[j].spread));
      const char *flag = change > noise ? "  slower" : change < -noise ? "  faster" : "";
      slower += change > noise;
      faster += change < -noise;
      printf(" %12.0f %+8.1f%%%s", base[j].ns, 100.0 * change, flag);
    }
    printf("\n");
    fflush(stdout);
  }
  if (compare)
    printf("%d slower, %d faster, the rest within noise\n", slower, faster);
  if (save) {
    FILE *f = fopen(save, "w");
    if (!f) {
      fprintf(stderr, "bench: can't write %s\n", save);
      return 2;
    }
    fprintf(f, "%s\n", header);
    for (int i = 0; i < n; i++)
      fprintf(f, "%s\t%.1f\t%.4f\n", results[i].name, results[i].ns, results[i].spread);
    if (fclose(f) != 0) {
      fprintf(stderr, "bench: can't write %s\n", save);
      return 2;
    }
  }
  return 0;
}
