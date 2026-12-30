/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Example: training the beat classifier (ecg_monitor.h) on the MIT-BIH
// Arrhythmia Database's DS1 records (mitdb.h).
//
// The beats are the ones the monitor itself finds, run over each record
// exactly as on the device, each labelled with the cardiologists' label of
// the annotated beat it matches. Four DS1 patients are held out to choose
// when to stop, so the stopping point is chosen on people the network
// hasn't seen, as it will be used.
//
// Normal beats outnumber the rest about 13 to 1, and fusion beats 200 to
// 1, so each training step draws a class first (class_share), then a beat
// of that class, then varies it: its amplitude (electrode contact and body
// shape vary from person to person), a baseline offset and noise, and its
// timing a little. Without the balancing, the network can do well by
// calling nearly everything normal.

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ecg_monitor.h"
#include "example_seed.h"
#include "mitdb.h"
#include "nn.h"

#define LEARNING_RATE 0.0003f
#define BATCH 32
#define EPOCH_BEATS 4096
#define PATIENCE 5
#define MAX_HALVINGS 4
#define MAX_EPOCHS 200

// How often each class is drawn.
static const float class_share[ECG_CLASSES] = { 0.55f, 0.2f, 0.2f, 0.05f };

typedef struct {
  mitdb_beat_t *beat;
  int count, capacity;
  int *by_class[ECG_CLASSES];
  int class_count[ECG_CLASSES];
} beat_set_t;

static int add_record(beat_set_t *s, const mitdb_beats_t *b)
{
  for (int k = 0; k < b->count; k++) {
    if (b->beat[k].label < 0)
      continue;
    if (s->count == s->capacity) {
      s->capacity = s->capacity ? 2 * s->capacity : 4096;
      mitdb_beat_t *grown = realloc(s->beat, (size_t)s->capacity * sizeof(*grown));
      if (grown == NULL)
        return -1;
      s->beat = grown;
    }
    s->beat[s->count++] = b->beat[k];
  }
  return 0;
}

static void beat_set_free(beat_set_t *s)
{
  free(s->beat);
  for (int c = 0; c < ECG_CLASSES; c++)
    free(s->by_class[c]);
}

static int index_classes(beat_set_t *s)
{
  for (int c = 0; c < ECG_CLASSES; c++) {
    s->by_class[c] = malloc((size_t)(s->count + 1) * sizeof(int));
    if (s->by_class[c] == NULL)
      return -1;
    s->class_count[c] = 0;
  }
  for (int k = 0; k < s->count; k++) {
    const int c = s->beat[k].label;
    s->by_class[c][s->class_count[c]++] = k;
  }
  return 0;
}

static float uniform01(void)
{
  return (float)rand() / (float)RAND_MAX;
}

// A varied copy of a training beat, as the network's input.
static void augment(const mitdb_beat_t *b, float input[ECG_INPUTS])
{
  ecg_example_t e;
  ecg_example(b->window, b->feature, (ecg_class_t)b->label, &e);
  ecg_augment(&e, input);
}

// Cross-entropy averaged over each class's beats, then over N, S and V:
// each class counts the same, however rare. Fusion beats are left out of
// it: the four validation patients have 16 between them, too few to steer
// by (EC57's headline figures are for S and V beats, too).
static double validation_error(nn_t *nn, const beat_set_t *s, float *input)
{
  double sum[ECG_CLASSES] = { 0 };
  int n[ECG_CLASSES] = { 0 };
  for (int k = 0; k < s->count; k++) {
    const mitdb_beat_t *b = &s->beat[k];
    ecg_beat_input(b->window, b->feature, input);
    const float p = nn_predict(nn, input)[b->label];
    sum[b->label] -= log(p > 1e-7f ? p : 1e-7f);
    n[b->label]++;
  }
  double total = 0.0;
  int classes = 0;
  for (int c = 0; c < ECG_F; c++)
    if (n[c]) {
      total += sum[c] / n[c];
      classes++;
    }
  return classes ? total / classes : 0.0;
}

int main(int argc, char *argv[])
{
  unsigned without = 0;
  int arg = 1;
  while (arg + 1 < argc && strcmp(argv[arg], "--without") == 0 && mitdb_without_flag(argv[arg + 1])) {
    without |= mitdb_without_flag(argv[arg + 1]);
    arg += 2;
  }
  if (argc - arg != 2) {
    printf("Usage: %s [--without template|rhythm]... <data-dir> <model-file>\n", argv[0]);
    printf("  --without X  : leave out the difference from the usual beat, or the timing features\n");
    printf("  <data-dir>   : the extracted MIT-BIH Arrhythmia Database (see README.md)\n");
    printf("  <model-file> : the model to load or create (e.g., model.txt or model.bin)\n");
    return 1;
  }
  const char *data_dir = argv[arg], *model_path = argv[arg + 1];
  example_seed();

  beat_set_t train = { 0 }, validation = { 0 };
  for (int i = 0; i < MITDB_RECORDS; i++) {
    mitdb_record_t r;
    mitdb_beats_t b;
    if (mitdb_load(data_dir, mitdb_ds1[i], &r) != 0)
      return 1;
    const bool held_out = mitdb_is_validation(mitdb_ds1[i]);
    if (mitdb_find_beats(&r, &b) != 0) {
      fprintf(stderr, "Error: out of memory.\n");
      return 1;
    }
    mitdb_without(&b, without);
    if (add_record(held_out ? &validation : &train, &b) != 0) {
      fprintf(stderr, "Error: out of memory.\n");
      return 1;
    }
    mitdb_beats_free(&b);
    mitdb_free(&r);
  }
  if (index_classes(&train) != 0 || index_classes(&validation) != 0) {
    fprintf(stderr, "Error: out of memory.\n");
    return 1;
  }
  printf("Training beats (%d DS1 records): N %d, S %d, V %d, F %d\n", MITDB_RECORDS - MITDB_VALIDATION, train.class_count[0],
         train.class_count[1], train.class_count[2], train.class_count[3]);
  printf("Validation beats (records");
  for (int v = 0; v < MITDB_VALIDATION; v++)
    printf(" %s", mitdb_validation[v]);
  printf("): N %d, S %d, V %d, F %d\n", validation.class_count[0], validation.class_count[1], validation.class_count[2],
         validation.class_count[3]);

  nn_model_format_t existing_format = nn_model_format(model_path);
  nn_t *nn = nn_load_model(model_path);
  const bool resuming = nn != NULL;
  if (nn == NULL) {
    printf("Creating new model.\n");
    nn = ecg_classifier_new();
    if (nn == NULL) {
      fprintf(stderr, "Error: Failed to initialize new neural network.\n");
      return 1;
    }
  } else {
    printf("Using existing model file: %s\n", model_path);
    if (nn->width[0] != ECG_INPUTS || nn->width[nn->depth - 1] != ECG_CLASSES) {
      fprintf(stderr, "Error: %s isn't a beat classifier.\n", model_path);
      nn_free(nn);
      return 1;
    }
  }
  if (nn_set_optimizer(nn, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f) != NN_ERROR_NONE || nn_set_batch_size(nn, BATCH) != NN_ERROR_NONE) {
    fprintf(stderr, "Error: could not set up training.\n");
    return 1;
  }
  float input[ECG_INPUTS];
  double best = resuming ? validation_error(nn, &validation, input) : DBL_MAX;
  if (resuming)
    printf("Starting validation error (existing model): %.4f\n", best);

  float rate = LEARNING_RATE;
  int epochs = 0, halvings = 0, stale = 0;
  double train_error = 0.0, error = 0.0;
  printf("epoch, train error, validation error, learning rate\n");
  while (epochs < MAX_EPOCHS && halvings <= MAX_HALVINGS) {
    double sum = 0.0;
    for (int k = 0; k < EPOCH_BEATS; k++) {
      float u = uniform01();
      int c = 0;
      while (c < ECG_CLASSES - 1 && u >= class_share[c]) {
        u -= class_share[c];
        c++;
      }
      float target[ECG_CLASSES] = { 0 };
      target[c] = 1.0f;
      augment(&train.beat[train.by_class[c][rand() % train.class_count[c]]], input);
      sum += nn_train(nn, input, target, rate);
    }
    nn_train_flush(nn, rate);
    train_error = sum / EPOCH_BEATS;
    error = validation_error(nn, &validation, input);
    epochs++;
    printf("%d, %.4f, %.4f, %g\n", epochs, train_error, error, rate);
    fflush(stdout);
    // Not isfinite(): -Ofast assumes every value finite and deletes it.
    if (!(error < 1e30)) {
      fprintf(stderr, "Error: training diverged.\n");
      return 1;
    }
    if (error < best) {
      best = error;
      stale = 0;
      const nn_error_t e = nn_save_model_replace(nn, model_path, resuming ? existing_format : NN_MODEL_FORMAT_UNKNOWN);
      if (e != NN_ERROR_NONE) {
        fprintf(stderr, "Error: could not save the model to %s (error %d).\n", model_path, (int)e);
        return 1;
      }
    } else if (++stale >= PATIENCE) {
      rate *= 0.5f;
      halvings++;
      stale = 0;
    }
  }
  printf("Final (last epoch) train error: %.4f, validation error: %.4f\n", train_error, error);
  printf("Best validation error (the model saved to disk): %.4f\n", best);
  printf("Training epochs: %d\n", epochs);
  nn_free(nn);
  beat_set_free(&train);
  beat_set_free(&validation);
  return 0;
}
