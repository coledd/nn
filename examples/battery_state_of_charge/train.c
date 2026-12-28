/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Example: training the state-of-charge estimator (soc_estimator.h) on the
// LG 18650HG2 drive cycles (cell_data.h).
//
// The network steps through each training cycle one second at a time, as
// the device will, with its hidden state carried from second to second.
// Each second's error is backpropagated BPTT_DEPTH seconds back through the
// GRU (nn_set_bptt_depth()), with one weight update per BPTT_DEPTH seconds,
// so the weights stay fixed over the span the gradient covers. Without
// that, the GRU learns nothing about holding information over time on
// purpose: README.md section 5.4 measures what the depth is worth.
//
// RANDOM_START of the passes begin at a random second of the cycle rather
// than at full charge, with the hidden state cleared, as after a reset in
// the field. Otherwise the network can learn that a fresh state means a
// full cell, and an estimator that joins a discharge partway through
// starts from 100%.
//
// Early stopping on the validation cycles (Mixed2 at each temperature): the
// rate halves after PATIENCE epochs without improvement, and training stops
// after MAX_HALVINGS halvings.

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cell_data.h"
#include "example_seed.h"
#include "nn.h"
#include "soc_estimator.h"

#define BPTT_DEPTH 64
#define GRADIENT_CLIP 1.0f
#define LEARNING_RATE 0.0003f
#define PASSES_PER_EPOCH 4 // over the training cycles, each in a new order
#define RANDOM_START 0.75f
#define PATIENCE 3
#define MAX_HALVINGS 5
#define MAX_EPOCHS 300

// Mean squared error per second over the validation cycles, each run from
// full charge with a cleared state, as the test runs it.
static double validation_error(nn_t *nn, const cell_data_t *d, int without)
{
  double se = 0.0;
  long n = 0;
  for (int k = 0; k < d->count; k++) {
    const cell_cycle_t *c = &d->cycle[k];
    if (c->split != CELL_VALIDATION || c->ambient == without)
      continue;
    nn_reset_state(nn);
    for (int s = 0; s < c->n; s++) {
      float input[SOC_INPUTS];
      soc_estimator_inputs(c->voltage[s], c->current[s], c->temperature[s], input);
      const float e = nn_predict(nn, input)[0] - c->soc[s];
      se += (double)e * e;
      n++;
    }
  }
  return n ? se / n : 0.0;
}

int main(int argc, char *argv[])
{
  int without = INT32_MIN, depth = BPTT_DEPTH;
  int arg = 1;
  while (arg + 1 < argc && strncmp(argv[arg], "--", 2) == 0) {
    if (strcmp(argv[arg], "--without") == 0)
      without = atoi(argv[arg + 1]);
    else if (strcmp(argv[arg], "--depth") == 0)
      depth = atoi(argv[arg + 1]);
    else
      break;
    arg += 2;
  }
  if (argc - arg != 2 || depth < 1) {
    printf("Usage: %s [--without TEMP] [--depth N] <data-dir> <model-file>\n", argv[0]);
    printf("  --without TEMP : leave out every cycle at this chamber temperature (-20, -10, 0, 10, 25 or 40)\n");
    printf("  --depth N      : backpropagate N seconds through the GRU (default %d)\n", BPTT_DEPTH);
    printf("  <data-dir>     : the LG 18650HG2 dataset, extracted (see README.md)\n");
    printf("  <model-file>   : the model to load or create (e.g., model.txt or model.bin)\n");
    return 1;
  }
  const char *data_dir = argv[arg], *model_path = argv[arg + 1];
  example_seed();

  cell_data_t data;
  if (cell_data_load(data_dir, &data) != 0)
    return 1;
  int train[CELL_TEMPERATURES * 12], train_count = 0;
  long train_seconds = 0, validation_seconds = 0;
  for (int k = 0; k < data.count; k++) {
    if (data.cycle[k].ambient == without)
      continue;
    if (data.cycle[k].split == CELL_TRAIN) {
      train[train_count++] = k;
      train_seconds += data.cycle[k].n;
    } else if (data.cycle[k].split == CELL_VALIDATION) {
      validation_seconds += data.cycle[k].n;
    }
  }
  printf("Training on %d drive cycles (%.1f hours), validating on %.1f hours", train_count, train_seconds / 3600.0, validation_seconds / 3600.0);
  if (without != INT32_MIN)
    printf(", without %d degC", without);
  printf(".\n");

  nn_model_format_t existing_format = nn_model_format(model_path);
  nn_t *nn = nn_load_model(model_path);
  const bool resuming = nn != NULL;
  if (nn == NULL) {
    printf("Creating new model.\n");
    nn = soc_estimator_new();
    if (nn == NULL) {
      fprintf(stderr, "Error: Failed to initialize new neural network.\n");
      return 1;
    }
  } else {
    printf("Using existing model file: %s\n", model_path);
    if (nn->width[0] != SOC_INPUTS || nn->width[nn->depth - 1] != 1) {
      fprintf(stderr, "Error: %s isn't a state-of-charge estimator.\n", model_path);
      nn_free(nn);
      return 1;
    }
  }
  if (nn_set_optimizer(nn, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f) != NN_ERROR_NONE ||
      nn_set_bptt_depth(nn, depth) != NN_ERROR_NONE || nn_set_batch_size(nn, depth) != NN_ERROR_NONE ||
      nn_set_gradient_clip(nn, GRADIENT_CLIP) != NN_ERROR_NONE) {
    fprintf(stderr, "Error: could not set up training.\n");
    return 1;
  }
  double best = resuming ? validation_error(nn, &data, without) : DBL_MAX;
  if (resuming)
    printf("Starting validation RMSE (existing model): %.3f%%\n", 100.0 * sqrt(best));

  float rate = LEARNING_RATE;
  int epochs = 0, halvings = 0, stale = 0;
  double train_error = 0.0, error = 0.0;
  printf("epoch, train RMSE, validation RMSE, learning rate\n");
  while (epochs < MAX_EPOCHS && halvings <= MAX_HALVINGS) {
    double se = 0.0;
    long n = 0;
    for (int pass = 0; pass < PASSES_PER_EPOCH; pass++) {
      for (int i = train_count - 1; i > 0; i--) {
        const int j = rand() % (i + 1), t = train[i];
        train[i] = train[j];
        train[j] = t;
      }
      for (int i = 0; i < train_count; i++) {
        const cell_cycle_t *c = &data.cycle[train[i]];
        int start = 0;
        if ((float)rand() / (float)RAND_MAX < RANDOM_START)
          start = rand() % (c->n * 3 / 4);
        nn_reset_state(nn);
        for (int s = start; s < c->n; s++) {
          float input[SOC_INPUTS], target = c->soc[s];
          soc_estimator_inputs(c->voltage[s], c->current[s], c->temperature[s], input);
          se += 2.0 * nn_train(nn, input, &target, rate); // nn_train returns half the squared error
          n++;
        }
        nn_train_flush(nn, rate);
      }
    }
    train_error = se / n;
    error = validation_error(nn, &data, without);
    epochs++;
    printf("%d, %.3f%%, %.3f%%, %g\n", epochs, 100.0 * sqrt(train_error), 100.0 * sqrt(error), rate);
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
  printf("Final (last epoch) train RMSE: %.3f%%, validation RMSE: %.3f%%\n", 100.0 * sqrt(train_error), 100.0 * sqrt(error));
  printf("Best validation RMSE (the model saved to disk): %.3f%%\n", 100.0 * sqrt(best));
  printf("Training epochs: %d\n", epochs);
  nn_free(nn);
  cell_data_free(&data);
  return 0;
}
