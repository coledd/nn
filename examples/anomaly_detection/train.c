/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Example: pretraining the autoencoder that each anomaly monitor
// fine-tunes to its own machine (see anomaly_monitor.h).
//
// No fault is ever shown to it. The training data is healthy running
// only: TRAIN_MACHINES simulated machines (../predictive_maintenance/
// machine_sim.[ch], every one built slightly differently), each
// commissioned the way the firmware does it, and each of its training
// snapshots standardized with that machine's own band statistics. What
// the network learns is how a healthy machine's standardized fingerprint
// varies from one snapshot to the next as load and speed change, which is
// much the same on every machine, so that a single model can start every
// monitor off; the device then fine-tunes it to the machine it's on.
//
// The network is fleet_new_autoencoder() (fleet.h).

#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fleet.h"
#include "example_seed.h"
#include "nn.h"

#define TRAIN_MACHINES 300
#define VALIDATION_MACHINES 60
#define BATCH 32
#define LEARNING_RATE 0.001f
// Halve the rate after an epoch without improvement, and stop after this
// many halvings, as ../image_classification/train.c does.
#define MAX_HALVINGS 6
#define MAX_EPOCHS 500

typedef struct {
  int rows;
  float *input; // rows x VF_FINGERPRINT_LEN, standardized
} dataset_t;

static anomaly_monitor_t am; // ~120KB: static rather than on the stack

// Commissions `machines` simulated machines and keeps each one's training
// snapshots, standardized with its own statistics.
static dataset_t generate_dataset(int machines)
{
  dataset_t d;
  d.rows = machines * AM_TRAINING_SNAPSHOTS;
  d.input = (float *)fleet_alloc((size_t)d.rows * VF_FINGERPRINT_LEN * sizeof(float));
  const am_calibration_t statistics_only = {.epochs = 0, .margin = {1.0f, 1.0f, 1.0f}};
  float scratch[2 * VF_FINGERPRINT_LEN];
  for (int i = 0; i < machines; i++) {
    machine_t m;
    machine_create(&m);
    anomaly_monitor_init(&am);
    fleet_collect(&am, NULL, &m);
    anomaly_monitor_commission(&am, NULL, &statistics_only, scratch);
    for (int s = 0; s < AM_TRAINING_SNAPSHOTS; s++)
      anomaly_monitor_standardize(&am, am.commissioning[s],
                                  d.input + ((size_t)i * AM_TRAINING_SNAPSHOTS + s) * VF_FINGERPRINT_LEN);
  }
  return d;
}

static float dataset_error(nn_t *nn, const dataset_t *d)
{
  float total = 0.0f;
  for (int i = 0; i < d->rows; i++) {
    float *row = d->input + (size_t)i * VF_FINGERPRINT_LEN;
    total += nn_error(nn, row, row);
  }
  return total / (float)d->rows;
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <model-file>\n", argv[0]);
    printf("  <model-file> : Path to the autoencoder to load or create (e.g., model.txt or model.bin)\n");
    return 1;
  }
  const char *model_path = argv[1];
  // NN_SEED, or the clock (see example_seed.h).
  example_seed();

  printf("Simulating %d training machines and %d validation machines, healthy, %d snapshots each...\n",
         TRAIN_MACHINES, VALIDATION_MACHINES, AM_COMMISSIONING_SNAPSHOTS);
  fflush(stdout);
  dataset_t train_data = generate_dataset(TRAIN_MACHINES);
  dataset_t validation_data = generate_dataset(VALIDATION_MACHINES);

  // Resume from an existing model if there is one (see
  // ../predictive_maintenance/train.c).
  nn_model_format_t existing_format = nn_model_format(model_path);
  nn_t *nn = nn_load_model(model_path);
  bool resuming = (nn != NULL);
  if (nn == NULL) {
    printf("Creating new model.\n");
    nn = fleet_new_autoencoder();
    if (nn == NULL) {
      printf("Error: Failed to initialize new neural network.\n");
      return 1;
    }
  } else {
    printf("Using existing model file: %s\n", model_path);
    if (nn->width[0] != VF_FINGERPRINT_LEN || nn->width[nn->depth - 1] != VF_FINGERPRINT_LEN) {
      printf("Error: Loaded model dimensions do not match expected: %d %d.\n", VF_FINGERPRINT_LEN, VF_FINGERPRINT_LEN);
      nn_free(nn);
      return 1;
    }
  }
  if (nn_set_optimizer(nn, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f) != NN_ERROR_NONE ||
      nn_set_batch_size(nn, BATCH) != NN_ERROR_NONE) {
    fprintf(stderr, "Error: could not set up Adam with batches of %d.\n", BATCH);
    return 1;
  }
  float best_validation_error = FLT_MAX;
  if (resuming) {
    best_validation_error = dataset_error(nn, &validation_data);
    printf("Starting validation error (existing model): %.5f\n", best_validation_error);
  }
  int *order = (int *)fleet_alloc((size_t)train_data.rows * sizeof(int));
  for (int i = 0; i < train_data.rows; i++)
    order[i] = i;
  float learning_rate = LEARNING_RATE, train_error = 0.0f, validation_error = 0.0f;
  int epochs = 0, halvings = 0;
  printf("train error, validation error, learning rate\n");
  while (epochs < MAX_EPOCHS) {
    for (int i = train_data.rows - 1; i > 0; i--) {
      int j = rand() % (i + 1);
      int tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    float total = 0.0f;
    for (int i = 0; i < train_data.rows; i++) {
      float *row = train_data.input + (size_t)order[i] * VF_FINGERPRINT_LEN;
      total += nn_train(nn, row, row, learning_rate);
    }
    nn_train_flush(nn, learning_rate);
    train_error = total / (float)train_data.rows;
    validation_error = dataset_error(nn, &validation_data);
    epochs++;
    printf("%.5f, %.5f, %.6f\n", train_error, validation_error, learning_rate);
    fflush(stdout);
    if (validation_error < best_validation_error) {
      best_validation_error = validation_error;
      nn_error_t save_err = nn_save_model_replace(nn, model_path, resuming ? existing_format : NN_MODEL_FORMAT_UNKNOWN);
      if (save_err != NN_ERROR_NONE) {
        fprintf(stderr, "Error: could not save the model to %s (error %d).\n", model_path, (int)save_err);
        exit(1);
      }
    } else {
      if (++halvings > MAX_HALVINGS)
        break;
      learning_rate *= 0.5f;
    }
  }
  free(order);
  printf("Final (last epoch) train error: %f, validation error: %f\n", train_error, validation_error);
  printf("Best validation error (the model saved to disk): %f\n", best_validation_error);
  printf("Training epochs: %d\n", epochs);
  free(train_data.input);
  free(validation_data.input);
  nn_free(nn);
  return 0;
}
