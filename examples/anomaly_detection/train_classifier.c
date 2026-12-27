/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Trains predictive maintenance's classifier exactly as
// ../predictive_maintenance/train.c does (with the baseline), except that
// one fault is left out of its training data: a stand-in for a fault
// nobody anticipated when the classifier was built. test.c then runs it
// on machines developing that fault, next to the anomaly detectors, which
// were never shown any fault at all.
//
// The network keeps all CONDITION_COUNT outputs, so the model works with
// test.c and health_monitor.c unchanged; the left-out condition's output
// just never has a training example.

#include <float.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "machine_sim.h"
#include "example_seed.h"
#include "nn.h"

// As in ../predictive_maintenance/train.c.
#define EARLY_STOPPING_PATIENCE 10
#define MAX_EPOCHS 500
#define TRAIN_MACHINES 400
#define VALIDATION_MACHINES 80
#define SNAPSHOTS_PER_MACHINE 16
#define MIN_TRAINING_SEVERITY 0.05f

typedef struct {
  int rows;
  float *input;  // rows x HM_INPUTS_WITH_BASELINE
  float *target; // rows x CONDITION_COUNT
} dataset_t;

static health_monitor_t hm;

static dataset_t generate_dataset(int machines, machine_condition_t without)
{
  dataset_t d;
  d.rows = machines * SNAPSHOTS_PER_MACHINE;
  d.input = (float *)malloc((size_t)d.rows * HM_INPUTS_WITH_BASELINE * sizeof(float));
  d.target = (float *)calloc((size_t)d.rows * CONDITION_COUNT, sizeof(float));
  if (d.input == NULL || d.target == NULL) {
    fprintf(stderr, "Error: Out of memory generating dataset.\n");
    exit(1);
  }
  int row = 0;
  for (int i = 0; i < machines; i++) {
    machine_t m;
    machine_create(&m);
    health_monitor_init(&hm, HM_INPUTS_WITH_BASELINE);
    machine_commission(&hm, &m);
    for (int j = 0; j < SNAPSHOTS_PER_MACHINE; j++) {
      machine_condition_t c;
      do
        c = (machine_condition_t)(rand() % CONDITION_COUNT);
      while (c == without);
      health_report_t report;
      machine_observe(&hm, NULL, &m, c, sim_uniform(MIN_TRAINING_SEVERITY, 1.0f), &report);
      memcpy(d.input + (size_t)row * HM_INPUTS_WITH_BASELINE, report.model_input, HM_INPUTS_WITH_BASELINE * sizeof(float));
      d.target[(size_t)row * CONDITION_COUNT + c] = 1.0f;
      row++;
    }
  }
  return d;
}

static float dataset_error(nn_t *nn, const dataset_t *d)
{
  float total = 0.0f;
  for (int i = 0; i < d->rows; i++)
    total += nn_error(nn, d->input + (size_t)i * HM_INPUTS_WITH_BASELINE, d->target + (size_t)i * CONDITION_COUNT);
  return total / (float)d->rows;
}

int main(int argc, char *argv[]) {
  machine_condition_t without = CONDITION_COUNT;
  if (argc == 3)
    for (int c = 1; c < CONDITION_COUNT; c++)
      if (strcmp(argv[1], condition_names[c]) == 0)
        without = (machine_condition_t)c;
  if (without == CONDITION_COUNT) {
    printf("Usage: %s <fault> <model-file>\n", argv[0]);
    printf("  <fault>      : the fault to leave out:");
    for (int c = 1; c < CONDITION_COUNT; c++)
      printf(" %s", condition_names[c]);
    printf("\n  <model-file> : where to save the classifier (a new file)\n");
    return 1;
  }
  const char *model_path = argv[2];
  example_seed();
  printf("Training predictive maintenance's classifier without %s.\n", condition_names[without]);
  fflush(stdout);
  dataset_t train_data = generate_dataset(TRAIN_MACHINES, without);
  dataset_t validation_data = generate_dataset(VALIDATION_MACHINES, without);

  nn_t *nn = nn_init();
  if (nn == NULL ||
      nn_add_layer(nn, LAYER_TYPE_INPUT, HM_INPUTS_WITH_BASELINE, ACTIVATION_FUNCTION_TYPE_NONE, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_FC, 32, ACTIVATION_FUNCTION_TYPE_GELU, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_FC, 16, ACTIVATION_FUNCTION_TYPE_GELU, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_OUTPUT, CONDITION_COUNT, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL) != NN_ERROR_NONE) {
    printf("Error: Failed to initialize the network.\n");
    return 1;
  }
  int *order = (int *)malloc((size_t)train_data.rows * sizeof(int));
  if (order == NULL) {
    fprintf(stderr, "Error: Out of memory.\n");
    return 1;
  }
  for (int i = 0; i < train_data.rows; i++)
    order[i] = i;
  float learning_rate = 0.01f, best_validation_error = FLT_MAX;
  int epochs = 0, epochs_since_improvement = 0;
  while (epochs < MAX_EPOCHS) {
    for (int i = train_data.rows - 1; i > 0; i--) {
      int j = rand() % (i + 1);
      int tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    for (int i = 0; i < train_data.rows; i++) {
      int r = order[i];
      nn_train(nn, train_data.input + (size_t)r * HM_INPUTS_WITH_BASELINE, train_data.target + (size_t)r * CONDITION_COUNT,
               learning_rate);
    }
    float validation_error = dataset_error(nn, &validation_data);
    epochs++;
    if (validation_error < best_validation_error) {
      best_validation_error = validation_error;
      epochs_since_improvement = 0;
      nn_error_t err = nn_save_model_replace(nn, model_path, NN_MODEL_FORMAT_UNKNOWN);
      if (err != NN_ERROR_NONE) {
        fprintf(stderr, "Error: could not save the model to %s (error %d).\n", model_path, (int)err);
        return 1;
      }
    } else if (++epochs_since_improvement >= EARLY_STOPPING_PATIENCE) {
      break;
    }
  }
  printf("Best validation error (the model saved to disk): %f after %d epochs\n", best_validation_error, epochs);
  free(order);
  free(train_data.input);
  free(train_data.target);
  free(validation_data.input);
  free(validation_data.target);
  nn_free(nn);
  return 0;
}
