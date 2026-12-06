/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "data_prep.h"
#include "nn.h"

// Scores `model` on every row of `path`: a digit counts as correct when
// the model's most probable class is its label, the usual way MNIST
// results are reported. Prints "<name>: correct/total = accuracy".
static int score(nn_t *model, const char *path, const char *name)
{
  int num_outputs = (int)model->width[model->depth - 1];
  data_t *data = data_load((char *)path, (int)model->width[0], num_outputs);
  if (data == NULL) {
    printf("Error: Could not load %s.\n", path);
    return 1;
  }
  int correct = 0;
  for (int i = 0; i < data->num_rows; i++) {
    // nn_predict() manages its own buffers; don't free the result.
    float *prediction = nn_predict(model, data->input[i]);
    int predicted = 0, label = 0;
    for (int j = 1; j < num_outputs; j++) {
      if (prediction[j] > prediction[predicted])
        predicted = j;
      if (data->target[i][j] > data->target[i][label])
        label = j;
    }
    correct += predicted == label;
  }
  printf("%s: %d/%d = %2.2f%%\n", name, correct, data->num_rows, (correct * 100.0f) / (float)data->num_rows);
  data_free(data);
  return 0;
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <model-file>\n", argv[0]);
    printf("  <model-file> : Path to a saved neural-net model (ascii, binary, or inplace; e.g., model.txt)\n");
    return 1;
  }
  const char *model_path = argv[1];
  // Load a previously saved model, in any of the three formats.
  nn_t *model = nn_load_model(model_path);
  if (model == NULL) {
    fprintf(stderr, "Error: Missing or invalid model file: %s\n", model_path);
    return 1;
  }
  if (score(model, "train.csv", "Train") != 0 || score(model, "test.csv", "Test ") != 0) {
    nn_free(model);
    return 1;
  }
  nn_free(model);
  return 0;
}
