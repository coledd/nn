/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Trains a CNN to tell a cat from a dog in a cropped photo, from the
// train.csv/validation.csv prepare_data.c builds out of the Kaggle Cats and
// Dogs and Oxford-IIIT Pet datasets. The training loop starts from
// ../character_recognition/train_cnn.c's (softmax output, early stopping on
// validation error), with conv+pool stages scaled to this task's 48x48
// color input and a global-average-pooling head instead of fully-connected
// layers. Three things in it are specific to this example: Adam with
// mini-batches, a fresh random mirror and shift of every row each time it
// is used, and halving the learning rate whenever validation error stops
// improving -- see this example's README for what each was measured to be
// worth.

#include <float.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "data_prep.h"
#include "image_prep.h"
#include "example_seed.h"
#include "nn.h"

// A fixed validation-error target doesn't mean much across different loss
// functions/architectures (e.g. cross-entropy's scale isn't MSE's), and
// guessing a new magic number every time one of those changes is fragile.
// Early stopping instead tracks the best validation error seen and stops
// once it hasn't improved for this many epochs in a row, saving only the
// best-so-far model (not necessarily the last epoch's, which may already be
// more overfit) -- self-adjusting to whatever the loss actually is.
#define EARLY_STOPPING_PATIENCE 5
// Hard safety cap so training can't run forever even if validation error
// somehow keeps eking out tiny improvements indefinitely.
#define MAX_EPOCHS 500
// The learning rate is halved after every epoch that doesn't improve
// validation error, and training stops once it has been halved this many
// times in total (1/64 of where it started). Counting the halvings in
// total, not in a row, is what ends a run: with the rate already tiny,
// validation error keeps improving by hair-widths, and each of those
// would otherwise restart the early-stopping count above (one measured
// run went 154 epochs that way, for no gain).
#define MAX_LR_HALVINGS 6
// Online augmentation: each time a training row is used, it is mirrored
// left-right with probability 1/2 and shifted by up to this many pixels
// in each direction (edge pixels repeat into the gap). prepare_data.c's
// rows are fixed, so without this the network saw the exact same ~46,000
// images every epoch and began memorizing them.
#define AUG_MAX_SHIFT 4
// Adam's updates are averaged over this many rows (nn_set_batch_size()).
#define BATCH_SIZE 32
// Channels of the first conv stage; each later stage doubles it. 16 gives
// 98,466 parameters; 8 gives 25,042 and a quarter of the flash, a third
// of the compute and about 100 KiB of RAM instead of about 182 KiB, at
// about 2.5 points less accuracy (see this example's README).
#define BASE_CHANNELS 16

// Writes a randomly mirrored and shifted copy of one CHW row (image_prep.h's
// layout) to `out` -- see AUG_MAX_SHIFT. Uses rand(), so NN_SEED repeats it.
static void augment(const float *in, float *out) {
  int flip = rand() & 1;
  int dx = (rand() % (2 * AUG_MAX_SHIFT + 1)) - AUG_MAX_SHIFT;
  int dy = (rand() % (2 * AUG_MAX_SHIFT + 1)) - AUG_MAX_SHIFT;
  for (int c = 0; c < IMG_CHANNELS; c++) {
    for (int y = 0; y < IMG_SIZE; y++) {
      int sy = y + dy;
      if (sy < 0) sy = 0;
      if (sy >= IMG_SIZE) sy = IMG_SIZE - 1;
      for (int x = 0; x < IMG_SIZE; x++) {
        int sx = (flip ? IMG_SIZE - 1 - x : x) + dx;
        if (sx < 0) sx = 0;
        if (sx >= IMG_SIZE) sx = IMG_SIZE - 1;
        out[(c * IMG_SIZE + y) * IMG_SIZE + x] = in[(c * IMG_SIZE + sy) * IMG_SIZE + sx];
      }
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <model-file>\n", argv[0]);
    printf("  <model-file> : Path to the neural net model to load or create (e.g., model.txt or model.bin)\n");
    return 1;
  }
  const char *model_path = argv[1];
  // Tunable hyperparameters
  int num_inputs = IMG_INPUTS;
  int num_outputs = CLASS_COUNT;
  // Adam's usual starting rate; halved as validation error stalls (see
  // MAX_LR_HALVINGS).
  float learning_rate = 0.001f;
  // End of tunable parameters
  data_t *train_data;
  data_t *validation_data;
  nn_t *nn;
  int j;
  int epochs = 0;
  float train_error = 1.0f;
  float validation_error = 1.0f;
  float total_train_error = 0.0f;
  float total_validation_err = 0.0f;
  // NN_SEED, or the clock (see example_seed.h).
  example_seed();
  // Load the training data into memory
  train_data = data_load("train.csv", num_inputs, num_outputs);
  if (train_data == NULL) {
    printf("Error: Could not load training data (train.csv).\n");
    return 1;
  }
  // Load the validation data into memory
  validation_data = data_load("validation.csv", num_inputs, num_outputs);
  if (validation_data == NULL) {
    printf("Error: Could not load validation data (validation.csv).\n");
    data_free(train_data);
    return 1;
  }
  // Resume from an existing model if there is one. nn_load_model() takes
  // any of the three formats and always returns a trainable model, even
  // for an inplace file. Any load failure (missing file, corrupt file,
  // whatever) just falls through to creating a new model, rather than
  // being treated as a distinct hard error. existing_format is kept to
  // save the result back in the same format.
  nn_model_format_t existing_format = nn_model_format(model_path);
  nn = nn_load_model(model_path);
  bool resuming = (nn != NULL);
  if (nn == NULL) {
    printf("Creating new model.\n");
    nn = nn_init();
    if (nn == NULL) {
      printf("Error: Failed to initialize new neural network.\n");
      data_free(train_data);
      data_free(validation_data);
      return 1;
    }
    // Construct the neural network, layer by layer
    nn_add_layer(nn, LAYER_TYPE_INPUT, num_inputs, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    // Four conv+pool stages, two more than
    // ../character_recognition/train_cnn.c's two: a 48x48 crop of a pet
    // on a couch or a lawn is a lot less clean than a centered digit on
    // a blank background, and every extra stage extracts a further level of
    // features. Channels double as the spatial size halves: 48x48x16 ->
    // 24x24x32 -> 12x12x64 -> 6x6x128, pooled to 3x3x128 (BASE_CHANNELS).
    //
    // Every conv layer uses GELU. Without an activation, a conv layer is
    // linear, leaving max pooling as the only nonlinearity between stages
    // (../character_recognition/train_cnn.c still works that way). Adding
    // GELU was the single biggest improvement measured here -- about +3
    // points of test accuracy at no cost in parameters, RAM, or compute --
    // and it's what made the extra fourth stage and the 48x48 input pay off
    // (neither helped without it). See this example's README for the
    // numbers.
    cnn_t cnn1 = {
      .in_h = IMG_SIZE,
      .in_w = IMG_SIZE,
      .in_channels = IMG_CHANNELS,
      .out_channels = BASE_CHANNELS,
      .kernel_h = 5,
      .kernel_w = 5,
      .stride_h = 1,
      .stride_w = 1,
      .padding_h = 2,
      .padding_w = 2,
      .weight_init = NN_INIT_XAVIER,
      .bias_init = NN_INIT_ZEROS,
    };
    nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, (cnn_t *)&cnn1);
    pool_t pool1 = {
      .in_h = IMG_SIZE,
      .in_w = IMG_SIZE,
      .channels = BASE_CHANNELS,
      .pool_h = 2,
      .pool_w = 2,
      .stride_h = 2,
      .stride_w = 2,
      .pooling_type = POOLING_TYPE_MAX,
    };
    nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (pool_t *)&pool1);
    cnn_t cnn2 = {
      .in_h = IMG_SIZE / 2,
      .in_w = IMG_SIZE / 2,
      .in_channels = BASE_CHANNELS,
      .out_channels = BASE_CHANNELS * 2,
      .kernel_h = 3,
      .kernel_w = 3,
      .stride_h = 1,
      .stride_w = 1,
      .padding_h = 1,
      .padding_w = 1,
      .weight_init = NN_INIT_XAVIER,
      .bias_init = NN_INIT_ZEROS,
    };
    nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, (cnn_t *)&cnn2);
    pool_t pool2 = {
      .in_h = IMG_SIZE / 2,
      .in_w = IMG_SIZE / 2,
      .channels = BASE_CHANNELS * 2,
      .pool_h = 2,
      .pool_w = 2,
      .stride_h = 2,
      .stride_w = 2,
      .pooling_type = POOLING_TYPE_MAX,
    };
    nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (pool_t *)&pool2);
    cnn_t cnn3 = {
      .in_h = IMG_SIZE / 4,
      .in_w = IMG_SIZE / 4,
      .in_channels = BASE_CHANNELS * 2,
      .out_channels = BASE_CHANNELS * 4,
      .kernel_h = 3,
      .kernel_w = 3,
      .stride_h = 1,
      .stride_w = 1,
      .padding_h = 1,
      .padding_w = 1,
      .weight_init = NN_INIT_XAVIER,
      .bias_init = NN_INIT_ZEROS,
    };
    nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, (cnn_t *)&cnn3);
    pool_t pool3 = {
      .in_h = IMG_SIZE / 4,
      .in_w = IMG_SIZE / 4,
      .channels = BASE_CHANNELS * 4,
      .pool_h = 2,
      .pool_w = 2,
      .stride_h = 2,
      .stride_w = 2,
      .pooling_type = POOLING_TYPE_MAX,
    };
    nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (pool_t *)&pool3);
    cnn_t cnn4 = {
      .in_h = IMG_SIZE / 8,
      .in_w = IMG_SIZE / 8,
      .in_channels = BASE_CHANNELS * 4,
      .out_channels = BASE_CHANNELS * 8,
      .kernel_h = 3,
      .kernel_w = 3,
      .stride_h = 1,
      .stride_w = 1,
      .padding_h = 1,
      .padding_w = 1,
      .weight_init = NN_INIT_XAVIER,
      .bias_init = NN_INIT_ZEROS,
    };
    nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, (cnn_t *)&cnn4);
    pool_t pool4 = {
      .in_h = IMG_SIZE / 8,
      .in_w = IMG_SIZE / 8,
      .channels = BASE_CHANNELS * 8,
      .pool_h = 2,
      .pool_w = 2,
      .stride_h = 2,
      .stride_w = 2,
      .pooling_type = POOLING_TYPE_MAX,
    };
    nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (pool_t *)&pool4);
    // Global average pooling: averages each of the 128 3x3 feature maps
    // down to a single value, so the output layer sees 128 inputs -- "how
    // much of each learned feature is anywhere in the crop" -- rather than a
    // flattened 1,152-wide map. A flatten -> 64-unit GELU FC -> 30% dropout
    // head in its place (as ../character_recognition/train_cnn.c uses) was
    // measured, when this example trained on Oxford-IIIT Pet alone, at the
    // same accuracy within run-to-run noise with 6x the parameters. With no
    // FC layer left to overfit, this head also needs no dropout.
    pool_t gap = {
      .in_h = IMG_SIZE / 16,
      .in_w = IMG_SIZE / 16,
      .channels = BASE_CHANNELS * 8,
      .pool_h = IMG_SIZE / 16,
      .pool_w = IMG_SIZE / 16,
      .stride_h = IMG_SIZE / 16,
      .stride_w = IMG_SIZE / 16,
      .pooling_type = POOLING_TYPE_AVG,
    };
    nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, (pool_t *)&gap);
    // Two-way softmax rather than a single sigmoid output, so test.c/
    // predict.c read it the same way as every other multi-class example
    // here -- and so adding a third class (fox, bobcat, ...) later is a
    // CLASS_COUNT change, not a different output layer.
    nn_add_layer(nn, LAYER_TYPE_OUTPUT, num_outputs, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  } else {
    printf("Using existing model file: %s\n", model_path);
    // Verify that model dimensions match expected inputs/outputs
    if ((nn->width[0] != (uint32_t)num_inputs) ||
        (nn->width[nn->depth - 1] != (uint32_t)num_outputs)) {
      printf("Error: Loaded model dimensions do not match expected: %d %d.\n", num_inputs, num_outputs);
      nn_free(nn);
      data_free(train_data);
      data_free(validation_data);
      return 1;
    }
  }
  // Establish a validation-error baseline before training: for a resumed
  // model, this is its current validation error, so early stopping (and
  // "only save on improvement" below) can't immediately overwrite an
  // already-good saved model with a worse one just because epoch 1 of this
  // run happens to land above where the previous run left off. For a brand
  // new model, there's nothing to beat yet, so +infinity makes the very
  // first epoch always count as an improvement.
  float best_validation_error = FLT_MAX;
  if (resuming) {
    total_validation_err = 0.0f;
    for (j = 0; j < validation_data->num_rows; j++) {
      total_validation_err += nn_error(nn, validation_data->input[j], validation_data->target[j]);
    }
    best_validation_error = total_validation_err / (float)validation_data->num_rows;
    printf("Starting validation error (existing model): %.5f\n", best_validation_error);
  }
  int epochs_since_improvement = 0;
  int lr_halvings = 0;
  // Adam's moment accumulators aren't saved to the model file (see
  // nn_set_optimizer() in nn.h), so a resumed run starts them afresh.
  nn_set_optimizer(nn, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f);
  nn_set_batch_size(nn, BATCH_SIZE);
  static float augmented[IMG_INPUTS];
  printf("train error, validation error, learning rate\n");
  while (epochs < MAX_EPOCHS) {
    // It is critical to shuffle training data before each epoch
    data_shuffle(train_data);
    // Train on each row of training data
    total_train_error = 0.0f;
    for (j = 0; j < train_data->num_rows; j++) {
      float *target = train_data->target[j];
      augment(train_data->input[j], augmented);
      total_train_error += nn_train(nn, augmented, target, learning_rate);
    }
    train_error = total_train_error / (float)train_data->num_rows;
    // Check the model against the validation data
    total_validation_err = 0.0f;
    for (j = 0; j < validation_data->num_rows; j++) {
      float *input = validation_data->input[j];
      float *target = validation_data->target[j];
      total_validation_err += nn_error(nn, input, target);
    }
    validation_error = total_validation_err / (float)validation_data->num_rows;
    epochs++;
    printf("%.5f, %.5f, %.5f\n", train_error, validation_error, learning_rate);
    if (validation_error < best_validation_error) {
      best_validation_error = validation_error;
      epochs_since_improvement = 0;
      // Only persist the best-so-far model, not every epoch's -- a later
      // epoch may already be more overfit (see the training-log discussion
      // that motivated early stopping) despite training error still
      // falling. When resuming an existing model, save back in the same
      // format it was loaded from (ascii/binary/inplace) rather than
      // picking by file extension, so continuing to train an inplace model
      // doesn't silently convert it to a different format; a brand-new
      // model has no existing format to preserve, so it keeps the
      // extension-based default (nn_save_model()).
      // A model that can't be saved ends the run: training on would only
      // report progress that never reaches the file. Saved through a
      // temporary file, so a failed save leaves the previous best model.
      nn_error_t save_err = nn_save_model_replace(nn, model_path, resuming ? existing_format : NN_MODEL_FORMAT_UNKNOWN);
      if (save_err != NN_ERROR_NONE) {
        fprintf(stderr, "Error: could not save the model to %s (error %d).\n", model_path, (int)save_err);
        exit(1);
      }
    } else {
      epochs_since_improvement++;
      learning_rate *= 0.5f;
      lr_halvings++;
      if (lr_halvings >= MAX_LR_HALVINGS) {
        printf("Learning rate halved %d times (best: %.5f) -- stopping.\n",
               MAX_LR_HALVINGS, best_validation_error);
        break;
      }
      if (epochs_since_improvement >= EARLY_STOPPING_PATIENCE) {
        printf("No validation improvement for %d epochs (best: %.5f) -- stopping early.\n",
               EARLY_STOPPING_PATIENCE, best_validation_error);
        break;
      }
    }
  }
  data_free(validation_data);
  data_free(train_data);
  nn_free(nn);
  printf("Final (last epoch) train error: %f, validation error: %f\n", train_error, validation_error);
  printf("Best validation error (the model saved to disk): %f\n", best_validation_error);
  printf("Training epochs: %d\n", epochs);
  return 0;
}
