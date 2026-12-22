/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// libFuzzer target for what a program does with a model after loading it:
// train, prune, quantize, dequantize, save, and reload. fuzz_load.c only
// loads and predicts, so a model that loads cleanly but breaks one of these
// goes unnoticed there.
//
// Input layout: one setup byte, then a binary-format model (as written by
// nn_save_model_binary()), loaded with nn_load_model_memory(). The setup
// byte picks the training configuration:
//   bits 0-1  optimizer: SGD, MOMENTUM, ADAM, ADAM with gradient clipping
//   bits 2-3  batch size: 1, 2, 3, 4
//   bits 4-5  BPTT depth: 1, 2, 4, 8
//   bit 6     prune a neuron before quantizing
//   bit 7     prune a neuron after dequantizing

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "nn.h"

// Skip models with more weights than this (estimated generously from the
// widths): one training step touches every weight several times, so a
// huge but valid model would turn into a timeout rather than a finding.
#define FUZZ_MAX_WEIGHTS (1 << 20)

// Saved models are written to one temporary file, reused for every run.
static char model_path[] = "/tmp/nn_fuzz_ops_XXXXXX";
static int model_fd = -1;

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
  (void)argc;
  (void)argv;
  // As in fuzz_load.c: the library reports rejected models on stderr,
  // which slows fuzzing down. NN_FUZZ_VERBOSE keeps the messages.
  if (!getenv("NN_FUZZ_VERBOSE")) {
    FILE *devnull = fopen("/dev/null", "w");
    if (devnull)
      stderr = devnull;
  }
  model_fd = mkstemp(model_path);
  if (model_fd < 0) {
    perror("mkstemp");
    abort();
  }
  unlink(model_path); // removed when the process exits; still open here
  snprintf(model_path, sizeof(model_path), "/proc/self/fd/%d", model_fd);
  return 0;
}

// An upper bound on the model's weight count: every layer as if it were an
// LSTM (4 gate rows, each as wide as the previous layer plus itself).
static uint64_t weight_estimate(const nn_t *nn)
{
  uint64_t total = 0;
  for (uint32_t L = 1; L < nn->depth; L++)
    total += 4 * (uint64_t)nn->width[L] * ((uint64_t)nn->width[L - 1] + nn->width[L] + 1);
  return total;
}

static float *inputs, *targets;

static void predict(nn_t *nn)
{
  nn_reset_state(nn);
  nn_predict(nn, inputs);
}

// A few training steps, which run the backward pass, the optimizer, and
// (with a batch size or BPTT depth above 1) the batch and history buffers.
static void train(nn_t *nn)
{
  for (int i = 0; i < 4; i++)
    nn_train(nn, inputs, targets, 0.05f);
  nn_error(nn, inputs, targets);
}

// Saves `nn` in the binary format, then loads it back, predicts with the
// copy, and frees it. Then the same for the inplace format, which
// nn_load_model() reads back through nn_load_model_inplace_copy().
static void save_and_reload(nn_t *nn)
{
  if (ftruncate(model_fd, 0) == 0 && nn_save_model_binary(nn, model_path) == NN_ERROR_NONE) {
    nn_t *copy = nn_load_model_binary(model_path);
    if (copy) {
      predict(copy);
      nn_free(copy);
    }
  }
  if (ftruncate(model_fd, 0) == 0 && nn_save_model_inplace(nn, model_path) == NN_ERROR_NONE) {
    nn_t *copy = nn_load_model(model_path);
    if (copy) {
      predict(copy);
      nn_free(copy);
    }
  }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
  if (size < 1)
    return 0;
  const uint8_t setup = data[0];
  nn_t *nn = nn_load_model_memory(data + 1, size - 1);
  if (!nn)
    return 0;
  if (nn->depth < 2 || weight_estimate(nn) > FUZZ_MAX_WEIGHTS) {
    nn_free(nn);
    return 0;
  }
  // Widths are at most FUZZ_MAX_WEIGHTS here, so these are small.
  inputs = malloc(nn->width[0] * sizeof(float));
  targets = malloc(nn->width[nn->depth - 1] * sizeof(float));
  if (!inputs || !targets)
    goto done;
  for (uint32_t i = 0; i < nn->width[0]; i++)
    inputs[i] = (float)(i % 7) / 7.0f - 0.3f;
  for (uint32_t i = 0; i < nn->width[nn->depth - 1]; i++)
    targets[i] = (float)(i % 2);

  static const nn_optimizer_t optimizers[] = {NN_OPTIMIZER_SGD, NN_OPTIMIZER_MOMENTUM, NN_OPTIMIZER_ADAM, NN_OPTIMIZER_ADAM};
  nn_set_optimizer(nn, optimizers[setup & 3], 0.9f, 0.999f, 1e-8f);
  // A limit small enough to clip nearly every update (see
  // nn_set_gradient_clip()).
  if ((setup & 3) == 3)
    nn_set_gradient_clip(nn, 0.01f);
  nn_set_batch_size(nn, 1 + ((setup >> 2) & 3));
  nn_set_bptt_depth(nn, 1 << ((setup >> 4) & 3));

  predict(nn);
  if (nn->quantized) {
    // A quantized model can't train; dequantize it first.
    if (nn_dequantize(nn) != NN_ERROR_NONE)
      goto done;
    predict(nn);
  }
  train(nn);
  if (setup & 0x40)
    nn_prune_lightest_neuron(nn);
  save_and_reload(nn);

  if (nn_quantize(nn) == NN_ERROR_NONE) {
    predict(nn);
    save_and_reload(nn);
    if (nn_dequantize(nn) == NN_ERROR_NONE) {
      if (setup & 0x80)
        nn_prune_lightest_neuron(nn);
      train(nn);
      predict(nn);
    }
  }

done:
  free(inputs);
  free(targets);
  inputs = targets = NULL;
  nn_free(nn);
  return 0;
}
