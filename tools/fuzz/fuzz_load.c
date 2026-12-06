/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// libFuzzer target for the model loaders. Each fuzz input is treated as a
// model file; if a loader accepts it, the model is run forward once with
// nn_predict(), since a model that loads but disagrees with itself (a
// layer's config against its width, say) shows up as a bad memory access
// there, not in the loader. Built three ways, one per file format, by
// defining FUZZ_FORMAT_ASCII, FUZZ_FORMAT_BINARY, or FUZZ_FORMAT_INPLACE
// (see the Makefile), so each target keeps a corpus of its own format.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "nn.h"

// Skip nn_predict() on models whose input layer is wider than this: the
// input buffer is allocated here, and a fuzzed width can ask for gigabytes.
#define FUZZ_MAX_INPUTS (1 << 20)

#if defined(FUZZ_FORMAT_ASCII)
// nn_load_model_ascii() takes a path, so each input is written to one
// temporary file, reused for every run.
static char ascii_path[] = "/tmp/nn_fuzz_ascii_XXXXXX";
static int ascii_fd = -1;
#endif

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
  (void)argc;
  (void)argv;
  // The loaders print the reason they rejected a model to stderr, which
  // floods the terminal and slows fuzzing to a crawl. Point the stderr
  // FILE at /dev/null instead: libFuzzer's own messages and sanitizer
  // reports don't go through it, so crashes are still reported. Set
  // NN_FUZZ_VERBOSE to keep the messages, e.g. when replaying one input.
  if (!getenv("NN_FUZZ_VERBOSE")) {
    FILE *devnull = fopen("/dev/null", "w");
    if (devnull)
      stderr = devnull;
  }
#if defined(FUZZ_FORMAT_ASCII)
  ascii_fd = mkstemp(ascii_path);
  if (ascii_fd < 0) {
    perror("mkstemp");
    abort();
  }
  unlink(ascii_path); // removed when the process exits; still open here
  snprintf(ascii_path, sizeof(ascii_path), "/proc/self/fd/%d", ascii_fd);
#endif
  return 0;
}

// Runs a loaded model forward once on an all-0.5 input, then frees it.
static void exercise(nn_t *nn)
{
  if (!nn)
    return;
  if (nn->depth > 0 && nn->width[0] > 0 && nn->width[0] <= FUZZ_MAX_INPUTS) {
    float *inputs = malloc(nn->width[0] * sizeof(float));
    if (inputs) {
      for (uint32_t i = 0; i < nn->width[0]; i++)
        inputs[i] = 0.5f;
      nn_predict(nn, inputs);
      free(inputs);
    }
  }
  nn_free(nn);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
#if defined(FUZZ_FORMAT_ASCII)
  if (ftruncate(ascii_fd, 0) != 0 || pwrite(ascii_fd, data, size, 0) != (ssize_t)size)
    abort();
  exercise(nn_load_model_ascii(ascii_path));
#elif defined(FUZZ_FORMAT_BINARY)
  exercise(nn_load_model_memory(data, size));
#elif defined(FUZZ_FORMAT_INPLACE)
  // The inplace format expects a 4-byte-aligned buffer (it aliases weights
  // straight out of it), and libFuzzer's buffer has no particular
  // alignment, so copy it into a malloc'd one. The buffer must outlive the
  // model loaded from it.
  uint8_t *buf = malloc(size ? size : 1);
  if (!buf)
    return 0;
  memcpy(buf, data, size);
  exercise(nn_load_model_inplace(buf, size));
  exercise(nn_load_model_inplace_copy(buf, size));
  free(buf);
#else
#error "Define FUZZ_FORMAT_ASCII, FUZZ_FORMAT_BINARY, or FUZZ_FORMAT_INPLACE"
#endif
  return 0;
}
