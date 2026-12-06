/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// libFuzzer targets for the data-file parsers the examples use to read
// training data: the WAV decoder (wav_reader.c) and the CSV loader
// (data_prep.c). Built two ways, by defining FUZZ_FILE_WAV or FUZZ_FILE_CSV
// (see the Makefile).
//
// For the CSV target, the first two input bytes choose the column layout
// data_load() is asked for -- 1 to 8 inputs and 0 to 3 outputs -- and the
// rest is the file.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#if defined(FUZZ_FILE_WAV)
#include "wav_reader.h"
#elif defined(FUZZ_FILE_CSV)
#include "data_prep.h"
#else
#error "Define FUZZ_FILE_WAV or FUZZ_FILE_CSV"
#endif

// Both parsers take a path, so each input is written to one temporary
// file, reused for every run.
static char path[] = "/tmp/nn_fuzz_file_XXXXXX";
static int fd = -1;

int LLVMFuzzerInitialize(int *argc, char ***argv)
{
  (void)argc;
  (void)argv;
  // data_load() reports bad lines on stderr; see fuzz_load.c.
  if (!getenv("NN_FUZZ_VERBOSE")) {
    FILE *devnull = fopen("/dev/null", "w");
    if (devnull)
      stderr = devnull;
  }
  fd = mkstemp(path);
  if (fd < 0) {
    perror("mkstemp");
    abort();
  }
  unlink(path); // removed when the process exits; still open here
  snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
  return 0;
}

static void write_file(const uint8_t *data, size_t size)
{
  if (ftruncate(fd, 0) != 0 || pwrite(fd, data, size, 0) != (ssize_t)size)
    abort();
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
#if defined(FUZZ_FILE_WAV)
  write_file(data, size);
  wav_t *wav = wav_load(path);
  if (wav) {
    // Read every sample, so a sample count larger than the buffer shows up.
    volatile float sum = 0.0f;
    for (int i = 0; i < wav->num_samples; i++)
      sum += wav->samples[i];
    wav_free(wav);
  }
#else
  if (size < 2)
    return 0;
  const int num_inputs = 1 + (data[0] & 7);
  const int num_outputs = data[1] & 3;
  write_file(data + 2, size - 2);
  data_t *d = data_load(path, num_inputs, num_outputs);
  if (d) {
    volatile float sum = 0.0f;
    for (int r = 0; r < d->num_rows; r++) {
      for (int i = 0; i < d->num_inputs; i++)
        sum += d->input[r][i];
      for (int o = 0; o < d->num_outputs; o++)
        sum += d->target[r][o];
    }
    data_shuffle(d);
    data_free(d);
  }
#endif
  return 0;
}
