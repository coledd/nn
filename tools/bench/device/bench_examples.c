/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Times the examples' own trained models on the board, as their READMEs'
// "Running on the device" sections report them: each model loaded with
// nn_load_model_inplace() from flash, and each test row copied into a RAM
// input buffer, as the caller's would be, then run from a reset state (all
// of a recurrent model's frames). For each model it prints the heap the
// model takes once loaded and after predicting, then each row's cycles and
// milliseconds (the fastest of RUNS), and whether its outputs match the
// desktop's. See make_example_models.c for what goes in.

#include <malloc.h>
#include <stdio.h>
#include <string.h>
#include "board.h"
#include "example_models.h"
#include "nn.h"

#define RUNS 3
#define TOLERANCE 1e-4f // how far from the desktop's outputs a model may predict
#define MAX_ROW_INPUTS 6912

static float input[MAX_ROW_INPUTS]; // the caller's buffer
static volatile float sink;

// One row, from a reset state; returns the last output vector.
static const float *run_row(nn_t *nn, const example_model_t *m)
{
  nn_reset_state(nn);
  const float *out = NULL;
  for (int t = 0; t < m->frames; t++)
    out = nn_predict(nn, input + (size_t)t * m->frame_inputs);
  return out;
}

static void print_ms(uint32_t cycles, uint32_t hz)
{
  // Milliseconds, to a hundredth, without floating-point printf.
  const uint64_t hundredths = (uint64_t)cycles * 100000u / hz;
  printf("%5lu.%02lu ms", (unsigned long)(hundredths / 100), (unsigned long)(hundredths % 100));
}

int main(void)
{
  const uint32_t hz = board_init();
  printf("\n# nn example models: %s\n", board_name());
  printf("# %s, %s\n", __VERSION__, BENCH_CFLAGS);
  int failures = 0;
  for (int i = 0; i < example_model_count; i++) {
    const example_model_t *m = &example_models[i];
    const size_t row_inputs = (size_t)m->frame_inputs * m->frames;
    if (row_inputs > MAX_ROW_INPUTS) {
      printf("%s: rows of %u inputs don't fit the %d-float buffer\n", m->name, (unsigned)row_inputs, MAX_ROW_INPUTS);
      failures++;
      continue;
    }
    const struct mallinfo before = mallinfo();
    nn_t *nn = nn_load_model_inplace(m->data, m->size);
    if (!nn) {
      printf("%s: couldn't load\n", m->name);
      failures++;
      continue;
    }
    const int loaded = mallinfo().uordblks - before.uordblks;
    printf("%s: %lu bytes of flash; heap %d bytes once loaded\n", m->name, (unsigned long)m->size, loaded);

    uint64_t total = 0;
    uint32_t fastest = UINT32_MAX, slowest = 0;
    for (int r = 0; r < m->rows; r++) {
      memcpy(input, m->inputs + (size_t)r * row_inputs, row_inputs * sizeof(float));
      // Check first, then time: the fastest of RUNS.
      const float *out = run_row(nn, m);
      const float *want = m->expected + (size_t)r * m->outputs;
      float worst = 0.0f;
      for (int j = 0; j < m->outputs; j++) {
        const float d = out[j] > want[j] ? out[j] - want[j] : want[j] - out[j];
        if (d > worst)
          worst = d;
      }
      uint32_t best = UINT32_MAX;
      for (int k = 0; k < RUNS; k++) {
        const uint32_t t0 = board_cycles();
        sink += run_row(nn, m)[0];
        const uint32_t c = board_cycles() - t0;
        if (c < best)
          best = c;
      }
      total += best;
      fastest = best < fastest ? best : fastest;
      slowest = best > slowest ? best : slowest;
      const bool ok = worst <= TOLERANCE;
      failures += !ok;
      printf("  row %d: %10lu cycles ", r, (unsigned long)best);
      if (hz)
        print_ms(best, hz);
      printf("  outputs %s (largest difference %lu e-9)\n", ok ? "ok" : "MISMATCH",
             (unsigned long)(worst * 1e9f));
    }
    const int predicted = mallinfo().uordblks - before.uordblks;
    printf("  heap after predicting: %d bytes; ", predicted);
    printf("rows %lu to %lu cycles, mean %lu", (unsigned long)fastest, (unsigned long)slowest,
           (unsigned long)(total / (uint64_t)m->rows));
    if (hz) {
      printf(" = ");
      print_ms((uint32_t)(total / (uint64_t)m->rows), hz);
    }
    printf("\n");
    nn_free(nn);
  }
  printf("# done: %d check%s failed\n", failures, failures == 1 ? "" : "s");
  return failures != 0;
}
