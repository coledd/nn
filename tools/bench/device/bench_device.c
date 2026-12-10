/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// How fast nn_predict() runs on a microcontroller: each benchmark model,
// float and quantized, with its weights read from flash (aliased there by
// nn_load_model_inplace(), as a deployed model is) and from a copy of the
// model in RAM, loaded the same way. Each line first checks the model
// predicts what the desktop did, then gives the fastest of several timed
// runs, in cycles and microseconds per call. Prints to the board's
// console; see README.md.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bench_models.h"
#include "board.h"
#include "nn.h"

#define RUNS 5
#define RUN_CYCLES 8000000u // roughly how long each run takes: 50 ms at 160 MHz
#define TOLERANCE 1e-4f     // how far from the desktop's outputs a model may predict

static float inputs[BENCH_SAMPLES][784];
static volatile float sink; // where outputs go, so no call can be optimized away

// `calls` predictions, cycling through the inputs; a recurrent model
// starts a new sequence every BENCH_SEQUENCE.
static void run(nn_t *nn, const bench_model_t *m, uint32_t calls)
{
  float acc = 0.0f;
  for (uint32_t i = 0; i < calls; i++) {
    if (m->recurrent && i % BENCH_SEQUENCE == 0)
      nn_reset_state(nn);
    acc += nn_predict(nn, inputs[i % BENCH_SAMPLES])[i % (uint32_t)m->outputs];
  }
  sink += acc;
}

// Whether nn predicts what the desktop did; if not, says where.
static bool check(nn_t *nn, const bench_model_t *m, char *why, size_t why_size)
{
  nn_reset_state(nn);
  const float *out = NULL;
  for (int t = 0; t < (m->recurrent ? BENCH_SEQUENCE : 1); t++)
    out = nn_predict(nn, inputs[t]);
  for (int j = 0; j < m->outputs; j++) {
    const float d = out[j] - m->expected[j];
    if (!(d <= TOLERANCE && d >= -TOLERANCE)) {
      snprintf(why, why_size, "MISMATCH: output %d is %.6f, the desktop's %.6f", j, (double)out[j],
               (double)m->expected[j]);
      return false;
    }
  }
  snprintf(why, why_size, "ok");
  return true;
}

// The fastest of RUNS runs, in cycles per call; 0 without a cycle counter.
static uint32_t measure(nn_t *nn, const bench_model_t *m)
{
  const uint32_t unit = m->recurrent ? BENCH_SEQUENCE : 1;
  uint32_t t0 = board_cycles();
  run(nn, m, unit);
  const uint32_t one = (board_cycles() - t0) / unit;
  if (one == 0)
    return 0;
  uint32_t calls = RUN_CYCLES / one / unit * unit;
  if (calls < unit)
    calls = unit;
  uint32_t best = UINT32_MAX;
  for (int r = 0; r < RUNS; r++) {
    t0 = board_cycles();
    run(nn, m, calls);
    const uint32_t per_call = (board_cycles() - t0) / calls;
    if (per_call < best)
      best = per_call;
  }
  return best;
}

int main(void)
{
  const uint32_t hz = board_init();
  for (int k = 0; k < BENCH_SAMPLES; k++)
    for (int i = 0; i < 784; i++)
      inputs[k][i] = bench_input(k, i);
  printf("\n# nn device benchmark: %s\n", board_name());
  printf("# %s, %s\n", __VERSION__, BENCH_CFLAGS);
  printf("%-24s %-6s %12s %10s  %s\n", "benchmark", "from", "cycles/call", "us/call", "outputs");
  int failures = 0;
  for (int i = 0; i < bench_model_count; i++) {
    const bench_model_t *m = &bench_models[i];
    for (int ram = 0; ram <= 1; ram++) {
      const char *where = ram ? "RAM" : "flash";
      // In RAM: the model's bytes copied there, and aliased just as they
      // are in flash, so the two differ only in where the weights are read
      // from. (nn_load_model_inplace_copy() would also allocate what
      // training needs: for the float FC model, twice what the heap has.)
      uint8_t *copy = NULL;
      if (ram && (copy = malloc(m->size)))
        memcpy(copy, m->data, m->size);
      nn_t *nn = ram ? (copy ? nn_load_model_inplace(copy, m->size) : NULL)
                     : nn_load_model_inplace(m->data, m->size);
      if (!nn) {
        printf("%-24s %-6s couldn't load (%s)\n", m->name, where,
               ram && !copy ? "out of memory" : "a bad model?");
        failures++;
        free(copy);
        continue;
      }
      char why[128];
      failures += !check(nn, m, why, sizeof(why));
      const uint32_t cycles = measure(nn, m);
      if (cycles && hz) {
        // Microseconds, to a tenth, without floating-point printf.
        const uint64_t tenths = (uint64_t)cycles * 10000000u / hz;
        printf("%-24s %-6s %12lu %8lu.%lu  %s\n", m->name, where, (unsigned long)cycles,
               (unsigned long)(tenths / 10), (unsigned long)(tenths % 10), why);
      } else {
        printf("%-24s %-6s %12s %10s  %s\n", m->name, where, "-", "-", why);
      }
      nn_free(nn);
      free(copy);
    }
  }
  printf("# done: %d of %d models %s\n", failures, 2 * bench_model_count,
         failures == 1 ? "failed its check" : "failed their checks");
  return failures != 0;
}
