/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// glibc's rand() and srand(), for the tests built for a Cortex-M33: newlib's
// rand() is a different generator, so the same seed would build different
// models there, with different random weights and DROPOUT masks, and the
// tests' seeds were chosen on the desktop (with newlib's, test_grad drew a
// DROPOUT mask that kept every unit, and two ReLU bias gradients missed
// their finite differences). This is glibc's
// default generator (TYPE_3: r[i] = r[i-3] + r[i-31], seeded by a
// Park-Miller sequence, the first 310 outputs discarded), so a test
// builds exactly the models it builds on the desktop. Linked ahead of
// the C library, it replaces newlib's for nn.c too.

#include <stdint.h>
#include <stdlib.h>

static int32_t state[34];
static unsigned next;
static int seeded;

void srand(unsigned seed)
{
  state[0] = (int32_t)seed;
  for (int i = 1; i < 31; i++) {
    // 16807 * state[i - 1] % (2^31 - 1), without overflowing (Schrage).
    const int32_t hi = state[i - 1] / 127773, lo = state[i - 1] % 127773;
    const int32_t w = 16807 * lo - 2836 * hi;
    state[i] = w < 0 ? w + 2147483647 : w;
  }
  for (int i = 31; i < 34; i++)
    state[i] = state[i - 31];
  next = 34;
  seeded = 1;
  for (int k = 0; k < 310; k++)
    rand();
}

int rand(void)
{
  if (!seeded)
    srand(1);
  const uint32_t v = (uint32_t)state[(next - 31) % 34] + (uint32_t)state[(next - 3) % 34];
  state[next % 34] = (int32_t)v;
  next++;
  return (int)(v >> 1);
}
