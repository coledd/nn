/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// An allocation budget for the MemorySanitizer fuzz targets. The Makefile
// compiles nn.c for them with malloc, calloc, realloc, and free renamed to
// the functions below, which return NULL once the library holds more than
// FUZZ_ALLOC_BUDGET bytes, as malloc would on a device that's out of
// memory. libFuzzer's own allocations don't go through here.
//
// MSan needs this where ASan doesn't: it marks every new allocation
// uninitialized, which writes to every page of it. A few bytes of model
// can declare hundreds of layers that have no weights, so the file-size
// checks don't limit them, but whose activation buffers come to many GB.
// Under ASan those buffers are never touched and cost only address space;
// under MSan they cost real memory, and the run stops on out-of-memory.
// A per-allocation cap small enough to prevent that also breaks libFuzzer,
// which needs larger blocks for itself.

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_ALLOC_BUDGET ((size_t)256 << 20)

// Every block carries its size, so free() and realloc() know how much to
// give back to the budget. A union with max_align_t keeps the pointer
// returned after it aligned the way malloc()'s is.
typedef union {
  size_t size;
  max_align_t align;
} fuzz_header_t;

static size_t live;

void *fuzz_malloc(size_t n)
{
  if (n > FUZZ_ALLOC_BUDGET - live)
    return NULL;
  fuzz_header_t *h = malloc(sizeof(*h) + n);
  if (!h)
    return NULL;
  h->size = n;
  live += n;
  return h + 1;
}

void *fuzz_calloc(size_t count, size_t size)
{
  if (size && count > FUZZ_ALLOC_BUDGET / size)
    return NULL;
  void *p = fuzz_malloc(count * size);
  if (p)
    memset(p, 0, count * size);
  return p;
}

void fuzz_free(void *p)
{
  if (!p)
    return;
  fuzz_header_t *h = (fuzz_header_t *)p - 1;
  live -= h->size;
  free(h);
}

// nn.c never calls realloc() with a size of 0 (see nn_shrink()), so that
// case isn't handled specially.
void *fuzz_realloc(void *p, size_t n)
{
  if (!p)
    return fuzz_malloc(n);
  fuzz_header_t *h = (fuzz_header_t *)p - 1;
  const size_t old = h->size;
  if (n > old && n - old > FUZZ_ALLOC_BUDGET - live)
    return NULL;
  fuzz_header_t *q = realloc(h, sizeof(*q) + n);
  if (!q)
    return NULL;
  q->size = n;
  live = live - old + n;
  return q + 1;
}
