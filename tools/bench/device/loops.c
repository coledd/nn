/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// What a dot product's inner loop costs on this core, written several
// ways, so the fastest can be chosen by measurement: each over the same
// 32 x 784 weight matrix in flash and in RAM, in cycles per weight. Some
// are C, compiled as nn.c is, to see what the compiler makes of a form;
// some are assembly, to see what the core can do with exactly the
// instructions given. The int8 x int8 ones are what quantizing the
// activations too buys (nn.c's quantized FC layers now do), with the
// cost of quantizing them. See
// README.md.

#include <arm_acle.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "board.h"
#include "loops.h"

#define PASSES 7 // timed passes over the matrix; the fastest is reported
#define N LOOP_INPUTS
#define WEIGHTS (LOOP_ROWS * LOOP_INPUTS)

static float inputs[N] __attribute__((aligned(16)));
static int8_t inputs_int8[N] __attribute__((aligned(16)));
static float ram_float[WEIGHTS] __attribute__((aligned(16)));
static int8_t ram_int8[WEIGHTS] __attribute__((aligned(16)));
static volatile float sink;

// One row's dot product: n inputs (float or int8) and n weights (float or
// int8). The int8 x int8 ones return their integer sum as a float (exact:
// it's under 2^24).
typedef float (*row_fn)(const void *x, const void *w, int n);

// --- float inputs, float weights ---

// As nn.c's FC layer does it.
__attribute__((noinline)) static float c_float_1(const void *xv, const void *wv, int n)
{
  const float *x = xv, *w = wv;
  float s = 0.0f;
  for (int k = 0; k < n; k++)
    s += x[k] * w[k];
  return s;
}

__attribute__((noinline)) static float c_float_4(const void *xv, const void *wv, int n)
{
  const float *x = xv, *w = wv;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < n; k += 4) {
    s0 += x[k] * w[k];
    s1 += x[k + 1] * w[k + 1];
    s2 += x[k + 2] * w[k + 2];
    s3 += x[k + 3] * w[k + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

// Only the loads: the floor for any loop that reads every input and weight.
__attribute__((noinline)) static float asm_loads(const void *x, const void *w, int n)
{
  __asm volatile("1:\n\t"
                 "vldmia %[x]!, {s0-s3}\n\t"
                 "vldmia %[w]!, {s4-s7}\n\t"
                 "subs %[n], %[n], #4\n\t"
                 "bne 1b\n\t"
                 : [x] "+r"(x), [w] "+r"(w), [n] "+r"(n)
                 :
                 : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "cc", "memory");
  return 0.0f;
}

// Four fused multiply-adds per 4-wide load, into ONE sum: each waits for
// the one before it.
__attribute__((noinline)) static float asm_fma_1(const void *x, const void *w, int n)
{
  float r;
  __asm volatile("vmov s8, %[zero]\n\t"
                 "1:\n\t"
                 "vldmia %[x]!, {s0-s3}\n\t"
                 "vldmia %[w]!, {s4-s7}\n\t"
                 "vfma.f32 s8, s0, s4\n\t"
                 "vfma.f32 s8, s1, s5\n\t"
                 "vfma.f32 s8, s2, s6\n\t"
                 "vfma.f32 s8, s3, s7\n\t"
                 "subs %[n], %[n], #4\n\t"
                 "bne 1b\n\t"
                 "vmov.f32 %[r], s8\n\t"
                 : [x] "+r"(x), [w] "+r"(w), [n] "+r"(n), [r] "=t"(r)
                 : [zero] "r"(0)
                 : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "cc", "memory");
  return r;
}

// The same into four sums: none waits for another.
__attribute__((noinline)) static float asm_fma_4(const void *x, const void *w, int n)
{
  float r;
  __asm volatile("vmov s8, %[zero]\n\t"
                 "vmov s9, %[zero]\n\t"
                 "vmov s10, %[zero]\n\t"
                 "vmov s11, %[zero]\n\t"
                 "1:\n\t"
                 "vldmia %[x]!, {s0-s3}\n\t"
                 "vldmia %[w]!, {s4-s7}\n\t"
                 "vfma.f32 s8, s0, s4\n\t"
                 "vfma.f32 s9, s1, s5\n\t"
                 "vfma.f32 s10, s2, s6\n\t"
                 "vfma.f32 s11, s3, s7\n\t"
                 "subs %[n], %[n], #4\n\t"
                 "bne 1b\n\t"
                 "vadd.f32 s8, s8, s9\n\t"
                 "vadd.f32 s10, s10, s11\n\t"
                 "vadd.f32 %[r], s8, s10\n\t"
                 : [x] "+r"(x), [w] "+r"(w), [n] "+r"(n), [r] "=t"(r)
                 : [zero] "r"(0)
                 : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "cc",
                   "memory");
  return r;
}

// Separate multiplies and adds rather than fused, into four sums.
__attribute__((noinline)) static float asm_mul_add_4(const void *x, const void *w, int n)
{
  float r;
  __asm volatile("vmov s8, %[zero]\n\t"
                 "vmov s9, %[zero]\n\t"
                 "vmov s10, %[zero]\n\t"
                 "vmov s11, %[zero]\n\t"
                 "1:\n\t"
                 "vldmia %[x]!, {s0-s3}\n\t"
                 "vldmia %[w]!, {s4-s7}\n\t"
                 "vmul.f32 s12, s0, s4\n\t"
                 "vmul.f32 s13, s1, s5\n\t"
                 "vmul.f32 s14, s2, s6\n\t"
                 "vmul.f32 s15, s3, s7\n\t"
                 "vadd.f32 s8, s8, s12\n\t"
                 "vadd.f32 s9, s9, s13\n\t"
                 "vadd.f32 s10, s10, s14\n\t"
                 "vadd.f32 s11, s11, s15\n\t"
                 "subs %[n], %[n], #4\n\t"
                 "bne 1b\n\t"
                 "vadd.f32 s8, s8, s9\n\t"
                 "vadd.f32 s10, s10, s11\n\t"
                 "vadd.f32 %[r], s8, s10\n\t"
                 : [x] "+r"(x), [w] "+r"(w), [n] "+r"(n), [r] "=t"(r)
                 : [zero] "r"(0)
                 : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12",
                   "s13", "s14", "s15", "cc", "memory");
  return r;
}

// Fused, four sums, 8-wide loads: half the loop overhead per weight.
__attribute__((noinline)) static float asm_fma_4_wide(const void *x, const void *w, int n)
{
  float r;
  __asm volatile("vmov s8, %[zero]\n\t"
                 "vmov s9, %[zero]\n\t"
                 "vmov s10, %[zero]\n\t"
                 "vmov s11, %[zero]\n\t"
                 "1:\n\t"
                 "vldmia %[x]!, {s0-s7}\n\t"
                 "vldmia %[w]!, {s16-s23}\n\t"
                 "vfma.f32 s8, s0, s16\n\t"
                 "vfma.f32 s9, s1, s17\n\t"
                 "vfma.f32 s10, s2, s18\n\t"
                 "vfma.f32 s11, s3, s19\n\t"
                 "vfma.f32 s8, s4, s20\n\t"
                 "vfma.f32 s9, s5, s21\n\t"
                 "vfma.f32 s10, s6, s22\n\t"
                 "vfma.f32 s11, s7, s23\n\t"
                 "subs %[n], %[n], #8\n\t"
                 "bne 1b\n\t"
                 "vadd.f32 s8, s8, s9\n\t"
                 "vadd.f32 s10, s10, s11\n\t"
                 "vadd.f32 %[r], s8, s10\n\t"
                 : [x] "+r"(x), [w] "+r"(w), [n] "+r"(n), [r] "=t"(r)
                 : [zero] "r"(0)
                 : "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s16",
                   "s17", "s18", "s19", "s20", "s21", "s22", "s23", "cc", "memory");
  return r;
}

// --- float inputs, int8 weights (nn.c's quantized CNN and recurrent layers) ---

// As nn.c's quantized FC layer did it before it quantized its inputs too
// (before the row's scale).
__attribute__((noinline)) static float c_int8w_1(const void *xv, const void *wv, int n)
{
  const float *x = xv;
  const int8_t *w = wv;
  float s = 0.0f;
  for (int k = 0; k < n; k++)
    s += x[k] * (float)w[k];
  return s;
}

__attribute__((noinline)) static float c_int8w_4(const void *xv, const void *wv, int n)
{
  const float *x = xv;
  const int8_t *w = wv;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < n; k += 4) {
    s0 += x[k] * (float)w[k];
    s1 += x[k + 1] * (float)w[k + 1];
    s2 += x[k + 2] * (float)w[k + 2];
    s3 += x[k + 3] * (float)w[k + 3];
  }
  return (s0 + s1) + (s2 + s3);
}

// --- int8 inputs, int8 weights (activations quantized too) ---

__attribute__((noinline)) static float c_int8_1(const void *xv, const void *wv, int n)
{
  const int8_t *x = xv, *w = wv;
  int32_t s = 0;
  for (int k = 0; k < n; k++)
    s += x[k] * w[k];
  return (float)s;
}

// The DSP extension's SMLAD: two 16-bit multiply-adds in one instruction.
// SXTB16 sign-extends bytes 0 and 2 of a word into two halfwords, and
// with the word rotated by 8, bytes 1 and 3: both operands are split the
// same way, so the pairs line up.
static inline int32_t smlad_4(const int8_t *x, const int8_t *w, int32_t s)
{
  uint32_t a, b;
  memcpy(&a, x, 4);
  memcpy(&b, w, 4);
  s = __smlad(__sxtb16(a), __sxtb16(b), s);
  return __smlad(__sxtb16(__ror(a, 8)), __sxtb16(__ror(b, 8)), s);
}

__attribute__((noinline)) static float c_smlad_4(const void *xv, const void *wv, int n)
{
  const int8_t *x = xv, *w = wv;
  int32_t s = 0;
  for (int k = 0; k < n; k += 4)
    s = smlad_4(x + k, w + k, s);
  return (float)s;
}

__attribute__((noinline)) static float c_smlad_16(const void *xv, const void *wv, int n)
{
  const int8_t *x = xv, *w = wv;
  int32_t s0 = 0, s1 = 0;
  for (int k = 0; k < n; k += 16) {
    s0 = smlad_4(x + k, w + k, s0);
    s1 = smlad_4(x + k + 4, w + k + 4, s1);
    s0 = smlad_4(x + k + 8, w + k + 8, s0);
    s1 = smlad_4(x + k + 12, w + k + 12, s1);
  }
  return (float)(s0 + s1);
}

// The same in assembly, with the rotate folded into SXTB16 (which GCC
// doesn't do): 8 instructions per 4 weights.
__attribute__((noinline)) static float asm_smlad(const void *x, const void *w, int n)
{
  int32_t s = 0;
  uint32_t a, b, c, d;
  __asm volatile("1:\n\t"
                 "ldr %[a], [%[x]], #4\n\t"
                 "ldr %[b], [%[w]], #4\n\t"
                 "sxtb16 %[c], %[a]\n\t"
                 "sxtb16 %[d], %[b]\n\t"
                 "smlad %[s], %[c], %[d], %[s]\n\t"
                 "sxtb16 %[c], %[a], ror #8\n\t"
                 "sxtb16 %[d], %[b], ror #8\n\t"
                 "smlad %[s], %[c], %[d], %[s]\n\t"
                 "subs %[n], %[n], #4\n\t"
                 "bne 1b\n\t"
                 : [x] "+r"(x), [w] "+r"(w), [n] "+r"(n), [s] "+r"(s), [a] "=&r"(a), [b] "=&r"(b),
                   [c] "=&r"(c), [d] "=&r"(d)
                 :
                 : "cc", "memory");
  return (float)s;
}

// Quantizing a layer's float inputs to int8, symmetrically, with one
// scale: what int8 x int8 costs on top of its dot products, once per
// layer per call. Returns the scale.
__attribute__((noinline)) static float quantize_inputs(const float *x, int8_t *q, int n)
{
  float max = 0.0f;
  for (int k = 0; k < n; k++)
    max = fmaxf(max, fabsf(x[k]));
  const float inv = max > 0.0f ? 127.0f / max : 0.0f;
  for (int k = 0; k < n; k++)
    q[k] = (int8_t)lrintf(x[k] * inv);
  return max / 127.0f;
}

typedef enum { FLOAT_FLOAT, FLOAT_INT8, INT8_INT8 } kind_t;

typedef struct {
  const char *name;
  row_fn fn;
  kind_t kind;
  int checked; // 0 for asm_loads, which computes nothing
} loop_t;

static const loop_t loops[] = {
  {"float: C, 1 sum (as nn.c)", c_float_1, FLOAT_FLOAT, 1},
  {"float: C, 4 sums", c_float_4, FLOAT_FLOAT, 1},
  {"float: asm, loads only", asm_loads, FLOAT_FLOAT, 0},
  {"float: asm, fma, 1 sum", asm_fma_1, FLOAT_FLOAT, 1},
  {"float: asm, fma, 4 sums", asm_fma_4, FLOAT_FLOAT, 1},
  {"float: asm, mul+add, 4 sums", asm_mul_add_4, FLOAT_FLOAT, 1},
  {"float: asm, fma, 4 sums, 8-wide", asm_fma_4_wide, FLOAT_FLOAT, 1},
  {"int8 w: C, 1 sum (nn.c before)", c_int8w_1, FLOAT_INT8, 1},
  {"int8 w: C, 4 sums", c_int8w_4, FLOAT_INT8, 1},
  {"int8 x int8: C, 1 sum", c_int8_1, INT8_INT8, 1},
  {"int8 x int8: C, SMLAD", c_smlad_4, INT8_INT8, 1},
  {"int8 x int8: C, SMLAD, 16/pass", c_smlad_16, INT8_INT8, 1},
  {"int8 x int8: asm, SMLAD", asm_smlad, INT8_INT8, 1},
};

// The whole matrix's sum, in double, and the sum of its terms' sizes,
// which is what rounding error scales with.
static void reference(kind_t kind, double *sum, double *size)
{
  *sum = 0.0;
  *size = 0.0;
  for (int i = 0; i < WEIGHTS; i++) {
    const int k = i % N;
    double t = kind == FLOAT_FLOAT ? (double)inputs[k] * loop_weights_float[i]
               : kind == FLOAT_INT8 ? (double)inputs[k] * loop_weights_int8[i]
                                    : (double)inputs_int8[k] * loop_weights_int8[i];
    *sum += t;
    *size += fabs(t);
  }
}

// One pass over the matrix: the sum of every row's dot product, in
// double, so the int8 x int8 ones' stays exact.
static double pass(const loop_t *l, const void *weights)
{
  const void *x = l->kind == INT8_INT8 ? (const void *)inputs_int8 : (const void *)inputs;
  const size_t row = l->kind == FLOAT_FLOAT ? N * sizeof(float) : N;
  double total = 0.0;
  for (int r = 0; r < LOOP_ROWS; r++)
    total += l->fn(x, (const uint8_t *)weights + r * row, N);
  return total;
}

// The fastest of PASSES passes, in cycles; *total is a pass's result.
static uint32_t measure(const loop_t *l, const void *weights, double *total)
{
  uint32_t best = UINT32_MAX;
  for (int p = 0; p < PASSES; p++) {
    const uint32_t start = board_cycles();
    *total = pass(l, weights);
    const uint32_t cycles = board_cycles() - start;
    sink = (float)*total;
    if (cycles < best)
      best = cycles;
  }
  return best;
}

// Cycles per item to two decimals, or "-" without a cycle counter.
static void print_per(uint32_t cycles, uint32_t items)
{
  if (!cycles) {
    printf(" %8s", "-");
    return;
  }
  const uint32_t hundredths = (uint32_t)((uint64_t)cycles * 100 / items);
  printf(" %5lu.%02lu", (unsigned long)(hundredths / 100), (unsigned long)(hundredths % 100));
}

int main(void)
{
  board_init();
  for (int k = 0; k < N; k++)
    inputs[k] = 0.5f + 0.5f * sinf(0.37f * (float)k);
  memcpy(ram_float, loop_weights_float, sizeof(ram_float));
  memcpy(ram_int8, loop_weights_int8, sizeof(ram_int8));
  printf("\n# inner loops: %s\n", board_name());
  printf("# %s, %s; %d rows of %d weights, cycles per weight\n", __VERSION__, BENCH_CFLAGS,
         LOOP_ROWS, N);
  printf("%-34s %8s %8s  %s\n", "loop", "flash", "RAM", "result");
  int failures = 0;
  for (size_t i = 0; i < sizeof(loops) / sizeof(loops[0]); i++) {
    const loop_t *l = &loops[i];
    if (l->kind == INT8_INT8 && i > 0 && loops[i - 1].kind != INT8_INT8) {
      // Quantize the inputs, timed, before the first int8 x int8 loop.
      uint32_t best = UINT32_MAX;
      for (int p = 0; p < PASSES; p++) {
        const uint32_t start = board_cycles();
        sink = quantize_inputs(inputs, inputs_int8, N);
        const uint32_t cycles = board_cycles() - start;
        if (cycles < best)
          best = cycles;
      }
      printf("%-34s", "quantizing the inputs, per input");
      print_per(best, N);
      printf("\n");
    }
    const void *flash = l->kind == FLOAT_FLOAT ? (const void *)loop_weights_float : (const void *)loop_weights_int8;
    const void *ram = l->kind == FLOAT_FLOAT ? (const void *)ram_float : (const void *)ram_int8;
    double from_flash, from_ram;
    const uint32_t flash_cycles = measure(l, flash, &from_flash);
    const uint32_t ram_cycles = measure(l, ram, &from_ram);
    printf("%-34s", l->name);
    print_per(flash_cycles, WEIGHTS);
    print_per(ram_cycles, WEIGHTS);
    if (!l->checked) {
      printf("  -\n");
      continue;
    }
    double sum, size;
    reference(l->kind, &sum, &size);
    const double err = fmax(fabs(from_flash - sum), fabs(from_ram - sum));
    // Float sums round; int8 x int8 ones mustn't.
    const int ok = l->kind == INT8_INT8 ? err == 0.0 : err <= 1e-5 * size;
    failures += !ok;
    if (ok)
      printf("  ok\n");
    else
      printf("  WRONG: %g, not %g\n", fabs(from_flash - sum) > fabs(from_ram - sum) ? from_flash : from_ram, sum);
  }
  printf("# done: %d wrong\n", failures);
  return failures != 0;
}
