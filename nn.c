/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include <ctype.h>
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
#include <arm_acle.h> // __smlad() and friends, for nn_dot_u8_s8()
#endif
#include "nn.h"

// Inlines a small function into every caller, where a compiler would call
// it instead: the 8-bit layers' helpers, which run once per neuron (or per
// output channel and pixel), and whose loops compile better in place. On
// a Cortex-M33, calling them made a quantized FC model 10% slower.
#if defined(__GNUC__) || defined(__clang__)
#define NN_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define NN_ALWAYS_INLINE inline
#endif

// Unrolls the loop it precedes completely, at -Os too: for loops over a
// constant few, as nn_conv_block()'s, whose sums only stay in registers
// unrolled. At -Os, gcc kept them in memory, and the heart rhythm model's
// convolutions took 3.4x as long as at -Ofast.
#if defined(__GNUC__) || defined(__clang__)
#define NN_UNROLL _Pragma("GCC unroll 16")
#else
#define NN_UNROLL
#endif

#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
// x rotated right by 8 bits, for the DSP intrinsics' byte pairs. Not
// ACLE's __ror(), which older arm_acle.h headers don't have; compilers
// make this the same single ROR, or fold it into the SXTB16 or UXTB16
// that takes it.
static NN_ALWAYS_INLINE uint32_t nn_ror8(uint32_t x)
{
  return (x >> 8) | (x << 24);
}
#endif

// How a quantized CNN layer's integer dot products run. With
// NN_CONV_PAIRS 1 (a CPU with the Arm DSP extension, a Cortex-M33 say),
// two output pixels' receptive fields are widened to 16 bits once, and
// two output channels' weights are taken against both at a time, so each
// weight word loaded and split feeds four SMLADs: 1.9 cycles per
// multiply-add on a Cortex-M33, against 3.5 one pixel and channel at a
// time (see nn_dot2x2_q15()). It needs room for both fields twice, in
// nn->input_quantized. Otherwise, one pixel and channel at a time, with
// nn_dot_u8_s8(). Both give the same integer sums, and scale them the
// same way, so the same outputs -- except that -ffast-math (in -Ofast)
// lets a compiler order the scaling differently on each path, so the
// last bit can differ. tools/tests' test_dsp checks both at -Os and -O2.
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
#define NN_CONV_PAIRS 1
#else
#define NN_CONV_PAIRS 0
#endif

// How quantized FC and recurrent layers' integer dot products run. With
// NN_ROW_QUADS 1 (a CPU with the Arm DSP extension), the layer's inputs
// (and a recurrent layer's previous state) are widened to 16 bits once,
// and four rows of weights taken against them at a time, so each widened
// input word loaded feeds four SMLADs (see nn_dot4_q15()). It needs room
// for the widened inputs in nn->input_quantized. Otherwise, a row at a
// time, with nn_dot_u8_s8(). Both give the same integer sums, and the
// same outputs except in the last bit under -ffast-math, as with
// NN_CONV_PAIRS.
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
#define NN_ROW_QUADS 1
#else
#define NN_ROW_QUADS 0
#endif

// Private functions

// First 4 bytes of every binary model file, so nn_load_model() can tell a
// binary model file apart from an ascii one by content rather than by
// trusting the file extension.
#define NN_BINARY_MAGIC_LEN 4
static const uint8_t NN_BINARY_MAGIC[NN_BINARY_MAGIC_LEN] = {'N', 'N', 'B', '1'};

// First 4 bytes of every "inplace"-format model (see nn_load_model_inplace()),
// distinct from NN_BINARY_MAGIC above so the two formats can never be
// confused for one another.
#define NN_INPLACE_MAGIC_LEN 4
static const uint8_t NN_INPLACE_MAGIC[NN_INPLACE_MAGIC_LEN] = {'N', 'N', 'P', '1'};

typedef float (*activation_function_t)(float a, bool derivative);

// Null activation function
static float activation_function_none(float a, bool derivative)
{
  (void)a;
  (void)derivative;
  return 0;
}

// Linear activation function (aka identity activation function)
static float activation_function_linear(float a, bool derivative)
{
  if (derivative)
    return 1;
  return a;
}

// Rectified Linear Unit (ReLU) activation function
static float activation_function_relu(float a, bool derivative)
{
  if (a >= 0)
    return (derivative ? 1 : a);
  return 0;
}

// Leaky Rectified Linear Unit (Leaky ReLU) activation function
static float activation_function_leaky_relu(float a, bool derivative)
{
  if (a > 0)
    return (derivative ? 1 : a);
  return (derivative ? 0.01f : a * 0.01f);
}

static float nn_exp(float x);

// Exponential Linear Unit (ELU) activation function
static float activation_function_elu(float a, bool derivative)
{
  if (a >= 0)
    return (derivative ? 1 : a);
  // For a < 0, elu(a) = exp(a) - 1, so elu'(a) = exp(a) (not elu(a) itself,
  // i.e. not exp(a) - 1).
  return (derivative ? nn_exp(a) : nn_exp(a) - 1);
}

// Threshold activation function
static float activation_function_threshold(float a, bool derivative)
{
  if (derivative)
    return 0;
  return a > 0;
}

// Sigmoid activation function (aka Logistic, aka Soft Step)
static float activation_function_sigmoid(float a, bool derivative)
{
  if (derivative) {
    float f = activation_function_sigmoid(a, false);
    return (f * (1.0f - f));
  }
  return 1.0f / (1.0f + nn_exp(-a));
}

// Whether f is NaN. Tests the bits rather than using isnan() or f != f,
// which the library's -Ofast build (-ffinite-math-only) lets the compiler
// assume are always false. gcc keeps this test, but clang may still
// delete it: it assumes no float value is NaN, whatever is done with its
// bits. Used only where speed matters more than that (see
// activation_function_sigmoid_fast()); checks that must hold under clang
// use nn_isnan_checked() or nn_floats_finite() instead.
static bool nn_isnan(float f)
{
  uint32_t u;
  memcpy(&u, &f, sizeof(u));
  return (u & 0x7fffffffu) > 0x7f800000u;
}

// How nn_exp() computes exp(x). With NN_FAST_EXP 1, it's the polynomial
// below, 47 cycles on a Cortex-M33 at any input, where newlib's expf()
// takes 140-165: LSTM, GRU, and RNN steps are 14-22% faster on the board.
// A desktop's C library has a table-driven expf() that's faster still
// one value at a time, as the recurrent gates call it, so on CPUs with
// float vector instructions NN_FAST_EXP is 0 and nn_exp() is expf()
// (vectorized activation loops run the same either way). Both give the
// same results to within about 2e-7. Define it to choose.
#ifndef NN_FAST_EXP
#if defined(__SSE2__) || defined(__ARM_NEON)
#define NN_FAST_EXP 0
#else
#define NN_FAST_EXP 1
#endif
#endif

// exp(x). With NN_FAST_EXP, to within about 2.5e-7 relative: x = n ln2 + r
// with n an integer and |r| <= ln2 / 2, then e^r from its Taylor series to
// r^6 (the next term is under 1.2e-7), times 2^n, set straight into a
// float's exponent bits. ln2 is split in two (Cody and Waite) so n ln2 is
// exact for any n here. x is clamped to [-88, 89], so n stays within
// [-127, 128], whose exponent bits are those of 0 and of infinity: exp(x)
// is exactly 0 below about -87.7 (where it would be a denormal) and
// infinity above about 88.4 (where expf() overflows from 88.7). NaN stays
// NaN, as with expf().
// -ffast-math lets the compiler reassociate: where nn_exp() is inlined,
// gcc folded the two halves of ln2 back into one, and fused the result
// into the caller's next add, so tanh rounded differently in one place
// than in another, as inlining went. NN_FP_BARRIER() makes a value opaque
// to the compiler, with no instruction: on a Cortex-M's FPU, the one
// target with NN_FAST_EXP by default. (Elsewhere it would keep loops from
// vectorizing, and is nothing.)
#if NN_FAST_EXP && defined(__arm__) && defined(__ARM_FP) && defined(__GNUC__)
#define NN_FP_BARRIER(v) __asm__("" : "+t"(v))
#else
#define NN_FP_BARRIER(v) ((void)0)
#endif
static float nn_exp(float x)
{
#if !NN_FAST_EXP
  return expf(x);
#else
  const float c = fminf(fmaxf(x, -88.0f), 89.0f);
  const float n = rintf(c * 1.44269504088896341f);
  float hi = c - n * 0.693145752f;
  NN_FP_BARRIER(hi);
  const float r = hi - n * 1.42860677e-6f;
  float p = 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  const uint32_t bits = (uint32_t)((int32_t)n + 127) << 23;
  float scale;
  memcpy(&scale, &bits, sizeof(scale));
  float e = p * scale;
  NN_FP_BARRIER(e);
  return nn_isnan(x) ? x : e;
#endif
}

// Like nn_isnan(), but holds under clang's -ffinite-math-only too: f goes
// through a volatile, so the compiler can't know the bits it reads back
// came from a float. Costs a store and a load, so it's for checks that run
// once, not per neuron.
static bool nn_isnan_checked(float f)
{
  volatile union {
    float f;
    uint32_t u;
  } v;
  v.f = f;
  return (v.u & 0x7fffffffu) > 0x7f800000u;
}

// Whether f is neither NaN nor infinite, read the same way as
// nn_isnan_checked() and for the same reason.
static bool nn_isfinite_checked(float f)
{
  volatile union {
    float f;
    uint32_t u;
  } v;
  v.f = f;
  return (v.u & 0x7f800000u) != 0x7f800000u;
}

// nn_isfinite_checked() for a double.
static bool nn_isfinite_checked_double(double d)
{
  volatile union {
    double d;
    uint64_t u;
  } v;
  v.d = d;
  return (v.u & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

// Whether f is in [0, 1), NaN excluded even under -ffinite-math-only.
static bool nn_in_unit_interval(float f)
{
  return nn_isfinite_checked(f) && f >= 0.0f && f < 1.0f;
}

// A quiet NaN, for nn_train() to return when it refuses to train. Under
// -ffinite-math-only, "return NAN" is undefined, and clang returns some
// ordinary number in its place; built in a volatile from its bits, the
// value can't be replaced.
static float nn_nan(void)
{
  volatile union {
    uint32_t u;
    float f;
  } v;
  v.u = 0x7fc00000u;
  return v.f;
}

// Sigmoid activation function using a lookup table: the sigmoid at every
// integer from -11 to 11, interpolated linearly in between, and constant
// beyond. Its derivative is the slope of the segment `a` falls on -- the
// derivative of the function computed, not of the true sigmoid, so
// training follows the gradient of what the model actually predicts (as
// activation_function_tanh_fast() does for its own approximation).
static float activation_function_sigmoid_fast(float a, bool derivative)
{
  // Sigmoid outputs. Static: a local array is built on the stack at every
  // call, which on a Cortex-M33 with newlib-nano's byte-at-a-time memcpy()
  // took 610 cycles a value, not 60.
  static const float s[] = {0.0f,      0.000045f, 0.000123f, 0.000335f, 0.000911f,
                     0.002473f, 0.006693f, 0.017986f, 0.047426f, 0.119203f,
                     0.268941f, 0.500000f, 0.731059f, 0.880797f, 0.952574f,
                     0.982014f, 0.993307f, 0.997527f, 0.999089f, 0.999665f,
                     0.999877f, 0.999955f, 1.0f};
  // Constant beyond the table: 0 below -11, 1 from 11 up. NaN gives 0
  // too: converting NaN to int below would be undefined behavior. (A NaN
  // here means a NaN weight, bias, or input upstream.)
  if (nn_isnan(a) || a < -11.0f)
    return derivative ? 0.0f : s[0];
  if (a >= 11.0f)
    return derivative ? 0.0f : s[22];
  // a is in [-11, 11), so index is in [0, 21], and the segment from
  // s[index] to s[index + 1] is in the table.
  const float lo = floorf(a);
  const int index = (int)lo + 11;
  const float fraction = a - lo;
  if (derivative) {
    return s[index + 1] - s[index];
  }
  return s[index] + (s[index + 1] - s[index]) * fraction;
}

// Tanh activation function
static float activation_function_tanh(float a, bool derivative)
{
  if (derivative)
    return 1.0f - activation_function_tanh(a, false) * activation_function_tanh(a, false);
  return (2.0f / (1.0f + nn_exp(-2.0f * a))) - 1.0f;
}

// Fast Tanh activation function
static float activation_function_tanh_fast(float a, bool derivative)
{
  if (derivative)
    return 1.0f / ((1.0f + fabsf(a)) * (1.0f + fabsf(a)));
  return a / (1.0f + fabsf(a));
}

// The standard normal CDF, (1 + erf(x / sqrt(2))) / 2, for GELU, to
// within 1.4e-7 in float. Its tail, q(t) = CDF(-t) = 1 - CDF(t), is a polynomial of
// degree 4 on each of 16 intervals of t = |x| from 0 to 5.5, each
// interpolating q at 5 Chebyshev nodes (c[i][k] multiplies f^k, with f
// the fraction of interval i that t is into it). Below 0 the CDF is q,
// above, 1 - q, so small values in the tail keep their precision. Beyond
// 5.5, a row of zeros: q is 1.9e-8 there, and 0 makes GELU(-1e30) 0. NaN
// gets that row too (fminf() ignores a NaN), so GELU stays NaN. A table
// lookup and 4 multiply-adds, where Abramowitz and Stegun's 7.1.28,
// which this replaces, needed 10 and a divide and was good to 9e-7: on a
// Cortex-M33, GELU over a layer takes 43 cycles a value at -Ofast, not
// 61, and 46 at -Os, not 64; its derivative 95, not 118, and 117, not 138.
static NN_ALWAYS_INLINE float nn_normal_cdf(float x)
{
  static const float c[17][5] = {
      {0.499999911f, -0.137131989f, -3.54599397e-05f, 0.00280082808f, -0.000116050331f},
      {0.36551711f, -0.12926656f, 0.00761896744f, 0.00229924638f, -0.000284881826f},
      {0.245883867f, -0.108272865f, 0.0127991866f, 0.00111200754f, -0.000310418051f},
      {0.151211858f, -0.080581598f, 0.0143030724f, -0.000157872157f, -0.000209788806f},
      {0.0845657736f, -0.0532881729f, 0.0126145817f, -0.000995967304f, -6.63190294e-05f},
      {0.0428299829f, -0.031311214f, 0.00926212966f, -0.00124233367f, 4.14856222e-05f},
      {0.0195800867f, -0.0163470041f, 0.00579774333f, -0.00105682411f, 8.46112307e-05f},
      {0.00805860851f, -0.00758299138f, 0.00313338288f, -0.000707658473f, 7.84305812e-05f},
      {0.00297975237f, -0.00312537327f, 0.00147316931f, -0.000391920767f, 5.26026161e-05f},
      {0.000988211483f, -0.00114450348f, 0.000605467241f, -0.000183790718f, 2.81783632e-05f},
      {0.000293550722f, -0.000372375624f, 0.000218258661f, -7.39477764e-05f, 1.25395927e-05f},
      {7.80193368e-05f, -0.000107643951f, 6.91713649e-05f, -2.57381489e-05f, 4.72993725e-06f},
      {1.85359513e-05f, -2.76463506e-05f, 1.9307141e-05f, -7.79256516e-06f, 1.53037865e-06f},
      {3.9336519e-06f, -6.30843442e-06f, 4.75255547e-06f, -2.06031996e-06f, 4.28018609e-07f},
      {7.4520176e-07f, -1.27890155e-06f, 1.0327783e-06f, -4.7708329e-07f, 1.04030612e-07f},
      {1.25956419e-07f, -2.30346117e-07f, 1.98298068e-07f, -9.69648468e-08f, 2.20582983e-08f},
      {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
  const float u = fminf(fabsf(x) * (16.0f / 5.5f), 16.0f);
  const int i = (int)u;
  const float f = u - (float)i;
  const float t = (((c[i][4] * f + c[i][3]) * f + c[i][2]) * f + c[i][1]) * f + c[i][0];
  return x < 0.0f ? t : 1.0f - t;
}

// Gaussian Error Linear Unit (GELU) activation function
static float activation_function_gelu(float a, bool derivative)
{
  const float inv_sqrt2pi = 0.39894228040143267794f;
  float cdf = nn_normal_cdf(a);
  if (derivative) {
    float pdf = inv_sqrt2pi * nn_exp(-0.5f * a * a);
    return cdf + a * pdf;
  }
  return a * cdf;
}

// GELU over a layer, out[j] = GELU(pre[j]). The same operations on each
// value as activation_function_gelu(), and so the same results.
__attribute__((noinline)) static void nn_gelu_layer(const float *restrict pre, float *restrict out, int n)
{
  for (int j = 0; j < n; ++j)
    out[j] = pre[j] * nn_normal_cdf(pre[j]);
}

// grad[j] *= GELU's derivative at pre[j], two values at a time: on a
// Cortex-M33, their exponentials interleave.
__attribute__((noinline)) static void nn_gelu_derivative_layer(const float *restrict pre, float *restrict grad, int n)
{
  const float inv_sqrt2pi = 0.39894228040143267794f;
  int j = 0;
  for (; j + 1 < n; j += 2) {
    const float a0 = pre[j], a1 = pre[j + 1];
    const float c0 = nn_normal_cdf(a0), c1 = nn_normal_cdf(a1);
    const float pdf0 = inv_sqrt2pi * nn_exp(-0.5f * a0 * a0), pdf1 = inv_sqrt2pi * nn_exp(-0.5f * a1 * a1);
    grad[j] *= c0 + a0 * pdf0;
    grad[j + 1] *= c1 + a1 * pdf1;
  }
  if (j < n)
    grad[j] *= activation_function_gelu(pre[j], true);
}

// Sigmoid Linear Unit (SiLU) activation function (aka Swish)
static float activation_function_silu(float a, bool derivative)
{
  float s = activation_function_sigmoid(a, false);
  if (derivative)
    return s + a * s * (1.0f - s);
  return a * s;
}

// These must be in the same order as the enum activation_function_type
// Softmax cannot be expressed as this table's per-neuron f(a, derivative):
// each output depends on every neuron's preact in the layer, not just its
// own (see forward_propagation()'s dedicated two-pass computation and
// nn_train()'s fused cross-entropy gradient for the actual math). This
// entry only exists so the array's length stays in sync with
// activation_function_type_t; nn_add_layer() restricts
// ACTIVATION_FUNCTION_TYPE_SOFTMAX to LAYER_TYPE_OUTPUT, whose forward/backward
// bypass this table for that entry entirely, so it is never actually called.
static float activation_function_softmax_unreachable(float a, bool derivative)
{
  (void)derivative;
  return a;
}

static activation_function_t activation_function[] = {
    activation_function_none,
    activation_function_linear,
    activation_function_relu,
    activation_function_leaky_relu,
    activation_function_elu,
    activation_function_threshold,
    activation_function_sigmoid,
    activation_function_sigmoid_fast,
    activation_function_tanh,
    activation_function_tanh_fast,
    activation_function_gelu,
    activation_function_silu,
    activation_function_softmax_unreachable};

// Sigmoid, tanh, and SiLU for the layer loops below, which gcc
// vectorizes. There, -Ofast divides by a reciprocal estimate and a Newton
// step, which gives NaN, not 0, for 1 / (1 + infinity): sigmoid and SiLU
// below about -88 and tanh below about -44, where exp(-a) or exp(-2a)
// overflows. So a is held above those, where it's finite. A NaN a stays
// NaN: fmaxf() alone would give the bound, as it does at -O2 or -Os,
// whose fmaxf() returns the number of a number and a NaN. The
// recurrent gates call sigmoid and tanh one value at a time, where the
// divide is exact and 1 / (1 + infinity) is 0, so they go without.
static float activation_function_sigmoid_layer(float a, bool derivative)
{
  return activation_function_sigmoid(nn_isnan(a) ? a : fmaxf(a, -88.0f), derivative);
}

static float activation_function_tanh_layer(float a, bool derivative)
{
  return activation_function_tanh(nn_isnan(a) ? a : fmaxf(a, -44.0f), derivative);
}

static float activation_function_silu_layer(float a, bool derivative)
{
  float s = activation_function_sigmoid_layer(a, false);
  if (derivative)
    return s + a * s * (1.0f - s);
  return a * s;
}

// One activation function over n values, named in the loop so the
// compiler can inline it, and vectorize it where it can, rather than
// call through activation_function[] once per value.
#define NN_ACTIVATION_CASES(LOOP)                                         \
  case ACTIVATION_FUNCTION_TYPE_NONE: LOOP(activation_function_none)      \
  case ACTIVATION_FUNCTION_TYPE_LINEAR: LOOP(activation_function_linear)  \
  case ACTIVATION_FUNCTION_TYPE_RELU: LOOP(activation_function_relu)      \
  case ACTIVATION_FUNCTION_TYPE_LEAKY_RELU: LOOP(activation_function_leaky_relu) \
  case ACTIVATION_FUNCTION_TYPE_ELU: LOOP(activation_function_elu)        \
  case ACTIVATION_FUNCTION_TYPE_THRESHOLD: LOOP(activation_function_threshold) \
  case ACTIVATION_FUNCTION_TYPE_SIGMOID: LOOP(activation_function_sigmoid_layer) \
  case ACTIVATION_FUNCTION_TYPE_SIGMOID_FAST: LOOP(activation_function_sigmoid_fast) \
  case ACTIVATION_FUNCTION_TYPE_TANH: LOOP(activation_function_tanh_layer) \
  case ACTIVATION_FUNCTION_TYPE_TANH_FAST: LOOP(activation_function_tanh_fast) \
  case ACTIVATION_FUNCTION_TYPE_SILU: LOOP(activation_function_silu_layer)

// out[j] = the activation of pre[j], for j below n. (Never softmax, which
// isn't per value; see activation_function_softmax_unreachable().)
static void nn_activate(int activation, const float *restrict pre, float *restrict out, int n)
{
#define NN_ACTIVATE_LOOP(f)                                               \
  for (int j = 0; j < n; j++)                                             \
    out[j] = f(pre[j], false);                                            \
  break;
  switch (activation) {
    NN_ACTIVATION_CASES(NN_ACTIVATE_LOOP)
  case ACTIVATION_FUNCTION_TYPE_GELU:
    nn_gelu_layer(pre, out, n);
    break;
  default:
    for (int j = 0; j < n; j++)
      out[j] = activation_function[activation](pre[j], false);
    break;
  }
#undef NN_ACTIVATE_LOOP
}

// grad[j] *= the activation's derivative at pre[j], for j below n.
static void nn_activate_derivative(int activation, const float *restrict pre, float *restrict grad, int n)
{
#define NN_DERIVATIVE_LOOP(f)                                             \
  for (int j = 0; j < n; j++)                                             \
    grad[j] *= f(pre[j], true);                                           \
  break;
  switch (activation) {
    NN_ACTIVATION_CASES(NN_DERIVATIVE_LOOP)
  case ACTIVATION_FUNCTION_TYPE_GELU:
    nn_gelu_derivative_layer(pre, grad, n);
    break;
  default:
    for (int j = 0; j < n; j++)
      grad[j] *= activation_function[activation](pre[j], true);
    break;
  }
#undef NN_DERIVATIVE_LOOP
}

// Checks a layer's type and activation before anything uses them: an
// activation indexes activation_function[] above, so an out-of-range one
// (e.g. from a corrupt or crafted model file) would make forward
// propagation call through a pointer read from past the end of that table.
// Takes uint32_t so a loader can pass a file's raw 32-bit field before
// narrowing it (a negative int converts to a huge value and is rejected).
// Also enforces that SOFTMAX appears only on LAYER_TYPE_OUTPUT (see the
// comment on ACTIVATION_FUNCTION_TYPE_SOFTMAX in nn.h) and NONE only where
// it's ignored (see below), and rejects
// LAYER_TYPE_NONE and unused numbers, which forward propagation would
// silently skip.
static nn_error_t nn_check_layer_types(uint32_t layer_type, uint32_t activation)
{
  switch (layer_type) {
    case LAYER_TYPE_INPUT:
    case LAYER_TYPE_FC:
    case LAYER_TYPE_CNN:
    case LAYER_TYPE_POOL:
    case LAYER_TYPE_RNN:
    case LAYER_TYPE_LSTM:
    case LAYER_TYPE_GRU:
    case LAYER_TYPE_DROPOUT:
    case LAYER_TYPE_OUTPUT:
      break;
    default:
      return NN_ERROR_UNSUPPORTED_LAYER;
  }
  if (activation >= sizeof(activation_function) / sizeof(activation_function[0]))
    return NN_ERROR_UNSUPPORTED_ACTIVATION;
  if (activation == ACTIVATION_FUNCTION_TYPE_SOFTMAX && layer_type != LAYER_TYPE_OUTPUT)
    return NN_ERROR_UNSUPPORTED_ACTIVATION;
  // NONE outputs 0 whatever its input, with a derivative of 0: a layer
  // that applies it outputs nothing and passes no gradient back, so it and
  // every layer below it never learn. Every layer type applies its
  // activation, POOL and DROPOUT included (LINEAR makes theirs a
  // pass-through), except INPUT and the gated LSTM and GRU, whose
  // nonlinearities are fixed.
  if (activation == ACTIVATION_FUNCTION_TYPE_NONE && layer_type != LAYER_TYPE_INPUT &&
      layer_type != LAYER_TYPE_LSTM && layer_type != LAYER_TYPE_GRU)
    return NN_ERROR_UNSUPPORTED_ACTIVATION;
  return NN_ERROR_NONE;
}

// Largest width any layer may have: an LSTM layer has 4 * width weight rows
// of width[layer - 1] + width columns each, and that arithmetic is done in
// int (see quantized_layer_shape()).
#define NN_MAX_LAYER_WIDTH (INT_MAX / 4)

// Checks a layer's shape against the previous layer's width (prev_width,
// meaningful only if has_prev) and sets *width_out to the width the layer
// must have: `width` itself for layer types given one directly, or the
// width a CNN/POOL/DROPOUT layer's config implies. For CNN/POOL, also sets
// *out_w/*out_h to the output dims that config implies. This keeps every
// buffer the forward pass indexes the size it expects -- a CNN or POOL
// layer reads in_h * in_w * channels values from the previous layer's
// output, so a config that doesn't match that layer's width would read
// past the end of it. Prints the reason to stderr, prefixed with `who`, on
// failure. Shared by nn_add_layer() and nn_load_model_inplace_impl(),
// which builds layers without it.
static nn_error_t nn_check_layer_shape(uint32_t layer_type, int64_t width, const void *config, bool has_prev, uint32_t prev_width, const char *who, uint32_t *width_out, int *out_w, int *out_h)
{
  *out_w = *out_h = 0;
  // The input layer comes first and only there. nn_predict() points layer
  // 0 at the caller's inputs whatever its type, and forward propagation skips
  // an INPUT layer anywhere else without writing its outputs, so the next
  // layer would read whatever its buffer held.
  if ((layer_type == LAYER_TYPE_INPUT) == has_prev) {
    fprintf(stderr, "%s: LAYER_TYPE_INPUT must be the first layer, and only the first\n", who);
    return NN_ERROR_INVALID_CONFIG;
  }
  if (layer_type == LAYER_TYPE_CNN) {
    const cnn_t *c = (const cnn_t *)config;
    if (c == NULL)
      return NN_ERROR_INVALID_CONFIG;
    if (c->in_h == 0 || c->in_w == 0 || c->in_channels == 0 || c->out_channels == 0 || c->kernel_h == 0 ||
        c->kernel_w == 0 || c->stride_h == 0 || c->stride_w == 0) {
      fprintf(stderr, "%s: CNN in_h, in_w, in_channels, out_channels, kernel_h, kernel_w, stride_h, and stride_w must all be at least 1\n", who);
      return NN_ERROR_INVALID_CONFIG;
    }
    // The padded input must hold the kernel at least once in each
    // dimension, or the output-size formula below underflows.
    if ((int)c->in_h + 2 * (int)c->padding_h < (int)c->kernel_h ||
        (int)c->in_w + 2 * (int)c->padding_w < (int)c->kernel_w) {
      fprintf(stderr, "%s: CNN kernel larger than its padded input (in_h=%u, in_w=%u, kernel_h=%u, kernel_w=%u, padding_h=%u, padding_w=%u)\n",
              who, c->in_h, c->in_w, c->kernel_h, c->kernel_w, c->padding_h, c->padding_w);
      return NN_ERROR_INVALID_CONFIG;
    }
    if (!has_prev || (uint64_t)c->in_h * c->in_w * c->in_channels != prev_width) {
      fprintf(stderr, "%s: CNN input (in_h=%u x in_w=%u x in_channels=%u) doesn't match the previous layer's width (%" PRIu32 ")\n",
              who, c->in_h, c->in_w, c->in_channels, has_prev ? prev_width : 0);
      return NN_ERROR_INVALID_CONFIG;
    }
    *out_w = ((c->in_w + 2 * c->padding_w - c->kernel_w) / c->stride_w) + 1;
    *out_h = ((c->in_h + 2 * c->padding_h - c->kernel_h) / c->stride_h) + 1;
    uint64_t w = (uint64_t)c->out_channels * (uint64_t)*out_w * (uint64_t)*out_h;
    // out_w/out_h are cached in uint16_t fields
    if (*out_w > UINT16_MAX || *out_h > UINT16_MAX || w > NN_MAX_LAYER_WIDTH) {
      fprintf(stderr, "%s: CNN output too large\n", who);
      return NN_ERROR_INVALID_CONFIG;
    }
    *width_out = (uint32_t)w;
  } else if (layer_type == LAYER_TYPE_POOL) {
    const pool_t *p = (const pool_t *)config;
    if (p == NULL)
      return NN_ERROR_INVALID_CONFIG;
    if (p->channels == 0 || p->pool_h == 0 || p->pool_w == 0 || p->stride_h == 0 || p->stride_w == 0 ||
        p->in_h < p->pool_h || p->in_w < p->pool_w) {
      fprintf(stderr, "%s: POOL channels, pool_h, pool_w, stride_h, and stride_w must be at least 1, pool_h at most in_h, and pool_w at most in_w\n", who);
      return NN_ERROR_INVALID_CONFIG;
    }
    if (p->pooling_type != POOLING_TYPE_MIN && p->pooling_type != POOLING_TYPE_MAX && p->pooling_type != POOLING_TYPE_AVG) {
      fprintf(stderr, "%s: POOL pooling_type must be MIN, MAX, or AVG (got %d)\n", who, (int)p->pooling_type);
      return NN_ERROR_INVALID_CONFIG;
    }
    if (!has_prev || (uint64_t)p->in_h * p->in_w * p->channels != prev_width) {
      fprintf(stderr, "%s: POOL input (in_h=%u x in_w=%u x channels=%u) doesn't match the previous layer's width (%" PRIu32 ")\n",
              who, p->in_h, p->in_w, p->channels, has_prev ? prev_width : 0);
      return NN_ERROR_INVALID_CONFIG;
    }
    *out_w = ((p->in_w - p->pool_w) / p->stride_w) + 1;
    *out_h = ((p->in_h - p->pool_h) / p->stride_h) + 1;
    // Never larger than the input, which already matched prev_width.
    *width_out = (uint32_t)p->channels * (uint32_t)*out_w * (uint32_t)*out_h;
  } else if (layer_type == LAYER_TYPE_DROPOUT) {
    const dropout_t *d = (const dropout_t *)config;
    if (d == NULL)
      return NN_ERROR_INVALID_CONFIG;
    // rate == 1 would mean every unit is always dropped, making the
    // inverted-dropout scale 1/(1-rate) divide by zero.
    // nn_isnan_checked() because -Ofast lets the compiler assume rate isn't
    // NaN and fold the two tests below into ones a NaN passes.
    if (nn_isnan_checked(d->rate) || !(d->rate >= 0.0f) || !(d->rate < 1.0f)) {
      fprintf(stderr, "%s: DROPOUT rate must be in [0, 1) (got %g)\n", who, (double)d->rate);
      return NN_ERROR_INVALID_CONFIG;
    }
    // A DROPOUT layer is a same-width pass-through, so it needs a previous
    // layer to take its width from.
    if (!has_prev) {
      fprintf(stderr, "%s: DROPOUT cannot be the first layer (no previous layer to derive its width from)\n", who);
      return NN_ERROR_INVALID_CONFIG;
    }
    *width_out = prev_width;
  } else {
    if (width < 1 || width > NN_MAX_LAYER_WIDTH) {
      fprintf(stderr, "%s: layer width must be from 1 to %d (got %lld)\n", who, NN_MAX_LAYER_WIDTH, (long long)width);
      return NN_ERROR_INVALID_ARGUMENT;
    }
    *width_out = (uint32_t)width;
  }
  return NN_ERROR_NONE;
}

// Computes the error given a cost function
// The loss function is a basic mean-square error (MSE)
static float error(float a, float b)
{
  return 0.5f * (a - b) * (a - b);
}

// Computes derivative of the error through the derivative of the cost function
static float error_derivative(float a, float b)
{
  return a - b;
}

// Per-class cross-entropy term -target*log(pred), used instead of error()
// for the output layer's reported error whenever its activation is softmax
// (see the comment on ACTIVATION_FUNCTION_TYPE_SOFTMAX in nn.h). `pred` is
// clamped away from 0 first: softmax can legitimately drive a class's
// probability arbitrarily close to (but never exactly) 0, and log(0) is
// -inf, which would turn into a NaN total the moment a target of 0
// multiplies it (the common case for every non-target class in a one-hot
// target vector).
static float cross_entropy_term(float target, float pred)
{
  const float eps = 1e-7f;
  return -target * logf(fmaxf(pred, eps));
}

// The shape computation behind quantized_layer_shape(), from a layer's type,
// width, previous layer's width, and config rather than from a layer that
// already exists -- so a loader can size a layer before building it (see
// nn_layer_param_count()). 64-bit so it can't overflow on unchecked widths.
static void nn_layer_shape(uint32_t layer_type, uint64_t width, uint64_t prev_width, const void *config,
                           uint64_t *rows, uint64_t *row_len, uint64_t *bias_count)
{
  if (layer_type == LAYER_TYPE_CNN) {
    const cnn_t *c = (const cnn_t *)config;
    *rows = (uint64_t)c->out_channels * c->in_channels;
    *row_len = (uint64_t)c->kernel_h * c->kernel_w;
    *bias_count = c->out_channels;
  } else if (layer_type == LAYER_TYPE_RNN) {
    *rows = width;
    *row_len = prev_width + width;
    *bias_count = width;
  } else if (layer_type == LAYER_TYPE_LSTM) {
    // Four gates (input, forget, cell-candidate, output), each with its own
    // row per hidden unit -- see LAYER_TYPE_LSTM's comment in nn.h and
    // forward_propagation()'s LAYER_TYPE_LSTM case for the row layout and
    // gate order. Each row is still row_len_in + hidden wide, exactly like
    // LAYER_TYPE_RNN's single gate.
    *rows = 4 * width;
    *row_len = prev_width + width;
    *bias_count = 4 * width;
  } else if (layer_type == LAYER_TYPE_GRU) {
    // Three gates (reset, update, candidate), each with its own row per
    // hidden unit -- see LAYER_TYPE_GRU's comment in nn.h and
    // forward_propagation()'s LAYER_TYPE_GRU case for the row layout and
    // gate order. Each row is still row_len_in + hidden wide, exactly like
    // LAYER_TYPE_RNN's single gate and LAYER_TYPE_LSTM's four.
    *rows = 3 * width;
    *row_len = prev_width + width;
    *bias_count = 3 * width;
  } else {
    *rows = width;
    *row_len = prev_width;
    *bias_count = width;
  }
}

// Number of weights plus biases the layer nn_add_layer(nn, layer_type,
// width, ..., config) would add to `nn`, so a loader can check a file holds
// that many values before nn_add_layer() allocates and initializes them.
// Returns 0 for a layer with none, and for one nn_add_layer() will reject
// anyway (bad width, missing config).
static uint64_t nn_layer_param_count(const nn_t *nn, uint32_t layer_type, int64_t width, const void *config)
{
  if (nn->depth == 0 || layer_type == LAYER_TYPE_POOL || layer_type == LAYER_TYPE_DROPOUT)
    return 0; // the input layer, and these two, have no weights
  if (layer_type == LAYER_TYPE_CNN ? config == NULL : (width < 1 || width > NN_MAX_LAYER_WIDTH))
    return 0;
  uint64_t rows, row_len, bias_count;
  // width and the previous layer's width are both at most NN_MAX_LAYER_WIDTH
  // (2^29), and a CNN config's channel and kernel counts are 8-bit, so this
  // can't overflow 64 bits.
  nn_layer_shape(layer_type, (uint64_t)width, nn->width[nn->depth - 1], config, &rows, &row_len, &bias_count);
  return rows * row_len + bias_count;
}

// A layer's weights, as a set of "rows": for a CNN layer a row is a kernel
// (out_channels * in_channels of them, row_len = kernel_h * kernel_w wide), with
// bias_count = out_channels; for FC/OUTPUT layers a row is a neuron
// (width[L] of them, row_len = width[L-1] wide), with bias_count =
// width[L]. An RNN layer's row is also one neuron (width[L] of them), but
// row_len = width[L-1] + width[L]: each row holds that neuron's
// input-to-hidden weights (against the previous layer's width[L-1] outputs)
// immediately followed by its hidden-to-hidden/recurrent weights (against
// this same layer's own width[L] previous-timestep hidden state) --
// concatenated into one flat row so every piece of generic per-row
// machinery below (quantization, save/load, Xavier init, ...) handles RNN
// layers automatically, with no separate weight array of its own. See the
// comment above forward_propagation()'s LAYER_TYPE_RNN case for how the two
// halves of a row are actually used. Pooling and dropout layers have no
// rows at all -- callers must check nn->layer_type[L] against
// LAYER_TYPE_POOL/LAYER_TYPE_DROPOUT themselves before using this.
static void quantized_layer_shape(nn_t *nn, int L, int *rows, int *row_len, int *bias_count)
{
  uint64_t r, len, b;
  nn_layer_shape(nn->layer_type[L], nn->width[L], nn->width[L - 1], nn->config[L], &r, &len, &b);
  *rows = (int)r;
  *row_len = (int)len;
  *bias_count = (int)b;
}

// How a quantized model groups layer L's int8 weights under its scales:
// `groups` scales, each for `group_len` consecutive weights. The rows of
// quantized_layer_shape(), except in a CNN layer, where one scale covers
// an output channel's kernels, for every input channel (in_channels *
// kernel_h * kernel_w weights, already consecutive), so that a convolution can
// sum across input channels in integers.
static void quantized_scale_shape(nn_t *nn, int L, int *groups, int *group_len)
{
  int rows, row_len, bias_count;
  quantized_layer_shape(nn, L, &rows, &row_len, &bias_count);
  if (nn->layer_type[L] == LAYER_TYPE_CNN) {
    const cnn_t *c = (const cnn_t *)nn->config[L];
    *groups = c->out_channels;
    *group_len = c->in_channels * row_len;
  } else {
    *groups = rows;
    *group_len = row_len;
  }
}

// (Re)allocates layer `layer`'s four optimizer moment buffers
// (weight_moment1/2, bias_moment1/2) to match nn->optimizer, freeing
// whichever of the four this optimizer doesn't need and zeroing whichever
// it does -- see their comment in nn.h. A no-op (all four end up NULL) for
// NN_OPTIMIZER_SGD, or for a layer type with no weights of its own (POOL/
// DROPOUT). Used by nn_add_layer() (a new layer, if an optimizer needing
// this state is already selected), nn_set_optimizer() (every existing
// layer, when switching optimizers), and nn_dequantize() (every layer,
// since nn_quantize() always frees this state first). nn_remove_neuron()
// resets this state the same way, but allocates it itself, before changing
// the model. Returns false only on a real allocation failure.
// nn_optimizer_alloc_layer_into() does the same into caller-supplied arrays
// instead of nn's own, for nn_dequantize(), which builds them on the side.
static bool nn_optimizer_alloc_layer_into(nn_t *nn, int layer, float **weight_moment1, float **weight_moment2, float **bias_moment1, float **bias_moment2)
{
  free(weight_moment1[layer]); weight_moment1[layer] = NULL;
  free(weight_moment2[layer]); weight_moment2[layer] = NULL;
  free(bias_moment1[layer]); bias_moment1[layer] = NULL;
  free(bias_moment2[layer]); bias_moment2[layer] = NULL;
  if (nn->optimizer == NN_OPTIMIZER_SGD)
    return true;
  if (nn->layer_type[layer] == LAYER_TYPE_POOL || nn->layer_type[layer] == LAYER_TYPE_DROPOUT)
    return true; // no weights/bias to optimize
  int rows, row_len, bias_count;
  quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
  weight_moment1[layer] = (float *)calloc((size_t)rows * row_len, sizeof(float));
  bias_moment1[layer] = (float *)calloc((size_t)bias_count, sizeof(float));
  if (!weight_moment1[layer] || !bias_moment1[layer])
    return false;
  if (nn->optimizer == NN_OPTIMIZER_ADAM) {
    weight_moment2[layer] = (float *)calloc((size_t)rows * row_len, sizeof(float));
    bias_moment2[layer] = (float *)calloc((size_t)bias_count, sizeof(float));
    if (!weight_moment2[layer] || !bias_moment2[layer])
      return false;
  }
  return true;
}

static bool nn_optimizer_alloc_layer(nn_t *nn, int layer)
{
  return nn_optimizer_alloc_layer_into(nn, layer, nn->weight_moment1, nn->weight_moment2, nn->bias_moment1, nn->bias_moment2);
}

// Frees a per-layer pointer array (one entry per layer, any of them NULL)
// along with every entry in it from layer 1 on. Layer 0 is skipped, as in
// nn_free(): it never has weights/biases, and nn_add_layer() leaves some
// arrays' layer 0 entry uninitialized. A NULL array is a no-op, so a
// partially built set of arrays can be torn down uniformly.
static void free_float_arrays(float **arrays, int depth)
{
  if (!arrays)
    return;
  for (int layer = 1; layer < depth; layer++)
    free(arrays[layer]);
  free(arrays);
}

static void free_int8_arrays(int8_t **arrays, int depth)
{
  if (!arrays)
    return;
  for (int layer = 1; layer < depth; layer++)
    free(arrays[layer]);
  free(arrays);
}

// Whether a layer type is RNN, LSTM, or GRU.
static bool nn_is_recurrent_layer_type(uint8_t layer_type)
{
  return layer_type == LAYER_TYPE_RNN || layer_type == LAYER_TYPE_GRU || layer_type == LAYER_TYPE_LSTM;
}

// Whether layer L of a quantized model runs on 8-bit inputs (see
// nn_quantize() in nn.h): every layer type with weights does.
static bool nn_int8_layer_type(uint8_t layer_type)
{
  return layer_type == LAYER_TYPE_FC || layer_type == LAYER_TYPE_OUTPUT || layer_type == LAYER_TYPE_CNN ||
         nn_is_recurrent_layer_type(layer_type);
}

// The bytes of a CNN layer's quantized inputs with their border of
// padding (see nn_quantize_padded()): none without padding.
static size_t nn_conv_padded_len(const cnn_t *cnn)
{
  if (!cnn->padding_h && !cnn->padding_w)
    return 0;
  return (size_t)cnn->in_channels * (cnn->in_h + 2 * cnn->padding_h) * (cnn->in_w + 2 * cnn->padding_w);
}

// The bytes of nn->input_quantized an 8-bit layer L uses: its inputs (for
// a CNN layer with padding, with their border of it); for a CNN layer,
// after them, one output pixel's receptive field (see nn_conv2d()), or with
// NN_CONV_PAIRS, two, and both again widened to 16 bits, 4-byte aligned;
// for an FC layer with NN_ROW_QUADS, after them, the same widened to 16
// bits, 4-byte aligned; for a recurrent layer, after them, its previous
// state, and with NN_ROW_QUADS, both widened, 4-byte aligned.
static size_t nn_int8_buffer_size(nn_t *nn, int L)
{
  int groups, group_len;
  quantized_scale_shape(nn, L, &groups, &group_len);
  size_t inputs = nn->width[L - 1], extra = 0;
  if (nn->layer_type[L] == LAYER_TYPE_CNN) {
    if (nn_conv_padded_len(nn->config[L]))
      inputs = nn_conv_padded_len(nn->config[L]);
    extra = NN_CONV_PAIRS ? 2 * (size_t)group_len + 3 + 2 * 2 * (((size_t)group_len + 3) / 4 * 4) : (size_t)group_len;
  }
  else if (nn_is_recurrent_layer_type(nn->layer_type[L]))
    extra = nn->width[L] + (NN_ROW_QUADS ? 3 + 2 * ((size_t)nn->width[L - 1] / 4 * 4 + (size_t)nn->width[L] / 4 * 4) : 0);
  else if (NN_ROW_QUADS && (nn->layer_type[L] == LAYER_TYPE_FC || nn->layer_type[L] == LAYER_TYPE_OUTPUT))
    extra = 3 + 2 * ((size_t)nn->width[L - 1] / 4 * 4);
  return inputs + extra;
}

// How many weight sums an 8-bit layer L has (see nn_sum_weight_rows()).
static int nn_weight_sum_count(nn_t *nn, int L)
{
  int groups, group_len;
  quantized_scale_shape(nn, L, &groups, &group_len);
  return nn_is_recurrent_layer_type(nn->layer_type[L]) ? 2 * groups : groups;
}

static void nn_free_int8_state(int32_t **weight_sum, uint8_t *input_quantized, int depth)
{
  if (weight_sum) {
    for (int layer = 1; layer < depth; layer++)
      free(weight_sum[layer]);
    free(weight_sum);
  }
  free(input_quantized);
}

// The sum of each scale group's int8 weights (see quantized_scale_shape()),
// for 8-bit layer L of a quantized model, into weight_sum[L]. A recurrent
// layer's rows multiply two vectors quantized apart, its inputs and its
// previous state, so each row has two sums: weight_sum[L][2 * row] for the
// row's input weights, and weight_sum[L][2 * row + 1] for its recurrent
// ones.
static void nn_sum_weight_rows(nn_t *nn, int8_t *const *weight_quantized, int32_t **weight_sum, int L)
{
  int groups, group_len;
  quantized_scale_shape(nn, L, &groups, &group_len);
  const bool split = nn_is_recurrent_layer_type(nn->layer_type[L]);
  const int first_len = split ? (int)nn->width[L - 1] : group_len;
  for (int g = 0; g < groups; g++) {
    const int8_t *w = weight_quantized[L] + (size_t)g * group_len;
    int32_t first = 0, rest = 0;
    for (int k = 0; k < first_len; k++)
      first += w[k];
    for (int k = first_len; k < group_len; k++)
      rest += w[k];
    if (split) {
      weight_sum[L][2 * g] = first;
      weight_sum[L][2 * g + 1] = rest;
    } else {
      weight_sum[L][g] = first;
    }
  }
}

// Builds what a quantized model's 8-bit layers need besides their weights
// (nn->weight_sum and nn->input_quantized; see nn.h) from
// `weight_quantized`, into *weight_sum and *input_quantized -- on the side,
// so nn_quantize() can fail without changing the model. Returns false if
// out of memory, having allocated nothing.
static bool nn_build_int8_state(nn_t *nn, int8_t *const *weight_quantized, int32_t ***weight_sum,
                                uint8_t **input_quantized)
{
  const int depth = (int)nn->depth;
  int32_t **sums = calloc(depth, sizeof(*sums));
  size_t widest = 1;
  bool ok = sums != NULL;
  for (int L = 1; ok && L < depth; L++) {
    if (!nn_int8_layer_type(nn->layer_type[L]))
      continue;
    sums[L] = malloc((size_t)nn_weight_sum_count(nn, L) * sizeof(int32_t));
    ok = sums[L] != NULL;
    if (ok)
      nn_sum_weight_rows(nn, weight_quantized, sums, L);
    if (nn_int8_buffer_size(nn, L) > widest)
      widest = nn_int8_buffer_size(nn, L);
  }
  uint8_t *buffer = ok ? malloc(widest) : NULL;
  if (!buffer) {
    nn_free_int8_state(sums, NULL, depth);
    return false;
  }
  *weight_sum = sums;
  *input_quantized = buffer;
  return true;
}

// The same, for a quantized model just loaded: into nn itself.
static bool nn_attach_int8_state(nn_t *nn)
{
  return nn_build_int8_state(nn, nn->weight_quantized, &nn->weight_sum, &nn->input_quantized);
}

// Applies one optimizer step to `total` contiguous elements of a weight or
// bias buffer (`param[idx] += f(grad[idx])`, `grad` already carrying
// whatever sign convention makes a plain "+=" move toward lower loss --
// exactly the quantity nn_train() already computes into weight_adj/a bias's
// own gradient today), using whichever of SGD/MOMENTUM/ADAM nn->optimizer
// currently selects. The switch is hoisted out to run once per call (i.e.
// once per layer, not once per weight), same rationale as the quantized/
// float branch hoisting elsewhere in this file. `moment1`/`moment2` are
// that layer's own weight_moment1[i]/weight_moment2[i] (or
// bias_moment1[i]/bias_moment2[i] for a bias update) -- unused (and may be
// NULL) under NN_OPTIMIZER_SGD.
// Adam's bias corrections for the current step, computed once per update
// rather than once per call of nn_optimizer_step(): two powf()s each.
typedef struct {
  float bias_correction1, bias_correction2;
} nn_optimizer_step_t;

static nn_optimizer_step_t nn_optimizer_begin(const nn_t *nn)
{
  nn_optimizer_step_t st = {1.0f, 1.0f};
  if (nn->optimizer == NN_OPTIMIZER_ADAM) {
    st.bias_correction1 = 1.0f - powf(nn->optimizer_momentum, (float)nn->adam_step);
    st.bias_correction2 = 1.0f - powf(nn->optimizer_beta2, (float)nn->adam_step);
  }
  return st;
}

// nn_optimizer_apply()'s loop. Kept out of line so that, called on a
// gradient nn_fc_optimizer_apply() has just computed, the compiler can't
// fold that computation into this one and reorder the arithmetic: the
// result stays the same to the bit as applying a stored gradient.
static __attribute__((noinline)) void nn_optimizer_step(const nn_t *nn, const nn_optimizer_step_t *st, float *param,
                                                        const float *grad, float *moment1, float *moment2, int total,
                                                        float rate)
{
  switch (nn->optimizer) {
    case NN_OPTIMIZER_MOMENTUM:
      for (int idx = 0; idx < total; idx++) {
        moment1[idx] = nn->optimizer_momentum * moment1[idx] + grad[idx];
        param[idx] += moment1[idx] * rate;
      }
      break;
    case NN_OPTIMIZER_ADAM: {
      const float beta1 = nn->optimizer_momentum;
      const float beta2 = nn->optimizer_beta2;
      const float epsilon = nn->optimizer_epsilon;
      const float bias_correction1 = st->bias_correction1;
      const float bias_correction2 = st->bias_correction2;
      for (int idx = 0; idx < total; idx++) {
        moment1[idx] = beta1 * moment1[idx] + (1.0f - beta1) * grad[idx];
        moment2[idx] = beta2 * moment2[idx] + (1.0f - beta2) * grad[idx] * grad[idx];
        float m_hat = moment1[idx] / bias_correction1;
        float v_hat = moment2[idx] / bias_correction2;
        param[idx] += rate * m_hat / (sqrtf(v_hat) + epsilon);
      }
      break;
    }
    case NN_OPTIMIZER_SGD:
    default:
      for (int idx = 0; idx < total; idx++)
        param[idx] += grad[idx] * rate;
      break;
  }
}

static void nn_optimizer_apply(nn_t *nn, float *param, const float *grad, float *moment1, float *moment2, int total, float rate)
{
  const nn_optimizer_step_t st = nn_optimizer_begin(nn);
  nn_optimizer_step(nn, &st, param, grad, moment1, moment2, total, rate);
}

// Gradients nn_fc_optimizer_apply() computes at a time, on the stack.
#define NN_FC_GRAD_CHUNK 256

// One optimizer step for an FC or output layer's weights, training one
// sample at a time. Each weight's gradient is loss[j] * input[k];
// computing it a chunk at a time, just before it's used, skips writing
// all of them to weight_adj and reading them back: on the desktop, 20% of
// an FC network's SGD training step, 6% of its Adam step, and 1-3% of a
// CNN's.
static void nn_fc_optimizer_apply(nn_t *nn, int layer, float rate)
{
  const nn_optimizer_step_t st = nn_optimizer_begin(nn);
  const int row_len = (int)nn->width[layer - 1];
  const size_t total = (size_t)nn->width[layer] * row_len;
  const float *in = nn->neuron[layer - 1], *loss = nn->loss[layer];
  float grad[NN_FC_GRAD_CHUNK];
  // A chunk runs on across rows, so a layer of short rows still takes few
  // calls: each costs a few dozen instructions, a lot next to a 32-weight
  // row on a microcontroller.
  int j = 0, k = 0;
  for (size_t at = 0; at < total; at += NN_FC_GRAD_CHUNK) {
    const int n = total - at < NN_FC_GRAD_CHUNK ? (int)(total - at) : NN_FC_GRAD_CHUNK;
    for (int c = 0; c < n;) {
      const int m = row_len - k < n - c ? row_len - k : n - c;
      const float l = loss[j];
      for (int t = 0; t < m; t++)
        grad[c + t] = l * in[k + t];
      c += m;
      k += m;
      if (k == row_len) {
        k = 0;
        j++;
      }
    }
    nn_optimizer_step(nn, &st, nn->weight[layer] + at, grad,
                      nn->weight_moment1[layer] ? nn->weight_moment1[layer] + at : NULL,
                      nn->weight_moment2[layer] ? nn->weight_moment2[layer] + at : NULL, n, rate);
  }
}

// True for the layer types whose weight gradients nn_train() stores in
// weight_adj: CNN and recurrent layers. FC and OUTPUT layers' gradients go
// straight to the optimizer (nn_fc_optimizer_apply()) or the batch's sum
// (nn_fc_grad_add()), so their weight_adj stays NULL, saving a buffer the
// size of their weights.
static bool nn_layer_uses_weight_adj(uint8_t layer_type)
{
  return layer_type == LAYER_TYPE_CNN || layer_type == LAYER_TYPE_RNN || layer_type == LAYER_TYPE_LSTM ||
         layer_type == LAYER_TYPE_GRU;
}

// True for a layer type with weights and biases of its own.
static bool nn_layer_has_params(const nn_t *nn, int layer)
{
  return layer > 0 && nn->layer_type[layer] != LAYER_TYPE_POOL && nn->layer_type[layer] != LAYER_TYPE_DROPOUT;
}

// Frees the mini-batch gradient sums (see batch_size's comment in nn.h),
// discarding any partial batch. Safe to call when none are allocated.
static void nn_batch_free(nn_t *nn)
{
  if (nn->weight_grad_sum) {
    for (int layer = 0; layer < (int)nn->depth; layer++)
      free(nn->weight_grad_sum[layer]);
    free(nn->weight_grad_sum);
  }
  if (nn->bias_grad_sum) {
    for (int layer = 0; layer < (int)nn->depth; layer++)
      free(nn->bias_grad_sum[layer]);
    free(nn->bias_grad_sum);
  }
  nn->weight_grad_sum = NULL;
  nn->bias_grad_sum = NULL;
  nn->batch_count = 0;
}

// Allocates zeroed mini-batch gradient sums for every layer with weights,
// shaped like weight[layer]/bias[layer]. Returns false (with nothing left
// allocated) on an allocation failure.
static bool nn_batch_alloc(nn_t *nn)
{
  nn->weight_grad_sum = (float **)calloc(nn->depth, sizeof(float *));
  nn->bias_grad_sum = (float **)calloc(nn->depth, sizeof(float *));
  if (!nn->weight_grad_sum || !nn->bias_grad_sum) {
    nn_batch_free(nn);
    return false;
  }
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (!nn_layer_has_params(nn, layer))
      continue;
    int rows, row_len, bias_count;
    quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
    nn->weight_grad_sum[layer] = (float *)calloc((size_t)rows * row_len, sizeof(float));
    nn->bias_grad_sum[layer] = (float *)calloc((size_t)bias_count, sizeof(float));
    if (!nn->weight_grad_sum[layer] || !nn->bias_grad_sum[layer]) {
      nn_batch_free(nn);
      return false;
    }
  }
  nn->batch_count = 0;
  return true;
}

// nn_train()'s one way to use a computed gradient for layer `layer`'s
// weights (is_bias false) or biases (true): apply it right away through the
// optimizer when batch_size is 1, or add it to the batch's running sum.
static void nn_param_update(nn_t *nn, int layer, bool is_bias, const float *grad, int total, float rate)
{
  if (nn->batch_size > 1) {
    float *sum = is_bias ? nn->bias_grad_sum[layer] : nn->weight_grad_sum[layer];
    for (int idx = 0; idx < total; idx++)
      sum[idx] += grad[idx];
  } else if (is_bias) {
    nn_optimizer_apply(nn, nn->bias[layer], grad, nn->bias_moment1[layer], nn->bias_moment2[layer], total, rate);
  } else {
    nn_optimizer_apply(nn, nn->weight[layer], grad, nn->weight_moment1[layer], nn->weight_moment2[layer], total, rate);
  }
}

// When mini-batching, an FC or output layer's weight gradients go
// straight into the batch's sum, skipping weight_adj: the weights don't
// change until the batch is applied, so there's nothing to wait for, and
// writing each gradient out only to read it back and add it in took 8
// cycles a weight on a Cortex-M33 (a fifth of a fine-tuning step). Kept
// out of line: inlined into nn_train_checked(), it changed how the
// compiler laid out that whole function, and unbatched training of a
// small RNN ran 3.5% slower on the desktop.
static __attribute__((noinline)) void nn_fc_grad_add(nn_t *nn, int layer)
{
  const int rows = (int)nn->width[layer], row_len = (int)nn->width[layer - 1];
  const float *in = nn->neuron[layer - 1];
  for (int j = 0; j < rows; j++) {
    float *sum = nn->weight_grad_sum[layer] + (size_t)j * row_len;
    const float l = nn->loss[layer][j];
    for (int k = 0; k < row_len; k++)
      sum[k] += l * in[k];
  }
}

// Backpropagates a loss through a weight matrix: out[j], for j < n, =
// the sum over k < rows of g[k] * w[k * row_len + j] -- the first n
// columns of each row. Row by row, four rows at a time, instead of one
// column at a time: a column is row_len floats apart in memory, so its
// dot product couldn't be vectorized, and backpropagating through a
// CNN's 784-to-120 FC layer took four times as long as its forward pass
// (13% of a training step on the desktop). Four rows a pass also keeps
// the M33 to five loads and a store per four multiply-adds, instead of
// eight loads.
static void nn_loss_back(float *restrict out, const float *restrict g, const float *restrict w, int rows,
                         int row_len, int n)
{
  memset(out, 0, (size_t)n * sizeof(float));
  int k = 0;
  for (; k + 4 <= rows; k += 4) {
    const float g0 = g[k], g1 = g[k + 1], g2 = g[k + 2], g3 = g[k + 3];
    const float *w0 = w + (size_t)k * row_len, *w1 = w0 + row_len, *w2 = w1 + row_len, *w3 = w2 + row_len;
    for (int j = 0; j < n; j++)
      out[j] += g0 * w0[j] + g1 * w1[j] + g2 * w2[j] + g3 * w3[j];
  }
  for (; k < rows; k++) {
    const float g0 = g[k];
    const float *w0 = w + (size_t)k * row_len;
    for (int j = 0; j < n; j++)
      out[j] += g0 * w0[j];
  }
}

// The factor that scales a gradient of squared length norm2 down to
// grad_clip (see nn_set_gradient_clip()), or 1 if it's no longer than that.
// A gradient that isn't finite is left alone: scaling can't repair it.
static float nn_clip_scale(const nn_t *nn, double norm2)
{
  const double limit = (double)nn->grad_clip;
  return nn_isfinite_checked_double(norm2) && norm2 > limit * limit ? (float)(limit / sqrt(norm2)) : 1.0f;
}

static double nn_sum_squares(const float *v, size_t n)
{
  double sum = 0.0;
  for (size_t idx = 0; idx < n; idx++)
    sum += (double)v[idx] * v[idx];
  return sum;
}

static void nn_scale(float *v, size_t n, float factor)
{
  for (size_t idx = 0; idx < n; idx++)
    v[idx] *= factor;
}

// Applies the mean of the batch_count gradients summed so far as one
// optimizer step, then zeroes the sums for the next batch.
static void nn_batch_apply(nn_t *nn, float rate)
{
  if (nn->batch_count == 0 || !nn->weight_grad_sum)
    return;
  nn->adam_step++;
  float scale = 1.0f / (float)nn->batch_count;
  // Gradient clipping (nn_set_gradient_clip()), of the batch's mean.
  if (nn->grad_clip > 0.0f) {
    double norm2 = 0.0;
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      if (!nn_layer_has_params(nn, layer))
        continue;
      int rows, row_len, bias_count;
      quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
      norm2 += nn_sum_squares(nn->weight_grad_sum[layer], (size_t)rows * row_len) +
               nn_sum_squares(nn->bias_grad_sum[layer], (size_t)bias_count);
    }
    scale *= nn_clip_scale(nn, norm2 * scale * scale);
  }
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (!nn_layer_has_params(nn, layer))
      continue;
    int rows, row_len, bias_count;
    quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
    const int total = rows * row_len;
    float *wsum = nn->weight_grad_sum[layer], *bsum = nn->bias_grad_sum[layer];
    for (int idx = 0; idx < total; idx++)
      wsum[idx] *= scale;
    for (int idx = 0; idx < bias_count; idx++)
      bsum[idx] *= scale;
    nn_optimizer_apply(nn, nn->weight[layer], wsum, nn->weight_moment1[layer], nn->weight_moment2[layer], total, rate);
    nn_optimizer_apply(nn, nn->bias[layer], bsum, nn->bias_moment1[layer], nn->bias_moment2[layer], bias_count, rate);
    memset(wsum, 0, (size_t)total * sizeof(float));
    memset(bsum, 0, (size_t)bias_count * sizeof(float));
  }
  nn->batch_count = 0;
}

// 2D pooling layer forward pass over the previous layer's (float) feature
// maps. Supports MIN/MAX ("winner take all", cached for backprop routing)
// and AVG (uniform reduction) pooling. Pooling has no weights/bias and no
// activation function of its own -- preact[layer] simply mirrors neuron[layer]
// so the generic activation-derivative machinery in nn_train() (with
// nn->activation[layer] set to ACTIVATION_FUNCTION_TYPE_LINEAR) is a no-op.
// One pooling layer's forward pass, with its pooling type and window
// height and width (ph by pw) as constants where nn_pool_forward() can
// make them so: a 2x2 max pool took 107 cycles an output on a Cortex-M33
// with all three read from the layer and a switch on the type per output.
// The windows are read in the same order as ever, so the outputs and
// winners are the same.
static NN_ALWAYS_INLINE void nn_pool_forward_k(nn_t *nn, int layer, const pooling_type_t type, const int ph,
                                               const int pw)
{
  const pool_t *pool = nn->config[layer];
  const int channels = pool->channels, stride_h = pool->stride_h, stride_w = pool->stride_w, in_w = pool->in_w;
  const int x_out = pool->out_w, y_out = pool->out_h;
  const int plane_in = in_w * pool->in_h;
  const float *in = nn->neuron[layer - 1];
  float *out = nn->neuron[layer];
  float *pre = nn->preact[layer];
  int *argmax = nn->pool_argmax[layer]; // NULL unless MIN/MAX pooling
  int oidx = 0;
  for (int c = 0; c < channels; ++c) {
    for (int oy = 0; oy < y_out; ++oy) {
      for (int ox = 0; ox < x_out; ++ox, ++oidx) {
        // The window's first input, and its index in the previous layer.
        const int first = c * plane_in + oy * stride_h * in_w + ox * stride_w;
        const float *win = in + first;
        float result = 0.0f;
        int winner = -1;
        if (type == POOLING_TYPE_MAX || type == POOLING_TYPE_MIN) {
          float best = type == POOLING_TYPE_MAX ? -FLT_MAX : FLT_MAX;
          for (int ky = 0; ky < ph; ++ky) {
            for (int kx = 0; kx < pw; ++kx) {
              const float v = win[ky * in_w + kx];
              if (type == POOLING_TYPE_MAX ? v > best : v < best) {
                best = v;
                winner = first + ky * in_w + kx;
              }
            }
          }
          result = best;
        } else if (type == POOLING_TYPE_AVG) {
          float sum = 0.0f;
          for (int ky = 0; ky < ph; ++ky)
            for (int kx = 0; kx < pw; ++kx)
              sum += win[ky * in_w + kx];
          result = sum / (float)(ph * pw);
        }
        out[oidx] = result;
        pre[oidx] = result;
        // A MIN/MAX window whose every input fails the comparison above (all
        // NaN, or all -inf/-FLT_MAX for MAX, +inf/FLT_MAX for MIN) has no
        // winner. Credit its first input then, so nn_pool_backward() routes
        // the gradient into the window instead of to index -1, before the
        // start of the previous layer's buffer.
        if (winner < 0)
          winner = first;
        if (argmax)
          argmax[oidx] = winner;
      }
    }
  }
}

// One row of a MIN/MAX pool's 2-wide, stride-2 windows, 2 high or 1:
// r0 and r1 are the window rows' inputs (r1 unused for 1 high), first the
// index of r0[0] in the previous layer. The same comparisons as
// nn_pool_forward_k()'s, in the same order -- the top row's pair, then the
// bottom's, each needing to beat the best so far -- but with each
// choosing by a select instead of a branch, and a row of windows at a
// time, so they vectorize. On a desktop, the examples' 2x2 max pools took
// 2.0x to 2.5x less time; on a Cortex-M33, a 1x2 one takes 2.9x less. The
// same results, but for the sign of a zero under -ffast-math.
// out and pre may be the same buffer: a model loaded in place shares its
// activation buffers (see nn_load_model_inplace_impl()).
static NN_ALWAYS_INLINE void nn_pool_row2(const float *restrict r0, const float *restrict r1, float *out, float *pre,
                                          int *restrict argmax, int first, int in_w, int x_out,
                                          const pooling_type_t type, const int ph, const bool winners)
{
  for (int ox = 0; ox < x_out; ++ox) {
    const int i = 2 * ox;
    const float a = r0[i], b = r0[i + 1];
    float best = type == POOLING_TYPE_MAX ? -FLT_MAX : FLT_MAX;
    int w = 0; // the winner's offset from the window's first input
    bool t = type == POOLING_TYPE_MAX ? a > best : a < best;
    best = t ? a : best;
    t = type == POOLING_TYPE_MAX ? b > best : b < best;
    best = t ? b : best;
    w = t ? 1 : w;
    if (ph == 2) {
      const float c = r1[i], d = r1[i + 1];
      t = type == POOLING_TYPE_MAX ? c > best : c < best;
      best = t ? c : best;
      w = t ? in_w : w;
      t = type == POOLING_TYPE_MAX ? d > best : d < best;
      best = t ? d : best;
      w = t ? in_w + 1 : w;
    }
    out[ox] = best;
    pre[ox] = best;
    // With no input passing (all NaN, or none beyond -FLT_MAX/FLT_MAX), w
    // stays 0: the window's first input, as nn_pool_forward_k() credits.
    if (winners)
      argmax[ox] = first + i + w;
  }
}

// nn_pool_forward_k() for a MIN/MAX pool of 2-wide, stride-2 windows, ph
// (1 or 2) high, at any vertical stride.
static NN_ALWAYS_INLINE void nn_pool_forward_x2(nn_t *nn, int layer, const pooling_type_t type, const int ph)
{
  const pool_t *pool = nn->config[layer];
  const int in_w = pool->in_w, x_out = pool->out_w, plane_in = in_w * pool->in_h;
  const int row_step = pool->stride_h * in_w;
  const float *in = nn->neuron[layer - 1];
  float *out = nn->neuron[layer], *pre = nn->preact[layer];
  int *argmax = nn->pool_argmax[layer];
  int oidx = 0;
  for (int c = 0; c < pool->channels; ++c)
    for (int oy = 0; oy < pool->out_h; ++oy, oidx += x_out) {
      const int first = c * plane_in + oy * row_step;
      const float *r0 = in + first, *r1 = ph == 2 ? r0 + in_w : r0;
      if (argmax)
        nn_pool_row2(r0, r1, out + oidx, pre + oidx, argmax + oidx, first, in_w, x_out, type, ph, true);
      else
        nn_pool_row2(r0, r1, out + oidx, pre + oidx, NULL, first, in_w, x_out, type, ph, false);
    }
}

void nn_pool_forward(nn_t *nn, int layer)
{
  const pool_t *pool = nn->config[layer];
  const int channels = pool->channels;
  const int plane_out = pool->out_w * pool->out_h;
  // Sanity-check shapes
  if ((channels <= 0) || ((uint32_t)channels * plane_out != nn->width[layer])) {
    fprintf(stderr, "pool2d: inconsistent shape (channels=%d, plane_out=%d, width[%d]=%" PRIu32 ")\n", channels, plane_out, layer, nn->width[layer]);
    return;
  }
  const int ph = pool->pool_h, pw = pool->pool_w;
  const bool square2 = ph == 2 && pw == 2, stride2 = pool->stride_h == 2 && pool->stride_w == 2;
  const bool row2 = ph == 1 && pw == 2 && pool->stride_w == 2;
  switch (pool->pooling_type) {
    case POOLING_TYPE_MAX:
      if (square2 && stride2)
        nn_pool_forward_x2(nn, layer, POOLING_TYPE_MAX, 2);
      else if (row2)
        nn_pool_forward_x2(nn, layer, POOLING_TYPE_MAX, 1);
      else if (square2)
        nn_pool_forward_k(nn, layer, POOLING_TYPE_MAX, 2, 2);
      else
        nn_pool_forward_k(nn, layer, POOLING_TYPE_MAX, ph, pw);
      break;
    case POOLING_TYPE_MIN:
      if (square2 && stride2)
        nn_pool_forward_x2(nn, layer, POOLING_TYPE_MIN, 2);
      else if (row2)
        nn_pool_forward_x2(nn, layer, POOLING_TYPE_MIN, 1);
      else if (square2)
        nn_pool_forward_k(nn, layer, POOLING_TYPE_MIN, 2, 2);
      else
        nn_pool_forward_k(nn, layer, POOLING_TYPE_MIN, ph, pw);
      break;
    case POOLING_TYPE_AVG:
      // Not with a constant 2: gcc's -Ofast then adds the four in another
      // order, which rounds differently.
      nn_pool_forward_k(nn, layer, POOLING_TYPE_AVG, ph, pw);
      break;
    case POOLING_TYPE_NONE:
    default:
      nn_pool_forward_k(nn, layer, POOLING_TYPE_NONE, ph, pw);
      break;
  }
}

// Routes/distributes a pooling layer's loss (dE/d(pool output), already
// computed in nn->loss[layer]) back into grad_in, which must be zeroed by the
// caller and sized to the pooling layer's input width (i.e. the previous
// layer's width). MIN/MAX pooling route the full gradient to the single
// cached winning input position; AVG pooling distributes it evenly across
// every input position in the window.
static void nn_pool_backward(nn_t *nn, int layer, float *grad_in)
{
  pool_t *pool = nn->config[layer];
  const int channels = pool->channels;
  const int ph = pool->pool_h, pw = pool->pool_w;
  const int stride_h = pool->stride_h, stride_w = pool->stride_w;
  const int x_out = pool->out_w;
  const int y_out = pool->out_h;
  const int plane_out = x_out * y_out;
  const int plane_in = pool->in_w * pool->in_h;
  const float *loss = nn->loss[layer];
  const int *argmax = nn->pool_argmax[layer];

  for (int c = 0; c < channels; ++c) {
    for (int oy = 0; oy < y_out; ++oy) {
      const int in_y = oy * stride_h;
      for (int ox = 0; ox < x_out; ++ox) {
        const int in_x = ox * stride_w;
        const int oidx = c * plane_out + oy * x_out + ox;
        const float g = loss[oidx];
        switch (pool->pooling_type) {
          case POOLING_TYPE_MAX:
          case POOLING_TYPE_MIN:
            grad_in[argmax[oidx]] += g;
            break;
          case POOLING_TYPE_AVG: {
            const float share = g / (float)(ph * pw);
            for (int ky = 0; ky < ph; ++ky)
              for (int kx = 0; kx < pw; ++kx)
                grad_in[c * plane_in + (in_y + ky) * pool->in_w + (in_x + kx)] += share;
            break;
          }
          case POOLING_TYPE_NONE:
          default:
            break;
        }
      }
    }
  }
}

// How the float convolution loops (forward, and both gradients) run.
// With NN_CONV_ROWS 1, each kernel tap runs over a row of outputs, which
// a CPU with float vector instructions does several at a time: about
// twice as fast on an x86 desktop. Without them -- a Cortex-M, say -- that
// only adds a load and store per multiply-add, so NN_CONV_ROWS 0 keeps
// each sum (an output's, an input's gradient or a weight's) in a
// register, 4 channels by 4 positions at a time (see nn_conv_block()):
// on a Cortex-M33, whose multiply-add takes 3 cycles, 1.6-2.2x faster
// than one at a time, with the same results. Both give the same results
// up to rounding. Define it to choose.
#ifndef NN_CONV_ROWS
#if defined(__SSE2__) || defined(__ARM_NEON)
#define NN_CONV_ROWS 1
#else
#define NN_CONV_ROWS 0
#endif
#endif

// An LSTM unit's four gate sums, before the bias: the dot products of rows
// w, w + stride, w + 2 * stride and w + 3 * stride (row_len floats each:
// input weights, then recurrent) with x (nx floats) then h (nh), each in
// order. Built for size without float vector instructions, out of line,
// so the loops keep their sums and pointers in registers: inside
// forward_propagation(), gcc -Os kept some on the stack, and LSTM and GRU
// steps took 15% longer on a Cortex-M33. Built for speed, out of line
// costs a call per unit, 3-6% there. With vector instructions, inline,
// where gcc vectorizes them as it always has, for the same results.
#if NN_CONV_ROWS || !defined(__OPTIMIZE_SIZE__)
#define NN_GATE_SUMS NN_ALWAYS_INLINE
#else
#define NN_GATE_SUMS __attribute__((noinline))
#endif
static NN_GATE_SUMS void nn_lstm_sums(float s[4], const float *restrict x, int nx,
                                                   const float *restrict h, int nh, const float *restrict w,
                                                   size_t stride)
{
  const float *w0 = w, *w1 = w + stride, *w2 = w1 + stride, *w3 = w2 + stride;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < nx; k++) {
    const float v = x[k];
    s0 += v * w0[k];
    s1 += v * w1[k];
    s2 += v * w2[k];
    s3 += v * w3[k];
  }
  for (int k = 0; k < nh; k++) {
    const float v = h[k];
    s0 += v * w0[nx + k];
    s1 += v * w1[nx + k];
    s2 += v * w2[nx + k];
    s3 += v * w3[nx + k];
  }
  s[0] = s0;
  s[1] = s1;
  s[2] = s2;
  s[3] = s3;
}

// A GRU unit's sums, the same way: s[0] and s[1] the reset and update
// gates' over x then h, s[2] the candidate's over x only, and s[3] its
// over h, which the reset gate scales.
static NN_GATE_SUMS void nn_gru_sums(float s[4], const float *restrict x, int nx,
                                                  const float *restrict h, int nh, const float *restrict w,
                                                  size_t stride)
{
  const float *w0 = w, *w1 = w + stride, *w2 = w1 + stride;
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int k = 0; k < nx; k++) {
    const float v = x[k];
    s0 += v * w0[k];
    s1 += v * w1[k];
    s2 += v * w2[k];
  }
  for (int k = 0; k < nh; k++) {
    const float v = h[k];
    s0 += v * w0[nx + k];
    s1 += v * w1[nx + k];
    s3 += v * w2[nx + k];
  }
  s[0] = s0;
  s[1] = s1;
  s[2] = s2;
  s[3] = s3;
}

// out[j] = bias[j] + the dot product of row j of w (row_len floats a row)
// with x (nx floats) then h (nh floats, the next nh of the row), for j
// below rows: a float FC or RNN layer's preactivations. Each row's sum adds
// its terms in order. On a CPU with float vector instructions
// (NN_CONV_ROWS 1), one row at a time, which the compiler vectorizes.
// Without them, 4 rows at a time, so each x[k] loaded serves four rows and
// the four multiply-adds don't wait on each other: a Cortex-M33's
// multiply-add takes 4 cycles when it needs the last one's result. gcc
// does this itself at -O3 and -Ofast, but not at -Os, where the
// benchmark's FC model took twice as long.
static void nn_rows_dot(float *restrict out, const float *restrict x, int nx, const float *restrict h, int nh,
                        const float *restrict w, int row_len, int rows, const float *restrict bias)
{
  int j = 0;
#if !NN_CONV_ROWS
  for (; j + 4 <= rows; j += 4) {
    const float *w0 = w + (size_t)j * row_len, *w1 = w0 + row_len, *w2 = w1 + row_len, *w3 = w2 + row_len;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < nx; k++) {
      const float v = x[k];
      s0 += v * w0[k];
      s1 += v * w1[k];
      s2 += v * w2[k];
      s3 += v * w3[k];
    }
    for (int k = 0; k < nh; k++) {
      const float v = h[k];
      s0 += v * w0[nx + k];
      s1 += v * w1[nx + k];
      s2 += v * w2[nx + k];
      s3 += v * w3[nx + k];
    }
    out[j] = s0 + bias[j];
    out[j + 1] = s1 + bias[j + 1];
    out[j + 2] = s2 + bias[j + 2];
    out[j + 3] = s3 + bias[j + 3];
  }
#endif
  for (; j < rows; j++) {
    const float *wrow = w + (size_t)j * row_len;
    float sum = 0.0f;
    for (int k = 0; k < nx; k++)
      sum += x[k] * wrow[k];
    for (int k = 0; k < nh; k++)
      sum += h[k] * wrow[nx + k];
    out[j] = sum + bias[j];
  }
}

#if NN_CONV_ROWS
// For kernel tap `k` along one axis: the outputs o, from *lo up to but not
// including *hi, whose input o * stride - padding + k lands inside
// [0, in_len) rather than on padding. The float convolution loops below
// run each tap over a row of outputs, so its padding is clipped once per
// tap instead of once per output, and the innermost loop is long and
// contiguous (with stride 1) for the compiler to vectorize.
static void nn_conv_tap_range(int k, int stride, int padding, int in_len, int out_len, int *lo, int *hi)
{
  const int first = padding - k; // o * stride must be at least this
  const int last = in_len - 1 + padding - k; // and at most this
  *lo = first <= 0 ? 0 : (first + stride - 1) / stride;
  *hi = last < 0 ? 0 : last / stride + 1;
  if (*hi > out_len)
    *hi = out_len;
  if (*lo > *hi)
    *lo = *hi;
}

// The row loops' inner steps (see NN_CONV_ROWS), for 4 output channels at
// once or 1, over n outputs of a row: each input read, and each output or
// input gradient loaded and stored, serves 4 multiply-adds instead of 1.
// Output column o reads input column o * stride.

// Forward: out_b[o] += w_b * src[o].
static NN_ALWAYS_INLINE void nn_conv_fwd4(float *restrict o0, float *restrict o1, float *restrict o2,
                                          float *restrict o3, const float *restrict src, const float *w, int n,
                                          int stride)
{
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  if (stride == 1) {
    for (int o = 0; o < n; ++o) {
      const float x = src[o];
      o0[o] += w0 * x;
      o1[o] += w1 * x;
      o2[o] += w2 * x;
      o3[o] += w3 * x;
    }
  } else {
    for (int o = 0; o < n; ++o) {
      const float x = src[o * stride];
      o0[o] += w0 * x;
      o1[o] += w1 * x;
      o2[o] += w2 * x;
      o3[o] += w3 * x;
    }
  }
}

static NN_ALWAYS_INLINE void nn_conv_fwd1(float *restrict out, const float *restrict src, float w, int n, int stride)
{
  if (stride == 1) {
    for (int o = 0; o < n; ++o)
      out[o] += w * src[o];
  } else {
    for (int o = 0; o < n; ++o)
      out[o] += w * src[o * stride];
  }
}

// Input gradient: drow[o] += the sum over b of w_b * l_b[o].
static NN_ALWAYS_INLINE void nn_conv_back4(float *restrict drow, const float *restrict l0, const float *restrict l1,
                                           const float *restrict l2, const float *restrict l3, const float *w, int n,
                                           int stride)
{
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  if (stride == 1) {
    for (int o = 0; o < n; ++o)
      drow[o] += w0 * l0[o] + w1 * l1[o] + w2 * l2[o] + w3 * l3[o];
  } else {
    for (int o = 0; o < n; ++o)
      drow[o * stride] += w0 * l0[o] + w1 * l1[o] + w2 * l2[o] + w3 * l3[o];
  }
}

static NN_ALWAYS_INLINE void nn_conv_back1(float *restrict drow, const float *restrict l, float w, int n, int stride)
{
  if (stride == 1) {
    for (int o = 0; o < n; ++o)
      drow[o] += w * l[o];
  } else {
    for (int o = 0; o < n; ++o)
      drow[o * stride] += w * l[o];
  }
}

// Weight gradient: sum[b] += the sum over o of l_b[o] * src[o].
static NN_ALWAYS_INLINE void nn_conv_wgrad4(float *sum, const float *restrict l0, const float *restrict l1,
                                            const float *restrict l2, const float *restrict l3,
                                            const float *restrict src, int n, int stride)
{
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  if (stride == 1) {
    for (int o = 0; o < n; ++o) {
      const float x = src[o];
      s0 += l0[o] * x;
      s1 += l1[o] * x;
      s2 += l2[o] * x;
      s3 += l3[o] * x;
    }
  } else {
    for (int o = 0; o < n; ++o) {
      const float x = src[o * stride];
      s0 += l0[o] * x;
      s1 += l1[o] * x;
      s2 += l2[o] * x;
      s3 += l3[o] * x;
    }
  }
  sum[0] += s0;
  sum[1] += s1;
  sum[2] += s2;
  sum[3] += s3;
}

static NN_ALWAYS_INLINE float nn_conv_wgrad1(const float *restrict l, const float *restrict src, int n, int stride)
{
  float s = 0.0f;
  if (stride == 1) {
    for (int o = 0; o < n; ++o)
      s += l[o] * src[o];
  } else {
    for (int o = 0; o < n; ++o)
      s += l[o] * src[o * stride];
  }
  return s;
}

// nn->conv_scratch, at least len floats long, or NULL if it can't be
// made that long.
static float *nn_conv_scratch(nn_t *nn, size_t len)
{
  if (len > nn->conv_scratch_len) {
    float *p = (float *)realloc(nn->conv_scratch, len * sizeof(float));
    if (!p)
      return NULL;
    nn->conv_scratch = p;
    nn->conv_scratch_len = len;
  }
  return nn->conv_scratch;
}

// A stride-1 float CNN layer's sizes on a padded grid. The input, copied
// with its zero padding in place, is pw wide and ph high. Outputs go on a
// grid pw wide too, output (oy, ox) at oy * pw + ox, so for kernel tap
// (ky, kx) it reads padded input ky * pw + kx further on, whatever the
// output: each tap is one loop over the whole grid, long enough for
// vector instructions however narrow the layer, where the row loops
// above run one output row at a time (6 wide, say, under one 8-float
// vector). The grid's last kernel_w - 1 columns aren't outputs; n is
// the grid up to and including the last output.
typedef struct {
  int pw, pplane, grid, n;
} nn_conv_grid_t;

static nn_conv_grid_t nn_conv_grid(const cnn_t *cnn)
{
  nn_conv_grid_t g;
  g.pw = cnn->in_w + 2 * cnn->padding_w;
  g.pplane = g.pw * (cnn->in_h + 2 * cnn->padding_h);
  g.grid = cnn->out_h * g.pw;
  g.n = (cnn->out_h - 1) * g.pw + cnn->out_w;
  return g;
}

// Forward: g_b[o] += w_b * src[o], over the grid.
static NN_ALWAYS_INLINE void nn_conv_grid_fwd4(float *restrict g0, float *restrict g1, float *restrict g2,
                                               float *restrict g3, const float *restrict src, const float *w, int n)
{
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  for (int o = 0; o < n; ++o) {
    const float x = src[o];
    g0[o] += w0 * x;
    g1[o] += w1 * x;
    g2[o] += w2 * x;
    g3[o] += w3 * x;
  }
}

// Whether the forward pass's fused kernel rows (nn_conv_grid_row4()) can
// add exactly as one pass per tap does: with an FMA instruction, which
// one pass per tap compiles each w * x + sum to, and which a compiler
// won't reorder when it's written as one. Without, the fused rows'
// additions could be reordered (as -Ofast allows), so one pass per tap
// stays.
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
#define NN_CONV_FMA 1
#else
#define NN_CONV_FMA 0
#endif

#if NN_CONV_FMA
// Forward, a kernel row of K taps (a constant) at once: g_b[o] += the
// sum over kx of w[b * K + kx] * src[o + kx], tap by tap, in fused
// multiply-adds. Each sum stays in a register over the row, where one
// pass per tap loads and stores it once a tap: 1.9-2.9x faster on an
// x86 desktop, with the same results.
static NN_ALWAYS_INLINE void nn_conv_grid_row4(float *restrict g0, float *restrict g1, float *restrict g2,
                                               float *restrict g3, const float *restrict src, const float *w, int n,
                                               const int K)
{
  for (int o = 0; o < n; ++o) {
    float a0 = g0[o], a1 = g1[o], a2 = g2[o], a3 = g3[o];
    for (int kx = 0; kx < K; ++kx) {
      const float x = src[o + kx];
      a0 = __builtin_fmaf(w[kx], x, a0);
      a1 = __builtin_fmaf(w[K + kx], x, a1);
      a2 = __builtin_fmaf(w[2 * K + kx], x, a2);
      a3 = __builtin_fmaf(w[3 * K + kx], x, a3);
    }
    g0[o] = a0;
    g1[o] = a1;
    g2[o] = a2;
    g3[o] = a3;
  }
}

static NN_ALWAYS_INLINE void nn_conv_grid_row1(float *restrict g, const float *restrict src, const float *w, int n,
                                               const int K)
{
  for (int o = 0; o < n; ++o) {
    float a = g[o];
    for (int kx = 0; kx < K; ++kx)
      a = __builtin_fmaf(w[kx], src[o + kx], a);
    g[o] = a;
  }
}

// Kernel row ky of input channel ic, for output channels oc on (nb of
// them, 4 or 1), into their sums on the grid: see nn_conv_grid_row4().
// K is the kernel's width, the layer's kernel_w.
static NN_ALWAYS_INLINE void nn_conv_grid_row(const nn_t *nn, int layer, const nn_conv_grid_t *g, float *sums,
                                              const float *base, int oc, int nb, int ic, int ky, const int K)
{
  const cnn_t *cnn = nn->config[layer];
  const int in_c = cnn->in_channels, row_len = cnn->kernel_h * K;
  float w[4 * 5]; // K is 3 or 5
  for (int b = 0; b < nb; ++b)
    for (int kx = 0; kx < K; ++kx)
      w[b * K + kx] = nn->weight[layer][((oc + b) * in_c + ic) * row_len + ky * K + kx];
  const float *src = base + ky * g->pw;
  if (nb == 4)
    nn_conv_grid_row4(sums, sums + g->grid, sums + 2 * g->grid, sums + 3 * g->grid, src, w, g->n, K);
  else
    nn_conv_grid_row1(sums, src, w, g->n, K);
}
#endif

// nn_conv2d() for a float layer with stride 1, on the padded grid (see
// nn_conv_grid()): each output gets the same terms in the same order as
// from the row loops, and a tap on padding adds w * 0, which leaves a sum
// as it was, so the results are the same (but for the sign of a zero sum,
// or a non-finite weight). About 2-3x faster for a layer under 16 wide on
// an x86 desktop. Returns false, having done nothing, for another stride
// or if it can't get its scratch space.
static bool nn_conv2d_padded(nn_t *nn, int layer)
{
  const cnn_t *cnn = nn->config[layer];
  if (cnn->stride_h != 1 || cnn->stride_w != 1)
    return false;
  const int in_c = cnn->in_channels, out_c = cnn->out_channels, kh = cnn->kernel_h, kw = cnn->kernel_w;
  const int pad_h = cnn->padding_h, pad_w = cnn->padding_w;
  const int x_out = cnn->out_w, y_out = cnn->out_h, plane_out = x_out * y_out, row_len = kh * kw;
  const nn_conv_grid_t g = nn_conv_grid(cnn);
  float *padded = nn_conv_scratch(nn, (size_t)in_c * g.pplane + 4 * (size_t)g.grid);
  if (!padded)
    return false;
  float *sums = padded + (size_t)in_c * g.pplane;
  memset(padded, 0, (size_t)in_c * g.pplane * sizeof(float));
  for (int ic = 0; ic < in_c; ++ic)
    for (int y = 0; y < cnn->in_h; ++y)
      memcpy(padded + (size_t)ic * g.pplane + (y + pad_h) * g.pw + pad_w,
             nn->neuron[layer - 1] + ((size_t)ic * cnn->in_h + y) * cnn->in_w, cnn->in_w * sizeof(float));
  // Output channels 4 at a time (the last few 1 at a time), as in the row
  // loops: see nn_conv_fwd4().
  for (int oc = 0; oc < out_c;) {
    const int nb = out_c - oc >= 4 ? 4 : 1;
    for (int b = 0; b < nb; ++b) {
      const float bias = nn->bias[layer][oc + b];
      for (int o = 0; o < g.grid; ++o)
        sums[b * g.grid + o] = bias;
    }
    for (int ic = 0; ic < in_c; ++ic) {
      const float *base = padded + (size_t)ic * g.pplane;
      for (int ky = 0; ky < kh; ++ky) {
#if NN_CONV_FMA
        // A kernel 3 or 5 wide has its rows fused (see nn_conv_grid_row4()).
        if (kw == 3) {
          nn_conv_grid_row(nn, layer, &g, sums, base, oc, nb, ic, ky, 3);
          continue;
        }
        if (kw == 5) {
          nn_conv_grid_row(nn, layer, &g, sums, base, oc, nb, ic, ky, 5);
          continue;
        }
#endif
        for (int kx = 0; kx < kw; ++kx) {
          float w[4];
          for (int b = 0; b < nb; ++b)
            w[b] = nn->weight[layer][((oc + b) * in_c + ic) * row_len + ky * kw + kx];
          const float *src = base + ky * g.pw + kx;
          if (nb == 4)
            nn_conv_grid_fwd4(sums, sums + g.grid, sums + 2 * g.grid, sums + 3 * g.grid, src, w, g.n);
          else
            nn_conv_fwd1(sums, src, w[0], g.n, 1);
        }
      }
    }
    float *pre = nn->preact[layer] + oc * plane_out;
    for (int b = 0; b < nb; ++b)
      for (int oy = 0; oy < y_out; ++oy)
        memcpy(pre + b * plane_out + oy * x_out, sums + b * g.grid + oy * g.pw, x_out * sizeof(float));
    nn_activate(nn->activation[layer], pre, nn->neuron[layer] + oc * plane_out, nb * plane_out);
    oc += nb;
  }
  return true;
}

// Input gradient: d[o] += the sum over b of w_b * l_b[o], over the grid.
static NN_ALWAYS_INLINE void nn_conv_grid_back4(float *restrict d, const float *restrict l0, const float *restrict l1,
                                                const float *restrict l2, const float *restrict l3, const float *w,
                                                int n)
{
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  for (int o = 0; o < n; ++o)
    d[o] += w0 * l0[o] + w1 * l1[o] + w2 * l2[o] + w3 * l3[o];
}

// A row of a kernel 3 wide (3x3, or 1x3, say): its three taps of the
// input gradient at once: d[o], for o in [0, n + 2), gets tap 0's sum
// over b of w[b * 3] * l_b[o], then tap 1's of w[b * 3 + 1] *
// l_b[o - 1], then tap 2's -- the same terms in the same order as
// nn_conv_grid_back4() at d, d + 1 and d + 2, but with d[o] kept in a
// register between them instead of stored and loaded again: 1.1x to
// 2.2x faster on the examples' 3x3 layers. (On a 5x5 row, the 20
// weights crowd out the sums, and it was slower than a tap at a time.)
// l_b[-1] and l_b[-2] must be zeros: the previous channel's extra grid
// columns, or for the first, the two kept before it. Not inlined: inside
// nn_conv_backward() its 12 weights and loss pointers didn't fit in the
// registers left, and reloading them made it 1.5x slower than a tap at a
// time.
__attribute__((noinline)) static void nn_conv_grid_back4_row3(float *restrict d, const float *restrict l0,
                                                              const float *restrict l1, const float *restrict l2,
                                                              const float *restrict l3, const float *w, int n)
{
  float w0[3], w1[3], w2[3], w3[3];
  for (int kx = 0; kx < 3; ++kx) {
    w0[kx] = w[kx];
    w1[kx] = w[3 + kx];
    w2[kx] = w[6 + kx];
    w3[kx] = w[9 + kx];
  }
  for (int o = 0; o < n + 2; ++o) {
    float a = d[o];
    for (int kx = 0; kx < 3; ++kx)
      a += w0[kx] * l0[o - kx] + w1[kx] * l1[o - kx] + w2[kx] * l2[o - kx] + w3[kx] * l3[o - kx];
    d[o] = a;
  }
}

// nn_conv_grid_back4_row3() for one output channel.
static NN_ALWAYS_INLINE void nn_conv_grid_back1_row3(float *restrict d, const float *restrict l, const float *w,
                                                     int n)
{
  for (int o = 0; o < n + 2; ++o) {
    float a = d[o];
    for (int kx = 0; kx < 3; ++kx)
      a += w[kx] * l[o - kx];
    d[o] = a;
  }
}

// nn_conv_backward() for a stride-1 layer, on the padded grid (see
// nn_conv_grid()): the loss goes onto the grid with its extra columns
// zero, and each tap adds into a padded copy of the input gradient (a
// kernel 3 wide a row of three taps at a time), whose interior is then
// added into grad_in. Each input's gradient gets the same terms in the
// same order as from the row loops (the zeros add nothing), so the same
// results, but for the sign of a zero. Returns
// false, having done nothing, for another stride or if it can't get its
// scratch space.
static bool nn_conv_backward_padded(nn_t *nn, int layer, float *grad_in)
{
  const cnn_t *cnn = nn->config[layer];
  if (cnn->stride_h != 1 || cnn->stride_w != 1)
    return false;
  const int in_c = cnn->in_channels, out_c = cnn->out_channels, kh = cnn->kernel_h, kw = cnn->kernel_w;
  const int pad_h = cnn->padding_h, pad_w = cnn->padding_w;
  const int x_out = cnn->out_w, y_out = cnn->out_h, plane_out = x_out * y_out, row_len = kh * kw;
  const nn_conv_grid_t g = nn_conv_grid(cnn);
  // The loss's grid follows two zeros, for nn_conv_grid_back4_row3().
  const size_t len = 2 + (size_t)out_c * g.grid + (size_t)in_c * g.pplane;
  float *scratch = nn_conv_scratch(nn, len);
  if (!scratch)
    return false;
  memset(scratch, 0, len * sizeof(float));
  float *lp = scratch + 2, *gp = lp + (size_t)out_c * g.grid;
  for (int oc = 0; oc < out_c; ++oc)
    for (int oy = 0; oy < y_out; ++oy)
      memcpy(lp + (size_t)oc * g.grid + oy * g.pw, nn->loss[layer] + (size_t)oc * plane_out + oy * x_out,
             x_out * sizeof(float));
  // Output channels 4 at a time (the last few 1 at a time), as in the row
  // loops: see nn_conv_back4().
  for (int oc = 0; oc < out_c;) {
    const int nb = out_c - oc >= 4 ? 4 : 1;
    const float *l = lp + (size_t)oc * g.grid;
    for (int ic = 0; ic < in_c; ++ic) {
      float *dst = gp + (size_t)ic * g.pplane;
      if (kw == 3) {
        for (int ky = 0; ky < kh; ++ky) {
          float w[4 * 3];
          for (int b = 0; b < nb; ++b)
            for (int kx = 0; kx < 3; ++kx)
              w[b * 3 + kx] = nn->weight[layer][((oc + b) * in_c + ic) * row_len + ky * 3 + kx];
          float *d = dst + ky * g.pw;
          if (nb == 4)
            nn_conv_grid_back4_row3(d, l, l + g.grid, l + 2 * g.grid, l + 3 * g.grid, w, g.n);
          else
            nn_conv_grid_back1_row3(d, l, w, g.n);
        }
        continue;
      }
      for (int ky = 0; ky < kh; ++ky)
        for (int kx = 0; kx < kw; ++kx) {
          float w[4];
          for (int b = 0; b < nb; ++b)
            w[b] = nn->weight[layer][((oc + b) * in_c + ic) * row_len + ky * kw + kx];
          float *d = dst + ky * g.pw + kx;
          if (nb == 4)
            nn_conv_grid_back4(d, l, l + g.grid, l + 2 * g.grid, l + 3 * g.grid, w, g.n);
          else
            nn_conv_back1(d, l, w[0], g.n, 1);
        }
    }
    oc += nb;
  }
  for (int ic = 0; ic < in_c; ++ic)
    for (int y = 0; y < cnn->in_h; ++y) {
      float *dst = grad_in + ((size_t)ic * cnn->in_h + y) * cnn->in_w;
      const float *src = gp + (size_t)ic * g.pplane + (y + pad_h) * g.pw + pad_w;
      for (int x = 0; x < cnn->in_w; ++x)
        dst[x] += src[x];
    }
  return true;
}

// Weight gradient: sum[b] = the sum over o of l_b[o] * src[o], over the
// grid.
static NN_ALWAYS_INLINE void nn_conv_grid_wgrad4(float *sum, const float *restrict l0, const float *restrict l1,
                                                 const float *restrict l2, const float *restrict l3,
                                                 const float *restrict src, int n)
{
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int o = 0; o < n; ++o) {
    const float x = src[o];
    s0 += l0[o] * x;
    s1 += l1[o] * x;
    s2 += l2[o] * x;
    s3 += l3[o] * x;
  }
  sum[0] = s0;
  sum[1] = s1;
  sum[2] = s2;
  sum[3] = s3;
}

// A stride-1 CNN layer's weight gradients (nn->weight_adj[layer]), on the
// padded grid (see nn_conv_grid()): the input with its padding in place,
// and the loss on the grid with its extra columns zero, so each weight's
// gradient is one sum over the whole grid. That adds the same terms as
// the row loops, but in another order -- over the plane at once, not a
// row at a time -- so the result can differ in its last bits. Returns
// false, having done nothing, for another stride or if it can't get its
// scratch space.
static bool nn_conv_wgrad_padded(nn_t *nn, int layer)
{
  const cnn_t *cnn = nn->config[layer];
  if (cnn->stride_h != 1 || cnn->stride_w != 1)
    return false;
  const int in_c = cnn->in_channels, out_c = cnn->out_channels, kh = cnn->kernel_h, kw = cnn->kernel_w;
  const int pad_h = cnn->padding_h, pad_w = cnn->padding_w;
  const int x_out = cnn->out_w, y_out = cnn->out_h, plane_out = x_out * y_out, row_len = kh * kw;
  const nn_conv_grid_t g = nn_conv_grid(cnn);
  float *padded = nn_conv_scratch(nn, (size_t)in_c * g.pplane + (size_t)out_c * g.grid);
  if (!padded)
    return false;
  float *lp = padded + (size_t)in_c * g.pplane;
  memset(padded, 0, ((size_t)in_c * g.pplane + (size_t)out_c * g.grid) * sizeof(float));
  for (int ic = 0; ic < in_c; ++ic)
    for (int y = 0; y < cnn->in_h; ++y)
      memcpy(padded + (size_t)ic * g.pplane + (y + pad_h) * g.pw + pad_w,
             nn->neuron[layer - 1] + ((size_t)ic * cnn->in_h + y) * cnn->in_w, cnn->in_w * sizeof(float));
  for (int oc = 0; oc < out_c; ++oc)
    for (int oy = 0; oy < y_out; ++oy)
      memcpy(lp + (size_t)oc * g.grid + oy * g.pw, nn->loss[layer] + (size_t)oc * plane_out + oy * x_out,
             x_out * sizeof(float));
  // Output channels 4 at a time (the last few 1 at a time), as in the row
  // loops: see nn_conv_wgrad4().
  for (int oc = 0; oc < out_c;) {
    const int nb = out_c - oc >= 4 ? 4 : 1;
    const float *l = lp + (size_t)oc * g.grid;
    for (int ic = 0; ic < in_c; ++ic) {
      const float *base = padded + (size_t)ic * g.pplane;
      for (int ky = 0; ky < kh; ++ky)
        for (int kx = 0; kx < kw; ++kx) {
          const float *src = base + ky * g.pw + kx;
          float sum[4];
          if (nb == 4)
            nn_conv_grid_wgrad4(sum, l, l + g.grid, l + 2 * g.grid, l + 3 * g.grid, src, g.n);
          else
            sum[0] = nn_conv_wgrad1(l, src, g.n, 1);
          for (int b = 0; b < nb; ++b)
            nn->weight_adj[layer][((oc + b) * in_c + ic) * row_len + ky * kw + kx] = sum[b];
        }
    }
    oc += nb;
  }
  return true;
}
#endif

#if !NN_CONV_ROWS
// A float CNN layer's arrays and sizes, for the convolution loops below,
// which keep each sum in a register (see NN_CONV_ROWS) and work on blocks
// of up to 4 channels by 4 positions along a row.
typedef struct {
  const float *in, *weight, *bias, *loss;
  float *pre;
  int in_c, in_h, in_w, out_c, out_h, x_out, plane_out, kh, kw, stride_h, stride_w, pad_h, pad_w, oc_len;
} nn_conv_block_t;

static nn_conv_block_t nn_conv_block_of(const nn_t *nn, int layer)
{
  const cnn_t *cnn = nn->config[layer];
  const nn_conv_block_t c = {nn->neuron[layer - 1], nn->weight[layer], nn->bias[layer], nn->loss[layer],
                             nn->preact[layer], cnn->in_channels, cnn->in_h, cnn->in_w, cnn->out_channels, cnn->out_h,
                             cnn->out_w, cnn->out_h * cnn->out_w, cnn->kernel_h, cnn->kernel_w, cnn->stride_h,
                             cnn->stride_w, cnn->padding_h, cnn->padding_w,
                             cnn->in_channels * cnn->kernel_h * cnn->kernel_w};
  return c;
}

// a / b rounded down and up, for b > 0 and a of either sign.
static int nn_div_floor(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
static int nn_div_ceil(int a, int b) { return -nn_div_floor(-a, b); }

// nn_conv2d()'s float layer, with each sum in a register (see
// NN_CONV_ROWS): NB output channels from oc by NX outputs of row oy from
// ox (NB and NX constants, 4 or 1). Every output adds its terms in the
// same order whatever NB and NX: each input channel's kernel rows
// ky_start to ky_end - 1 (the rest land on padding), each row's taps in
// turn, then the bias. Each weight loaded serves NX outputs and each
// input NB: with 4 x 4, 8 loads and one pass of the loop for 16
// multiply-adds, where one output at a time takes 2 and one for each.
// With NX 4, every tap of all four outputs must land on the input; with
// NX 1, only the taps that do are added.
static NN_ALWAYS_INLINE void nn_conv_block(const nn_conv_block_t *c, int oc, int oy, int ox, int in_y0, int ky_start,
                                           int ky_end, const int NB, const int NX, const bool STRIDE1)
{
  const int kw = c->kw, stride = STRIDE1 ? 1 : c->stride_w, in_x0 = ox * stride - c->pad_w;
  const int kx_start = NX == 1 && in_x0 < 0 ? -in_x0 : 0;
  const int kx_end = NX == 1 && in_x0 + kw > c->in_w ? c->in_w - in_x0 : kw;
  float s[4][4];
  NN_UNROLL
  for (int b = 0; b < NB; ++b)
    NN_UNROLL
    for (int j = 0; j < NX; ++j)
      s[b][j] = 0.0f;
  for (int ic = 0; ic < c->in_c; ++ic) {
    const float *base = c->in + ic * c->in_h * c->in_w;
    const float *kptr = c->weight + (oc * c->in_c + ic) * c->kh * kw;
    for (int ky = ky_start; ky < ky_end; ++ky) {
      const float *src = base + (in_y0 + ky) * c->in_w + in_x0;
      const float *wrow = kptr + ky * kw;
      // With STRIDE1 (-Os only; see nn_conv_block_main()), each channel's
      // row of weights is set once a kernel row, so the loop just indexes
      // it: gcc -Os recomputed them.
      const float *wr[4];
      NN_UNROLL
      for (int b = 0; b < NB; ++b)
        wr[b] = wrow + b * c->oc_len;
      for (int kx = kx_start; kx < kx_end; ++kx) {
        float x[4], w[4];
        NN_UNROLL
        for (int j = 0; j < NX; ++j)
          x[j] = src[kx + j * stride];
        NN_UNROLL
        for (int b = 0; b < NB; ++b)
          w[b] = STRIDE1 ? wr[b][kx] : wrow[b * c->oc_len + kx];
        NN_UNROLL
        for (int b = 0; b < NB; ++b)
          NN_UNROLL
          for (int j = 0; j < NX; ++j)
            s[b][j] += x[j] * w[b];
      }
    }
  }
  float *pre = c->pre + oc * c->plane_out + oy * c->x_out + ox;
  NN_UNROLL
  for (int b = 0; b < NB; ++b)
    NN_UNROLL
    for (int j = 0; j < NX; ++j)
      pre[b * c->plane_out + j] = s[b][j] + c->bias[oc + b];
}

// nn_conv_block() for 4 output channels by 4 outputs, the most of a
// layer. Built for size, out of line, with a copy for stride 1: inlined
// in nn_conv2d(), gcc -Os kept the loop's pointers on the stack, and the
// heart rhythm model's convolutions took 1.33x as long as at -Ofast, where
// now 1.07x. Built for speed, inline as before, where the registers suffice
// and the stride-1 copy only made it slower.
#if defined(__OPTIMIZE_SIZE__)
__attribute__((noinline))
#else
NN_ALWAYS_INLINE
#endif
static void nn_conv_block_main(const nn_conv_block_t *c, int oc, int oy, int ox, int in_y0, int ky_start, int ky_end)
{
#if defined(__OPTIMIZE_SIZE__)
  if (c->stride_w == 1) {
    nn_conv_block(c, oc, oy, ox, in_y0, ky_start, ky_end, 4, 4, true);
    return;
  }
#endif
  nn_conv_block(c, oc, oy, ox, in_y0, ky_start, ky_end, 4, 4, false);
}

// nn_conv_block() for 4 output channels by 1 output, where its taps land
// on padding: one copy of it.
__attribute__((noinline)) static void nn_conv_block_edge(const nn_conv_block_t *c, int oc, int oy, int ox, int in_y0,
                                                         int ky_start, int ky_end)
{
  nn_conv_block(c, oc, oy, ox, in_y0, ky_start, ky_end, 4, 1, false);
}

// nn_conv_block() for one of the last few output channels, by 4 outputs
// or 1 (nx): one copy of each, since they're a small part of a layer.
__attribute__((noinline)) static void nn_conv_block_one(const nn_conv_block_t *c, int oc, int oy, int ox, int in_y0,
                                                        int ky_start, int ky_end, int nx)
{
  if (nx == 4)
    nn_conv_block(c, oc, oy, ox, in_y0, ky_start, ky_end, 1, 4, false);
  else
    nn_conv_block(c, oc, oy, ox, in_y0, ky_start, ky_end, 1, 1, false);
}

// Weight gradients, nn_train()'s for a float CNN layer: those of NB
// output channels from oc (NB a constant, 4 or 1) for input channel ic,
// kernel row ky and NK taps from kx0 (NK a constant, 4 or 1), each the
// sum over the outputs, row by row, in order, of each one's loss times
// the input its tap read, in a register. Each loss loaded serves NK
// weights and each input NB. Where some of the NK taps land on padding,
// outputs go one at a time, adding only the taps that don't.
static NN_ALWAYS_INLINE void nn_conv_wgrad_block(const nn_conv_block_t *c, float *adj, int oc, int ic, int ky, int kx0,
                                                 const int NB, const int NK)
{
  const int sw = c->stride_w, pw = c->pad_w;
  // Tap k's outputs: [lo[k], hi[k]). All NK taps': [all_lo, all_hi).
  int lo[4], hi[4], any_lo = c->x_out, any_hi = 0, all_lo = 0, all_hi = c->x_out;
  NN_UNROLL
  for (int k = 0; k < NK; ++k) {
    lo[k] = nn_div_ceil(pw - kx0 - k, sw);
    hi[k] = nn_div_floor(c->in_w - 1 + pw - kx0 - k, sw) + 1;
    lo[k] = lo[k] < 0 ? 0 : lo[k];
    hi[k] = hi[k] > c->x_out ? c->x_out : hi[k];
    if (hi[k] < lo[k])
      hi[k] = lo[k];
    any_lo = lo[k] < any_lo ? lo[k] : any_lo;
    any_hi = hi[k] > any_hi ? hi[k] : any_hi;
    all_lo = lo[k] > all_lo ? lo[k] : all_lo;
    all_hi = hi[k] < all_hi ? hi[k] : all_hi;
  }
  if (all_hi < all_lo)
    all_lo = all_hi = any_hi;
  float s[4][4];
  NN_UNROLL
  for (int b = 0; b < NB; ++b)
    NN_UNROLL
    for (int k = 0; k < NK; ++k)
      s[b][k] = 0.0f;
  for (int oy = 0; oy < c->out_h; ++oy) {
    const int iy = oy * c->stride_h - c->pad_h + ky;
    if (iy < 0 || iy >= c->in_h)
      continue;
    // Output ox's tap kx0 + k reads src[ox * sw + k].
    const float *src = c->in + (ic * c->in_h + iy) * c->in_w - pw + kx0;
    const float *l = c->loss + oc * c->plane_out + oy * c->x_out;
    int ox = any_lo;
    for (; ox < all_lo; ++ox)
      NN_UNROLL
      for (int k = 0; k < NK; ++k)
        if (ox >= lo[k] && ox < hi[k])
          NN_UNROLL
          for (int b = 0; b < NB; ++b)
            s[b][k] += l[b * c->plane_out + ox] * src[ox * sw + k];
    for (; ox < all_hi; ++ox) {
      float x[4], d[4];
      NN_UNROLL
      for (int k = 0; k < NK; ++k)
        x[k] = src[ox * sw + k];
      NN_UNROLL
      for (int b = 0; b < NB; ++b)
        d[b] = l[b * c->plane_out + ox];
      NN_UNROLL
      for (int b = 0; b < NB; ++b)
        NN_UNROLL
        for (int k = 0; k < NK; ++k)
          s[b][k] += d[b] * x[k];
    }
    for (; ox < any_hi; ++ox)
      NN_UNROLL
      for (int k = 0; k < NK; ++k)
        if (ox >= lo[k] && ox < hi[k])
          NN_UNROLL
          for (int b = 0; b < NB; ++b)
            s[b][k] += l[b * c->plane_out + ox] * src[ox * sw + k];
  }
  NN_UNROLL
  for (int b = 0; b < NB; ++b)
    NN_UNROLL
    for (int k = 0; k < NK; ++k)
      adj[(oc + b) * c->oc_len + (ic * c->kh + ky) * c->kw + kx0 + k] = s[b][k];
}

// nn_conv_wgrad_block() for one of the last few output channels, by 4
// taps or 1 (nk).
__attribute__((noinline)) static void nn_conv_wgrad_one(const nn_conv_block_t *c, float *adj, int oc, int ic, int ky,
                                                        int kx0, int nk)
{
  if (nk == 4)
    nn_conv_wgrad_block(c, adj, oc, ic, ky, kx0, 1, 4);
  else
    nn_conv_wgrad_block(c, adj, oc, ic, ky, kx0, 1, 1);
}

// All of a float CNN layer's weight gradients, into adj: see
// nn_conv_wgrad_block(). 4 output channels by 4 taps or 1 (a 3-wide
// kernel's), then the last few output channels.
static void nn_conv_wgrad_rows0(const nn_t *nn, int layer, float *adj)
{
  const nn_conv_block_t c = nn_conv_block_of(nn, layer);
  int oc = 0;
  for (; oc + 4 <= c.out_c; oc += 4)
    for (int ic = 0; ic < c.in_c; ++ic)
      for (int ky = 0; ky < c.kh; ++ky) {
        int kx = 0;
        for (; kx + 4 <= c.kw; kx += 4)
          nn_conv_wgrad_block(&c, adj, oc, ic, ky, kx, 4, 4);
        for (; kx < c.kw; ++kx)
          nn_conv_wgrad_block(&c, adj, oc, ic, ky, kx, 4, 1);
      }
  for (; oc < c.out_c; ++oc)
    for (int ic = 0; ic < c.in_c; ++ic)
      for (int ky = 0; ky < c.kh; ++ky) {
        int kx = 0;
        for (; kx + 4 <= c.kw; kx += 4)
          nn_conv_wgrad_one(&c, adj, oc, ic, ky, kx, 4);
        for (; kx < c.kw; ++kx)
          nn_conv_wgrad_one(&c, adj, oc, ic, ky, kx, 1);
      }
}

// Input gradients, nn_conv_backward()'s: those of NB input channels from
// ic (NB a constant, 4 or 1) at NX inputs of row iy (NX a constant, 4 or
// 1), ix, ix + stride_w and so on, each added to grad_in in a register.
// Each one's terms come in the same order as added to it one by one:
// output channel by output channel, output by output along each row,
// row by row. Input ix + j * stride_w gets output t + j's loss times its
// tap ix + pad_w - t * stride_w, the same tap for every j, so each loss
// loaded serves NB inputs and each weight NX. Where some of the NX
// outputs t + j fall outside the row, they go one at a time.
static NN_ALWAYS_INLINE void nn_conv_igrad_block(const nn_conv_block_t *c, float *grad_in, int ic, int iy, int ix,
                                                 const int NB, const int NX)
{
  const int sw = c->stride_w, kw = c->kw, row_len = c->kh * kw;
  float *g = grad_in + (ic * c->in_h + iy) * c->in_w + ix;
  const int in_plane = c->in_h * c->in_w;
  float s[4][4];
  NN_UNROLL
  for (int b = 0; b < NB; ++b)
    NN_UNROLL
    for (int j = 0; j < NX; ++j)
      s[b][j] = g[b * in_plane + j * sw];
  // The outputs whose kernel row reaches row iy, and the t whose tap
  // ix + pad_w - t * stride_w is in the kernel.
  int oy_lo = nn_div_ceil(iy + c->pad_h - c->kh + 1, c->stride_h), oy_hi = nn_div_floor(iy + c->pad_h, c->stride_h);
  oy_lo = oy_lo < 0 ? 0 : oy_lo;
  oy_hi = oy_hi > c->out_h - 1 ? c->out_h - 1 : oy_hi;
  const int t_lo = nn_div_ceil(ix + c->pad_w - kw + 1, sw), t_hi = nn_div_floor(ix + c->pad_w, sw) + 1;
  // Where every t + j is an output.
  int all_lo = t_lo < 0 ? 0 : t_lo, all_hi = t_hi > c->x_out - NX + 1 ? c->x_out - NX + 1 : t_hi;
  if (all_hi < all_lo)
    all_lo = all_hi = t_hi;
  if (NB == 4 && NX == 4 && all_lo == t_lo && all_hi == t_hi) {
    // Every output t + j is in the row: one loop over the taps, without
    // the edges' two, 10% faster on a Cortex-M33. (Only for the 4 by 4
    // blocks that do most of the work: the others are at a row's ends,
    // where outputs fall outside it.)
    const int n = t_hi - t_lo;
    for (int oc = 0; oc < c->out_c; ++oc)
      for (int oy = oy_lo; oy <= oy_hi; ++oy) {
        const int ky = iy + c->pad_h - oy * c->stride_h;
        const float *l = c->loss + oc * c->plane_out + oy * c->x_out + t_lo;
        const float *w = c->weight + (oc * c->in_c + ic) * row_len + ky * kw + ix + c->pad_w - t_lo * sw;
        for (int k = 0; k < n; ++k) {
          float d[4], wb[4];
          NN_UNROLL
          for (int j = 0; j < NX; ++j)
            d[j] = l[k + j];
          NN_UNROLL
          for (int b = 0; b < NB; ++b)
            wb[b] = w[b * row_len - k * sw];
          NN_UNROLL
          for (int b = 0; b < NB; ++b)
            NN_UNROLL
            for (int j = 0; j < NX; ++j)
              s[b][j] += d[j] * wb[b];
        }
      }
  } else
  for (int oc = 0; oc < c->out_c; ++oc)
    for (int oy = oy_lo; oy <= oy_hi; ++oy) {
      const int ky = iy + c->pad_h - oy * c->stride_h;
      const float *l = c->loss + oc * c->plane_out + oy * c->x_out;
      // Tap ix + pad_w - t * stride_w of row ky, for input channel ic + b.
      const float *w = c->weight + (oc * c->in_c + ic) * row_len + ky * kw + ix + c->pad_w;
      int t = t_lo;
      for (; t < all_lo; ++t)
        NN_UNROLL
        for (int j = 0; j < NX; ++j)
          if (t + j >= 0 && t + j < c->x_out)
            NN_UNROLL
            for (int b = 0; b < NB; ++b)
              s[b][j] += l[t + j] * w[b * row_len - t * sw];
      for (; t < all_hi; ++t) {
        float d[4], wb[4];
        NN_UNROLL
        for (int j = 0; j < NX; ++j)
          d[j] = l[t + j];
        NN_UNROLL
        for (int b = 0; b < NB; ++b)
          wb[b] = w[b * row_len - t * sw];
        NN_UNROLL
        for (int b = 0; b < NB; ++b)
          NN_UNROLL
          for (int j = 0; j < NX; ++j)
            s[b][j] += d[j] * wb[b];
      }
      for (; t < t_hi; ++t)
        NN_UNROLL
        for (int j = 0; j < NX; ++j)
          if (t + j >= 0 && t + j < c->x_out)
            NN_UNROLL
            for (int b = 0; b < NB; ++b)
              s[b][j] += l[t + j] * w[b * row_len - t * sw];
    }
  NN_UNROLL
  for (int b = 0; b < NB; ++b)
    NN_UNROLL
    for (int j = 0; j < NX; ++j)
      g[b * in_plane + j * sw] = s[b][j];
}

// nn_conv_igrad_block() for the last few inputs of a row (nx 1), and
// the last few input channels (nb 1): 4 by 1, 1 by 4 or 1 by 1.
__attribute__((noinline)) static void nn_conv_igrad_edge(const nn_conv_block_t *c, float *grad_in, int ic, int iy,
                                                         int ix, int nb, int nx)
{
  if (nb == 4)
    nn_conv_igrad_block(c, grad_in, ic, iy, ix, 4, 1);
  else if (nx == 4)
    nn_conv_igrad_block(c, grad_in, ic, iy, ix, 1, 4);
  else
    nn_conv_igrad_block(c, grad_in, ic, iy, ix, 1, 1);
}

// One input row's gradients, for nb input channels from ic (4 or 1):
// inputs ix, ix + stride_w and so on, 4 at a time (see
// nn_conv_igrad_block()).
static void nn_conv_igrad_row(const nn_conv_block_t *c, float *grad_in, int ic, int iy, int nb)
{
  const int sw = c->stride_w;
  for (int r = 0; r < sw && r < c->in_w; ++r) {
    const int n = (c->in_w - r + sw - 1) / sw;
    int i = 0;
    for (; i + 4 <= n; i += 4)
      if (nb == 4)
        nn_conv_igrad_block(c, grad_in, ic, iy, r + i * sw, 4, 4);
      else
        nn_conv_igrad_edge(c, grad_in, ic, iy, r + i * sw, nb, 4);
    for (; i < n; ++i)
      nn_conv_igrad_edge(c, grad_in, ic, iy, r + i * sw, nb, 1);
  }
}
#endif

// Routes a CNN layer's loss (dE/d(preact), already computed in nn->loss[layer])
// back into grad_in, which must be zeroed by the caller and sized to the CNN
// layer's input width (i.e. the previous layer's width) -- same contract as
// nn_pool_backward() above. This is the transpose of nn_conv2d()'s forward
// pass: each output position's loss is scattered back across the input
// positions its kernel window read from, weighted by that same kernel.
// Padding is handled the same way nn_conv2d() handles it: only taps whose
// input is real, not padding, are summed, so padding positions are simply
// never written to grad_in instead of needing an actual padded buffer.
static void nn_conv_backward(nn_t *nn, int layer, float *grad_in)
{
  cnn_t *cnn = nn->config[layer];
  const int in_c = cnn->in_channels;
  const int out_c = cnn->out_channels;
  const int kh = cnn->kernel_h, kw = cnn->kernel_w;
  const int stride_h = cnn->stride_h, stride_w = cnn->stride_w;
  const int pad_h = cnn->padding_h, pad_w = cnn->padding_w;
  const int x_out = cnn->out_w;
  const int y_out = cnn->out_h;
  const int plane_out = x_out * y_out;
  const int in_plane = cnn->in_w * cnn->in_h;
  const int row_len = kh * kw;

#if NN_CONV_ROWS
  if (nn_conv_backward_padded(nn, layer, grad_in))
    return;
  // Another stride (or no scratch space): output channels 4 at a time
  // (the last few 1 at a time); see nn_conv_back4().
  for (int oc = 0; oc < out_c;) {
    const int nb = out_c - oc >= 4 ? 4 : 1;
    const float *loss = nn->loss[layer] + oc * plane_out;
    for (int ic = 0; ic < in_c; ++ic) {
      float *dst_base = grad_in + ic * in_plane;
      for (int ky = 0; ky < kh; ++ky) {
        int oy_lo, oy_hi;
        nn_conv_tap_range(ky, stride_h, pad_h, cnn->in_h, y_out, &oy_lo, &oy_hi);
        for (int kx = 0; kx < kw; ++kx) {
          int ox_lo, ox_hi;
          nn_conv_tap_range(kx, stride_w, pad_w, cnn->in_w, x_out, &ox_lo, &ox_hi);
          float w[4];
          for (int b = 0; b < nb; ++b)
            w[b] = nn->weight[layer][((oc + b) * in_c + ic) * row_len + ky * kw + kx];
          const int n = ox_hi - ox_lo, in_x = ox_lo * stride_w - pad_w + kx;
          for (int oy = oy_lo; oy < oy_hi; ++oy) {
            // Where this tap's input is for output row oy, from column
            // ox_lo on.
            float *drow = dst_base + (oy * stride_h - pad_h + ky) * cnn->in_w + in_x;
            const float *lrow = loss + oy * x_out + ox_lo;
            if (nb == 4)
              nn_conv_back4(drow, lrow, lrow + plane_out, lrow + 2 * plane_out, lrow + 3 * plane_out, w, n,
                            stride_w);
            else
              nn_conv_back1(drow, lrow, w[0], n, stride_w);
          }
        }
      }
    }
    oc += nb;
  }
#else
  // Each input's gradient in a register, 4 input channels by 4 inputs
  // of a row at a time: see nn_conv_igrad_block().
  (void)out_c, (void)stride_h, (void)stride_w, (void)pad_h, (void)pad_w, (void)x_out, (void)y_out, (void)plane_out,
      (void)in_plane, (void)row_len;
  const nn_conv_block_t c = nn_conv_block_of(nn, layer);
  int ic = 0;
  for (; ic + 4 <= in_c; ic += 4)
    for (int iy = 0; iy < cnn->in_h; ++iy)
      nn_conv_igrad_row(&c, grad_in, ic, iy, 4);
  for (; ic < in_c; ++ic)
    for (int iy = 0; iy < cnn->in_h; ++iy)
      nn_conv_igrad_row(&c, grad_in, ic, iy, 1);
#endif
}

// True if `nn` contains a stateful recurrent layer (RNN/GRU/LSTM) anywhere
// in its stack. Those layer types always process one timestep per
// nn_train()/nn_predict()/nn_error() call (see their comments in nn.h), a
// property of the whole network rather than of any one layer's position --
// nn_dropout_forward() below uses this to decide whether it's regularizing
// an independent sample (ordinary dropout: resample every call) or one
// frame of an ongoing sequence (hold one mask per sequence instead). depth
// is small in practice (a handful of layers), so this cheap O(depth) scan
// on every dropout forward call isn't worth caching.
static bool nn_has_recurrent_layer(const nn_t *nn)
{
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (nn_is_recurrent_layer_type(nn->layer_type[layer]))
      return true;
  }
  return false;
}

// Dropout layer forward pass: a same-width pass-through of the previous
// layer's output. At inference (training == false) every unit simply
// passes through unchanged. During training, each unit is independently
// zeroed with probability `rate` (nn->config[layer]->rate); a surviving
// unit is scaled by 1/(1-rate) ("inverted dropout", the standard
// convention -- it keeps the expected output magnitude the same as at
// inference, so nothing needs adjusting when dropout is later turned off).
// The per-neuron scale actually applied (0 or 1/(1-rate)) is cached in
// nn->dropout_scale[layer] for nn_dropout_backward() to reuse.
// Like nn_pool_forward(), preact[layer] simply mirrors neuron[layer]
// (dropout has no activation function of its own) -- add a DROPOUT layer
// with ACTIVATION_FUNCTION_TYPE_LINEAR so the generic activation-derivative
// machinery in nn_train() is a no-op.
static void nn_dropout_forward(nn_t *nn, int layer, bool training)
{
  const int width = (int)nn->width[layer];
  const float *in = nn->neuron[layer - 1];
  float *out = nn->neuron[layer];
  float *pre = nn->preact[layer];

  if (!training) {
    memcpy(out, in, (size_t)width * sizeof(float));
    memcpy(pre, in, (size_t)width * sizeof(float));
    return;
  }
  // In a network with a recurrent layer, every call is one timestep of an
  // ongoing sequence, not an independent sample -- hold the same mask
  // already cached in dropout_scale[layer] for the whole sequence instead
  // of drawing a fresh one every timestep, which would inject a different
  // random mask into the recurrent layer's hidden state on every single
  // frame rather than cleanly regularizing it. dropout_mask_valid[layer]
  // is invalidated by nn_reset_state(), the same call that already marks a
  // new, independent sequence starting for RNN/GRU/LSTM state -- see its
  // comment in nn.h. A network with no recurrent layer never takes this
  // branch (nn_has_recurrent_layer() is false), so this is a no-op change
  // for a purely feedforward network's dropout, which still resamples
  // every call exactly as before.
  if (nn->dropout_mask_valid[layer] && nn_has_recurrent_layer(nn)) {
    const float *scale = nn->dropout_scale[layer];
    for (int j = 0; j < width; j++) {
      out[j] = in[j] * scale[j];
      pre[j] = out[j];
    }
    return;
  }
  dropout_t *dropout = nn->config[layer];
  const float rate = dropout->rate;
  const float inv_keep = 1.0f / (1.0f - rate); // rate < 1 is enforced by nn_add_layer()
  float *scale = nn->dropout_scale[layer];
  for (int j = 0; j < width; ++j) {
    const bool keep = (rand() / (float)RAND_MAX) >= rate;
    scale[j] = keep ? inv_keep : 0.0f;
    out[j] = in[j] * scale[j];
    pre[j] = out[j];
  }
  nn->dropout_mask_valid[layer] = true;
}

// Routes a dropout layer's loss (dE/d(preact), already computed in
// nn->loss[layer]) back into grad_in, which must be zeroed by the caller and
// sized to the dropout layer's input width (same contract as
// nn_pool_backward()/nn_conv_backward() above). Since dropout is an
// elementwise, same-width pass-through, this simply re-applies the same
// per-neuron scale nn_dropout_forward() cached for this forward pass: a
// dropped unit (scale 0) blocks its gradient entirely, and a surviving unit
// passes its gradient through scaled by 1/(1-rate), consistent with the
// forward multiply.
static void nn_dropout_backward(nn_t *nn, int layer, float *grad_in)
{
  const int width = (int)nn->width[layer];
  const float *loss = nn->loss[layer];
  const float *scale = nn->dropout_scale[layer];
  for (int j = 0; j < width; ++j)
    grad_in[j] += loss[j] * scale[j];
}

// Backward pass for one LSTM layer's own internal gates, given `dh` -- the
// already-gathered incoming gradient dL/dh_t (dh[j] = dE/d(neuron[layer][j]),
// this timestep's hidden-state output), routed here exactly the way the
// generic case in nn_train()'s backprop loop computes `sum` before applying
// its trailing activation-derivative multiply. An LSTM's output is not a
// scalar function of one preact per neuron the way every other layer
// type's is (h_t = o_t * tanh(c_t), itself built from four gates), so
// there's no single "own activation derivative" to multiply by -- this
// function IS that missing piece, computing all four gates' preact-space
// gradients (written into nn->lstm_gate_grad[layer], one width[layer]-wide
// segment per gate in input/forget/cell-candidate/output order) from dh,
// this timestep's cached gate values (nn->lstm_cache[layer]), and its
// just-committed cell state.
//
// Truncated BPTT, depth 1 (same simplification as LAYER_TYPE_RNN -- see its
// comment in nn.h): only this timestep's own local contribution to
// dL/d(gate preacts) is computed here; nn->lstm_cache[layer]'s cached
// cell_prev/hidden_prev are read as given constants, and no gradient is
// propagated into the previous timestep's cell or hidden state here.
// nn_set_bptt_depth() adds that, in nn_bptt_backward().
//
// nn_lstm_backward_step() is the same computation for any one timestep,
// given that timestep's cache (lstm_cache's layout) and where to write its
// gate gradients; nn_bptt_backward() uses it for earlier timesteps, where
// dc_in carries the cell-state gradient back from the timestep after it
// and dc_out receives this timestep's total, to carry further. Both are
// NULL for the current timestep, which nothing later feeds.
static void nn_lstm_backward_step(int hidden, const float *cache, const float *dh, const float *dc_in, float *grad, float *dc_out)
{
  const float *c_prev = cache + 0 * hidden;
  const float *gate_i = cache + 2 * hidden;
  const float *gate_f = cache + 3 * hidden;
  const float *gate_g = cache + 4 * hidden;
  const float *gate_o = cache + 5 * hidden;
  const float *tanh_c = cache + 6 * hidden;
  // grad segments: [0,h)=i, [h,2h)=f, [2h,3h)=g, [3h,4h)=o

  for (int j = 0; j < hidden; j++) {
    // dh's contribution to the cell state, through h_t = o_t * tanh(c_t),
    // plus, for an earlier timestep under nn_set_bptt_depth(), the cell
    // gradient carried back from the timestep after it.
    float dc = dh[j] * gate_o[j] * (1.0f - tanh_c[j] * tanh_c[j]);
    if (dc_in)
      dc += dc_in[j];
    if (dc_out)
      dc_out[j] = dc;
    grad[0 * hidden + j] = dc * gate_g[j] * gate_i[j] * (1.0f - gate_i[j]);       // d(input gate preact)
    grad[1 * hidden + j] = dc * c_prev[j] * gate_f[j] * (1.0f - gate_f[j]);       // d(forget gate preact)
    grad[2 * hidden + j] = dc * gate_i[j] * (1.0f - gate_g[j] * gate_g[j]);       // d(cell-candidate preact)
    grad[3 * hidden + j] = dh[j] * tanh_c[j] * gate_o[j] * (1.0f - gate_o[j]);    // d(output gate preact)
  }
}

static void nn_lstm_backward(nn_t *nn, int layer, const float *dh)
{
  nn_lstm_backward_step((int)nn->width[layer], nn->lstm_cache[layer], dh, NULL, nn->lstm_gate_grad[layer], NULL);
}

// Backward pass for one GRU layer's own internal gates, given `dh` -- the
// already-gathered incoming gradient dL/dh_t -- the same way
// nn_lstm_backward() is used (see its comment for the general rationale;
// this is that same missing piece for GRU's h_t = (1-z_t)*h_prev + z_t*n_t).
// Writes the three gates' preact-space gradients into
// nn->gru_gate_grad[layer] (segments: [0,h)=reset, [h,2h)=update,
// [2h,3h)=candidate), using this timestep's cached gate values
// (nn->gru_cache[layer]).
//
// The candidate gate's recurrent contribution is reset-gated (n_t =
// tanh(W_n x_t + r_t * (U_n h_prev) + b_n)), which is why
// nn->gru_cache[layer] also caches n_recur_raw (U_n h_prev, before the
// reset-gate multiply) -- it's what the reset gate's own gradient (dr_t =
// dn_preact * n_recur_raw) is computed from, and nn_train()'s
// weight-adjustment loop needs r_t itself (also cached) to correctly scale
// the candidate gate's recurrent weight gradients.
//
// Truncated BPTT, depth 1 (same simplification as LAYER_TYPE_RNN/LSTM --
// see their comments in nn.h): only this timestep's own local contribution
// is computed; nn->gru_cache[layer]'s cached hidden_prev is read as a given
// constant, and no gradient is propagated into the previous timestep here.
// nn_set_bptt_depth() adds that, in nn_bptt_backward().
//
// nn_gru_backward_step() is the same computation for any one timestep,
// given its cache (gru_cache's layout) -- see nn_lstm_backward_step().
static void nn_gru_backward_step(int hidden, const float *cache, const float *dh, float *grad)
{
  const float *h_prev = cache + 0 * hidden;
  const float *gate_r = cache + 1 * hidden;
  const float *gate_z = cache + 2 * hidden;
  const float *gate_n = cache + 3 * hidden;
  const float *n_recur_raw = cache + 4 * hidden;
  // grad segments: [0,h)=reset, [h,2h)=update, [2h,3h)=candidate

  for (int j = 0; j < hidden; j++) {
    float dz = dh[j] * (gate_n[j] - h_prev[j]);                      // dL/d(update gate output)
    float dn = dh[j] * gate_z[j];                                    // dL/d(candidate output)
    float dn_preact = dn * (1.0f - gate_n[j] * gate_n[j]);           // through candidate's tanh
    float dr = dn_preact * n_recur_raw[j];                           // dL/d(reset gate output), via n's r-gating
    grad[0 * hidden + j] = dr * gate_r[j] * (1.0f - gate_r[j]);      // d(reset gate preact)
    grad[1 * hidden + j] = dz * gate_z[j] * (1.0f - gate_z[j]);      // d(update gate preact)
    grad[2 * hidden + j] = dn_preact;                                // d(candidate preact)
  }
}

static void nn_gru_backward(nn_t *nn, int layer, const float *dh)
{
  nn_gru_backward_step((int)nn->width[layer], nn->gru_cache[layer], dh, nn->gru_gate_grad[layer]);
}

// One recurrent layer's backpropagation-through-time state (see bptt_depth's
// comment in nn.h). `history` is a ring of `slots` (= bptt_depth - 1) past
// timesteps, most recent at head - 1, of which the last `count` are from
// the current sequence. Each slot is the layer's input at that timestep
// (width[layer - 1] floats) followed by the same values the layer's backward
// pass reads from its live caches: for RNN, the previous hidden state and
// this timestep's preact (2 * width); for LSTM, a copy of lstm_cache
// (7 * width); for GRU, of gru_cache (5 * width). The rest is scratch for
// nn_bptt_backward(): the gradients it adds up for this layer's weights and
// biases, and one timestep's hidden-state, cell-state and gate gradients.
struct nn_bptt_layer {
  int slots, slot_len, count, head;
  float *history;
  float *weight_grad, *bias_grad;
  float *dh, *dc, *grad;
};

// Gate rows per hidden unit: one weight row (and bias) per gate per unit.
static int nn_recurrent_gates(uint8_t layer_type)
{
  return layer_type == LAYER_TYPE_LSTM ? 4 : layer_type == LAYER_TYPE_GRU ? 3 : 1;
}

static int nn_recurrent_cache_len(uint8_t layer_type, int hidden)
{
  return (layer_type == LAYER_TYPE_LSTM ? 7 : layer_type == LAYER_TYPE_GRU ? 5 : 2) * hidden;
}

static void nn_bptt_free(nn_t *nn)
{
  if (!nn->bptt)
    return;
  for (int layer = 0; layer < (int)nn->depth; layer++) {
    struct nn_bptt_layer *b = nn->bptt[layer];
    if (!b)
      continue;
    free(b->history);
    free(b->weight_grad);
    free(b->bias_grad);
    free(b->dh);
    free(b->dc);
    free(b->grad);
    free(b);
  }
  free(nn->bptt);
  nn->bptt = NULL;
}

// Allocates an empty history for every recurrent layer. Returns false
// (with nothing left allocated) on an allocation failure.
static bool nn_bptt_alloc(nn_t *nn)
{
  nn->bptt = (struct nn_bptt_layer **)calloc(nn->depth, sizeof(*nn->bptt));
  if (!nn->bptt)
    return false;
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (!nn_is_recurrent_layer_type(nn->layer_type[layer]))
      continue;
    const int hidden = (int)nn->width[layer], in = (int)nn->width[layer - 1];
    const int rows = nn_recurrent_gates(nn->layer_type[layer]) * hidden;
    struct nn_bptt_layer *b = (struct nn_bptt_layer *)calloc(1, sizeof(*b));
    nn->bptt[layer] = b;
    if (!b) {
      nn_bptt_free(nn);
      return false;
    }
    b->slots = (int)nn->bptt_depth - 1;
    b->slot_len = in + nn_recurrent_cache_len(nn->layer_type[layer], hidden);
    b->history = (float *)malloc((size_t)b->slots * b->slot_len * sizeof(float));
    b->weight_grad = (float *)malloc((size_t)rows * (in + hidden) * sizeof(float));
    b->bias_grad = (float *)malloc((size_t)rows * sizeof(float));
    b->dh = (float *)malloc((size_t)hidden * sizeof(float));
    b->dc = (float *)malloc((size_t)hidden * sizeof(float));
    b->grad = (float *)malloc((size_t)rows * sizeof(float));
    if (!b->history || !b->weight_grad || !b->bias_grad || !b->dh || !b->dc || !b->grad) {
      nn_bptt_free(nn);
      return false;
    }
  }
  return true;
}

// Appends the timestep nn_train() just trained on to each recurrent layer's
// history, overwriting the oldest once the ring is full.
static void nn_bptt_record(nn_t *nn)
{
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    struct nn_bptt_layer *b = nn->bptt[layer];
    if (!b)
      continue;
    const int hidden = (int)nn->width[layer], in = (int)nn->width[layer - 1];
    float *slot = b->history + (size_t)b->head * b->slot_len;
    memcpy(slot, nn->neuron[layer - 1], (size_t)in * sizeof(float));
    if (nn->layer_type[layer] == LAYER_TYPE_RNN) {
      memcpy(slot + in, nn->rnn_hidden_prev[layer], (size_t)hidden * sizeof(float));
      memcpy(slot + in + hidden, nn->preact[layer], (size_t)hidden * sizeof(float));
    } else if (nn->layer_type[layer] == LAYER_TYPE_LSTM) {
      memcpy(slot + in, nn->lstm_cache[layer], 7 * (size_t)hidden * sizeof(float));
    } else {
      memcpy(slot + in, nn->gru_cache[layer], 5 * (size_t)hidden * sizeof(float));
    }
    b->head = (b->head + 1) % b->slots;
    if (b->count < b->slots)
      b->count++;
  }
}

// Carries recurrent layer `layer`'s current-timestep gradient back through
// its recorded history, filling b->weight_grad/b->bias_grad with the
// earlier timesteps' contributions to its weight and bias gradients (in
// weight_adj's sign convention, so nn_train() simply adds them in). Runs
// after nn_train()'s backprop loop, when nn->loss[layer] holds this
// timestep's dL/d(preact) (RNN) or dL/dh (LSTM/GRU) and lstm_gate_grad/
// gru_gate_grad its gate gradients. Uses the current weights for every
// step back, so it's exact when the weights haven't changed since those
// timesteps (nn_set_batch_size() spanning the sequence), and the usual
// online approximation otherwise.
//
// Going back one timestep, from s to s-1, dL/dh_{s-1} is the sum over
// every gate row r of U[r][k] * (that row's preact gradient at s) -- with
// the GRU candidate's rows scaled by r_s, which gates U_n's contribution
// -- plus, for GRU, dL/dh_s * (1 - z_s) through h_s = (1-z_s) h_{s-1} +
// z_s n_s directly. An LSTM also carries dL/dc_{s-1} = dL/dc_s * f_s
// through its cell. Timestep s-1's own backward pass then turns those into
// its gate gradients, exactly as for the current timestep.
static void nn_bptt_backward(nn_t *nn, int layer)
{
  struct nn_bptt_layer *b = nn->bptt[layer];
  const uint8_t type = nn->layer_type[layer];
  const int hidden = (int)nn->width[layer], in = (int)nn->width[layer - 1];
  const int rows = nn_recurrent_gates(type) * hidden, row_len = in + hidden;
  const float *w = nn->weight[layer];
  memset(b->weight_grad, 0, (size_t)rows * row_len * sizeof(float));
  memset(b->bias_grad, 0, (size_t)rows * sizeof(float));

  // The later timestep's gate gradients, dL/dh and cache, starting from the
  // current timestep's live ones.
  const float *grad_later = type == LAYER_TYPE_RNN ? nn->loss[layer] :
                            type == LAYER_TYPE_LSTM ? nn->lstm_gate_grad[layer] : nn->gru_gate_grad[layer];
  const float *dh_later = nn->loss[layer];
  const float *cache_later = type == LAYER_TYPE_LSTM ? nn->lstm_cache[layer] :
                             type == LAYER_TYPE_GRU ? nn->gru_cache[layer] : NULL;
  if (type == LAYER_TYPE_LSTM) {
    // The current timestep's total cell gradient, as nn_lstm_backward_step() computed it.
    const float *gate_o = cache_later + 5 * hidden, *tanh_c = cache_later + 6 * hidden;
    for (int j = 0; j < hidden; j++)
      b->dc[j] = dh_later[j] * gate_o[j] * (1.0f - tanh_c[j] * tanh_c[j]);
  }

  for (int n = 1; n <= b->count; n++) {
    const float *slot = b->history + (size_t)((b->head - n + b->slots) % b->slots) * b->slot_len;
    const float *x = slot, *cache = slot + in;
    // dL/dh at the earlier timestep. Reads dh_later[k] before overwriting
    // b->dh[k], so it's safe when dh_later is b->dh itself.
    const float *r_later = type == LAYER_TYPE_GRU ? cache_later + 1 * hidden : NULL;
    const float *z_later = type == LAYER_TYPE_GRU ? cache_later + 2 * hidden : NULL;
    for (int k = 0; k < hidden; k++) {
      float sum = 0.0f;
      for (int r = 0; r < rows; r++) {
        float g = grad_later[r];
        if (type == LAYER_TYPE_GRU && r >= 2 * hidden)
          g *= r_later[r - 2 * hidden];
        sum += w[(size_t)r * row_len + in + k] * g;
      }
      if (type == LAYER_TYPE_GRU)
        sum += dh_later[k] * (1.0f - z_later[k]);
      b->dh[k] = sum;
    }
    // That timestep's own gate gradients (grad_later is fully read above,
    // so b->grad can be overwritten even when it is grad_later).
    const float *h_prev;
    const float *gate_r = NULL;
    if (type == LAYER_TYPE_RNN) {
      const float *preact = cache + hidden;
      for (int j = 0; j < hidden; j++)
        b->grad[j] = b->dh[j] * activation_function[nn->activation[layer]](preact[j], true);
      h_prev = cache;
    } else if (type == LAYER_TYPE_LSTM) {
      const float *gate_f_later = cache_later + 3 * hidden;
      for (int j = 0; j < hidden; j++)
        b->dc[j] *= gate_f_later[j];
      nn_lstm_backward_step(hidden, cache, b->dh, b->dc, b->grad, b->dc);
      h_prev = cache + 1 * hidden;
    } else {
      nn_gru_backward_step(hidden, cache, b->dh, b->grad);
      h_prev = cache;
      gate_r = cache + 1 * hidden;
    }
    // Its contribution to the weight and bias gradients: the same outer
    // products nn_train() forms for the current timestep, against that
    // timestep's input and previous hidden state.
    for (int r = 0; r < rows; r++) {
      const float g = b->grad[r];
      float *wrow = b->weight_grad + (size_t)r * row_len;
      b->bias_grad[r] += g;
      for (int k = 0; k < in; k++)
        wrow[k] += g * x[k];
      const float recur = (gate_r && r >= 2 * hidden) ? g * gate_r[r - 2 * hidden] : g;
      for (int k = 0; k < hidden; k++)
        wrow[in + k] += recur * h_prev[k];
    }
    grad_later = b->grad;
    dh_later = b->dh;
    cache_later = cache;
  }
}

// The bias gradient nn_train() should apply for layer `layer`: `grad`, the
// current timestep's, or -- for a recurrent layer under nn_set_bptt_depth()
// -- that plus nn_bptt_backward()'s earlier-timestep total, so the
// optimizer sees one combined gradient.
static const float *nn_bptt_bias_grad(nn_t *nn, int layer, const float *grad, int total)
{
  struct nn_bptt_layer *b = nn->bptt ? nn->bptt[layer] : NULL;
  if (!b)
    return grad;
  for (int idx = 0; idx < total; idx++)
    b->bias_grad[idx] += grad[idx];
  return b->bias_grad;
}

// Clips one sample's gradient, before nn_train() applies any of it: its
// length over every layer's weights and biases, the earlier timesteps'
// contributions under nn_set_bptt_depth() included, scaled down to
// grad_clip if it's longer. Each gradient is scaled where nn_train() will
// read it: an FC or output layer's weight gradients are loss[layer] times
// its input, formed as they're applied, so scaling loss[layer] scales them
// and its biases' together; a CNN's and recurrent layer's weight gradients
// are in weight_adj, and their biases' come from loss[layer] (CNN, RNN) or
// the gate gradients (LSTM, GRU), plus nn_bptt_backward()'s total.
static void nn_clip_gradient(nn_t *nn)
{
  double norm2 = 0.0;
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    const uint8_t type = nn->layer_type[layer];
    if (!nn_layer_has_params(nn, layer))
      continue;
    const size_t in = nn->width[layer - 1], out = nn->width[layer];
    if (type == LAYER_TYPE_CNN) {
      const cnn_t *cnn = nn->config[layer];
      const int plane = cnn->out_w * cnn->out_h;
      norm2 += nn_sum_squares(nn->weight_adj[layer], (size_t)cnn->out_channels * cnn->in_channels *
                                                         cnn->kernel_h * cnn->kernel_w);
      for (int c = 0; c < cnn->out_channels; c++) {
        double db = 0.0;
        for (int k = 0; k < plane; k++)
          db += nn->loss[layer][c * plane + k];
        norm2 += db * db;
      }
    } else if (type == LAYER_TYPE_RNN || type == LAYER_TYPE_LSTM || type == LAYER_TYPE_GRU) {
      const size_t rows = (size_t)nn_recurrent_gates(type) * out;
      const float *grad = type == LAYER_TYPE_LSTM ? nn->lstm_gate_grad[layer] :
                          type == LAYER_TYPE_GRU ? nn->gru_gate_grad[layer] : nn->loss[layer];
      const struct nn_bptt_layer *b = nn->bptt ? nn->bptt[layer] : NULL;
      norm2 += nn_sum_squares(nn->weight_adj[layer], rows * (in + out));
      for (size_t idx = 0; idx < rows; idx++) {
        const double g = (double)grad[idx] + (b ? b->bias_grad[idx] : 0.0f);
        norm2 += g * g;
      }
    } else {
      norm2 += nn_sum_squares(nn->loss[layer], out) * (nn_sum_squares(nn->neuron[layer - 1], in) + 1.0);
    }
  }
  const float factor = nn_clip_scale(nn, norm2);
  if (factor == 1.0f)
    return;
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    const uint8_t type = nn->layer_type[layer];
    if (!nn_layer_has_params(nn, layer))
      continue;
    const size_t in = nn->width[layer - 1], out = nn->width[layer];
    if (type == LAYER_TYPE_CNN) {
      const cnn_t *cnn = nn->config[layer];
      nn_scale(nn->weight_adj[layer], (size_t)cnn->out_channels * cnn->in_channels * cnn->kernel_h * cnn->kernel_w,
               factor);
      nn_scale(nn->loss[layer], (size_t)cnn->out_channels * cnn->out_w * cnn->out_h, factor);
    } else if (type == LAYER_TYPE_RNN || type == LAYER_TYPE_LSTM || type == LAYER_TYPE_GRU) {
      const size_t rows = (size_t)nn_recurrent_gates(type) * out;
      nn_scale(nn->weight_adj[layer], rows * (in + out), factor);
      nn_scale(type == LAYER_TYPE_LSTM ? nn->lstm_gate_grad[layer] :
               type == LAYER_TYPE_GRU ? nn->gru_gate_grad[layer] : nn->loss[layer], rows, factor);
      if (nn->bptt && nn->bptt[layer])
        nn_scale(nn->bptt[layer]->bias_grad, rows, factor);
    } else {
      nn_scale(nn->loss[layer], out, factor);
    }
  }
}

// A quantized model's 8-bit layers (see nn_quantize() in nn.h). First,
// the layer's n inputs to unsigned 8-bit, into q: the range from the
// smallest to the largest, widened to include 0, in 255 equal steps, so
// that each input is about (q - zero point) * scale. The zero point is
// where 0 falls, so 0 itself is exact, as ReLU's many are. Returns the
// scale, and the zero point in *zero_point. Inputs all within 2e-30 of 0
// (all zero, as a rule) give a scale of 0 and all-zero q, so that the
// layer's outputs are its biases: an error of at most 2e-30 times the
// weights, where 255 steps of a range that small could overflow. An input
// that is NaN or infinite gives a scale of NaN, so that the layer's
// outputs are NaN, as in a float model, instead of converting a NaN to an
// integer, which is undefined.
//
// nn_quantize_range() is the first half: it finds the scale, into
// *scale, and returns false where every q is 0 (with a zero point of 0),
// or true with *inv, what each input is multiplied by, and *zero_point.
// nn_quantize_inputs() and nn_quantize_padded() write the q's from that.
static NN_ALWAYS_INLINE bool nn_quantize_range(const float *x, int n, float *scale, float *inv_out, int32_t *zero_point)
{
  const unsigned char *bytes = (const unsigned char *)x;
  // Two of each, even and odd inputs, so that each min and max needn't
  // wait for the last: 3 cycles an input less on a Cortex-M33. The same
  // lo and hi, but for the sign of a zero, which changes nothing below.
  float lo = 0.0f, hi = 0.0f, lo1 = 0.0f, hi1 = 0.0f;
  uint32_t bad = 0;
  int k = 0;
  for (; k + 2 <= n; k += 2) {
    // The bits, as nn_floats_finite() reads them: -ffinite-math-only
    // would delete a floating-point test for NaN.
    uint32_t u, v;
    memcpy(&u, bytes + (size_t)k * sizeof(u), sizeof(u));
    memcpy(&v, bytes + (size_t)(k + 1) * sizeof(v), sizeof(v));
    bad |= (u & 0x7f800000u) == 0x7f800000u;
    bad |= (v & 0x7f800000u) == 0x7f800000u;
    lo = fminf(lo, x[k]);
    hi = fmaxf(hi, x[k]);
    lo1 = fminf(lo1, x[k + 1]);
    hi1 = fmaxf(hi1, x[k + 1]);
  }
  for (; k < n; k++) {
    uint32_t u;
    memcpy(&u, bytes + (size_t)k * sizeof(u), sizeof(u));
    bad |= (u & 0x7f800000u) == 0x7f800000u;
    lo = fminf(lo, x[k]);
    hi = fmaxf(hi, x[k]);
  }
  lo = fminf(lo, lo1);
  hi = fmaxf(hi, hi1);
  *zero_point = 0;
  if (bad) {
    *scale = nn_nan();
    return false;
  }
  // Half the range, which can't overflow as hi - lo can when the inputs
  // span more than FLT_MAX. Halving is exact for all but subnormals, so
  // inv and the scale returned are 255 / (hi - lo) and its inverse. Through
  // a volatile, so that -ffast-math can't factor it back into
  // 0.5f * (hi - lo).
  volatile float half_hi = 0.5f * hi;
  const float half = half_hi - 0.5f * lo;
  if (!(half >= 1e-30f)) {
    *scale = 0.0f;
    return false;
  }
  const float inv = 127.5f / half;
  // rintf() is one instruction on a Cortex-M33's FPU, as on x86, where
  // lrintf() is a call. lo * inv is within [-255, 0], so z is a valid
  // zero point, and each x * inv + z within [0, 255] up to rounding (see
  // nn_quantize_u8()).
  *zero_point = (int32_t)rintf(-lo * inv);
  *inv_out = inv;
  *scale = half / 127.5f;
  return true;
}

// On an Arm CPU with the DSP extension and an FPU, a Cortex-M33 say,
// nn_quantize_u8() and nn_quantize_row() round with VCVTR, which rounds as
// rintf() does (to nearest, ties to even, the FPSCR's default) as it
// converts, and clamp with USAT: two instructions where the C takes five
// and a branch, for the same results. With nn_quantize_range()'s two
// chains, a Cortex-M33 quantizes 784 inputs in 16K cycles, not 24K.
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP && defined(__ARM_FP) && (__ARM_FP & 4) && \
    (defined(__GNUC__) || defined(__clang__))
#define NN_QUANTIZE_VCVTR 1
#else
#define NN_QUANTIZE_VCVTR 0
#endif

// One input, x, to 8 bits, given nn_quantize_range()'s inv and zero point.
static NN_ALWAYS_INLINE uint8_t nn_quantize_u8(float x, float inv, int32_t z)
{
#if NN_QUANTIZE_VCVTR
  float r;
  __asm__("vcvtr.s32.f32 %0, %1" : "=t"(r) : "t"(x * inv));
  int32_t v;
  memcpy(&v, &r, sizeof(v));
  return (uint8_t)__usat(v + z, 8);
#else
  const int32_t v = (int32_t)rintf(x * inv) + z;
  return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
#endif
}

// n inputs x to 8 bits, into q. With VCVTR, four at a time, each step
// for all four before the next, so that none waits on the step before
// it, then the rest. Out of line: it's called once a layer, or once a
// row of a CNN layer's inputs, and inlined, it would be copied into
// every caller.
static __attribute__((noinline)) void nn_quantize_row(const float *x, int n, uint8_t *q, float inv, int32_t z)
{
  int k = 0;
#if NN_QUANTIZE_VCVTR
  for (; k + 4 <= n; k += 4) {
    const float p0 = x[k] * inv, p1 = x[k + 1] * inv, p2 = x[k + 2] * inv, p3 = x[k + 3] * inv;
    float r0, r1, r2, r3;
    __asm__("vcvtr.s32.f32 %0, %4\n\t"
            "vcvtr.s32.f32 %1, %5\n\t"
            "vcvtr.s32.f32 %2, %6\n\t"
            "vcvtr.s32.f32 %3, %7"
            : "=&t"(r0), "=&t"(r1), "=&t"(r2), "=&t"(r3)
            : "t"(p0), "t"(p1), "t"(p2), "t"(p3));
    int32_t v[4];
    memcpy(&v[0], &r0, 4);
    memcpy(&v[1], &r1, 4);
    memcpy(&v[2], &r2, 4);
    memcpy(&v[3], &r3, 4);
    q[k] = (uint8_t)__usat(v[0] + z, 8);
    q[k + 1] = (uint8_t)__usat(v[1] + z, 8);
    q[k + 2] = (uint8_t)__usat(v[2] + z, 8);
    q[k + 3] = (uint8_t)__usat(v[3] + z, 8);
  }
#endif
  for (; k < n; k++)
    q[k] = nn_quantize_u8(x[k], inv, z);
}

static NN_ALWAYS_INLINE float nn_quantize_inputs(const float *x, int n, uint8_t *q, int32_t *zero_point)
{
  float scale, inv;
  if (!nn_quantize_range(x, n, &scale, &inv, zero_point)) {
    memset(q, 0, (size_t)n);
    return scale;
  }
  nn_quantize_row(x, n, q, inv, *zero_point);
  return scale;
}

// The sum of q[k] * w[k]: unsigned 8-bit inputs by signed 8-bit weights,
// exact in 32 bits for any row under 66,000 long.
static NN_ALWAYS_INLINE int32_t nn_dot_u8_s8(const uint8_t *q, const int8_t *w, int n)
{
  int32_t s0 = 0, s1 = 0;
  int k = 0;
#if defined(__ARM_FEATURE_DSP) && __ARM_FEATURE_DSP
  // Four at a time from a 32-bit word of each: UXTB16 (SXTB16, for the
  // weights) widens bytes 0 and 2 to two 16-bit halves, and, of the word
  // rotated by 8, bytes 1 and 3. SMLAD multiplies both pairs and adds
  // them. Inputs and weights are split alike, so the pairs line up. Two
  // words of each per pass, into two sums.
  for (; k + 8 <= n; k += 8) {
    uint32_t a, b, c, d;
    memcpy(&a, q + k, 4);
    memcpy(&b, w + k, 4);
    memcpy(&c, q + k + 4, 4);
    memcpy(&d, w + k + 4, 4);
    s0 = __smlad(__uxtb16(a), __sxtb16(b), s0);
    s0 = __smlad(__uxtb16(nn_ror8(a)), __sxtb16(nn_ror8(b)), s0);
    s1 = __smlad(__uxtb16(c), __sxtb16(d), s1);
    s1 = __smlad(__uxtb16(nn_ror8(c)), __sxtb16(nn_ror8(d)), s1);
  }
#endif
  for (; k < n; k++)
    s0 += (int32_t)q[k] * w[k];
  return s0 + s1;
}

#if NN_ROW_QUADS
// Widens n bytes (n a multiple of 4) to 16 bits, two to a word, in the
// order SXTB16 splits a word of weights: for each 4 bytes, a word of
// (b0, b2), then one of (b1, b3), so that SMLAD pairs them up.
static void nn_widen_u8(const uint8_t *b, int n, uint32_t *wide)
{
  for (int k = 0; k < n; k += 4, wide += 2) {
    uint32_t x;
    memcpy(&x, b + k, 4);
    wide[0] = __uxtb16(x);
    wide[1] = __uxtb16(nn_ror8(x));
  }
}

// SXTB16 of a word rotated right by 8 bits, as the one instruction it is
// (the rotation is part of it), where gcc emits two, and uses a register
// more for it: in nn_dot4_q15()'s loop, one too many.
static NN_ALWAYS_INLINE uint32_t nn_sxtb16_ror8(uint32_t x)
{
#if defined(__GNUC__) || defined(__clang__)
  uint32_t r;
  __asm__("sxtb16 %0, %1, ror #8" : "=r"(r) : "r"(x));
  return r;
#else
  return __sxtb16(nn_ror8(x));
#endif
}

#if defined(__thumb2__) && (defined(__GNUC__) || defined(__clang__))
#define NN_DOT4_ASM 1
#else
#define NN_DOT4_ASM 0
#endif

// One group of nn_dot4_q15()'s assembly loop: 4 bytes of each of the four
// rows against 4 widened inputs. Each row's word is split as it's used,
// in t and v alone, and each load is followed by the last row's last
// SMLAD, which doesn't need it, so the core needn't wait for it.
#define NN_DOT4_GROUP                                 \
  "ldr    %[t], [%[w0], %[rl]]\n\t"             \
  "ldrd   %[x02], %[x13], [%[x]], #8\n\t"       \
  "sxtb16 %[v], %[t]\n\t"                       \
  "smlad  %[s1], %[v], %[x02], %[s1]\n\t"       \
  "sxtb16 %[v], %[t], ror #8\n\t"               \
  "ldr    %[t], [%[w0]], #4\n\t"                \
  "smlad  %[s1], %[v], %[x13], %[s1]\n\t"       \
  "sxtb16 %[v], %[t]\n\t"                       \
  "smlad  %[s0], %[v], %[x02], %[s0]\n\t"       \
  "sxtb16 %[v], %[t], ror #8\n\t"               \
  "ldr    %[t], [%[w2], %[rl]]\n\t"             \
  "smlad  %[s0], %[v], %[x13], %[s0]\n\t"       \
  "sxtb16 %[v], %[t]\n\t"                       \
  "smlad  %[s3], %[v], %[x02], %[s3]\n\t"       \
  "sxtb16 %[v], %[t], ror #8\n\t"               \
  "ldr    %[t], [%[w2]], #4\n\t"                \
  "smlad  %[s3], %[v], %[x13], %[s3]\n\t"       \
  "sxtb16 %[v], %[t]\n\t"                       \
  "smlad  %[s2], %[v], %[x02], %[s2]\n\t"       \
  "sxtb16 %[v], %[t], ror #8\n\t"               \
  "smlad  %[s2], %[v], %[x13], %[s2]\n\t"

// The integer dot products of four weight rows, w and the next three,
// row_len apart, with inputs widened by nn_widen_u8(), over their first
// n4 bytes (a multiple of 4), into s. Each widened word loaded feeds four
// SMLADs: on a Cortex-M33, a 784-input layer of 128 rows takes 243K
// cycles from flash, against 387K a row at a time.
//
// With gcc or clang in Thumb-2, the loop is assembly: in C, gcc kept two
// of its values on the stack, and loaded each word just before splitting
// it, so the core waited for it. In assembly, it takes 12 registers, so
// it builds at -O0 and with -fno-omit-frame-pointer too, two groups of 4
// bytes a pass (an odd one first, in C), reading the loop's end from
// memory once a pass. The same sums, 24% faster on a Cortex-M33 from RAM
// and 18% from flash: 1.86 and 2.43 cycles a multiply-add.
static __attribute__((noinline)) void nn_dot4_q15(const uint32_t *x, const int8_t *w, int row_len, int n4,
                                                  int32_t s[4])
{
  // Two pointers, each for two rows, the second row_len on: four would
  // leave too few registers, and the loop would keep some on the stack.
  const int8_t *w0 = w, *w2 = w + 2 * (size_t)row_len;
  const int8_t *const end = w + n4;
  int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if NN_DOT4_ASM
  if (n4 & 4) {
    // An odd number of groups: the first in C.
    const uint32_t x02 = x[0], x13 = x[1];
    uint32_t a, b, c, d;
    memcpy(&a, w0, 4);
    memcpy(&b, w0 + row_len, 4);
    memcpy(&c, w2, 4);
    memcpy(&d, w2 + row_len, 4);
    s0 = __smlad(nn_sxtb16_ror8(a), x13, __smlad(__sxtb16(a), x02, s0));
    s1 = __smlad(nn_sxtb16_ror8(b), x13, __smlad(__sxtb16(b), x02, s1));
    s2 = __smlad(nn_sxtb16_ror8(c), x13, __smlad(__sxtb16(c), x02, s2));
    s3 = __smlad(nn_sxtb16_ror8(d), x13, __smlad(__sxtb16(d), x02, s3));
    w0 += 4;
    w2 += 4;
    x += 2;
  }
  if (w0 < end) {
    uint32_t x02, x13, t, v;
    __asm__("1:\n\t" NN_DOT4_GROUP NN_DOT4_GROUP
            "ldr    %[t], %[end]\n\t"
            "cmp    %[w0], %[t]\n\t"
            "bne    1b"
            : [x] "+r"(x), [w0] "+r"(w0), [w2] "+r"(w2), [s0] "+r"(s0), [s1] "+r"(s1), [s2] "+r"(s2),
              [s3] "+r"(s3), [x02] "=&r"(x02), [x13] "=&r"(x13), [t] "=&r"(t), [v] "=&r"(v)
            : [rl] "r"(row_len), [end] "m"(end)
            : "cc", "memory");
  }
#else
  for (; w0 < end; w0 += 4, w2 += 4, x += 2) {
    const uint32_t x02 = x[0], x13 = x[1];
    uint32_t a, b, c, d;
    memcpy(&a, w0, 4);
    memcpy(&b, w0 + row_len, 4);
    memcpy(&c, w2, 4);
    memcpy(&d, w2 + row_len, 4);
    s0 = __smlad(nn_sxtb16_ror8(a), x13, __smlad(__sxtb16(a), x02, s0));
    s1 = __smlad(nn_sxtb16_ror8(b), x13, __smlad(__sxtb16(b), x02, s1));
    s2 = __smlad(nn_sxtb16_ror8(c), x13, __smlad(__sxtb16(c), x02, s2));
    s3 = __smlad(nn_sxtb16_ror8(d), x13, __smlad(__sxtb16(d), x02, s3));
  }
#endif
  s[0] = s0;
  s[1] = s1;
  s[2] = s2;
  s[3] = s3;
}
#endif

#if NN_ROW_QUADS
// Row r of a quantized recurrent layer i (see nn_recurrent_int8()), from
// its integer sums over the inputs, dx, and over the previous state, dh:
// the same as nn_recurrent_int8()'s row-at-a-time loop.
static NN_ALWAYS_INLINE void nn_recurrent_row(nn_t *nn, int i, int r, int32_t dx, int32_t dh, int32_t zx, int32_t zh,
                                              float sx, float sh, float *pre, int split_from, float *recur)
{
  const int32_t *sum = nn->weight_sum[i];
  const float ws = nn->weight_scale[i][r];
  const float x_part = (float)(dx - zx * sum[2 * r]) * sx;
  const float h_part = (float)(dh - zh * sum[2 * r + 1]) * sh;
  if (r < split_from) {
    pre[r] = (x_part + h_part) * ws + nn->bias[i][r];
  } else {
    pre[r] = x_part * ws + nn->bias[i][r];
    recur[r - split_from] = h_part * ws;
  }
}
#endif

// A quantized recurrent layer i's weight rows times its 8-bit inputs x
// (nn->neuron[i - 1]) and previous state h, each quantized with its own
// scale and zero point -- their ranges can differ widely -- for every row
// r: pre[r] = (x part + h part) * row scale + bias. Rows from `split_from`
// on (the GRU candidate's, whose recurrent part the reset gate scales
// alone) get only the x part and the bias, and their h part, scaled, goes
// into recur[r - split_from] instead. A layer's rows are gate-major (see
// quantized_layer_shape()), as the LSTM and GRU caches are, so pre can be
// the cache itself. One function for all three layer types keeps one copy
// of the dot product's loop.
static void nn_recurrent_int8(nn_t *nn, int i, const float *h, float *pre, int split_from, float *recur)
{
  const int nx = (int)nn->width[i - 1], nh = (int)nn->width[i], row_len = nx + nh;
  int rows, unused_len, bias_count;
  quantized_layer_shape(nn, i, &rows, &unused_len, &bias_count);
  uint8_t *qx = nn->input_quantized, *qh = qx + nx; // nn_int8_buffer_size() makes room
  int32_t zx, zh;
  const float sx = nn_quantize_inputs(nn->neuron[i - 1], nx, qx, &zx);
  const float sh = nn_quantize_inputs(h, nh, qh, &zh);
  const int8_t *wq = nn->weight_quantized[i];
  int r = 0;
#if NN_ROW_QUADS
  // Four rows at a time, the inputs' and the state's sums apart: see
  // NN_ROW_QUADS. Each part's last length % 4 values a byte at a time,
  // and the last rows % 4 rows below. Not for fewer than 8 rows (see
  // forward_propagation()'s FC layers).
  if (rows >= 8) {
    const int nx4 = nx / 4 * 4, nh4 = nh / 4 * 4;
    uint32_t *wx = (uint32_t *)(((uintptr_t)(qh + nh) + 3) & ~(uintptr_t)3), *wh = wx + nx4 / 2;
    nn_widen_u8(qx, nx4, wx);
    nn_widen_u8(qh, nh4, wh);
    for (; r + 4 <= rows; r += 4) {
      const int8_t *w = wq + (size_t)r * row_len;
      int32_t dx[4], dh[4];
      nn_dot4_q15(wx, w, row_len, nx4, dx);
      nn_dot4_q15(wh, w + nx, row_len, nh4, dh);
      for (int t = 0; t < 4; t++) {
        const int8_t *wt = w + (size_t)t * row_len;
        for (int k = nx4; k < nx; k++)
          dx[t] += (int32_t)qx[k] * wt[k];
        for (int k = nh4; k < nh; k++)
          dh[t] += (int32_t)qh[k] * wt[nx + k];
        nn_recurrent_row(nn, i, r + t, dx[t], dh[t], zx, zh, sx, sh, pre, split_from, recur);
      }
    }
  }
#endif
  const int32_t *sum = nn->weight_sum[i];
  for (; r < rows; r++) {
    const int8_t *w = wq + (size_t)r * row_len;
    const float ws = nn->weight_scale[i][r];
    const float x_part = (float)(nn_dot_u8_s8(qx, w, nx) - zx * sum[2 * r]) * sx;
    const float h_part = (float)(nn_dot_u8_s8(qh, w + nx, nh) - zh * sum[2 * r + 1]) * sh;
    if (r < split_from) {
      pre[r] = (x_part + h_part) * ws + nn->bias[i][r];
    } else {
      pre[r] = x_part * ws + nn->bias[i][r];
      recur[r - split_from] = h_part * ws;
    }
  }
}

// `training` selects DROPOUT layer behavior: true (only from nn_train())
// randomly zeroes units (inverted-dropout scaling on the survivors) and
// caches the per-neuron scale used in nn->dropout_scale for the backward
// pass; false (from nn_predict()/nn_error()) makes every DROPOUT layer a
// pure pass-through, as is standard at inference.
static void forward_propagation(nn_t *nn, bool training)
{
  int i, j;

  // Calculate neuron values in each layer
  for (i = 1; i < (int)nn->depth; i++) {
    switch(nn->layer_type[i]) {
      case LAYER_TYPE_FC:
      case LAYER_TYPE_OUTPUT:
        // Fully Connected Layer. The quantized/float branch and the
        // per-neuron weight_scale multiply are hoisted out of the innermost
        // dot-product loop (checked/applied once per neuron rather than
        // once per weight) so the accumulation loop is a plain, easily
        // vectorized float multiply-add either way.
        {
          const int row_len = (int)nn->width[i - 1]; // flat weight buffer stride for this layer
          const int width_i = (int)nn->width[i];
          // First pass: compute every neuron's preact (dot product + bias)
          // for this layer, same as before. The activation itself is
          // applied in a second pass below instead of inline here, because
          // softmax (unlike every other activation) needs every neuron's
          // preact already computed before it can normalize any one of
          // them -- see the comment on ACTIVATION_FUNCTION_TYPE_SOFTMAX in nn.h.
          if (nn->quantized) {
            // 8-bit inputs by 8-bit weights (see nn_quantize() in nn.h):
            // each input is (q - zero point) * input scale, and each weight
            // w * its row's scale, so the dot product is
            // (sum(q * w) - zero point * sum(w)) * both scales.
            int32_t zero_point;
            const float in_scale = nn_quantize_inputs(nn->neuron[i - 1], row_len, nn->input_quantized, &zero_point);
            j = 0;
#if NN_ROW_QUADS
            // Four rows at a time: see NN_ROW_QUADS. The last row_len % 4
            // inputs a byte at a time, and the last width_i % 4 rows
            // below. Not for fewer than 8 rows: widening the inputs costs
            // about as much as one group of four saves.
            if (width_i >= 8) {
              const uint8_t *q = nn->input_quantized;
              uint32_t *wide = (uint32_t *)(((uintptr_t)(q + row_len) + 3) & ~(uintptr_t)3);
              const int n4 = row_len / 4 * 4;
              nn_widen_u8(q, n4, wide);
              for (; j + 4 <= width_i; j += 4) {
                const int8_t *w = nn->weight_quantized[i] + (size_t)j * row_len;
                int32_t s[4];
                nn_dot4_q15(wide, w, row_len, n4, s);
                for (int t = 0; t < 4; t++) {
                  const int8_t *wt = w + (size_t)t * row_len;
                  for (int k = n4; k < row_len; k++)
                    s[t] += (int32_t)q[k] * wt[k];
                  const int32_t acc = s[t] - zero_point * nn->weight_sum[i][j + t];
                  nn->preact[i][j + t] = (float)acc * (in_scale * nn->weight_scale[i][j + t]) + nn->bias[i][j + t];
                }
              }
            }
#endif
            for (; j < width_i; j++) {
              const int32_t acc = nn_dot_u8_s8(nn->input_quantized, nn->weight_quantized[i] + j * row_len, row_len) -
                                  zero_point * nn->weight_sum[i][j];
              nn->preact[i][j] = (float)acc * (in_scale * nn->weight_scale[i][j]) + nn->bias[i][j];
            }
          } else {
            nn_rows_dot(nn->preact[i], nn->neuron[i - 1], row_len, NULL, 0, nn->weight[i], row_len, width_i,
                        nn->bias[i]);
          }
          // Second pass: apply the activation. Softmax (only ever valid
          // here on LAYER_TYPE_OUTPUT -- enforced by nn_add_layer()) is a
          // numerically-stable whole-layer normalization: subtracting the
          // layer's max preact before exponentiating changes no ratios
          // (exp(x-m)/sum(exp(x-m)) == exp(x)/sum(exp(x)) for any constant
          // m) but keeps the largest exponent at exp(0)=1 instead of
          // risking exp() overflowing to inf for a large preact.
          if (nn->activation[i] == ACTIVATION_FUNCTION_TYPE_SOFTMAX) {
            float maxv = nn->preact[i][0];
            for (j = 1; j < width_i; j++)
              if (nn->preact[i][j] > maxv)
                maxv = nn->preact[i][j];
            float sumexp = 0.0f;
            for (j = 0; j < width_i; j++) {
              float e = nn_exp(nn->preact[i][j] - maxv);
              nn->neuron[i][j] = e; // temporarily unnormalized; divided through below
              sumexp += e;
            }
            for (j = 0; j < width_i; j++)
              nn->neuron[i][j] /= sumexp;
          } else {
            nn_activate(nn->activation[i], nn->preact[i], nn->neuron[i], width_i);
          }
        }
        break;
      case LAYER_TYPE_CNN:
        // Convolutional Neural Network Layer
        nn_conv2d(nn, i);
        break;
      case LAYER_TYPE_POOL:
        // Pooling Layer
        nn_pool_forward(nn, i);
        break;
      case LAYER_TYPE_DROPOUT:
        // Dropout Layer
        nn_dropout_forward(nn, i, training);
        break;
      case LAYER_TYPE_RNN:
        // Recurrent (Elman) Neural Network Layer. Each row of this layer's
        // flat weight buffer is [input-to-hidden weights (row_len_in of
        // them) | hidden-to-hidden/recurrent weights (hidden of them)] --
        // see quantized_layer_shape()'s comment. The recurrent half is
        // multiplied against this same layer's own hidden state from the
        // *previous* timestep, i.e. whatever nn->neuron[i] already holds
        // when this call begins (left there by the previous
        // nn_train()/nn_predict()/nn_error() call, or zeroed by
        // nn_add_layer()/nn_reset_state() for the very first timestep of a
        // sequence) -- NOT the value being computed this call.
        //
        // That previous state is cached into rnn_hidden_prev[i] up front
        // (nn_train()'s backward pass needs it after this function returns,
        // by which point neuron[i] has already been overwritten below with
        // the new state). The two-pass structure below (compute every
        // neuron's preact first, then apply the activation) is what makes
        // this safe: the recurrent dot product only ever reads neuron[i]/
        // rnn_hidden_prev[i], never writes it, so it doesn't matter that
        // neuron[i] is about to become this timestep's output.
        {
          const int row_len_in = (int)nn->width[i - 1]; // input-to-hidden half of each row
          const int hidden = (int)nn->width[i];          // == recurrent half's width == this layer's width
          const int row_len = row_len_in + hidden;        // total flat row length (see quantized_layer_shape())
          float *prev = nn->rnn_hidden_prev[i];
          memcpy(prev, nn->neuron[i], (size_t)hidden * sizeof(float));
          if (nn->quantized) {
            // 8-bit inputs and state (see nn_recurrent_int8()).
            nn_recurrent_int8(nn, i, prev, nn->preact[i], hidden, NULL);
          } else {
            nn_rows_dot(nn->preact[i], nn->neuron[i - 1], row_len_in, prev, hidden, nn->weight[i], row_len, hidden,
                        nn->bias[i]);
          }
          // Softmax is restricted to LAYER_TYPE_OUTPUT by nn_add_layer(), so
          // (unlike the FC/OUTPUT case above) there is no whole-layer
          // normalization branch to consider here -- every RNN activation is
          // a plain per-neuron function of its own preact.
          nn_activate(nn->activation[i], nn->preact[i], nn->neuron[i], hidden);
        }
        break;
      case LAYER_TYPE_LSTM:
        // Long Short-Term Memory Layer. Like LAYER_TYPE_RNN, this processes
        // one timestep per call with state persisted across calls -- but
        // TWO state vectors instead of one: nn->neuron[i] (the hidden state
        // h, exactly as for RNN) and nn->lstm_cell[i] (the cell state c).
        // This layer's flat weight buffer has 4*hidden rows (see
        // quantized_layer_shape()): rows [0,hidden) are the input gate's,
        // [hidden,2*hidden) the forget gate's, [2*hidden,3*hidden) the cell
        // candidate's, and [3*hidden,4*hidden) the output gate's -- each
        // row_len = row_len_in + hidden wide (input-to-hidden columns
        // followed by hidden-to-hidden/recurrent columns, exactly like
        // LAYER_TYPE_RNN's single gate). Gate nonlinearities are fixed
        // (sigmoid for input/forget/output, tanh for the cell candidate)
        // rather than user-selectable -- nn->activation[i] is stored for
        // this layer but not read here.
        //
        // nn->lstm_cache[i] caches this timestep's previous cell/hidden
        // state and every gate's activation (needed by nn_train()'s
        // backward pass, nn_lstm_backward(), which runs after this
        // function returns -- by which point nn->neuron[i]/lstm_cell[i]
        // already hold the NEW state) as seven width[i]-wide segments, in
        // this order: cell_prev, hidden_prev, gate_i, gate_f, gate_g,
        // gate_o, tanh_c.
        {
          const int row_len_in = (int)nn->width[i - 1];
          const int hidden = (int)nn->width[i];
          const int row_len = row_len_in + hidden;
          float *cache = nn->lstm_cache[i];
          float *c_prev = cache + 0 * hidden;
          float *h_prev = cache + 1 * hidden;
          float *gate_i = cache + 2 * hidden;
          float *gate_f = cache + 3 * hidden;
          float *gate_g = cache + 4 * hidden;
          float *gate_o = cache + 5 * hidden;
          float *tanh_c = cache + 6 * hidden;
          memcpy(c_prev, nn->lstm_cell[i], (size_t)hidden * sizeof(float));
          memcpy(h_prev, nn->neuron[i], (size_t)hidden * sizeof(float));
          // The quantized/float branch is hoisted out per-layer (not
          // per-gate/per-weight), same rationale as the FC/OUTPUT and RNN
          // cases above.
          if (nn->quantized) {
            // 8-bit inputs and state (see nn_recurrent_int8()): each gate's
            // preacts first, into the cache where its activations go --
            // gate_i through gate_o are its four gates' rows, in order.
            nn_recurrent_int8(nn, i, h_prev, gate_i, 4 * hidden, NULL);
            for (j = 0; j < hidden; j++) {
              const float pre_i = gate_i[j], pre_f = gate_f[j], pre_g = gate_g[j], pre_o = gate_o[j];
              gate_i[j] = activation_function_sigmoid(pre_i, false);
              gate_f[j] = activation_function_sigmoid(pre_f, false);
              gate_g[j] = activation_function_tanh(pre_g, false);
              gate_o[j] = activation_function_sigmoid(pre_o, false);
              float c_new = gate_f[j] * c_prev[j] + gate_i[j] * gate_g[j];
              nn->lstm_cell[i][j] = c_new;
              tanh_c[j] = activation_function_tanh(c_new, false);
              nn->neuron[i][j] = gate_o[j] * tanh_c[j];
              nn->preact[i][j] = nn->neuron[i][j]; // no single "preact" applies here -- mirrored for consistency only, never read for this layer type
            }
          } else {
            for (j = 0; j < hidden; j++) {
              float sums[4];
              nn_lstm_sums(sums, nn->neuron[i - 1], row_len_in, h_prev, hidden, nn->weight[i] + (size_t)j * row_len,
                           (size_t)hidden * row_len);
              float pre_i = sums[0], pre_f = sums[1], pre_g = sums[2], pre_o = sums[3];
              pre_i += nn->bias[i][0 * hidden + j];
              pre_f += nn->bias[i][1 * hidden + j];
              pre_g += nn->bias[i][2 * hidden + j];
              pre_o += nn->bias[i][3 * hidden + j];
              gate_i[j] = activation_function_sigmoid(pre_i, false);
              gate_f[j] = activation_function_sigmoid(pre_f, false);
              gate_g[j] = activation_function_tanh(pre_g, false);
              gate_o[j] = activation_function_sigmoid(pre_o, false);
              float c_new = gate_f[j] * c_prev[j] + gate_i[j] * gate_g[j];
              nn->lstm_cell[i][j] = c_new;
              tanh_c[j] = activation_function_tanh(c_new, false);
              nn->neuron[i][j] = gate_o[j] * tanh_c[j];
              nn->preact[i][j] = nn->neuron[i][j]; // no single "preact" applies here -- mirrored for consistency only, never read for this layer type
            }
          }
        }
        break;
      case LAYER_TYPE_GRU:
        // Gated Recurrent Unit Layer. Like LAYER_TYPE_LSTM, this processes
        // one timestep per call with state persisted across calls, but with
        // only ONE state vector -- nn->neuron[i], the hidden state h, same
        // as LAYER_TYPE_RNN -- and three gates instead of LSTM's four. This
        // layer's flat weight buffer has 3*hidden rows (see
        // quantized_layer_shape()): rows [0,hidden) are the reset gate's,
        // [hidden,2*hidden) the update gate's, [2*hidden,3*hidden) the
        // candidate gate's -- each row_len = row_len_in + hidden wide,
        // exactly like LAYER_TYPE_RNN's single gate. Reset/update use a
        // sigmoid; the candidate uses tanh, with its recurrent contribution
        // scaled by the reset gate *before* the bias is added:
        //   r = sigmoid(W_r x + U_r h_prev + b_r)
        //   z = sigmoid(W_z x + U_z h_prev + b_z)
        //   n = tanh(W_n x + r * (U_n h_prev) + b_n)
        //   h_new = (1 - z) * h_prev + z * n
        // (z close to 1 means "take the new candidate"; z close to 0 means
        // "keep the old state" -- the single update gate does the job LSTM
        // splits across separate input/forget gates.)
        //
        // nn->gru_cache[i] caches this timestep's previous hidden state and
        // every gate's activation (needed by nn_train()'s backward pass,
        // nn_gru_backward(), which runs after this function returns -- by
        // which point nn->neuron[i] already holds the NEW state) as five
        // width[i]-wide segments, in this order: hidden_prev, gate_r,
        // gate_z, gate_n, n_recur_raw (U_n h_prev, cached before the reset
        // gate multiplies it -- needed for the reset gate's own gradient).
        {
          const int row_len_in = (int)nn->width[i - 1];
          const int hidden = (int)nn->width[i];
          const int row_len = row_len_in + hidden;
          float *cache = nn->gru_cache[i];
          float *h_prev = cache + 0 * hidden;
          float *gate_r = cache + 1 * hidden;
          float *gate_z = cache + 2 * hidden;
          float *gate_n = cache + 3 * hidden;
          float *n_recur_raw = cache + 4 * hidden;
          memcpy(h_prev, nn->neuron[i], (size_t)hidden * sizeof(float));
          // The quantized/float branch is hoisted out per-layer (not
          // per-gate/per-weight), same rationale as the FC/OUTPUT, RNN, and
          // LSTM cases above.
          if (nn->quantized) {
            // 8-bit inputs and state (see nn_recurrent_int8()): each gate's
            // preacts first, into the cache where its activations go --
            // gate_r, gate_z, and gate_n are its three gates' rows, in
            // order -- with the candidate's recurrent part apart, in
            // n_recur_raw, for the reset gate to scale.
            nn_recurrent_int8(nn, i, h_prev, gate_r, 2 * hidden, n_recur_raw);
            for (j = 0; j < hidden; j++) {
              const float pre_r = gate_r[j], pre_z = gate_z[j], n_recur = n_recur_raw[j];
              gate_r[j] = activation_function_sigmoid(pre_r, false);
              gate_z[j] = activation_function_sigmoid(pre_z, false);
              const float pre_n = gate_n[j] + gate_r[j] * n_recur;
              gate_n[j] = activation_function_tanh(pre_n, false);
              float h_new = (1.0f - gate_z[j]) * h_prev[j] + gate_z[j] * gate_n[j];
              nn->neuron[i][j] = h_new;
              nn->preact[i][j] = h_new; // no single "preact" applies here -- mirrored for consistency only, never read for this layer type
            }
          } else {
            for (j = 0; j < hidden; j++) {
              float sums[4];
              nn_gru_sums(sums, nn->neuron[i - 1], row_len_in, h_prev, hidden, nn->weight[i] + (size_t)j * row_len,
                          (size_t)hidden * row_len);
              float pre_r = sums[0], pre_z = sums[1], pre_n = sums[2];
              const float n_recur = sums[3];
              pre_r += nn->bias[i][0 * hidden + j];
              pre_z += nn->bias[i][1 * hidden + j];
              gate_r[j] = activation_function_sigmoid(pre_r, false);
              gate_z[j] = activation_function_sigmoid(pre_z, false);
              n_recur_raw[j] = n_recur;
              pre_n += gate_r[j] * n_recur + nn->bias[i][2 * hidden + j];
              gate_n[j] = activation_function_tanh(pre_n, false);
              float h_new = (1.0f - gate_z[j]) * h_prev[j] + gate_z[j] * gate_n[j];
              nn->neuron[i][j] = h_new;
              nn->preact[i][j] = h_new; // no single "preact" applies here -- mirrored for consistency only, never read for this layer type
            }
          }
        }
        break;
      case LAYER_TYPE_INPUT:
      case LAYER_TYPE_NONE:
      default:
        // No operation for this layer
        break;
    }
  }
}

// Public functions

uint32_t nn_version(void)
{
  return ((uint32_t)NN_VERSION_MAJOR << 24) |
         ((uint32_t)NN_VERSION_MINOR << 16) |
         ((uint32_t)NN_VERSION_PATCH << 8) |
         (uint32_t)NN_VERSION_BUILD;
}

nn_t *nn_init(void)
{
  nn_t *nn = (nn_t *)malloc(sizeof(nn_t));
  if (nn == NULL)
    return NULL;
  // Mark as non-quantized by default
  nn->quantized = false;
  // Populate version from macros
  nn->version_major = NN_VERSION_MAJOR;
  nn->version_minor = NN_VERSION_MINOR;
  nn->version_patch = NN_VERSION_PATCH;
  nn->version_build = NN_VERSION_BUILD;
  nn->depth = 0;
  nn->layer_type = NULL;
  nn->width = NULL;
  nn->activation = NULL;
  nn->config = NULL;
  // Floats-only pointers are NULL initially
  nn->neuron = NULL;
  nn->loss = NULL;
  nn->preact = NULL;
  nn->weight = NULL;
  nn->weight_adj = NULL;
  nn->bias = NULL;
  // Quantization-related pointers start NULL
  nn->weight_quantized = NULL;
  nn->weight_scale = NULL;
  nn->weight_sum = NULL;
  nn->input_quantized = NULL;
  nn->pool_argmax = NULL;
  nn->dropout_scale = NULL;
  nn->dropout_mask_valid = NULL;
  nn->rnn_hidden_prev = NULL;
  nn->lstm_cell = NULL;
  nn->lstm_cache = NULL;
  nn->lstm_gate_grad = NULL;
  nn->gru_cache = NULL;
  nn->gru_gate_grad = NULL;
  // Optimizer defaults to plain SGD (value 0), matching this library's
  // original behavior exactly -- no persistent per-weight state, and the
  // hyperparameter fields/moment buffers below are simply unused until
  // nn_set_optimizer() selects something else.
  nn->optimizer = NN_OPTIMIZER_SGD;
  nn->optimizer_momentum = 0.0f;
  nn->optimizer_beta2 = 0.0f;
  nn->optimizer_epsilon = 0.0f;
  nn->adam_step = 0;
  nn->weight_moment1 = NULL;
  nn->weight_moment2 = NULL;
  nn->bias_moment1 = NULL;
  nn->bias_moment2 = NULL;
  nn->batch_size = 1;
  nn->batch_count = 0;
  nn->weight_grad_sum = NULL;
  nn->bias_grad_sum = NULL;
  nn->bptt_depth = 1;
  nn->bptt = NULL;
  nn->grad_clip = 0.0f;
  nn->activation_buffer = NULL;
  nn->conv_scratch = NULL;
  nn->conv_scratch_len = 0;
  nn->immutable = false;
  return nn;
}

// False only for a layer whose neuron[]/preact[] point into a model's shared
// activation_buffer (see its comment in nn.h) rather than at the layer's own
// allocations: every non-recurrent layer of a model loaded with
// nn_load_model_inplace(). Recurrent layers always own theirs, since their
// neuron[] is persistent state.
static bool nn_owns_activations(const nn_t *nn, int layer)
{
  return !nn->activation_buffer || nn_is_recurrent_layer_type(nn->layer_type[layer]);
}

void nn_free(nn_t *nn)
{
  if (nn == NULL)
    return;
  // Free weight and bias related arrays layer by layer (float side)
  // There are no weights/biases for layer 0, so start from layer 1.
  if (!nn->quantized) {
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      // weight/weight_adj are each one flat buffer per layer (or NULL for
      // POOL); free(NULL) is a no-op so this is safe uniformly across
      // every layer type. Except: for a model loaded with
      // nn_load_model_inplace(), weight[layer]/bias[layer] alias the
      // caller's buffer instead of being owned allocations -- freeing them
      // would be undefined behavior, so immutable gates those two.
      if (!nn->immutable) {
        free(nn->weight[layer]);
        free(nn->bias[layer]);
      }
      free(nn->weight_adj[layer]);
      free(nn->weight_scale[layer]);
      // Optimizer moment buffers: NULL (free() no-ops) unless
      // nn_set_optimizer() selected MOMENTUM/ADAM -- see their comment in nn.h.
      free(nn->weight_moment1[layer]);
      free(nn->weight_moment2[layer]);
      free(nn->bias_moment1[layer]);
      free(nn->bias_moment2[layer]);
      free(nn->config[layer]);
      if (nn_owns_activations(nn, layer)) {
        free(nn->neuron[layer]);
        free(nn->preact[layer]);
      }
      free(nn->loss[layer]);
    }
    free(nn->weight);
    free(nn->weight_adj);
    free(nn->weight_scale);
    free(nn->weight_moment1);
    free(nn->weight_moment2);
    free(nn->bias);
    free(nn->bias_moment1);
    free(nn->bias_moment2);
    free(nn->neuron);
    free(nn->loss);
    free(nn->preact);
    free(nn->layer_type);
    free(nn->width);
    free(nn->activation);
    // The loop above starts at layer 1. Layer 0 never keeps a config, but
    // the inplace loader reads one before rejecting it there.
    if (nn->config && nn->depth > 0)
      free(nn->config[0]);
    free(nn->config);
  }
  // Free quantized side arrays if allocated
  if (nn->quantized) {
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      // weight_quantized is one flat buffer per layer (or NULL for POOL);
      // free(NULL) is a no-op so this is safe uniformly. Guard the whole
      // group on the top-level pointer, though: a load failure part-way
      // through reading a quantized file can leave weight_quantized (and
      // its siblings) already torn down and NULLed by the caller, in which
      // case there's nothing left here to index into.
      // As above (float-side comment), weight_quantized[layer]/
      // weight_scale[layer]/bias[layer] alias the caller's buffer for a
      // model loaded with nn_load_model_inplace() and must not be freed.
      if (!nn->immutable) {
        if (nn->weight_quantized)
          free(nn->weight_quantized[layer]);
        if (nn->weight_scale)
          free(nn->weight_scale[layer]);
        if (nn->bias)
          free(nn->bias[layer]);
      }
      free(nn->config[layer]);
      if (nn_owns_activations(nn, layer)) {
        free(nn->neuron[layer]);
        free(nn->preact[layer]);
      }
      free(nn->loss[layer]);
    }
    free(nn->weight_quantized);
    free(nn->weight_scale);
    free(nn->bias);
    // A quantized model has no optimizer moment buffers (nn_quantize()
    // frees them), but one loaded from a file still has the per-layer
    // arrays nn_add_layer() allocated for them, every entry NULL.
    free_float_arrays(nn->weight_moment1, (int)nn->depth);
    free_float_arrays(nn->weight_moment2, (int)nn->depth);
    free_float_arrays(nn->bias_moment1, (int)nn->depth);
    free_float_arrays(nn->bias_moment2, (int)nn->depth);
    free(nn->neuron);
    free(nn->loss);
    free(nn->preact);
    free(nn->layer_type);
    free(nn->width);
    free(nn->activation);
    // The loop above starts at layer 1. Layer 0 never keeps a config, but
    // the inplace loader reads one before rejecting it there.
    if (nn->config && nn->depth > 0)
      free(nn->config[0]);
    free(nn->config);
  }
  nn_free_int8_state(nn->weight_sum, nn->input_quantized, (int)nn->depth);
  // Free the pooling argmax cache (independent of quantized state)
  if (nn->pool_argmax) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->pool_argmax[layer]);
    free(nn->pool_argmax);
  }
  // Free the dropout per-neuron scale cache (independent of quantized state,
  // same as pool_argmax above)
  if (nn->dropout_scale) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->dropout_scale[layer]);
    free(nn->dropout_scale);
  }
  // Flat, one-bool-per-layer (not nested like dropout_scale above) -- a
  // single free, no per-layer loop.
  free(nn->dropout_mask_valid);
  // Free the RNN previous-hidden-state cache (independent of quantized
  // state, same as pool_argmax/dropout_scale above)
  if (nn->rnn_hidden_prev) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->rnn_hidden_prev[layer]);
    free(nn->rnn_hidden_prev);
  }
  // Free the LSTM cell state and its backward-pass caches (independent of
  // quantized state, same as pool_argmax/dropout_scale/rnn_hidden_prev above)
  if (nn->lstm_cell) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->lstm_cell[layer]);
    free(nn->lstm_cell);
  }
  if (nn->lstm_cache) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->lstm_cache[layer]);
    free(nn->lstm_cache);
  }
  if (nn->lstm_gate_grad) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->lstm_gate_grad[layer]);
    free(nn->lstm_gate_grad);
  }
  // Free the GRU backward-pass caches (independent of quantized state, same
  // as the LSTM arrays above). GRU has no separate persistent-state array
  // of its own (unlike lstm_cell) -- its one state lives in neuron[] like RNN.
  if (nn->gru_cache) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->gru_cache[layer]);
    free(nn->gru_cache);
  }
  if (nn->gru_gate_grad) {
    for (int layer = 1; layer < (int)nn->depth; layer++)
      free(nn->gru_gate_grad[layer]);
    free(nn->gru_gate_grad);
  }
  nn_batch_free(nn);
  nn_bptt_free(nn);
  free(nn->activation_buffer);
  free(nn->conv_scratch);
  free(nn);
}

nn_error_t nn_add_layer(nn_t *nn, layer_type_t layer_type, int width, int activation, void *config)
{
  cnn_t *cnn = NULL;
  pool_t *pool = NULL;
  int out_w = 0, out_h = 0; // CNN/POOL output spatial dims, computed once below

  // Validate everything before mutating `nn` at all, so a rejected call
  // leaves the network completely unchanged (in particular, still safe to
  // keep using or to nn_free()).
  if (nn->immutable) {
    // nn_free() doesn't free the weights of a model loaded with
    // nn_load_model_inplace() (they alias the caller's buffer), so a new
    // layer's would leak.
    return NN_ERROR_READ_ONLY_MODEL;
  }
  if (nn->quantized) {
    // A new layer is built with float weights, which a quantized model has
    // nowhere to keep (and nn_free() wouldn't free).
    fprintf(stderr, "nn_add_layer: cannot add a layer to a quantized model; dequantize it first\n");
    return NN_ERROR_INVALID_ARGUMENT;
  }
  nn_error_t type_err = nn_check_layer_types((uint32_t)layer_type, (uint32_t)activation);
  if (type_err != NN_ERROR_NONE) {
    if (type_err == NN_ERROR_UNSUPPORTED_LAYER)
      fprintf(stderr, "nn_add_layer: unsupported layer type %d\n", (int)layer_type);
    else if (activation == ACTIVATION_FUNCTION_TYPE_SOFTMAX)
      fprintf(stderr, "nn_add_layer: SOFTMAX activation is only valid on LAYER_TYPE_OUTPUT (got layer_type=%d)\n", (int)layer_type);
    else if (activation == ACTIVATION_FUNCTION_TYPE_NONE)
      fprintf(stderr, "nn_add_layer: layer type %d can't take activation NONE: it would output 0 and never learn "
                      "(for a pass-through, use LINEAR)\n", (int)layer_type);
    else
      fprintf(stderr, "nn_add_layer: unsupported activation %d\n", activation);
    return type_err;
  }
  uint32_t layer_width;
  nn_error_t shape_err = nn_check_layer_shape((uint32_t)layer_type, width, config, nn->depth > 0,
                                              nn->depth > 0 ? nn->width[nn->depth - 1] : 0, "nn_add_layer",
                                              &layer_width, &out_w, &out_h);
  if (shape_err != NN_ERROR_NONE)
    return shape_err;
  // Grow every per-layer array by one slot, zeroed (NULL, 0, or false),
  // BEFORE touching nn->depth: if any realloc fails, nn->depth still
  // matches every array's valid contents, so the model is unchanged (some
  // arrays just have a spare slot) and still safe to use or nn_free().
  // NN_GROW_LAYER_ARRAY returns NN_ERROR_OUT_OF_MEMORY itself on failure,
  // and only reassigns the array on success, so nothing leaks.
  const uint32_t new_depth = nn->depth + 1;
#define NN_GROW_LAYER_ARRAY(array, count) \
  do { \
    void *grown_ = realloc((array), (size_t)(count) * sizeof(*(array))); \
    if (grown_ == NULL) \
      return NN_ERROR_OUT_OF_MEMORY; \
    (array) = grown_; \
    memset(&(array)[(count) - 1], 0, sizeof(*(array))); \
  } while (0)
  NN_GROW_LAYER_ARRAY(nn->layer_type, new_depth);
  NN_GROW_LAYER_ARRAY(nn->width, new_depth);
  NN_GROW_LAYER_ARRAY(nn->activation, new_depth);
  NN_GROW_LAYER_ARRAY(nn->config, new_depth);
  NN_GROW_LAYER_ARRAY(nn->neuron, new_depth);
  NN_GROW_LAYER_ARRAY(nn->loss, new_depth);
  NN_GROW_LAYER_ARRAY(nn->preact, new_depth);
  NN_GROW_LAYER_ARRAY(nn->weight, new_depth);
  NN_GROW_LAYER_ARRAY(nn->weight_adj, new_depth);
  NN_GROW_LAYER_ARRAY(nn->weight_scale, new_depth);
  NN_GROW_LAYER_ARRAY(nn->bias, new_depth);
  NN_GROW_LAYER_ARRAY(nn->pool_argmax, new_depth);
  NN_GROW_LAYER_ARRAY(nn->dropout_scale, new_depth);
  NN_GROW_LAYER_ARRAY(nn->dropout_mask_valid, new_depth);
  NN_GROW_LAYER_ARRAY(nn->rnn_hidden_prev, new_depth);
  NN_GROW_LAYER_ARRAY(nn->lstm_cell, new_depth);
  NN_GROW_LAYER_ARRAY(nn->lstm_cache, new_depth);
  NN_GROW_LAYER_ARRAY(nn->lstm_gate_grad, new_depth);
  NN_GROW_LAYER_ARRAY(nn->gru_cache, new_depth);
  NN_GROW_LAYER_ARRAY(nn->gru_gate_grad, new_depth);
  NN_GROW_LAYER_ARRAY(nn->weight_moment1, new_depth);
  NN_GROW_LAYER_ARRAY(nn->weight_moment2, new_depth);
  NN_GROW_LAYER_ARRAY(nn->bias_moment1, new_depth);
  NN_GROW_LAYER_ARRAY(nn->bias_moment2, new_depth);
#undef NN_GROW_LAYER_ARRAY
  // The mini-batch sums are shaped to the old layer list (see batch_size's
  // comment in nn.h); drop them, and nn_train() reallocates to match. The
  // same goes for any backpropagation-through-time history.
  nn_batch_free(nn);
  nn_bptt_free(nn);
  // From here on the new layer counts. Every one of its slots starts zeroed,
  // so if an allocation below fails, out_of_memory: frees whatever this
  // layer got and drops it again, leaving the model as it was.
  nn->depth = new_depth;
  // nn->depth - 1 is the index of the new layer that we are adding
  nn->layer_type[nn->depth - 1] = (uint8_t)layer_type;
  // Given directly, or implied by a CNN/POOL/DROPOUT config -- see
  // nn_check_layer_shape(), which also computed out_w/out_h above.
  nn->width[nn->depth - 1] = layer_width;
  nn->activation[nn->depth - 1] = (uint8_t)activation;
  if (layer_type == LAYER_TYPE_CNN)
    cnn = (cnn_t *)config;
  else if (layer_type == LAYER_TYPE_POOL)
    pool = (pool_t *)config;
  if (layer_type == LAYER_TYPE_CNN) {
    nn->config[nn->depth - 1] = (void *)malloc(sizeof(cnn_t));
    if (nn->config[nn->depth - 1] == NULL)
      goto out_of_memory;
    // Copy the CNN configuration
    memcpy(nn->config[nn->depth - 1], config, sizeof(cnn_t));
    // Cache the output dims so nn_conv2d() and nn_train() never need to
    // re-derive them via division on every sample/epoch.
    ((cnn_t *)nn->config[nn->depth - 1])->out_w = (uint16_t)out_w;
    ((cnn_t *)nn->config[nn->depth - 1])->out_h = (uint16_t)out_h;
  } else if (layer_type == LAYER_TYPE_POOL) {
    nn->config[nn->depth - 1] = (void *)malloc(sizeof(pool_t));
    if (nn->config[nn->depth - 1] == NULL)
      goto out_of_memory;
    // Copy the pooling configuration
    memcpy(nn->config[nn->depth - 1], config, sizeof(pool_t));
    // Cache the output dims for the same reason as the CNN case above.
    ((pool_t *)nn->config[nn->depth - 1])->out_w = (uint16_t)out_w;
    ((pool_t *)nn->config[nn->depth - 1])->out_h = (uint16_t)out_h;
  } else if (layer_type == LAYER_TYPE_DROPOUT) {
    nn->config[nn->depth - 1] = (void *)malloc(sizeof(dropout_t));
    if (nn->config[nn->depth - 1] == NULL)
      goto out_of_memory;
    // Copy the dropout configuration (no output dims to cache -- width was
    // already derived directly from the previous layer above).
    memcpy(nn->config[nn->depth - 1], config, sizeof(dropout_t));
  }
  // For layer 0, we do not allocate neuron/loss/preact (input is provided externally)
  if (nn->depth > 1) {
    nn->neuron[nn->depth - 1] = (float *)malloc(nn->width[nn->depth - 1] * sizeof(float));
    if (nn->neuron[nn->depth - 1] == NULL)
      goto out_of_memory;
    nn->loss[nn->depth - 1] = (float *)malloc(nn->width[nn->depth - 1] * sizeof(float));
    if (nn->loss[nn->depth - 1] == NULL)
      goto out_of_memory;
    nn->preact[nn->depth - 1] = (float *)malloc(nn->width[nn->depth - 1] * sizeof(float));
    if (nn->preact[nn->depth - 1] == NULL)
      goto out_of_memory;
    if (layer_type == LAYER_TYPE_POOL || layer_type == LAYER_TYPE_DROPOUT) {
      // Pooling and dropout both have no learnable parameters
      nn->weight[nn->depth - 1] = NULL;
      nn->weight_adj[nn->depth - 1] = NULL;
      nn->weight_scale[nn->depth - 1] = NULL;
      nn->bias[nn->depth - 1] = NULL;
      if (layer_type == LAYER_TYPE_POOL) {
        // MIN/MAX pooling need to remember which input position "won" each
        // output, so backprop can route the gradient to only that position.
        if (pool->pooling_type == POOLING_TYPE_MAX || pool->pooling_type == POOLING_TYPE_MIN) {
          nn->pool_argmax[nn->depth - 1] = (int *)malloc(nn->width[nn->depth - 1] * sizeof(int));
          if (nn->pool_argmax[nn->depth - 1] == NULL)
            goto out_of_memory;
        }
      } else {
        // DROPOUT: nn_dropout_forward() fills this in on every training
        // forward pass with the per-neuron scale it applied (0 or
        // 1/(1-rate)), so nn_dropout_backward() can route the gradient the
        // same way. Allocated here (not lazily) so a later OOM can't happen
        // mid-training; unused (never populated or read) for a model that's
        // only ever run through nn_predict()/nn_error().
        nn->dropout_scale[nn->depth - 1] = (float *)malloc(nn->width[nn->depth - 1] * sizeof(float));
        if (nn->dropout_scale[nn->depth - 1] == NULL)
          goto out_of_memory;
      }
    } else {
      // CNN, FC, OUTPUT, and RNN layers all store weight/weight_adj as one
      // flat, row-major buffer of rows*row_len elements: a "row" is a kernel
      // for CNN layers (row_len = kernel_h * kernel_w, one bias per output
      // channel), a neuron for FC/OUTPUT layers (row_len = previous layer's
      // width, one bias per neuron), or a neuron for RNN layers (row_len =
      // previous layer's width + this layer's own width, one bias per
      // neuron) -- see quantized_layer_shape().
      int rows, row_len, bias_count;
      quantized_layer_shape(nn, nn->depth - 1, &rows, &row_len, &bias_count);
      float range;
      if (layer_type == LAYER_TYPE_CNN) {
        // Xavier (Glorot) initialisation: fan_in/fan_out count every
        // connection a kernel weight participates in, i.e. across all
        // input/output channels, not just its own row_len.
        range = sqrtf(6.0f / (float)(cnn->in_channels * row_len + cnn->out_channels * row_len));
      } else {
        // Xavier (Glorot) initialization
        range = sqrtf(6.0f / (float)(rows + row_len));
      }
      nn->weight[nn->depth - 1] = (float *)malloc((size_t)rows * row_len * sizeof(float));
      const bool uses_adj = nn_layer_uses_weight_adj(layer_type);
      nn->weight_adj[nn->depth - 1] = uses_adj ? (float *)calloc((size_t)rows * row_len, sizeof(float)) : NULL;
      nn->weight_scale[nn->depth - 1] = (float *)malloc((size_t)rows * sizeof(float));
      nn->bias[nn->depth - 1] = (float *)malloc((size_t)bias_count * sizeof(float));
      if (!nn->weight[nn->depth - 1] || (uses_adj && !nn->weight_adj[nn->depth - 1]) || !nn->weight_scale[nn->depth - 1] || !nn->bias[nn->depth - 1])
        goto out_of_memory;
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < row_len; ++c)
          nn->weight[nn->depth - 1][r * row_len + c] = range * 2.0f * ((rand() / (float)RAND_MAX) - 0.5f);
        nn->weight_scale[nn->depth - 1][r] = 0.0f; /* filled during quantise */
      }
      for (int b = 0; b < bias_count; ++b)
        nn->bias[nn->depth - 1][b] = 0.0f;
      if (layer_type == LAYER_TYPE_RNN) {
        // nn->neuron[nn->depth - 1] (malloc'd, not zeroed, just above) IS
        // this layer's hidden state -- it must start at all-zeros so the
        // very first timestep's recurrent dot product (forward_propagation()'s
        // LAYER_TYPE_RNN case) reads a defined "no history yet" state
        // instead of uninitialized memory. nn_reset_state() re-zeros this
        // the same way to start a new sequence later.
        memset(nn->neuron[nn->depth - 1], 0, (size_t)bias_count * sizeof(float));
        // Cache of this layer's hidden state from just before the most
        // recent forward pass overwrote it -- see forward_propagation()'s
        // LAYER_TYPE_RNN case and nn_train()'s recurrent weight_adj
        // computation.
        nn->rnn_hidden_prev[nn->depth - 1] = (float *)malloc((size_t)bias_count * sizeof(float));
        if (nn->rnn_hidden_prev[nn->depth - 1] == NULL)
          goto out_of_memory;
      } else if (layer_type == LAYER_TYPE_LSTM) {
        // bias_count == 4 * hidden here (see quantized_layer_shape()); the
        // actual per-gate hidden width is nn->width[nn->depth - 1].
        const int hidden = (int)nn->width[nn->depth - 1];
        // neuron[nn->depth-1] doubles as this layer's hidden state h (same
        // as RNN, and for the same reason) and must start at all-zeros.
        memset(nn->neuron[nn->depth - 1], 0, (size_t)hidden * sizeof(float));
        // The cell state c, this layer's second (longer-lived) piece of
        // persistent memory -- also starts at all-zeros. nn_reset_state()
        // re-zeros both this and neuron[] to start a new sequence.
        nn->lstm_cell[nn->depth - 1] = (float *)malloc((size_t)hidden * sizeof(float));
        if (nn->lstm_cell[nn->depth - 1] == NULL)
          goto out_of_memory;
        memset(nn->lstm_cell[nn->depth - 1], 0, (size_t)hidden * sizeof(float));
        // Cache of this timestep's previous cell/hidden state and every
        // gate's activation, for nn_train()'s backward pass -- see its
        // layout comment where lstm_cache is declared in nn.h.
        nn->lstm_cache[nn->depth - 1] = (float *)malloc(7 * (size_t)hidden * sizeof(float));
        if (nn->lstm_cache[nn->depth - 1] == NULL)
          goto out_of_memory;
        // Backward-pass output: each of the four gates' preact-space
        // gradient, one width[nn->depth-1]-wide segment per gate (see
        // nn_lstm_backward()).
        nn->lstm_gate_grad[nn->depth - 1] = (float *)malloc(4 * (size_t)hidden * sizeof(float));
        if (nn->lstm_gate_grad[nn->depth - 1] == NULL)
          goto out_of_memory;
      } else if (layer_type == LAYER_TYPE_GRU) {
        // bias_count == 3 * hidden here (see quantized_layer_shape()); the
        // actual per-gate hidden width is nn->width[nn->depth - 1].
        const int hidden = (int)nn->width[nn->depth - 1];
        // neuron[nn->depth-1] doubles as this layer's hidden state h (same
        // as RNN/LSTM, and for the same reason) and must start at all-zeros.
        // Unlike LSTM, GRU has no second persistent-state array -- just this.
        memset(nn->neuron[nn->depth - 1], 0, (size_t)hidden * sizeof(float));
        // Cache of this timestep's previous hidden state and every gate's
        // activation, for nn_train()'s backward pass -- see its layout
        // comment where gru_cache is declared in nn.h.
        nn->gru_cache[nn->depth - 1] = (float *)malloc(5 * (size_t)hidden * sizeof(float));
        if (nn->gru_cache[nn->depth - 1] == NULL)
          goto out_of_memory;
        // Backward-pass output: each of the three gates' preact-space
        // gradient, one width[nn->depth-1]-wide segment per gate (see
        // nn_gru_backward()).
        nn->gru_gate_grad[nn->depth - 1] = (float *)malloc(3 * (size_t)hidden * sizeof(float));
        if (nn->gru_gate_grad[nn->depth - 1] == NULL)
          goto out_of_memory;
      }
    }
  }
  // If an optimizer needing persistent per-weight state was already
  // selected (nn_set_optimizer() called before this layer was added), give
  // the new layer its own moment buffers too -- see
  // nn_optimizer_alloc_layer()'s comment. A no-op under NN_OPTIMIZER_SGD
  // (the default), and only runs at model-construction time, never inside
  // the hot training/inference path. Layer 0 (the INPUT layer) never has
  // weights of its own -- quantized_layer_shape() assumes a previous layer
  // exists, so this is skipped for it the same way weight/weight_adj/bias
  // themselves are above.
  if (nn->depth > 1 && !nn_optimizer_alloc_layer(nn, (int)nn->depth - 1))
    goto out_of_memory;
  return NN_ERROR_NONE;
out_of_memory:
  // Undo this call: free everything the new layer got (every slot started
  // zeroed, and free(NULL) is a no-op) and drop it from the model.
  {
    const int L = (int)nn->depth - 1;
    free(nn->config[L]);
    free(nn->neuron[L]);
    free(nn->loss[L]);
    free(nn->preact[L]);
    free(nn->weight[L]);
    free(nn->weight_adj[L]);
    free(nn->weight_scale[L]);
    free(nn->bias[L]);
    free(nn->pool_argmax[L]);
    free(nn->dropout_scale[L]);
    free(nn->rnn_hidden_prev[L]);
    free(nn->lstm_cell[L]);
    free(nn->lstm_cache[L]);
    free(nn->lstm_gate_grad[L]);
    free(nn->gru_cache[L]);
    free(nn->gru_gate_grad[L]);
    free(nn->weight_moment1[L]);
    free(nn->weight_moment2[L]);
    free(nn->bias_moment1[L]);
    free(nn->bias_moment2[L]);
    nn->config[L] = NULL;
    nn->neuron[L] = nn->loss[L] = nn->preact[L] = NULL;
    nn->weight[L] = nn->weight_adj[L] = nn->weight_scale[L] = nn->bias[L] = NULL;
    nn->pool_argmax[L] = NULL;
    nn->dropout_scale[L] = nn->rnn_hidden_prev[L] = NULL;
    nn->lstm_cell[L] = nn->lstm_cache[L] = nn->lstm_gate_grad[L] = NULL;
    nn->gru_cache[L] = nn->gru_gate_grad[L] = NULL;
    nn->weight_moment1[L] = nn->weight_moment2[L] = nn->bias_moment1[L] = nn->bias_moment2[L] = NULL;
    nn->depth = (uint32_t)L;
  }
  return NN_ERROR_OUT_OF_MEMORY;
}

// Returns the total error of the network given a set of inputs and target outputs
float nn_error(nn_t *nn, float *inputs, float *targets)
{
  int i, j;
  float err = 0.0f;

  // Layer 0's neuron pointers simply reference the input array
  nn->neuron[0] = inputs;
  // training=false: any DROPOUT layer is a pass-through here, so nn_error()
  // reports a stable, reproducible figure (e.g. for validation/test error)
  // rather than one perturbed by dropout's per-call randomness.
  forward_propagation(nn, false);
  // Sum error on the final (output) layer: cross-entropy if this network
  // uses a softmax output (see the comment on ACTIVATION_FUNCTION_TYPE_SOFTMAX
  // in nn.h -- softmax and MSE are not a matched pair), MSE otherwise.
  i = (int)nn->depth - 1;
  if (nn->activation[i] == ACTIVATION_FUNCTION_TYPE_SOFTMAX) {
    for (j = 0; j < (int)nn->width[i]; j++) {
      err += cross_entropy_term(targets[j], nn->neuron[i][j]);
    }
  } else {
    for (j = 0; j < (int)nn->width[i]; j++) {
      err += error(targets[j], nn->neuron[i][j]);
    }
  }
  return err;
}

// Trains a nn with a given input and target output at a specified learning
// rate. The rate (or step size) controls how far in the search space to move
// against the gradient in each iteration of the algorithm. A quantized model
// is dequantized first (and stays dequantized). On success, stores the
// error between the target and the network's output, from before this
// step's update, in *loss (if loss isn't NULL) and returns NN_ERROR_NONE.
// Otherwise returns why it didn't train, prints it to stderr, and leaves
// *loss unchanged: NN_ERROR_READ_ONLY_MODEL for a model
// nn_load_model_inplace() aliases into its buffer,
// NN_ERROR_UNSUPPORTED_LAYER for an LSTM or GRU output layer, or
// NN_ERROR_OUT_OF_MEMORY.
nn_error_t nn_train_checked(nn_t *nn, float *inputs, float *targets, float rate, float *loss)
{
  float sum;
  int i, j, k;
  float err;

  if (nn->immutable) {
    // A model loaded with nn_load_model_inplace() has its weights aliased
    // into the caller's (typically flash-resident, read-only) buffer --
    // there is nothing writable here for gradient descent to update.
    fprintf(stderr, "nn_train: cannot train a read-only, flash-resident model loaded with nn_load_model_inplace()\n");
    return NN_ERROR_READ_ONLY_MODEL;
  }
  // The backward pass below runs an LSTM or GRU layer's gates
  // (nn_lstm_backward()/nn_gru_backward()) only for the layers before the
  // output layer, so as the output layer one would have its weights
  // updated from a gate gradient that was never computed. nn_predict()
  // runs such a model correctly; only training is refused.
  const uint8_t last_type = nn->layer_type[nn->depth - 1];
  if (last_type == LAYER_TYPE_LSTM || last_type == LAYER_TYPE_GRU) {
    fprintf(stderr, "nn_train: cannot train a model whose output layer is an LSTM or GRU; follow it with an FC or OUTPUT layer\n");
    return NN_ERROR_UNSUPPORTED_LAYER;
  }
  if (nn->quantized) {
    // Cannot train a quantized network, so convert to a floating point model first.
    nn_error_t e = nn_dequantize(nn);
    if (e != NN_ERROR_NONE) {
      fprintf(stderr, "nn_train: out of memory dequantizing the model for training\n");
      return e;
    }
  }
  if (nn->batch_size > 1 && !nn->weight_grad_sum && !nn_batch_alloc(nn)) {
    fprintf(stderr, "nn_train: out of memory allocating mini-batch gradient sums\n");
    return NN_ERROR_OUT_OF_MEMORY;
  }
  if (nn->bptt_depth > 1 && !nn->bptt && nn_has_recurrent_layer(nn) && !nn_bptt_alloc(nn)) {
    fprintf(stderr, "nn_train: out of memory allocating backpropagation-through-time history\n");
    return NN_ERROR_OUT_OF_MEMORY;
  }
  nn->neuron[0] = inputs;
  // training=true: any DROPOUT layer actually drops/scales units here (see
  // forward_propagation()).
  forward_propagation(nn, true);
  // Capture this sample's pre-update error now, while neuron[] still reflects
  // the forward pass above. This is the conventional "training loss" and lets
  // us avoid a second, redundant forward_propagation() call at the end of
  // this function (nn->neuron[] is not touched again until the next forward
  // pass, so this is equivalent to what a trailing nn_error() call would have
  // computed from the pre-update weights -- except for the contribution of
  // any DROPOUT layer, which nn_error() always runs as a pass-through).
  i = (int)nn->depth - 1;
  err = 0.0f;
  const bool softmax_output = (nn->activation[i] == ACTIVATION_FUNCTION_TYPE_SOFTMAX);
  if (softmax_output) {
    for (j = 0; j < (int)nn->width[i]; j++) {
      err += cross_entropy_term(targets[j], nn->neuron[i][j]);
    }
  } else {
    for (j = 0; j < (int)nn->width[i]; j++) {
      err += error(targets[j], nn->neuron[i][j]);
    }
  }
  // Perform back propagation using gradient descent, which is an optimization
  // algorithm that follows the negative gradient of the objective function to
  // find the minimum of the function. Start at the output layer, and work
  // backward toward the input layer, adjusting weights along the way. Calculate
  // the error aka loss aka delta at the output.
  // Compute output layer loss. This must include the output layer's own
  // activation derivative here (not later), so that loss[] always
  // uniformly represents -dE/d(preact) at every layer -- the propagation
  // step below then never needs to re-derive a layer's own derivative from
  // its neighbor's loss.
  if (softmax_output) {
    // Softmax + cross-entropy: the two Jacobians (softmax's own, and
    // cross-entropy's derivative w.r.t. softmax's output) cancel into this
    // simple difference -- see the comment on ACTIVATION_FUNCTION_TYPE_SOFTMAX
    // in nn.h. There is no separate activation-derivative factor to apply
    // here (unlike every other activation below): softmax's true derivative
    // is a full cross-neuron Jacobian, not a per-neuron scalar, so
    // activation_function[...](preact, true) cannot represent it anyway.
    for (j = 0; j < (int)nn->width[i]; j++) {
      nn->loss[i][j] = error_derivative(targets[j], nn->neuron[i][j]);
    }
  } else {
    for (j = 0; j < (int)nn->width[i]; j++) {
      nn->loss[i][j] = error_derivative(targets[j], nn->neuron[i][j]);
    }
    nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
  }
  // Backpropagate loss into earlier layers
  for (i = nn->depth - 2; i > 0; i--) {
    if (nn->layer_type[i] == LAYER_TYPE_LSTM) {
      // An LSTM layer's own backward pass (nn_lstm_backward()) needs
      // dL/dh_t -- the raw gradient flowing in from layer i+1 -- routed
      // through its four internal gates instead of the generic
      // "* activation_derivative(preact[i][j])" multiply every branch
      // below finishes with (an LSTM's output is not a scalar function of
      // one preact per neuron the way every other layer type's is -- see
      // nn_lstm_backward()'s comment). So: gather that raw gradient first,
      // using the exact same per-(layer_type[i+1]) rules as the branches
      // below, just without their trailing activation-derivative multiply,
      // then hand it to nn_lstm_backward() instead.
      //
      // nn->loss[i] is repurposed here as scratch space for that gathered
      // gradient -- for an LSTM layer, it never holds a per-neuron loss
      // value the way it does for every other layer type;
      // nn->lstm_gate_grad[i] (computed by nn_lstm_backward() below) takes
      // over that role for the bias/weight-adjustment loops further down.
      float *dh = nn->loss[i];
      if (nn->layer_type[i + 1] == LAYER_TYPE_POOL) {
        memset(dh, 0, nn->width[i] * sizeof(float));
        nn_pool_backward(nn, i + 1, dh);
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_CNN) {
        memset(dh, 0, nn->width[i] * sizeof(float));
        nn_conv_backward(nn, i + 1, dh);
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_DROPOUT) {
        memset(dh, 0, nn->width[i] * sizeof(float));
        nn_dropout_backward(nn, i + 1, dh);
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_RNN) {
        const int row_len = (int)nn->width[i] + (int)nn->width[i + 1];
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < (int)nn->width[i + 1]; k++)
            sum += nn->loss[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_LSTM) {
        const int hidden_next = (int)nn->width[i + 1];
        const int row_len = (int)nn->width[i] + hidden_next;
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < 4 * hidden_next; k++)
            sum += nn->lstm_gate_grad[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_GRU) {
        const int hidden_next = (int)nn->width[i + 1];
        const int row_len = (int)nn->width[i] + hidden_next;
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < 3 * hidden_next; k++)
            sum += nn->gru_gate_grad[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      } else {
        const int row_len = (int)nn->width[i];
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < (int)nn->width[i + 1]; k++)
            sum += nn->loss[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      }
      nn_lstm_backward(nn, i, dh);
    } else if (nn->layer_type[i] == LAYER_TYPE_GRU) {
      // Same idea as the LSTM-owning branch just above (see its comment for
      // the full rationale): gather dL/dh_t using the same per-(next-layer-
      // type) rules, without any trailing activation-derivative multiply,
      // then hand it to nn_gru_backward() instead. nn->loss[i] is reused as
      // scratch space the same way.
      float *dh = nn->loss[i];
      if (nn->layer_type[i + 1] == LAYER_TYPE_POOL) {
        memset(dh, 0, nn->width[i] * sizeof(float));
        nn_pool_backward(nn, i + 1, dh);
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_CNN) {
        memset(dh, 0, nn->width[i] * sizeof(float));
        nn_conv_backward(nn, i + 1, dh);
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_DROPOUT) {
        memset(dh, 0, nn->width[i] * sizeof(float));
        nn_dropout_backward(nn, i + 1, dh);
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_RNN) {
        const int row_len = (int)nn->width[i] + (int)nn->width[i + 1];
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < (int)nn->width[i + 1]; k++)
            sum += nn->loss[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_LSTM) {
        const int hidden_next = (int)nn->width[i + 1];
        const int row_len = (int)nn->width[i] + hidden_next;
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < 4 * hidden_next; k++)
            sum += nn->lstm_gate_grad[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      } else if (nn->layer_type[i + 1] == LAYER_TYPE_GRU) {
        const int hidden_next = (int)nn->width[i + 1];
        const int row_len = (int)nn->width[i] + hidden_next;
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < 3 * hidden_next; k++)
            sum += nn->gru_gate_grad[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      } else {
        const int row_len = (int)nn->width[i];
        for (j = 0; j < (int)nn->width[i]; j++) {
          sum = 0.0f;
          for (k = 0; k < (int)nn->width[i + 1]; k++)
            sum += nn->loss[i + 1][k] * nn->weight[i + 1][k * row_len + j];
          dh[j] = sum;
        }
      }
      nn_gru_backward(nn, i, dh);
    } else if (nn->layer_type[i + 1] == LAYER_TYPE_POOL) {
      // Pooling has no weight matrix -- route/distribute the gradient
      // directly according to the pooling type instead of the generic
      // weighted-sum formula below. Accumulate routed gradients straight
      // into loss[i] (zeroed first), then apply layer i's own activation
      // derivative in place, same as the generic case does.
      memset(nn->loss[i], 0, nn->width[i] * sizeof(float));
      nn_pool_backward(nn, i + 1, nn->loss[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    } else if (nn->layer_type[i + 1] == LAYER_TYPE_CNN) {
      // Same idea as the POOL case above, but routed through the CNN
      // layer's kernels (nn_conv_backward()) instead of a pooling rule --
      // the generic weighted-sum formula below assumes a flat FC-style
      // weight matrix, which a CNN layer's weight buffer is not.
      memset(nn->loss[i], 0, nn->width[i] * sizeof(float));
      nn_conv_backward(nn, i + 1, nn->loss[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    } else if (nn->layer_type[i + 1] == LAYER_TYPE_DROPOUT) {
      // Same idea again: a DROPOUT layer has no weight matrix (it's a
      // same-width pass-through), so the generic weighted-sum formula below
      // does not apply -- route through nn_dropout_backward() instead,
      // which re-applies the same per-neuron scale the forward pass used.
      memset(nn->loss[i], 0, nn->width[i] * sizeof(float));
      nn_dropout_backward(nn, i + 1, nn->loss[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    } else if (nn->layer_type[i + 1] == LAYER_TYPE_RNN) {
      // An RNN layer's flat weight buffer has a row per its own neuron, but
      // (unlike the plain FC/OUTPUT case below) each row is row_len =
      // width[i] + width[i+1] wide: the first width[i] columns are the
      // input-to-hidden weights against OUR neurons (what we need here),
      // and the remaining width[i+1] columns are that layer's own
      // recurrent/hidden-to-hidden weights, applied against ITS previous
      // hidden state -- not ours. Only the input-to-hidden columns
      // contribute to our loss; the recurrent columns are deliberately
      // skipped (truncated BPTT depth 1 -- see LAYER_TYPE_RNN's comment in
      // nn.h and forward_propagation()'s LAYER_TYPE_RNN case).
      const int row_len = (int)nn->width[i] + (int)nn->width[i + 1];
      nn_loss_back(nn->loss[i], nn->loss[i + 1], nn->weight[i + 1], (int)nn->width[i + 1], row_len,
                   (int)nn->width[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    } else if (nn->layer_type[i + 1] == LAYER_TYPE_LSTM) {
      // Same idea as the RNN-next-layer case above, but layer i+1's flat
      // weight buffer has 4*width[i+1] rows (one per gate per hidden unit
      // -- see quantized_layer_shape()) and its gate gradients live in
      // lstm_gate_grad[i+1], not loss[i+1]. Only the input-to-hidden
      // columns of each of the four gates' rows contribute to our loss;
      // the recurrent columns are deliberately skipped, same rationale as
      // the RNN case (truncated BPTT depth 1).
      const int hidden_next = (int)nn->width[i + 1];
      const int row_len = (int)nn->width[i] + hidden_next;
      nn_loss_back(nn->loss[i], nn->lstm_gate_grad[i + 1], nn->weight[i + 1], 4 * hidden_next, row_len,
                   (int)nn->width[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    } else if (nn->layer_type[i + 1] == LAYER_TYPE_GRU) {
      // Same idea as the LSTM-next-layer case above, but layer i+1's flat
      // weight buffer has 3*width[i+1] rows (one per gate per hidden unit
      // -- see quantized_layer_shape()) and its gate gradients live in
      // gru_gate_grad[i+1], not loss[i+1]. Only the input-to-hidden columns
      // of each of the three gates' rows contribute to our loss; the
      // recurrent columns are deliberately skipped, same rationale as the
      // RNN/LSTM cases (truncated BPTT depth 1).
      const int hidden_next = (int)nn->width[i + 1];
      const int row_len = (int)nn->width[i] + hidden_next;
      nn_loss_back(nn->loss[i], nn->gru_gate_grad[i + 1], nn->weight[i + 1], 3 * hidden_next, row_len,
                   (int)nn->width[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    } else {
      // Layer i+1's flat weight buffer has a row per its own neuron, each
      // row_len = width[i] wide (its previous layer's width, i.e. ours).
      // loss[i+1] already has layer i+1's own activation derivative baked
      // in (it was applied when loss[i+1] was computed, whether at
      // output-layer init above or in this same branch one recursion level
      // up) -- do not re-apply it here. The chain rule does call for our
      // own derivative, applied straight after.
      const int row_len = (int)nn->width[i];
      nn_loss_back(nn->loss[i], nn->loss[i + 1], nn->weight[i + 1], (int)nn->width[i + 1], row_len,
                   (int)nn->width[i]);
      nn_activate_derivative(nn->activation[i], nn->preact[i], nn->loss[i], (int)nn->width[i]);
    }
  }
  // Backpropagation through time, under nn_set_bptt_depth(): each
  // recurrent layer's earlier-timestep gradient contributions, added to
  // its bias and weight gradients below.
  if (nn->bptt) {
    for (i = 1; i < (int)nn->depth; i++)
      if (nn->bptt[i])
        nn_bptt_backward(nn, i);
  }
  // Adam's step counter: one increment per weight update, shared across
  // every layer's update within it (see its comment in nn.h) -- here, per
  // nn_train() call, unless mini-batching, where nn_batch_apply() bumps it
  // once per batch instead. Only ever read back under NN_OPTIMIZER_ADAM.
  if (nn->batch_size <= 1)
    nn->adam_step++;
  // Calculate the weight adjustments. Note that their update is delayed until
  // after full backprop traversal. The weights cannot be updated while
  // back-propagating, because back propagating each layer depends on the next
  // layer's weights. So we save the weight adjustments in a temporary array and
  // apply them all at once later.
  // Compute weight adjustments (store in weight_adj)
  for (i = (int)nn->depth - 1; i > 0; i--) {
    if (nn->layer_type[i] == LAYER_TYPE_CNN) {
      // Convolution gradient
      cnn_t *cnn = nn->config[i];
      int in_c   = cnn->in_channels;
      int out_c  = cnn->out_channels;
      const int kh = cnn->kernel_h, kw = cnn->kernel_w;
      const int stride_h = cnn->stride_h, stride_w = cnn->stride_w;
      const int pad_h = cnn->padding_h, pad_w = cnn->padding_w;
      int x_out  = cnn->out_w;
      int y_out  = cnn->out_h;
      int plane_out = x_out * y_out;
      int in_plane  = cnn->in_w * cnn->in_h;
#if NN_CONV_ROWS
      if (!nn_conv_wgrad_padded(nn, i)) {
        // Another stride (or no scratch space): output channels 4 at a time
        // (the last few 1 at a time); see nn_conv_wgrad4().
        for (int oc = 0; oc < out_c;) {
          const int nb = out_c - oc >= 4 ? 4 : 1;
          const float *loss = nn->loss[i] + oc * plane_out;
          for (int ic = 0; ic < in_c; ++ic) {
            const float *base = nn->neuron[i - 1] + ic * in_plane;
            // Each weight's gradient: its tap's input times the loss, summed
            // over the outputs whose input is real, not padding (a padding
            // tap multiplied an implicit zero in the forward pass, so adds
            // nothing; see nn_conv_tap_range()).
            for (int ky = 0; ky < kh; ++ky) {
              int oy_lo, oy_hi;
              nn_conv_tap_range(ky, stride_h, pad_h, cnn->in_h, y_out, &oy_lo, &oy_hi);
              for (int kx = 0; kx < kw; ++kx) {
                int ox_lo, ox_hi;
                nn_conv_tap_range(kx, stride_w, pad_w, cnn->in_w, x_out, &ox_lo, &ox_hi);
                const int n = ox_hi - ox_lo, in_x = ox_lo * stride_w - pad_w + kx;
                float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int oy = oy_lo; oy < oy_hi; ++oy) {
                  const float *src = base + (oy * stride_h - pad_h + ky) * cnn->in_w + in_x;
                  const float *lrow = loss + oy * x_out + ox_lo;
                  if (nb == 4)
                    nn_conv_wgrad4(sum, lrow, lrow + plane_out, lrow + 2 * plane_out, lrow + 3 * plane_out, src, n,
                                   stride_w);
                  else
                    sum[0] += nn_conv_wgrad1(lrow, src, n, stride_w);
                }
                for (int b = 0; b < nb; ++b)
                  nn->weight_adj[i][((oc + b) * in_c + ic) * kh * kw + ky * kw + kx] = sum[b];
              }
            }
          }
          oc += nb;
        }
      }
#else
      // Each weight's gradient in a register, 4 output channels by 4 taps
      // at a time: see nn_conv_wgrad_block().
      (void)in_c, (void)out_c, (void)kh, (void)kw, (void)stride_h, (void)stride_w, (void)pad_h, (void)pad_w,
          (void)x_out, (void)y_out, (void)plane_out, (void)in_plane;
      nn_conv_wgrad_rows0(nn, i, nn->weight_adj[i]);
#endif
    } else if (nn->layer_type[i] == LAYER_TYPE_POOL || nn->layer_type[i] == LAYER_TYPE_DROPOUT) {
      // Pooling and dropout both have no weights
    } else if (nn->layer_type[i] == LAYER_TYPE_RNN) {
      // Same row layout as forward_propagation()'s LAYER_TYPE_RNN case:
      // input-to-hidden columns first (gradient w.r.t. our previous layer's
      // current-timestep output, exactly like the FC/OUTPUT case below),
      // then hidden-to-hidden/recurrent columns (gradient w.r.t. THIS
      // layer's own hidden state from the *previous* timestep --
      // rnn_hidden_prev[i], cached by forward_propagation() before it got
      // overwritten with this timestep's state; nn->neuron[i] itself no
      // longer holds that value by this point in nn_train()). The recurrent
      // weight is trained (this is its only gradient term -- truncated BPTT
      // depth 1), but no gradient is propagated further back through it.
      const int row_len_in = (int)nn->width[i - 1];
      const int hidden = (int)nn->width[i];
      const int row_len = row_len_in + hidden;
      const float *prev = nn->rnn_hidden_prev[i];
      for (j = 0; j < hidden; j++) {
        for (k = 0; k < row_len_in; k++)
          nn->weight_adj[i][j * row_len + k] = nn->loss[i][j] * nn->neuron[i - 1][k];
        for (k = 0; k < hidden; k++)
          nn->weight_adj[i][j * row_len + row_len_in + k] = nn->loss[i][j] * prev[k];
      }
    } else if (nn->layer_type[i] == LAYER_TYPE_LSTM) {
      // Same idea as the RNN case above, but for all 4*hidden rows (one per
      // gate per hidden unit -- see quantized_layer_shape()) at once: the
      // gradient for row `j` (regardless of which gate it belongs to) comes
      // from lstm_gate_grad[i][j], and h_prev (this layer's hidden state
      // from the *previous* timestep, cached in lstm_cache[i] before this
      // call's forward pass overwrote it) is shared across every gate/row,
      // not just the one it happens to belong to.
      const int row_len_in = (int)nn->width[i - 1];
      const int hidden = (int)nn->width[i];
      const int row_len = row_len_in + hidden;
      const float *h_prev = nn->lstm_cache[i] + 1 * hidden;
      const float *grad = nn->lstm_gate_grad[i];
      for (j = 0; j < 4 * hidden; j++) {
        for (k = 0; k < row_len_in; k++)
          nn->weight_adj[i][j * row_len + k] = grad[j] * nn->neuron[i - 1][k];
        for (k = 0; k < hidden; k++)
          nn->weight_adj[i][j * row_len + row_len_in + k] = grad[j] * h_prev[k];
      }
    } else if (nn->layer_type[i] == LAYER_TYPE_GRU) {
      // Same idea as the LSTM case above (rows [0,hidden)=reset,
      // [hidden,2*hidden)=update, [2*hidden,3*hidden)=candidate -- see
      // quantized_layer_shape()), EXCEPT the candidate gate's recurrent
      // columns need an extra factor of the reset gate's own output r[j]:
      // its preact is W_n x + r*(U_n h_prev) + b_n (see
      // forward_propagation()'s LAYER_TYPE_GRU case), so
      // d(preact)/d(U_n[j,k]) = r[j] * h_prev[k], not just h_prev[k] the
      // way it is for the reset/update gates' own recurrent weights.
      const int row_len_in = (int)nn->width[i - 1];
      const int hidden = (int)nn->width[i];
      const int row_len = row_len_in + hidden;
      const float *h_prev = nn->gru_cache[i] + 0 * hidden;
      const float *gate_r = nn->gru_cache[i] + 1 * hidden;
      const float *grad = nn->gru_gate_grad[i];
      for (j = 0; j < 3 * hidden; j++) {
        for (k = 0; k < row_len_in; k++)
          nn->weight_adj[i][j * row_len + k] = grad[j] * nn->neuron[i - 1][k];
        // j / hidden: 0=reset, 1=update, 2=candidate; j % hidden: which
        // hidden unit's row within that gate.
        float recur_scale = (j / hidden == 2) ? grad[j] * gate_r[j % hidden] : grad[j];
        for (k = 0; k < hidden; k++)
          nn->weight_adj[i][j * row_len + row_len_in + k] = recur_scale * h_prev[k];
      }
    } else {
      // FC / output layers. When mini-batching, straight into the batch's
      // sum (see nn_fc_grad_add()); one sample at a time, computed as the
      // optimizer applies them below (see nn_fc_optimizer_apply()).
      if (nn->batch_size > 1)
        nn_fc_grad_add(nn, i);
    }
  }
  // Add each recurrent layer's earlier-timestep weight gradients (see
  // nn_bptt_backward()) to this timestep's.
  if (nn->bptt) {
    for (i = 1; i < (int)nn->depth; i++) {
      if (!nn->bptt[i])
        continue;
      const int total = nn_recurrent_gates(nn->layer_type[i]) * (int)nn->width[i] * ((int)nn->width[i - 1] + (int)nn->width[i]);
      for (k = 0; k < total; k++)
        nn->weight_adj[i][k] += nn->bptt[i]->weight_grad[k];
    }
  }
  // Gradient clipping (nn_set_gradient_clip()): every gradient is now
  // computed and none applied, so the whole update can be scaled down at
  // once. When mini-batching, nn_batch_apply() clips the batch's mean
  // instead.
  if (nn->grad_clip > 0.0f && nn->batch_size <= 1)
    nn_clip_gradient(nn);
  // Update biases (optimizer step -- SGD/MOMENTUM/ADAM, see nn_optimizer_apply() --
  // or, when mini-batching, add to the batch's sums; see nn_param_update())
  for (i = 1; i < (int)nn->depth; i++) {
    if (nn->layer_type[i] == LAYER_TYPE_CNN) {
      cnn_t *cnn = nn->config[i];
      int out_c  = cnn->out_channels;
      int x_out  = cnn->out_w;
      int y_out  = cnn->out_h;
      int plane  = x_out * y_out;
      float db[256]; // out_channels is a uint8_t (max 255)
      for (j = 0; j < out_c; ++j) {
        db[j] = 0.0f;
        for (k = 0; k < plane; ++k)
          db[j] += nn->loss[i][j * plane + k];
      }
      nn_param_update(nn, i, true, db, out_c, rate);
    } else if (nn->layer_type[i] == LAYER_TYPE_POOL || nn->layer_type[i] == LAYER_TYPE_DROPOUT) {
      // Pooling and dropout both have no bias
    } else if (nn->layer_type[i] == LAYER_TYPE_LSTM) {
      // 4*hidden biases (one per gate per hidden unit); the gradient for
      // each comes from lstm_gate_grad[i], not loss[i] (which is repurposed
      // as scratch space for this layer type -- see the backprop loop above).
      nn_param_update(nn, i, true, nn_bptt_bias_grad(nn, i, nn->lstm_gate_grad[i], 4 * (int)nn->width[i]), 4 * (int)nn->width[i], rate);
    } else if (nn->layer_type[i] == LAYER_TYPE_GRU) {
      // 3*hidden biases (one per gate per hidden unit); the gradient for
      // each comes from gru_gate_grad[i], not loss[i] (which is repurposed
      // as scratch space for this layer type -- see the backprop loop above).
      nn_param_update(nn, i, true, nn_bptt_bias_grad(nn, i, nn->gru_gate_grad[i], 3 * (int)nn->width[i]), 3 * (int)nn->width[i], rate);
    } else {
      // FC / output / RNN layers
      nn_param_update(nn, i, true, nn_bptt_bias_grad(nn, i, nn->loss[i], (int)nn->width[i]), (int)nn->width[i], rate);
    }
  }
  // Apply weight adjustments (optimizer step -- SGD/MOMENTUM/ADAM, see
  // nn_optimizer_apply()). Once weight_adj is filled, this pass is
  // identical mechanically regardless of which layer type produced it --
  // just a different element count -- so every branch below only computes
  // `total` and defers the actual update to the shared helper. FC and
  // OUTPUT layers have no weight_adj: nn_fc_optimizer_apply() computes
  // their gradients as it applies them.
  for (i = (int)nn->depth - 1; i > 0; i--) {
    if (nn->layer_type[i] == LAYER_TYPE_CNN) {
      cnn_t *cnn = nn->config[i];
      int kernels = cnn->out_channels * cnn->in_channels;
      int k_elems = cnn->kernel_h * cnn->kernel_w;
      int total = kernels * k_elems;
      nn_param_update(nn, i, false, nn->weight_adj[i], total, rate);
    } else if (nn->layer_type[i] == LAYER_TYPE_POOL || nn->layer_type[i] == LAYER_TYPE_DROPOUT) {
      // Pooling and dropout both have no weights
    } else if (nn->layer_type[i] == LAYER_TYPE_RNN) {
      // Row length includes both the input-to-hidden and recurrent halves
      // (see quantized_layer_shape()); weight_adj was filled with both
      // above, so a single flat update over the whole row-major buffer
      // updates both halves correctly.
      int total = (int)nn->width[i] * ((int)nn->width[i - 1] + (int)nn->width[i]);
      nn_param_update(nn, i, false, nn->weight_adj[i], total, rate);
    } else if (nn->layer_type[i] == LAYER_TYPE_LSTM) {
      // Same idea as RNN above, but 4x the rows (one per gate per hidden
      // unit -- see quantized_layer_shape()).
      int rows, row_len, bias_count;
      quantized_layer_shape(nn, i, &rows, &row_len, &bias_count);
      int total = rows * row_len;
      nn_param_update(nn, i, false, nn->weight_adj[i], total, rate);
    } else if (nn->layer_type[i] == LAYER_TYPE_GRU) {
      // Same idea as RNN/LSTM above, but 3x the rows (one per gate per
      // hidden unit -- see quantized_layer_shape()).
      int rows, row_len, bias_count;
      quantized_layer_shape(nn, i, &rows, &row_len, &bias_count);
      int total = rows * row_len;
      nn_param_update(nn, i, false, nn->weight_adj[i], total, rate);
    } else if (nn->batch_size <= 1) {
      // FC / output layers (already added to the batch's sum above when
      // mini-batching)
      nn_fc_optimizer_apply(nn, i, rate);
    }
  }
  // This timestep becomes history for the next nn_train() call.
  if (nn->bptt)
    nn_bptt_record(nn);
  // A full mini-batch: apply its mean gradient as one update.
  if (nn->batch_size > 1 && ++nn->batch_count >= nn->batch_size)
    nn_batch_apply(nn, rate);
  // Report the pre-update error computed above
  if (loss)
    *loss = err;
  return NN_ERROR_NONE;
}

// nn_train_checked(), returning the error, or NaN if it didn't train. NaN is
// the older way to report failure, and the less reliable one: a caller built
// with -ffinite-math-only (-Ofast) may have its isnan() test deleted, which
// clang does, when it can see this function's code (-flto), even when NaN
// is returned. nn_train_checked()'s result can't be optimized away.
float nn_train(nn_t *nn, float *inputs, float *targets, float rate)
{
  float err;
  if (nn_train_checked(nn, inputs, targets, rate, &err) != NN_ERROR_NONE)
    return nn_nan();
  return err;
}

// Returns an output prediction given an input.
float *nn_predict(nn_t *nn, float *inputs)
{
  nn->neuron[0] = inputs;
  // training=false: any DROPOUT layer is a pass-through at inference.
  forward_propagation(nn, false);
  // Return the output layer
  return nn->neuron[nn->depth - 1];
}

// Zeros every RNN layer's hidden state (see LAYER_TYPE_RNN's comment in
// nn.h). Call this before feeding the first timestep of a new, independent
// sequence -- otherwise the previous sequence's final hidden state would
// leak into the next one.
void nn_reset_state(nn_t *nn)
{
  if (!nn)
    return;
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (nn->layer_type[layer] == LAYER_TYPE_RNN || nn->layer_type[layer] == LAYER_TYPE_LSTM ||
        nn->layer_type[layer] == LAYER_TYPE_GRU)
      memset(nn->neuron[layer], 0, (size_t)nn->width[layer] * sizeof(float));
    if (nn->layer_type[layer] == LAYER_TYPE_LSTM)
      memset(nn->lstm_cell[layer], 0, (size_t)nn->width[layer] * sizeof(float));
    // A new sequence has no earlier timesteps to backpropagate through.
    if (nn->bptt && nn->bptt[layer])
      nn->bptt[layer]->count = 0;
    // Also invalidates any DROPOUT layer's held mask (see
    // dropout_mask_valid's comment in nn.h) -- this call is already the
    // "a new, independent sequence starts here" signal for RNN/GRU/LSTM
    // state above, so it's the same boundary a recurrent network's dropout
    // mask needs to refresh at.
    if (nn->layer_type[layer] == LAYER_TYPE_DROPOUT)
      nn->dropout_mask_valid[layer] = false;
  }
}

nn_error_t nn_set_optimizer(nn_t *nn, nn_optimizer_t optimizer, float momentum, float beta2, float epsilon)
{
  if (!nn) {
    return NN_ERROR_INVALID_ARGUMENT;
  }
  if (nn->immutable) {
    // Same reasoning as nn_train() itself: nothing writable to optimize.
    return NN_ERROR_READ_ONLY_MODEL;
  }
  // Checked before anything changes, so a refused call leaves the model as
  // it was. Out of range, these make training silently ruin the weights:
  // Adam divides by 1 - beta1^t and 1 - beta2^t, which are 0 when either
  // beta is 1, and by sqrt(v) + epsilon, which is 0 when a gradient is 0
  // and epsilon isn't positive; a momentum of 1 or more makes the velocity
  // grow without bound. The weights turn NaN, and the loaders refuse the
  // saved model. SGD ignores all three. epsilon needs a floor, not just
  // > 0: -Ofast turns Adam's division by sqrt(v) + epsilon into a multiply
  // by its reciprocal, and where v is 0, 1/epsilon overflows to infinity
  // (gcc, below about 3e-39) or the approximate reciprocal clang uses goes
  // wrong (below about 1.2e-37 on x86), and 0 * infinity is NaN. 1e-30 is
  // far from both, and far below the 1e-7 or 1e-8 used in practice.
  if (optimizer == NN_OPTIMIZER_MOMENTUM) {
    if (!nn_in_unit_interval(momentum)) {
      fprintf(stderr, "nn_set_optimizer: MOMENTUM momentum must be in [0, 1) (got %g)\n", (double)momentum);
      return NN_ERROR_INVALID_ARGUMENT;
    }
  } else if (optimizer == NN_OPTIMIZER_ADAM) {
    if (!nn_in_unit_interval(momentum) || !nn_in_unit_interval(beta2) || !nn_isfinite_checked(epsilon) || !(epsilon >= 1e-30f)) {
      fprintf(stderr, "nn_set_optimizer: ADAM needs beta1 and beta2 in [0, 1) and a finite epsilon >= 1e-30 (got %g, %g, %g)\n",
              (double)momentum, (double)beta2, (double)epsilon);
      return NN_ERROR_INVALID_ARGUMENT;
    }
  } else if (optimizer != NN_OPTIMIZER_SGD) {
    fprintf(stderr, "nn_set_optimizer: unknown optimizer %d\n", (int)optimizer);
    return NN_ERROR_INVALID_ARGUMENT;
  }
  nn->optimizer = optimizer;
  nn->optimizer_momentum = momentum;
  nn->optimizer_beta2 = beta2;
  nn->optimizer_epsilon = epsilon;
  // Any prior optimizer's accumulated history no longer applies (the
  // buffers are about to be freed/reallocated below anyway) -- and a fresh
  // Adam run should always get its own proper warmup rather than picking up
  // a stale step count, even when switching back to ADAM after a detour
  // through another optimizer.
  nn->adam_step = 0;
  // A quantized model has no moment buffers at all right now (nn_quantize()
  // already freed them) and can't train until dequantized -- nn_dequantize()
  // will call nn_optimizer_alloc_layer() itself at that point, using
  // whatever `optimizer`/hyperparameters were just set here. Nothing further
  // to allocate immediately in that case.
  if (nn->quantized) {
    return NN_ERROR_NONE;
  }
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (!nn_optimizer_alloc_layer(nn, layer)) {
      // Some layers have this optimizer's buffers and some don't, and
      // nn_train() would write through the missing ones. Fall back to SGD,
      // which needs none: freeing every layer's buffers can't fail, and the
      // model stays trainable. (The previous optimizer's buffers are
      // already gone, and getting them back could fail too.)
      nn->optimizer = NN_OPTIMIZER_SGD;
      for (int l = 1; l < (int)nn->depth; l++)
        nn_optimizer_alloc_layer(nn, l);
      return NN_ERROR_OUT_OF_MEMORY;
    }
  }
  return NN_ERROR_NONE;
}

// See the comments on these two in nn.h.
nn_error_t nn_set_batch_size(nn_t *nn, int batch_size)
{
  if (!nn || batch_size < 1)
    return NN_ERROR_INVALID_ARGUMENT;
  if (nn->immutable)
    return NN_ERROR_READ_ONLY_MODEL;
  nn_batch_free(nn);
  nn->batch_size = (uint32_t)batch_size;
  return NN_ERROR_NONE;
}

nn_error_t nn_train_flush(nn_t *nn, float rate)
{
  if (!nn)
    return NN_ERROR_INVALID_ARGUMENT;
  nn_batch_apply(nn, rate);
  return NN_ERROR_NONE;
}

// See the comment on this in nn.h.
nn_error_t nn_set_gradient_clip(nn_t *nn, float max_norm)
{
  if (!nn)
    return NN_ERROR_INVALID_ARGUMENT;
  if (nn->immutable)
    return NN_ERROR_READ_ONLY_MODEL;
  if (!nn_isfinite_checked(max_norm) || !(max_norm >= 0.0f))
    return NN_ERROR_INVALID_ARGUMENT;
  nn->grad_clip = max_norm;
  return NN_ERROR_NONE;
}

nn_error_t nn_set_bptt_depth(nn_t *nn, int depth)
{
  if (!nn || depth < 1)
    return NN_ERROR_INVALID_ARGUMENT;
  if (nn->immutable)
    return NN_ERROR_READ_ONLY_MODEL;
  nn_bptt_free(nn);
  nn->bptt_depth = (uint32_t)depth;
  return NN_ERROR_NONE;
}

// Returns a file's size, leaving its position at the start, or -1 if it
// can't be determined (e.g. a pipe).
static long nn_file_size(FILE *file)
{
  if (fseek(file, 0, SEEK_END) != 0)
    return -1;
  long size = ftell(file);
  if (fseek(file, 0, SEEK_SET) != 0)
    return -1;
  return size;
}

// Bytes left to read in a file of `size` bytes (from nn_file_size()), or
// UINT64_MAX if unknown.
static uint64_t nn_file_bytes_left(FILE *file, long size)
{
  long pos = ftell(file);
  if (size < 0 || pos < 0 || pos > size)
    return UINT64_MAX;
  return (uint64_t)(size - pos);
}

// Whether all n floats at v are neither NaN nor infinite. Reads each one's
// bits straight from memory as a uint32_t, never as a float: clang's
// -ffinite-math-only assumes no float value is NaN or infinite and deletes
// a test on one, even a test of its bits, but it can't assume anything
// about integers. Doesn't stop at the first bad value: without the early
// exit the loop vectorizes, and scans a good model (the usual case) about
// half again faster.
static bool nn_floats_finite(const float *v, size_t n)
{
  const unsigned char *bytes = (const unsigned char *)v;
  uint32_t bad = 0;
  for (size_t i = 0; i < n; i++) {
    uint32_t u;
    memcpy(&u, bytes + i * sizeof(u), sizeof(u));
    bad |= (u & 0x7f800000u) == 0x7f800000u;
  }
  return !bad;
}

// Whether every weight and bias a just-loaded model holds is finite -- in a
// quantized model, every scale and bias (its int8 values always are). Every loader
// checks this last and rejects the model otherwise: a single NaN or
// infinity spreads through the forward pass and makes every prediction
// NaN, with nothing to say why. Reads the weights where they are, so an
// inplace model's aliased flash costs only the one pass.
static bool nn_params_finite(nn_t *nn, const char *who)
{
  for (int L = 1; L < (int)nn->depth; L++) {
    if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT)
      continue;
    int rows, row_len, bias_count, groups, group_len;
    quantized_layer_shape(nn, L, &rows, &row_len, &bias_count);
    quantized_scale_shape(nn, L, &groups, &group_len);
    bool ok;
    if (nn->quantized)
      ok = nn_floats_finite(nn->weight_scale[L], groups) && nn_floats_finite(nn->bias[L], bias_count);
    else
      ok = nn_floats_finite(nn->weight[L], (size_t)rows * row_len) && nn_floats_finite(nn->bias[L], bias_count);
    if (!ok) {
      fprintf(stderr, "%s: layer %d has a NaN or infinite %s\n", who, L, nn->quantized ? "scale or bias" : "weight or bias");
      return false;
    }
  }
  return true;
}

// Loads a neural net model from a file.
nn_t *nn_load_model_ascii(const char *path)
{
  FILE *file = fopen(path, "r");
  if (!file)
    return NULL;
  const long file_size = nn_file_size(file);
  nn_t *nn = nn_init();
  if (!nn) {
    fclose(file);
    return NULL;
  }
  // Read quantized flag
  int quant_flag = 0;
  if (fscanf(file, "%d\n", &quant_flag) != 1) {
    fclose(file);
    nn_free(nn);
    return NULL;
  }
  // Not stored in nn->quantized yet: nn_add_layer() below builds every
  // layer with float-side arrays, and nn_free() picks which arrays to free
  // from nn->quantized, so it must stay false until those are swapped for
  // the quantized ones -- or a failure in between leaks the float side.
  const bool quantized = (quant_flag != 0);
  // Read model version, use %hhu since version_* are uint8_t.
  if (fscanf(file, "%hhu %hhu %hhu %hhu\n", &nn->version_major, &nn->version_minor, &nn->version_patch, &nn->version_build) != 4) {
    fclose(file);
    nn_free(nn);
    return NULL;
  }
  // Read depth. Every model has at least its input layer, and everything
  // below (and nn_predict(), which writes neuron[0]) assumes it does.
  int depth = 0;
  if (fscanf(file, "%d\n", &depth) != 1 || depth < 1) {
    fclose(file);
    nn_free(nn);
    return NULL;
  }
  // Weights and biases the layers so far need (see below)
  uint64_t params_needed = 0;
  // Call nn_add_layer for each (layer_type, width, activation)
  for (int i = 0; i < depth; i++) {
    int layer_type, w, act;
    // peek layer_type first to know if cnn_t follows
    if (fscanf(file, "%d", &layer_type) != 1) {
      fclose(file);
      nn_free(nn);
      return NULL;
    }
    if (fscanf(file, "%d %d", &w, &act) != 2) {
      fclose(file);
      nn_free(nn);
      return NULL;
    }
    // Zeroed, padding included: the file doesn't hold every field (a CNN's
    // weight_init and bias_init), and nn_add_layer() copies the whole
    // struct into the model, where nn_save_model_binary() writes it out
    // byte for byte.
    cnn_t ctmp;
    pool_t ptmp;
    dropout_t dtmp;
    memset(&ctmp, 0, sizeof(ctmp));
    memset(&ptmp, 0, sizeof(ptmp));
    memset(&dtmp, 0, sizeof(dtmp));
    void *cptr = NULL;
    if (layer_type == LAYER_TYPE_CNN) {
      if (fscanf(file, " %hu %hu %hhu %hhu %hhu %hhu %hhu %hhu %hhu %hhu", &ctmp.in_h, &ctmp.in_w, &ctmp.in_channels,
                 &ctmp.out_channels, &ctmp.kernel_h, &ctmp.kernel_w, &ctmp.stride_h, &ctmp.stride_w, &ctmp.padding_h,
                 &ctmp.padding_w) != 10) {
        fclose(file);
        nn_free(nn);
        return NULL;
      }
      cptr = &ctmp;
      // nn_add_layer will recompute width
      w = 0;
    } else if (layer_type == LAYER_TYPE_POOL) {
      int pt;
      if (fscanf(file, " %hu %hu %hhu %hhu %hhu %hhu %hhu %d", &ptmp.in_h, &ptmp.in_w, &ptmp.channels, &ptmp.pool_h,
                 &ptmp.pool_w, &ptmp.stride_h, &ptmp.stride_w, &pt) != 8) {
        fclose(file);
        nn_free(nn);
        return NULL;
      }
      ptmp.pooling_type = (pooling_type_t)pt;
      cptr = &ptmp;
      // nn_add_layer will recompute width
      w = 0;
    } else if (layer_type == LAYER_TYPE_DROPOUT) {
      if (fscanf(file, " %f", &dtmp.rate) != 1) {
        fclose(file);
        nn_free(nn);
        return NULL;
      }
      cptr = &dtmp;
      // nn_add_layer will recompute width
      w = 0;
    }
    // Consume '\n'
    fgetc(file);
    // Every weight and bias is a number of at least one digit plus a
    // separator, so the rest of the file must hold at least 2 bytes per
    // one the layers so far need (less 1, for a missing final newline) --
    // checked before nn_add_layer() allocates and initializes them.
    params_needed += nn_layer_param_count(nn, (uint32_t)layer_type, w, cptr);
    uint64_t bytes_left = nn_file_bytes_left(file, file_size);
    if (bytes_left != UINT64_MAX && params_needed > (bytes_left + 1) / 2) {
      fclose(file);
      nn_free(nn);
      return NULL;
    }
    if (nn_add_layer(nn, layer_type, w, act, cptr) != 0) {
      fclose(file);
      nn_free(nn);
      return NULL;
    }
  }
  // Note: neuron/loss/preact for every layer >= 1 were already allocated by
  // nn_add_layer() inside the layer-construction loop above; re-allocating
  // them here would just leak those allocations.
  // If float mode, read floats into nn->weight / nn->bias
  if (!quantized) {
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      float dummy_scale;
      // Skip the layer's placeholder (0; see the README's Model File Format)
      if (fscanf(file, "%f\n", &dummy_scale) != 1) {
        goto cleanup_float;
      }
      if (nn->layer_type[layer] == LAYER_TYPE_CNN) {
        cnn_t *c = nn->config[layer];
        int kernels = c->out_channels * c->in_channels;
        int k_elems = c->kernel_h * c->kernel_w;
        // Extra dummy line that the saver emits before the kernels
        if (fscanf(file, "%f\n", &dummy_scale) != 1)
          goto cleanup_float;
        // kernels
        for (int k = 0; k < kernels; ++k) {
          // per-kernel weight-scale placeholder
          if (fscanf(file, "%f\n", &dummy_scale) != 1)
            goto cleanup_float;
          for (int e = 0; e < k_elems; ++e) {
            if (fscanf(file, "%f\n", &nn->weight[layer][k * k_elems + e]) != 1)
              goto cleanup_float;
          }
        }
        // One bias per output channel
        for (int oc = 0; oc < c->out_channels; ++oc) {
          if (fscanf(file, "%f\n", &nn->bias[layer][oc]) != 1)
            goto cleanup_float;
        }
      } else if (nn->layer_type[layer] == LAYER_TYPE_POOL || nn->layer_type[layer] == LAYER_TYPE_DROPOUT) {
        // Pooling and dropout both have no weights/bias beyond the placeholder line already consumed above
      } else {
        // Fully-connected / output / RNN layer. row_len comes from
        // quantized_layer_shape() (not a hardcoded width[layer-1]) so this
        // handles an RNN layer's wider row (input-to-hidden + recurrent
        // columns, see that function's comment) the same as FC/OUTPUT's
        // plain row -- both are just a flat row_len-wide read per neuron.
        int rows, row_len, bias_count;
        quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
        // `rows` (not width[layer]) is the right loop bound here: for
        // FC/OUTPUT/RNN it happens to equal width[layer], but for LSTM
        // rows == 4*width[layer] (four gates' worth of rows -- see that
        // function's comment) and bias_count == rows too, so iterating
        // `rows` reads every gate's weights and biases instead of just the
        // first quarter of them.
        for (int i = 0; i < rows; i++) {
          // Skip weight_scale (0)
          if (fscanf(file, "%f\n", &dummy_scale) != 1)
            goto cleanup_float;
          for (int j = 0; j < row_len; j++) {
            if (fscanf(file, "%f\n", &nn->weight[layer][i * row_len + j]) != 1)
              goto cleanup_float;
          }
          if (fscanf(file, "%f\n", &nn->bias[layer][i]) != 1)
            goto cleanup_float;
        }
      }
    }
    if (!nn_params_finite(nn, "nn_load_model_ascii"))
      goto cleanup_float;
    fclose(file);
    return nn;
  cleanup_float:
    fclose(file);
    nn_free(nn);
    return NULL;
  }
  // Otherwise, quantized. nn_add_layer() built a float model: its biases
  // stay (a quantized model's are float too), and so do its weight_scale
  // arrays, one float per row, which the scales are read into. Only the
  // float weights give way to int8 ones. Converting first means that from
  // here on, nn_free()'s quantized branch can tear down whatever is there.
  free_float_arrays(nn->weight, (int)nn->depth);
  free_float_arrays(nn->weight_adj, (int)nn->depth);
  nn->weight = NULL;
  nn->weight_adj = NULL;
  nn->quantized = true;
  nn->weight_quantized = (int8_t **)calloc(nn->depth, sizeof(int8_t *));
  if (!nn->weight_quantized)
    goto cleanup_quant;
  for (int layer = 1; layer < (int)nn->depth; layer++) {
    if (nn->layer_type[layer] == LAYER_TYPE_POOL || nn->layer_type[layer] == LAYER_TYPE_DROPOUT)
      continue; // no weights or biases
    int rows, row_len, bias_count, groups, group_len;
    quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
    quantized_scale_shape(nn, layer, &groups, &group_len);
    nn->weight_quantized[layer] = (int8_t *)malloc((size_t)rows * row_len * sizeof(int8_t));
    if (!nn->weight_quantized[layer])
      goto cleanup_quant;
    // For each scale group (a neuron, or a CNN output channel): its scale,
    // then its int8 weights. The per-row weight_scale array nn_add_layer()
    // built has room: a CNN layer has fewer groups than rows.
    for (int g = 0; g < groups; g++) {
      if (fscanf(file, "%f\n", &nn->weight_scale[layer][g]) != 1)
        goto cleanup_quant;
      for (int w = 0; w < group_len; w++) {
        int int_w;
        if (fscanf(file, "%d\n", &int_w) != 1 || int_w < -128 || int_w > 127)
          goto cleanup_quant;
        nn->weight_quantized[layer][(size_t)g * group_len + w] = (int8_t)int_w;
      }
    }
    // Then its biases, in float (one per output channel for CNN, one per
    // row for the rest).
    for (int b = 0; b < bias_count; b++) {
      if (fscanf(file, "%f\n", &nn->bias[layer][b]) != 1)
        goto cleanup_quant;
    }
  }
  if (!nn_params_finite(nn, "nn_load_model_ascii") || !nn_attach_int8_state(nn))
    goto cleanup_quant;
  fclose(file);
  return nn;
cleanup_quant:
  fclose(file);
  nn_free(nn);
  return NULL;
}

// Minimal reader abstraction so the binary model format only needs to be
// parsed once, whether the bytes come from an open FILE* (nn_load_model_binary(),
// reading from disk) or directly from a caller-supplied buffer
// (nn_load_model_memory(), e.g. a model baked into flash on a microcontroller
// with no filesystem).
typedef struct {
  FILE *file;           // Non-NULL when reading from a file
  long file_size;       // The file's size, or -1 if unknown
  const uint8_t *buf;   // Non-NULL when reading from a memory buffer
  size_t buf_len;
  size_t buf_pos;
} nn_reader_t;

// Bytes left to read from `r`, or UINT64_MAX if unknown. A model file
// declares its layers' sizes before their weights, so the loaders use this
// to reject a file too short to hold the weights it declares before
// allocating them -- otherwise a few corrupt bytes could make a loader
// allocate and initialize gigabytes.
static uint64_t nn_reader_remaining(const nn_reader_t *r)
{
  if (r->file)
    return nn_file_bytes_left(r->file, r->file_size);
  return r->buf_len - r->buf_pos;
}

static bool nn_reader_read(nn_reader_t *r, void *dst, size_t n)
{
  if (r->file)
    return fread(dst, 1, n, r->file) == n;
  if (n > r->buf_len - r->buf_pos)
    return false;
  memcpy(dst, r->buf + r->buf_pos, n);
  r->buf_pos += n;
  return true;
}

// Advances a reader past `n` bytes without copying them. Used only for
// skipping the "inplace" format's alignment padding (see nn_load_model_inplace()),
// where the skipped bytes themselves are never meaningful.
static bool nn_reader_skip(nn_reader_t *r, size_t n)
{
  if (r->file)
    return fseek(r->file, (long)n, SEEK_CUR) == 0;
  if (n > r->buf_len - r->buf_pos)
    return false;
  r->buf_pos += n;
  return true;
}

// Reads `n` bytes into `dst` (copying, like nn_reader_read()), then skips
// forward to the next 4-byte boundary -- the padding nn_save_model_inplace()
// writes after every field so the fields that follow (in particular, the
// blocks nn_reader_alias_padded() below hands back as raw pointers) always
// start 4-byte aligned relative to the start of the buffer.
static bool nn_reader_read_padded(nn_reader_t *r, void *dst, size_t n)
{
  if (!nn_reader_read(r, dst, n))
    return false;
  size_t pad = (4 - (n % 4)) % 4;
  return pad == 0 || nn_reader_skip(r, pad);
}

// Hands back a pointer to the next `n` bytes of a memory-backed reader
// without copying them, advancing the read position past them; false if
// fewer than n bytes remain. Only valid for memory-backed readers (r->file
// must be NULL) -- a FILE*-backed stream has no stable address to alias.
// This is what gives nn_load_model_inplace() its zero-copy weight/bias
// arrays: the returned pointer aliases directly into the caller's buffer.
static bool nn_reader_alias(nn_reader_t *r, const void **out, size_t n)
{
  if (r->file || n > r->buf_len - r->buf_pos)
    return false;
  *out = r->buf + r->buf_pos;
  r->buf_pos += n;
  return true;
}

// Same as nn_reader_alias(), but also skips the trailing alignment padding
// (see nn_reader_read_padded() above).
static bool nn_reader_alias_padded(nn_reader_t *r, const void **out, size_t n)
{
  if (!nn_reader_alias(r, out, n))
    return false;
  size_t pad = (4 - (n % 4)) % 4;
  return pad == 0 || nn_reader_skip(r, pad);
}

// Obtains `n` bytes (plus alignment padding) from a memory-backed reader
// either by aliasing them directly (copy == false, used by
// nn_load_model_inplace() for zero-copy loading) or by allocating a fresh
// buffer and copying them into it (copy == true, used by
// nn_load_model_inplace_copy() to produce a normal, fully owned/mutable
// model instead). `*out` is set to the resulting pointer (aliased or
// owned) on success; the caller owns it in the copy case and must free()
// it eventually (nn_free() already does, via the same fields it would free
// for any other owned model).
static bool nn_reader_obtain(nn_reader_t *r, void **out, size_t n, bool copy)
{
  if (!copy) {
    const void *block;
    if (!nn_reader_alias_padded(r, &block, n))
      return false;
    *out = (void *)block; // see nn->immutable's doc comment in nn.h: the
                           // caller (nn_load_model_inplace) never writes
                           // through this despite the field's mutable type
    return true;
  }
  if (n > nn_reader_remaining(r))
    return false; // don't allocate for bytes that aren't there
  void *buf = n ? malloc(n) : NULL;
  if (n && !buf)
    return false;
  if (!nn_reader_read_padded(r, buf, n)) {
    free(buf);
    return false;
  }
  *out = buf;
  return true;
}

// How the binary and inplace formats store a cnn_t or a pool_t: field by
// field, at fixed offsets, with the enums as uint32_t and every gap zeroed,
// rather than as the struct itself. The struct's layout depends on the
// compiler: arm-none-eabi-gcc defaults to -fshort-enums, which makes each
// enum one byte, and cnn_t 16 bytes rather than x86's 24 -- so a file that
// stored the struct raw could only be read by a build with the same enum
// size, and its gaps held whatever the caller's stack did. These offsets
// are x86's layout. Both sizes are multiples of 4, as the inplace format
// needs.
#define NN_CNN_FILE_SIZE 24
#define NN_POOL_FILE_SIZE 20

static void nn_put_u16(uint8_t *at, uint16_t v) { memcpy(at, &v, sizeof(v)); }
static void nn_put_u32(uint8_t *at, uint32_t v) { memcpy(at, &v, sizeof(v)); }
static uint16_t nn_get_u16(const uint8_t *at) { uint16_t v; memcpy(&v, at, sizeof(v)); return v; }
static uint32_t nn_get_u32(const uint8_t *at) { uint32_t v; memcpy(&v, at, sizeof(v)); return v; }

static void nn_cnn_to_file(const cnn_t *c, uint8_t out[NN_CNN_FILE_SIZE])
{
  memset(out, 0, NN_CNN_FILE_SIZE);
  nn_put_u16(out + 0, c->in_h);
  nn_put_u16(out + 2, c->in_w);
  out[4] = c->in_channels;
  out[5] = c->out_channels;
  out[6] = c->kernel_h;
  out[7] = c->kernel_w;
  out[8] = c->stride_h;
  out[9] = c->stride_w;
  out[10] = c->padding_h;
  out[11] = c->padding_w;
  nn_put_u32(out + 12, (uint32_t)c->weight_init);
  nn_put_u32(out + 16, (uint32_t)c->bias_init);
  nn_put_u16(out + 20, c->out_h);
  nn_put_u16(out + 22, c->out_w);
}

// False for an enum value no build can hold: with one-byte enums, 258
// would otherwise become a valid 2.
static bool nn_cnn_from_file(const uint8_t in[NN_CNN_FILE_SIZE], cnn_t *c)
{
  const uint32_t weight_init = nn_get_u32(in + 12), bias_init = nn_get_u32(in + 16);
  if (weight_init > UINT8_MAX || bias_init > UINT8_MAX)
    return false;
  memset(c, 0, sizeof(*c));
  c->in_h = nn_get_u16(in + 0);
  c->in_w = nn_get_u16(in + 2);
  c->in_channels = in[4];
  c->out_channels = in[5];
  c->kernel_h = in[6];
  c->kernel_w = in[7];
  c->stride_h = in[8];
  c->stride_w = in[9];
  c->padding_h = in[10];
  c->padding_w = in[11];
  c->weight_init = (nn_init_t)weight_init;
  c->bias_init = (nn_init_t)bias_init;
  c->out_h = nn_get_u16(in + 20);
  c->out_w = nn_get_u16(in + 22);
  return true;
}

static void nn_pool_to_file(const pool_t *p, uint8_t out[NN_POOL_FILE_SIZE])
{
  memset(out, 0, NN_POOL_FILE_SIZE);
  nn_put_u16(out + 0, p->in_h);
  nn_put_u16(out + 2, p->in_w);
  out[4] = p->channels;
  out[5] = p->pool_h;
  out[6] = p->pool_w;
  out[7] = p->stride_h;
  out[8] = p->stride_w;
  nn_put_u32(out + 12, (uint32_t)p->pooling_type);
  nn_put_u16(out + 16, p->out_h);
  nn_put_u16(out + 18, p->out_w);
}

static bool nn_pool_from_file(const uint8_t in[NN_POOL_FILE_SIZE], pool_t *p)
{
  const uint32_t pooling_type = nn_get_u32(in + 12);
  if (pooling_type > UINT8_MAX)
    return false;
  memset(p, 0, sizeof(*p));
  p->in_h = nn_get_u16(in + 0);
  p->in_w = nn_get_u16(in + 2);
  p->channels = in[4];
  p->pool_h = in[5];
  p->pool_w = in[6];
  p->stride_h = in[7];
  p->stride_w = in[8];
  p->pooling_type = (pooling_type_t)pooling_type;
  p->out_h = nn_get_u16(in + 16);
  p->out_w = nn_get_u16(in + 18);
  return true;
}

// Parses the binary model format described at the top of nn_save_model_binary()
// from `r`. Common to both nn_load_model_binary() and nn_load_model_memory().
static nn_t *nn_load_model_binary_impl(nn_reader_t *r)
{
  // Magic number
  uint8_t magic[NN_BINARY_MAGIC_LEN];
  if (!nn_reader_read(r, magic, NN_BINARY_MAGIC_LEN) ||
      memcmp(magic, NN_BINARY_MAGIC, NN_BINARY_MAGIC_LEN) != 0)
    return NULL;
  nn_t *nn = nn_init();
  if (!nn)
    return NULL;
  // Quantized flag
  uint8_t qflag;
  if (!nn_reader_read(r, &qflag, sizeof(qflag)))
    goto fail;
  // Not stored in nn->quantized yet, for the same reason as in
  // nn_load_model_ascii(): nn_add_layer() builds float-side arrays, and
  // nn_free() must free those if a layer below is rejected.
  const bool quantized = (qflag != 0);
  // Model version
  if (!nn_reader_read(r, &nn->version_major, sizeof(nn->version_major)))
    goto fail;
  if (!nn_reader_read(r, &nn->version_minor, sizeof(nn->version_minor)))
    goto fail;
  if (!nn_reader_read(r, &nn->version_patch, sizeof(nn->version_patch)))
    goto fail;
  if (!nn_reader_read(r, &nn->version_build, sizeof(nn->version_build)))
    goto fail;
  // Depth: at least the input layer, as in nn_load_model_ascii()
  uint32_t depth;
  if (!nn_reader_read(r, &depth, sizeof(depth)) || depth < 1)
    goto fail;
  // Weights and biases the layers so far need: at least 4 bytes each in a
  // float model, 1 in a quantized one. Checked against what's left of the
  // file before each layer is built (see nn_reader_remaining()).
  uint64_t params_needed = 0;
  const uint64_t bytes_per_param = quantized ? 1 : 4;
  // Read each layer's width, layer type, and activation and call nn_add_layer()
  for (uint32_t i = 0; i < depth; i++) {
    uint8_t layer_type;
    uint32_t w;
    uint8_t a;
    if (!nn_reader_read(r, &layer_type, sizeof(layer_type)))
      goto fail;
    if (!nn_reader_read(r, &w, sizeof(w)))
      goto fail;
    if (!nn_reader_read(r, &a, sizeof(a)))
      goto fail;
    cnn_t ctmp;
    pool_t ptmp;
    dropout_t dtmp;
    void *cptr = NULL;
    uint8_t stored[NN_CNN_FILE_SIZE];
    if (layer_type == LAYER_TYPE_CNN) {
      if (!nn_reader_read(r, stored, NN_CNN_FILE_SIZE) || !nn_cnn_from_file(stored, &ctmp))
        goto fail;
      cptr = &ctmp; w = 0;
    } else if (layer_type == LAYER_TYPE_POOL) {
      if (!nn_reader_read(r, stored, NN_POOL_FILE_SIZE) || !nn_pool_from_file(stored, &ptmp))
        goto fail;
      cptr = &ptmp; w = 0;
    } else if (layer_type == LAYER_TYPE_DROPOUT) {
      if (!nn_reader_read(r, &dtmp, sizeof(dtmp)))
        goto fail;
      cptr = &dtmp; w = 0;
    }
    params_needed += nn_layer_param_count(nn, layer_type, (int64_t)w, cptr);
    if (params_needed > nn_reader_remaining(r) / bytes_per_param)
      goto fail;
    if (nn_add_layer(nn, layer_type, (int)w, (int)a, cptr) != 0)
     goto fail;
  }
  // Note: neuron/loss/preact for every layer >= 1 were already allocated by
  // nn_add_layer() inside the layer-construction loop above; re-allocating
  // them here would just leak those allocations.
  // Read weights & biases
  if (!quantized) {
    // Float-mode: read dummy scales + real floats
    for (int L = 1; L < (int)depth; L++) {
      float dummy;
      // The layer's placeholder (0)
      if (!nn_reader_read(r, &dummy, sizeof(dummy)))
        goto fail;
      if (nn->layer_type[L] == LAYER_TYPE_CNN) {
        cnn_t *c = nn->config[L];
        int kernels = c->out_channels * c->in_channels;
        int k_elems = c->kernel_h * c->kernel_w;
        for (int k = 0; k < kernels; ++k) {
          // per-kernel weight-scale placeholder
          if (!nn_reader_read(r, &dummy, sizeof(dummy)))
            goto fail;
          if (!nn_reader_read(r, nn->weight[L] + k * k_elems, sizeof(float) * (size_t)k_elems))
            goto fail;
        }
        // One bias per output channel
        if (!nn_reader_read(r, nn->bias[L], sizeof(float) * (size_t)c->out_channels))
          goto fail;
      } else if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT) {
        // Pooling and dropout both have no weights/bias beyond the placeholder read above
      } else {
        // FC / output / RNN -- row_len (named `prev` historically) comes
        // from quantized_layer_shape() so an RNN layer's wider row
        // (input-to-hidden + recurrent columns) is read the same way as
        // FC/OUTPUT's plain row; see that function's comment.
        int rows, prev, bias_count;
        quantized_layer_shape(nn, (int)L, &rows, &prev, &bias_count);
        // `rows` (not width[L]) is the right loop bound -- see the ascii
        // loader's identical comment for why (LSTM's rows == 4*width[L]).
        uint32_t curr = (uint32_t)rows;
        for (uint32_t i = 0; i < curr; i++) {
          // weight_scale placeholder
          if (!nn_reader_read(r, &dummy, sizeof(dummy)))
            goto fail;
          // weights
          if (!nn_reader_read(r, nn->weight[L] + i * prev, sizeof(float) * (size_t)prev))
            goto fail;
          // bias
          if (!nn_reader_read(r, &nn->bias[L][i], sizeof(float)))
            goto fail;
        }
      }
    }
  } else {
    // Quantized: as in nn_load_model_ascii(), the float model
    // nn_add_layer() built keeps its biases and per-row weight_scale
    // arrays, and only its float weights give way to int8 ones.
    free_float_arrays(nn->weight, (int)depth);
    free_float_arrays(nn->weight_adj, (int)depth);
    nn->weight = NULL;
    nn->weight_adj = NULL;
    nn->quantized = true;
    nn->weight_quantized = calloc(depth, sizeof(int8_t *));
    if (!nn->weight_quantized)
      goto fail;
    for (int L = 1; L < (int)depth; L++) {
      if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT)
        continue; // no weights or biases
      int rows, row_len, bias_count, groups, group_len;
      quantized_layer_shape(nn, L, &rows, &row_len, &bias_count);
      quantized_scale_shape(nn, L, &groups, &group_len);
      nn->weight_quantized[L] = malloc((size_t)rows * row_len * sizeof(int8_t));
      if (!nn->weight_quantized[L])
        goto fail;
      // Each scale group's (a neuron, or a CNN output channel) scale and
      // int8 weights.
      for (int g = 0; g < groups; g++) {
        if (!nn_reader_read(r, &nn->weight_scale[L][g], sizeof(float)))
          goto fail;
        if (!nn_reader_read(r, nn->weight_quantized[L] + (size_t)g * group_len, sizeof(int8_t) * (size_t)group_len))
          goto fail;
      }
      // Then its biases, in float (one per output channel for CNN, one per
      // row for the rest).
      if (!nn_reader_read(r, nn->bias[L], sizeof(float) * (size_t)bias_count))
        goto fail;
    }
    if (!nn_attach_int8_state(nn))
      goto fail;
  }
  if (!nn_params_finite(nn, "nn_load_model_binary"))
    goto fail;
  return nn;
fail:
  nn_free(nn);
  return NULL;
}

// Loads a neural-net model from a raw binary file.
nn_t *nn_load_model_binary(const char *path)
{
  FILE *file = fopen(path, "rb");
  if (!file)
    return NULL;
  nn_reader_t r = {.file = file, .file_size = nn_file_size(file)};
  nn_t *nn = nn_load_model_binary_impl(&r);
  fclose(file);
  return nn;
}

// Loads a neural-net model from a binary-format buffer already resident in
// memory (e.g. a model baked into flash as a byte array on a microcontroller
// with no filesystem) instead of from a file. `data` must hold `size` bytes
// in the same format nn_save_model_binary() writes, and must stay valid only
// for the duration of this call -- the model is copied into its own
// allocations, so the buffer may be freed or reused immediately afterward.
// Intended for the inference path: load a model produced by nn_save_model_binary()
// (float or quantized) and use it with nn_predict(); the returned nn_t is
// otherwise identical to one loaded from a file and must still be released
// with nn_free().
nn_t *nn_load_model_memory(const uint8_t *data, size_t size)
{
  if (!data)
    return NULL;
  nn_reader_t r = {.buf = data, .buf_len = size};
  return nn_load_model_binary_impl(&r);
}

// Writes `n` bytes from `data`, then zero-pads to the next 4-byte boundary --
// the write-side counterpart of nn_reader_read_padded()/nn_reader_alias_padded(),
// used by nn_save_model_inplace() to keep every field in the "inplace"
// format aligned.
static bool nn_write_padded(FILE *file, const void *data, size_t n)
{
  if (n && fwrite(data, 1, n, file) != n)
    return false;
  size_t pad = (4 - (n % 4)) % 4;
  if (pad) {
    static const uint8_t zeros[4] = {0, 0, 0, 0};
    if (fwrite(zeros, 1, pad, file) != pad)
      return false;
  }
  return true;
}

// Closes a file a save function wrote, and reports whether every write to
// it succeeded. fprintf()/fwrite() errors are sticky (ferror()), and
// fclose() fails if the final buffered data can't be flushed -- e.g. on a
// full disk -- so a save that returns NN_ERROR_NONE really wrote the file.
static nn_error_t nn_close_written_file(FILE *file)
{
  bool ok = !ferror(file);
  if (fclose(file) != 0)
    ok = false;
  return ok ? NN_ERROR_NONE : NN_ERROR_FILE_WRITE;
}

// Writes a neural-net model in the "inplace" format (magic "NNP1"): a
// variant of the binary format tailored for nn_load_model_inplace()'s
// zero-copy loading. Every field is written at an offset that is a multiple
// of 4 bytes from the start of the file (fixed-size fields are themselves
// always a multiple of 4 bytes; the variable-length int8 arrays in a
// quantized model are zero-padded up to the next 4-byte boundary
// immediately after being written), and each layer's weight/bias data (or
// weight_scale/weight_quantized/bias data, for a quantized model) is
// written out contiguously, exactly matching the in-memory layout
// nn->weight[layer]/nn->bias[layer] (etc.) already use --
// see the comment on those fields in nn.h. That lets nn_load_model_inplace()
// simply alias a pointer into the middle of its input buffer for each of
// those arrays instead of parsing/copying them.
//
// Layout:
//   magic[4]                "NNP1"
//   uint32_t quantized_flag  0 or 1
//   uint32_t version         (major<<24)|(minor<<16)|(patch<<8)|build
//   uint32_t depth
//   -- per layer i in [0, depth): --
//     uint32_t layer_type
//     uint32_t width
//     uint32_t activation
//     cnn_t config, 24 bytes  (only if layer_type == LAYER_TYPE_CNN; see nn_cnn_to_file())
//     pool_t config, 16 bytes (only if layer_type == LAYER_TYPE_POOL; see nn_pool_to_file())
//     dropout_t config        (only if layer_type == LAYER_TYPE_DROPOUT)
//   -- per layer L in [1, depth), skipped entirely for LAYER_TYPE_POOL and
//      LAYER_TYPE_DROPOUT (neither has weights/bias): --
//     if quantized:
//       float weight_scale[groups]
//       int8_t weight_quantized[rows * row_len]
//       float bias[bias_count]
//     else:
//       float weight[rows * row_len]
//       float bias[bias_count]
// (every field above is individually 4-byte-padded; rows/row_len/bias_count
// per layer are exactly quantized_layer_shape()'s output, and groups
// quantized_scale_shape()'s)
nn_error_t nn_save_model_inplace(nn_t *nn, const char *path)
{
  // See nn_save_model_ascii() for why this comes before fopen().
  if (!nn || !nn_params_finite(nn, "nn_save_model_inplace"))
    return NN_ERROR_INVALID_ARGUMENT;
  FILE *file = fopen(path, "wb");
  if (!file)
    return NN_ERROR_FILE_WRITE;
  uint32_t qflag = nn->quantized ? 1 : 0;
  uint32_t version = ((uint32_t)nn->version_major << 24) | ((uint32_t)nn->version_minor << 16) |
                      ((uint32_t)nn->version_patch << 8) | (uint32_t)nn->version_build;
  uint32_t depth = nn->depth;
  if (!nn_write_padded(file, NN_INPLACE_MAGIC, NN_INPLACE_MAGIC_LEN) ||
      !nn_write_padded(file, &qflag, sizeof(qflag)) ||
      !nn_write_padded(file, &version, sizeof(version)) ||
      !nn_write_padded(file, &depth, sizeof(depth)))
    goto fail;
  for (uint32_t i = 0; i < depth; i++) {
    uint32_t layer_type = nn->layer_type[i];
    uint32_t width = nn->width[i];
    uint32_t activation = nn->activation[i];
    if (!nn_write_padded(file, &layer_type, sizeof(layer_type)) ||
        !nn_write_padded(file, &width, sizeof(width)) ||
        !nn_write_padded(file, &activation, sizeof(activation)))
      goto fail;
    uint8_t stored[NN_CNN_FILE_SIZE];
    if (layer_type == LAYER_TYPE_CNN) {
      nn_cnn_to_file(nn->config[i], stored);
      if (!nn_write_padded(file, stored, NN_CNN_FILE_SIZE))
        goto fail;
    } else if (layer_type == LAYER_TYPE_POOL) {
      nn_pool_to_file(nn->config[i], stored);
      if (!nn_write_padded(file, stored, NN_POOL_FILE_SIZE))
        goto fail;
    } else if (layer_type == LAYER_TYPE_DROPOUT) {
      if (!nn_write_padded(file, nn->config[i], sizeof(dropout_t)))
        goto fail;
    }
  }
  for (uint32_t L = 1; L < depth; L++) {
    if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT)
      continue;
    int rows, row_len, bias_count, groups, group_len;
    quantized_layer_shape(nn, (int)L, &rows, &row_len, &bias_count);
    quantized_scale_shape(nn, (int)L, &groups, &group_len);
    if (nn->quantized) {
      if (!nn_write_padded(file, nn->weight_scale[L], sizeof(float) * (size_t)groups) ||
          !nn_write_padded(file, nn->weight_quantized[L], sizeof(int8_t) * (size_t)rows * row_len) ||
          !nn_write_padded(file, nn->bias[L], sizeof(float) * (size_t)bias_count))
        goto fail;
    } else {
      if (!nn_write_padded(file, nn->weight[L], sizeof(float) * (size_t)rows * row_len) ||
          !nn_write_padded(file, nn->bias[L], sizeof(float) * (size_t)bias_count))
        goto fail;
    }
  }
  return nn_close_written_file(file);
fail:
  fclose(file);
  return NN_ERROR_FILE_WRITE;
}

// Shared by nn_load_model_inplace() (copy == false: zero-copy, aliased,
// immutable) and nn_load_model_inplace_copy() (copy == true: everything
// copied into freshly owned, mutable allocations -- same relationship as
// nn_load_model_binary() vs. nn_load_model_memory(), just for the inplace
// format instead of the regular binary one). See the comments on those two
// public functions for what each mode is for.
static nn_t *nn_load_model_inplace_impl(const uint8_t *data, size_t size, bool copy)
{
  if (!data)
    return NULL;
  nn_reader_t r = {.buf = data, .buf_len = size};
  uint8_t magic[NN_INPLACE_MAGIC_LEN];
  if (!nn_reader_read_padded(&r, magic, NN_INPLACE_MAGIC_LEN) ||
      memcmp(magic, NN_INPLACE_MAGIC, NN_INPLACE_MAGIC_LEN) != 0)
    return NULL;
  uint32_t qflag, version, depth;
  if (!nn_reader_read_padded(&r, &qflag, sizeof(qflag)) ||
      !nn_reader_read_padded(&r, &version, sizeof(version)) ||
      !nn_reader_read_padded(&r, &depth, sizeof(depth)))
    return NULL;
  // At least the input layer, as in nn_load_model_ascii(). And no more than
  // the buffer has room to describe -- each layer's descriptor takes at
  // least 12 bytes -- so a few corrupt bytes can't make this allocate (and
  // nn_free() walk) arrays for billions of layers.
  if (depth < 1 || depth > nn_reader_remaining(&r) / (3 * sizeof(uint32_t)))
    return NULL;

  nn_t *nn = (nn_t *)malloc(sizeof(nn_t));
  if (!nn)
    return NULL;
  nn->quantized = (qflag != 0);
  nn->version_major = (uint8_t)(version >> 24);
  nn->version_minor = (uint8_t)(version >> 16);
  nn->version_patch = (uint8_t)(version >> 8);
  nn->version_build = (uint8_t)version;
  nn->immutable = !copy;
  nn->depth = 0; // Only set to `depth` once every array below is allocated (see comment there)
  nn->layer_type = NULL; nn->width = NULL; nn->activation = NULL; nn->config = NULL;
  nn->neuron = NULL; nn->loss = NULL; nn->preact = NULL;
  nn->weight = NULL; nn->weight_adj = NULL; nn->bias = NULL;
  nn->weight_quantized = NULL; nn->weight_scale = NULL;
  nn->weight_sum = NULL; nn->input_quantized = NULL;
  nn->pool_argmax = NULL;
  nn->dropout_scale = NULL;
  nn->dropout_mask_valid = NULL;
  nn->rnn_hidden_prev = NULL;
  nn->lstm_cell = NULL;
  nn->lstm_cache = NULL;
  nn->lstm_gate_grad = NULL;
  nn->gru_cache = NULL;
  nn->gru_gate_grad = NULL;
  nn->optimizer = NN_OPTIMIZER_SGD;
  nn->optimizer_momentum = 0.0f;
  nn->optimizer_beta2 = 0.0f;
  nn->optimizer_epsilon = 0.0f;
  nn->adam_step = 0;
  nn->weight_moment1 = NULL;
  nn->weight_moment2 = NULL;
  nn->bias_moment1 = NULL;
  nn->bias_moment2 = NULL;
  nn->batch_size = 1;
  nn->batch_count = 0;
  nn->weight_grad_sum = NULL;
  nn->bias_grad_sum = NULL;
  nn->bptt_depth = 1;
  nn->bptt = NULL;
  nn->grad_clip = 0.0f;
  nn->activation_buffer = NULL;
  nn->conv_scratch = NULL;
  nn->conv_scratch_len = 0;

  // Allocate every top-level array up front, all sized to `depth` and
  // zeroed, before touching nn->depth: nn_free() indexes every layer <
  // nn->depth into each of these, so if any allocation below fails, the
  // nn_free(nn) call sees a fully consistent "empty" (depth still 0) model
  // instead of a depth that outruns arrays it hasn't allocated yet.
  //
  // weight/weight_adj and weight_quantized are each allocated on ONE side
  // only, matching nn->quantized -- exactly the invariant nn_free() (and
  // nn_quantize()/nn_dequantize()) already rely on elsewhere in this file:
  // a float model never has weight_quantized allocated, and a quantized
  // model never has weight/weight_adj. Allocating both unconditionally
  // would leave whichever side nn_free()'s matching branch doesn't look at
  // leaked. Both have float biases.
  nn->layer_type = (uint8_t *)calloc(depth, sizeof(*nn->layer_type));
  nn->width = (uint32_t *)calloc(depth, sizeof(*nn->width));
  nn->activation = (uint8_t *)calloc(depth, sizeof(*nn->activation));
  nn->config = (void **)calloc(depth, sizeof(*nn->config));
  nn->neuron = (float **)calloc(depth, sizeof(*nn->neuron));
  nn->loss = (float **)calloc(depth, sizeof(*nn->loss));
  nn->preact = (float **)calloc(depth, sizeof(*nn->preact));
  nn->weight_scale = (float **)calloc(depth, sizeof(*nn->weight_scale));
  nn->bias = (float **)calloc(depth, sizeof(*nn->bias));
  nn->pool_argmax = (int **)calloc(depth, sizeof(*nn->pool_argmax));
  // dropout_scale is training-only scratch (see its field comment in nn.h)
  // that an inplace-loaded (inference-only) model never populates or reads;
  // still allocated (all-NULL) so nn_free() can safely iterate it uniformly.
  nn->dropout_scale = (float **)calloc(depth, sizeof(*nn->dropout_scale));
  // Same reasoning as dropout_scale above -- training-only, unused by an
  // inplace-loaded model -- and calloc's all-zero (false) is exactly the
  // "no mask sampled yet" starting state nn_add_layer() also gives it.
  nn->dropout_mask_valid = (bool *)calloc(depth, sizeof(*nn->dropout_mask_valid));
  // Per RNN layer, holds the previous-hidden-state cache (see its field
  // comment in nn.h) -- unlike dropout_scale, this IS populated by every
  // forward pass (including nn_predict()/nn_error() on an immutable model),
  // so it's allocated per-layer below regardless of `copy`, not just when
  // copy == true.
  nn->rnn_hidden_prev = (float **)calloc(depth, sizeof(*nn->rnn_hidden_prev));
  // Per LSTM layer: cell state (lstm_cell, persistent -- like neuron[] but
  // for c) and its two backward-pass caches (lstm_cache, lstm_gate_grad).
  // All three are populated by every forward pass, same reasoning as
  // rnn_hidden_prev above -- allocated per-layer below regardless of `copy`.
  nn->lstm_cell = (float **)calloc(depth, sizeof(*nn->lstm_cell));
  nn->lstm_cache = (float **)calloc(depth, sizeof(*nn->lstm_cache));
  nn->lstm_gate_grad = (float **)calloc(depth, sizeof(*nn->lstm_gate_grad));
  // Per GRU layer: its one backward-pass cache (gru_cache) and gate-grad
  // buffer (gru_gate_grad) -- no separate persistent-state array, unlike
  // LSTM's lstm_cell, since GRU's one state lives in neuron[] like RNN's.
  nn->gru_cache = (float **)calloc(depth, sizeof(*nn->gru_cache));
  nn->gru_gate_grad = (float **)calloc(depth, sizeof(*nn->gru_gate_grad));
  bool top_level_ok = nn->layer_type && nn->width && nn->activation && nn->config &&
      nn->neuron && nn->loss && nn->preact && nn->weight_scale && nn->bias &&
      nn->pool_argmax && nn->dropout_scale && nn->dropout_mask_valid && nn->rnn_hidden_prev &&
      nn->lstm_cell && nn->lstm_cache && nn->lstm_gate_grad &&
      nn->gru_cache && nn->gru_gate_grad;
  if (nn->quantized) {
    nn->weight_quantized = (int8_t **)calloc(depth, sizeof(*nn->weight_quantized));
    top_level_ok = top_level_ok && nn->weight_quantized;
  } else {
    nn->weight = (float **)calloc(depth, sizeof(*nn->weight));
    nn->weight_adj = (float **)calloc(depth, sizeof(*nn->weight_adj));
    // Optimizer moment buffers, same top-level-only allocation as
    // weight_adj: every entry starts NULL (nn->optimizer is NN_OPTIMIZER_SGD
    // by default, set below), and stays that way unless/until a caller
    // later calls nn_set_optimizer() on this (necessarily mutable, copy ==
    // true) model.
    nn->weight_moment1 = (float **)calloc(depth, sizeof(*nn->weight_moment1));
    nn->weight_moment2 = (float **)calloc(depth, sizeof(*nn->weight_moment2));
    nn->bias_moment1 = (float **)calloc(depth, sizeof(*nn->bias_moment1));
    nn->bias_moment2 = (float **)calloc(depth, sizeof(*nn->bias_moment2));
    top_level_ok = top_level_ok && nn->weight && nn->weight_adj && nn->bias &&
      nn->weight_moment1 && nn->weight_moment2 && nn->bias_moment1 && nn->bias_moment2;
  }
  if (!top_level_ok) {
    nn_free(nn);
    return NULL;
  }
  nn->depth = depth;

  // Layer descriptors: layer_type/width/activation/config for every layer,
  // including layer 0 (INPUT), which -- like the rest of this format's
  // header -- is small and simply copied rather than aliased.
  for (uint32_t i = 0; i < depth; i++) {
    uint32_t layer_type, width, activation;
    if (!nn_reader_read_padded(&r, &layer_type, sizeof(layer_type)) ||
        !nn_reader_read_padded(&r, &width, sizeof(width)) ||
        !nn_reader_read_padded(&r, &activation, sizeof(activation)))
      goto fail;
    // This loader builds layers directly rather than through nn_add_layer(),
    // so check the types here -- on the full 32-bit fields, before they're
    // narrowed to uint8_t (which would turn e.g. 258 into a valid 2).
    if (nn_check_layer_types(layer_type, activation) != NN_ERROR_NONE)
      goto fail;
    nn->layer_type[i] = (uint8_t)layer_type;
    nn->width[i] = width;
    nn->activation[i] = (uint8_t)activation;
    uint8_t stored[NN_CNN_FILE_SIZE];
    if (layer_type == LAYER_TYPE_CNN) {
      cnn_t *c = (cnn_t *)malloc(sizeof(cnn_t));
      if (!c || !nn_reader_read_padded(&r, stored, NN_CNN_FILE_SIZE) || !nn_cnn_from_file(stored, c)) {
        free(c);
        goto fail;
      }
      nn->config[i] = c;
    } else if (layer_type == LAYER_TYPE_POOL) {
      pool_t *p = (pool_t *)malloc(sizeof(pool_t));
      if (!p || !nn_reader_read_padded(&r, stored, NN_POOL_FILE_SIZE) || !nn_pool_from_file(stored, p)) {
        free(p);
        goto fail;
      }
      nn->config[i] = p;
    } else if (layer_type == LAYER_TYPE_DROPOUT) {
      dropout_t *d = (dropout_t *)malloc(sizeof(dropout_t));
      if (!d || !nn_reader_read_padded(&r, d, sizeof(dropout_t))) {
        free(d);
        goto fail;
      }
      nn->config[i] = d;
    }
    // Check the layer's shape against the previous layer, the same way
    // nn_add_layer() does, and that the stored width and cached CNN/POOL
    // output dims are the ones its config implies: the forward pass sizes
    // and indexes its buffers from all of them.
    uint32_t expected_width;
    int out_w, out_h;
    if (nn_check_layer_shape(layer_type, width, nn->config[i], i > 0, i > 0 ? nn->width[i - 1] : 0,
                             "nn_load_model_inplace", &expected_width, &out_w, &out_h) != NN_ERROR_NONE)
      goto fail;
    if (width != expected_width) {
      fprintf(stderr, "nn_load_model_inplace: layer %" PRIu32 " width %" PRIu32 " doesn't match its config (expected %" PRIu32 ")\n", i, width, expected_width);
      goto fail;
    }
    if ((layer_type == LAYER_TYPE_CNN &&
         (((cnn_t *)nn->config[i])->out_w != out_w || ((cnn_t *)nn->config[i])->out_h != out_h)) ||
        (layer_type == LAYER_TYPE_POOL &&
         (((pool_t *)nn->config[i])->out_w != out_w || ((pool_t *)nn->config[i])->out_h != out_h))) {
      fprintf(stderr, "nn_load_model_inplace: layer %" PRIu32 " cached output dims don't match its config\n", i);
      goto fail;
    }
  }

  // The weights and biases these layers need -- 4 bytes each in a float
  // model, at least 1 in a quantized one -- must fit in what's left of the
  // buffer, checked before allocating activation buffers sized from the
  // same (possibly corrupt) widths.
  {
    const uint64_t params_room = nn_reader_remaining(&r) / (nn->quantized ? 1 : sizeof(float));
    uint64_t params_needed = 0;
    for (uint32_t i = 1; i < depth; i++) {
      if (nn->layer_type[i] == LAYER_TYPE_POOL || nn->layer_type[i] == LAYER_TYPE_DROPOUT)
        continue;
      uint64_t rows, row_len, bias_count;
      nn_layer_shape(nn->layer_type[i], nn->width[i], nn->width[i - 1], nn->config[i], &rows, &row_len, &bias_count);
      // Each layer is under 2^62 values (widths are checked), and the total
      // is checked as it grows, so this can't overflow.
      params_needed += rows * row_len + bias_count;
      if (params_needed > params_room)
        goto fail;
    }
  }

  // An immutable model only ever runs forward, and a forward pass reads
  // nothing but the layer just below the one it's computing, so every
  // non-recurrent layer's activations can live in one of two buffers
  // shared by the whole network, alternating layer by layer, instead of in
  // two buffers of its own (neuron[] and preact[]). preact[] shares
  // neuron[]'s storage: every layer type writes each element's preact and
  // then its activation from it, element by element, so the activation
  // simply overwrites the value it was computed from. That makes the RAM
  // two full-width buffers of the widest layers instead of two per layer --
  // on a CNN, where the first convolution's output dominates, about a third
  // of what it was. Recurrent layers keep their own neuron[]/preact[]
  // (their neuron[] is persistent state), allocated in the loop below.
  // A mutable (copy == true) model may be trained, and backprop needs
  // every layer's activations at once, so it keeps per-layer buffers too.
  size_t shared_width[2] = {0, 0};
  if (!copy) {
    int side = 0;
    for (uint32_t L = 1; L < depth; L++) {
      if (nn_is_recurrent_layer_type(nn->layer_type[L]))
        continue;
      if (nn->width[L] > shared_width[side])
        shared_width[side] = nn->width[L];
      side = 1 - side;
    }
    if (shared_width[0] + shared_width[1] > 0) {
      nn->activation_buffer = (float *)malloc((shared_width[0] + shared_width[1]) * sizeof(float));
      if (!nn->activation_buffer)
        goto fail;
    }
  }

  // Per-layer activation buffers (owned, small) and weight/bias data (for
  // everything but LAYER_TYPE_POOL/LAYER_TYPE_DROPOUT, which have neither):
  // aliased directly into `data` when copy == false, or allocated fresh and
  // copied out of it when copy == true (see nn_reader_obtain()) -- either
  // way, this loop never calls malloc() for weight/weight_quantized/
  // weight_scale/bias itself.
  int side = 0;
  for (uint32_t L = 1; L < depth; L++) {
    if (nn_owns_activations(nn, (int)L)) {
      nn->neuron[L] = (float *)malloc((size_t)nn->width[L] * sizeof(float));
      nn->preact[L] = (float *)malloc((size_t)nn->width[L] * sizeof(float));
      if (!nn->neuron[L] || !nn->preact[L])
        goto fail;
    } else {
      // Same alternation as the sizing pass above.
      nn->neuron[L] = nn->activation_buffer + (side ? shared_width[0] : 0);
      nn->preact[L] = nn->neuron[L];
      side = 1 - side;
    }
    if (nn->layer_type[L] == LAYER_TYPE_RNN) {
      // neuron[L] doubles as this layer's hidden state (see LAYER_TYPE_RNN's
      // comment in nn.h) and must start at all-zeros, matching
      // nn_add_layer(); malloc() above left it uninitialized.
      memset(nn->neuron[L], 0, (size_t)nn->width[L] * sizeof(float));
      // Populated by every forward pass (including nn_predict()/nn_error()
      // on this immutable model, not just training) -- see rnn_hidden_prev's
      // field comment in nn.h -- so this is allocated unconditionally, not
      // gated on `copy` like weight_adj/pool_argmax/dropout_scale below.
      nn->rnn_hidden_prev[L] = (float *)malloc((size_t)nn->width[L] * sizeof(float));
      if (!nn->rnn_hidden_prev[L])
        goto fail;
    }
    if (nn->layer_type[L] == LAYER_TYPE_LSTM) {
      const int hidden = (int)nn->width[L];
      // neuron[L] doubles as this layer's hidden state h (same as RNN, and
      // for the same reason) and must start at all-zeros.
      memset(nn->neuron[L], 0, (size_t)hidden * sizeof(float));
      // The cell state c -- also persistent, also must start at all-zeros,
      // also populated by every forward pass (including on this immutable
      // model), so also allocated unconditionally here.
      nn->lstm_cell[L] = (float *)malloc((size_t)hidden * sizeof(float));
      if (!nn->lstm_cell[L])
        goto fail;
      memset(nn->lstm_cell[L], 0, (size_t)hidden * sizeof(float));
      // Cache of this timestep's previous cell/hidden state and every
      // gate's activation -- like lstm_cell, written by every forward pass
      // regardless of training, so also unconditional.
      nn->lstm_cache[L] = (float *)malloc(7 * (size_t)hidden * sizeof(float));
      if (!nn->lstm_cache[L])
        goto fail;
      if (copy) {
        // Unlike lstm_cell/lstm_cache above, this is only ever written by
        // nn_train()'s backward pass (nn_lstm_backward()), never by a
        // forward-only call -- so, like weight_adj below, it only needs to
        // exist for a mutable model.
        nn->lstm_gate_grad[L] = (float *)malloc(4 * (size_t)hidden * sizeof(float));
        if (!nn->lstm_gate_grad[L])
          goto fail;
      }
    }
    if (nn->layer_type[L] == LAYER_TYPE_GRU) {
      const int hidden = (int)nn->width[L];
      // neuron[L] doubles as this layer's hidden state h (same as RNN/LSTM,
      // and for the same reason) and must start at all-zeros. Unlike LSTM,
      // GRU has no second persistent-state array.
      memset(nn->neuron[L], 0, (size_t)hidden * sizeof(float));
      // Cache of this timestep's previous hidden state and every gate's
      // activation -- written by every forward pass regardless of
      // training, so unconditional (same reasoning as lstm_cache above).
      nn->gru_cache[L] = (float *)malloc(5 * (size_t)hidden * sizeof(float));
      if (!nn->gru_cache[L])
        goto fail;
      if (copy) {
        // Only ever written by nn_train()'s backward pass
        // (nn_gru_backward()), never by a forward-only call -- so, like
        // lstm_gate_grad above, only needs to exist for a mutable model.
        nn->gru_gate_grad[L] = (float *)malloc(3 * (size_t)hidden * sizeof(float));
        if (!nn->gru_gate_grad[L])
          goto fail;
      }
    }
    if (copy) {
      // A mutable model needs loss[L] the moment it's ever trained at all
      // (its own contents don't need pre-initializing -- nn_train()'s
      // backward pass always overwrites every element before reading it --
      // but the array itself must exist): the output layer is written
      // directly, and every hidden layer is written by the backprop loop,
      // on every single nn_train() call. nn_add_layer() always allocates
      // this for every layer too.
      nn->loss[L] = (float *)malloc((size_t)nn->width[L] * sizeof(float));
      if (!nn->loss[L])
        goto fail;
    }
    if (nn->layer_type[L] == LAYER_TYPE_POOL) {
      // Only MAX/MIN pooling's backward pass (nn_pool_backward()) reads
      // pool_argmax, and it does so unconditionally (unlike the forward
      // write side, nn_pool_forward(), which is NULL-guarded) -- match
      // nn_add_layer()'s allocation exactly (only for MAX/MIN, never for
      // AVG), or a mutable copy with MAX/MIN pooling would crash the
      // first time it's ever trained.
      if (copy) {
        pool_t *p = nn->config[L];
        if (p->pooling_type == POOLING_TYPE_MAX || p->pooling_type == POOLING_TYPE_MIN) {
          nn->pool_argmax[L] = (int *)malloc((size_t)nn->width[L] * sizeof(int));
          if (!nn->pool_argmax[L])
            goto fail;
        }
      }
      continue;
    }
    if (nn->layer_type[L] == LAYER_TYPE_DROPOUT) {
      // Unlike weight_adj/pool_argmax above, nn_dropout_forward() writes
      // into dropout_scale[L] unconditionally the moment a mutable model
      // is ever trained at all (not lazily on first actual use) -- so this
      // has to be allocated up front too, matching nn_add_layer().
      if (copy) {
        nn->dropout_scale[L] = (float *)malloc((size_t)nn->width[L] * sizeof(float));
        if (!nn->dropout_scale[L])
          goto fail;
      }
      continue;
    }
    int rows, row_len, bias_count, groups, group_len;
    quantized_layer_shape(nn, (int)L, &rows, &row_len, &bias_count);
    quantized_scale_shape(nn, (int)L, &groups, &group_len);
    void *block;
    if (nn->quantized) {
      if (!nn_reader_obtain(&r, &block, sizeof(float) * (size_t)groups, copy))
        goto fail;
      nn->weight_scale[L] = (float *)block;
      if (!nn_reader_obtain(&r, &block, sizeof(int8_t) * (size_t)rows * row_len, copy))
        goto fail;
      nn->weight_quantized[L] = (int8_t *)block;
      if (!nn_reader_obtain(&r, &block, sizeof(float) * (size_t)bias_count, copy))
        goto fail;
      nn->bias[L] = (float *)block;
    } else {
      if (!nn_reader_obtain(&r, &block, sizeof(float) * (size_t)rows * row_len, copy))
        goto fail;
      nn->weight[L] = (float *)block;
      if (!nn_reader_obtain(&r, &block, sizeof(float) * (size_t)bias_count, copy))
        goto fail;
      nn->bias[L] = (float *)block;
      if (copy && nn_layer_uses_weight_adj(nn->layer_type[L])) {
        // A mutable model needs a real (if initially zeroed) weight_adj to
        // train a CNN or recurrent layer -- nn_add_layer() allocates it
        // too; the immutable/aliased mode above leaves it NULL forever
        // since nothing is allowed to write to it there.
        nn->weight_adj[L] = (float *)calloc((size_t)rows * row_len, sizeof(float));
        if (!nn->weight_adj[L])
          goto fail;
      }
    }
  }
  if (!nn_params_finite(nn, "nn_load_model_inplace") || (nn->quantized && !nn_attach_int8_state(nn)))
    goto fail;
  return nn;
fail:
  nn_free(nn);
  return NULL;
}

// Loads a neural-net model from an "inplace"-format buffer (magic "NNP1",
// written by nn_save_model_inplace()) with zero-copy weight/bias aliasing:
// nn->weight/nn->bias (float models) or nn->weight_quantized/nn->weight_scale/
// nn->bias (quantized models) point directly into `data` instead
// of being copied into freshly malloc'd RAM. This is the entry point meant
// for microcontroller targets where the model lives in flash and RAM is
// tight: the dominant cost -- the weight matrices -- never gets duplicated
// into RAM at all. Activations, the RAM that remains, take two buffers
// shared by the whole network (nn->activation_buffer) rather than two per
// layer, since an inference-only forward pass never needs more than the
// layer it's computing and the one below it; see the comment where
// nn_load_model_inplace_impl() sizes them. RNN/LSTM/GRU layers keep their
// own, since their outputs are state carried to the next call.
//
// Requirements on `data`:
//  - It must stay valid and UNCHANGED for as long as the returned nn_t is
//    used -- typically forever, since it is normally a `static const
//    uint8_t[]` baked into flash. This is unlike nn_load_model_memory(),
//    which copies everything and only needs `data` valid for the call.
//  - It should be at least 4-byte aligned (true of any ordinary `const
//    uint8_t[]` in practice). Every field in this format sits at a
//    4-byte-aligned offset from the start of `data` (see the layout comment
//    above nn_save_model_inplace()), so a 4-byte-aligned `data` keeps every
//    aliased float/int32 access aligned too -- required on some
//    microcontroller cores (e.g. Cortex-M0), which fault on unaligned word
//    accesses.
//
// The returned model is read-only: nn_train(), nn_quantize(), nn_dequantize(),
// nn_remove_neuron(), and nn_prune_lightest_neuron() all refuse to run
// against it (nn->immutable is set to true), since each would need to
// write through the aliased pointers above. Use nn_predict()/nn_error() for
// inference. Release it with nn_free() as usual -- nn_free() checks
// immutable to know it must not free those aliased pointers, only
// the small bookkeeping this function allocates itself (layer_type/width/
// activation/config, the top-level pointer arrays, and the activation
// buffers).
nn_t *nn_load_model_inplace(const uint8_t *data, size_t size)
{
  return nn_load_model_inplace_impl(data, size, false);
}

// Loads a neural-net model from an "inplace"-format buffer the same way
// nn_load_model_inplace() does, except every weight/bias array is copied
// into a freshly owned allocation instead of aliased -- a normal, fully
// mutable model (nn->immutable is false), usable with nn_train(),
// nn_quantize(), nn_dequantize(), nn_remove_neuron(), and
// nn_prune_lightest_neuron(), at the cost of the RAM copy
// nn_load_model_inplace() exists to avoid. Intended for tools that need to
// modify an inplace-format model (e.g. quantize/dequantize converting one
// in place) rather than just run inference against it. Unlike
// nn_load_model_inplace(), `data` only needs to stay valid for the
// duration of this call, same as nn_load_model_memory().
nn_t *nn_load_model_inplace_copy(const uint8_t *data, size_t size)
{
  return nn_load_model_inplace_impl(data, size, true);
}

// Saves a neural net model to a file, in ASCII format. Floats are written
// with "%.9g": nine significant digits are always enough for the "%f" in
// nn_load_model_ascii() to read back the exact float written, so a model
// survives an ASCII round trip bit for bit, as it does a binary one. (Files
// from before this, written with "%f", load as they always did.)
nn_error_t nn_save_model_ascii(nn_t *nn, const char *path)
{
  // Every loader refuses a model with a NaN or infinite weight, bias, or
  // scale, so don't write one: checked before fopen(), so that a training
  // run that diverged doesn't replace the last good model at `path` with
  // a file nothing can load.
  if (!nn || !nn_params_finite(nn, "nn_save_model_ascii"))
    return NN_ERROR_INVALID_ARGUMENT;
  FILE *file = fopen(path, "w");
  if (file == NULL)
    return NN_ERROR_FILE_WRITE;
  // Write quantized flag: 0 = floating, 1 = fixed point
  fprintf(file, "%d\n", nn->quantized ? 1 : 0);
  // Write model version (major, minor, patch, build)
  fprintf(file, "%hhu %hhu %hhu %hhu\n", nn->version_major, nn->version_minor, nn->version_patch, nn->version_build);
  // Write depth
  fprintf(file, "%" PRId32 "\n", nn->depth);
  // Write each layer's type, width, and activation
  for (int i = 0; i < (int)nn->depth; i++) {
    // fprintf(file, "%d %" PRId32 " %d\n", nn->layer_type[i], nn->width[i], nn->activation[i]);
    fprintf(file, "%d %" PRId32 " %d", nn->layer_type[i], nn->width[i], nn->activation[i]);
    if (nn->layer_type[i] == LAYER_TYPE_CNN) {
      cnn_t *c = nn->config[i];
      fprintf(file, " %d %d %d %d %d %d %d %d %d %d", c->in_h, c->in_w, c->in_channels, c->out_channels, c->kernel_h,
              c->kernel_w, c->stride_h, c->stride_w, c->padding_h, c->padding_w);
    } else if (nn->layer_type[i] == LAYER_TYPE_POOL) {
      pool_t *p = nn->config[i];
      fprintf(file, " %d %d %d %d %d %d %d %d", p->in_h, p->in_w, p->channels, p->pool_h, p->pool_w, p->stride_h,
              p->stride_w, (int)p->pooling_type);
    } else if (nn->layer_type[i] == LAYER_TYPE_DROPOUT) {
      dropout_t *d = nn->config[i];
      fprintf(file, " %.9g", (double)d->rate);
    }
    fputc('\n', file);
  }
  // Write weights & biases
  if (!nn->quantized) {
    // Float mode: write weight_scale (0), weights, and bias
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      // The layer's placeholder
      fprintf(file, "0\n");
      if (nn->layer_type[layer] == LAYER_TYPE_CNN) {
        cnn_t *c = nn->config[layer];
        int kernels = c->out_channels * c->in_channels;
        int k_elems = c->kernel_h * c->kernel_w;
        // A second placeholder, then each kernel's placeholder and its k²
        // weights
        fprintf(file, "0\n");
        for (int k = 0; k < kernels; ++k) {
          fprintf(file, "0\n");
          for (int e = 0; e < k_elems; ++e)
            fprintf(file, "%.9g\n", nn->weight[layer][k * k_elems + e]);
        }
        for (int oc = 0; oc < c->out_channels; ++oc)
          fprintf(file, "%.9g\n", nn->bias[layer][oc]);
      } else if (nn->layer_type[layer] == LAYER_TYPE_POOL || nn->layer_type[layer] == LAYER_TYPE_DROPOUT) {
        // Pooling and dropout both have no weights/bias beyond the placeholder line already written above
      } else {
        // FC / output / RNN -- see the matching read side in
        // nn_load_model_ascii() for why row_len comes from
        // quantized_layer_shape() here instead of a hardcoded width[layer-1].
        int rows, row_len, bias_count;
        quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
        // `rows` (not width[layer]) is the right loop bound -- see the
        // matching read side's comment in nn_load_model_ascii().
        for (int i = 0; i < rows; i++) {
          // weight_scale placeholder
          fprintf(file, "0\n");
          for (int j = 0; j < row_len; j++) {
            fprintf(file, "%.9g\n", nn->weight[layer][i * row_len + j]);
          }
          fprintf(file, "%.9g\n", nn->bias[layer][i]);
        }
      }
    }
  } else {
    // Quantized mode: each row's scale and int8 weights, then the biases
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      if (nn->layer_type[layer] == LAYER_TYPE_POOL || nn->layer_type[layer] == LAYER_TYPE_DROPOUT) {
        // Pooling and dropout both have no weights/bias to write
        continue;
      }
      int rows, row_len, bias_count, groups, group_len;
      quantized_layer_shape(nn, layer, &rows, &row_len, &bias_count);
      quantized_scale_shape(nn, layer, &groups, &group_len);
      for (int g = 0; g < groups; g++) {
        fprintf(file, "%.9g\n", nn->weight_scale[layer][g]);
        for (int w = 0; w < group_len; w++) {
          fprintf(file, "%d\n", (int)nn->weight_quantized[layer][(size_t)g * group_len + w]);
        }
      }
      for (int b = 0; b < bias_count; b++)
        fprintf(file, "%.9g\n", nn->bias[layer][b]);
    }
  }
  return nn_close_written_file(file);
}

// Exports a neural net model as raw binary
nn_error_t nn_save_model_binary(nn_t *nn, const char *path)
{
  // See nn_save_model_ascii() for why this comes before fopen().
  if (!nn || !nn_params_finite(nn, "nn_save_model_binary"))
    return NN_ERROR_INVALID_ARGUMENT;
  FILE *file = fopen(path, "wb");
  if (!file)
    return NN_ERROR_FILE_WRITE;
  // Magic number
  fwrite(NN_BINARY_MAGIC, 1, NN_BINARY_MAGIC_LEN, file);
  // Quantized flag
  uint8_t qflag = nn->quantized ? 1 : 0;
  fwrite(&qflag, sizeof(qflag), 1, file);
  // Model version (major, minor, patch, build)
  fwrite(&nn->version_major, sizeof(nn->version_major), 1, file);
  fwrite(&nn->version_minor, sizeof(nn->version_minor), 1, file);
  fwrite(&nn->version_patch, sizeof(nn->version_patch), 1, file);
  fwrite(&nn->version_build, sizeof(nn->version_build), 1, file);
  // Depth
  uint32_t depth = nn->depth;
  fwrite(&depth, sizeof(depth), 1, file);
  // layer_type, width, and activation per layer
  for (uint32_t i = 0; i < depth; i++) {
    uint8_t layer_type = nn->layer_type[i];
    uint32_t w = nn->width[i];
    uint8_t a = nn->activation[i];
    fwrite(&layer_type, sizeof(layer_type), 1, file);
    fwrite(&w, sizeof(w), 1, file);
    fwrite(&a, sizeof(a), 1, file);
    if (layer_type == LAYER_TYPE_CNN) {
      cnn_t *c = nn->config[i];
      // Struct is POD -> dump
      uint8_t stored[NN_CNN_FILE_SIZE];
      nn_cnn_to_file(c, stored);
      fwrite(stored, NN_CNN_FILE_SIZE, 1, file);
    } else if (layer_type == LAYER_TYPE_POOL) {
      pool_t *p = nn->config[i];
      uint8_t stored[NN_POOL_FILE_SIZE];
      nn_pool_to_file(p, stored);
      fwrite(stored, NN_POOL_FILE_SIZE, 1, file);
    } else if (layer_type == LAYER_TYPE_DROPOUT) {
      dropout_t *d = nn->config[i];
      fwrite(d, sizeof(dropout_t), 1, file);
    }
  }
  // Weights & biases
  if (!nn->quantized) {
    // Float mode: placeholders for scales and actual floats
    for (uint32_t L = 1; L < depth; L++) {
      const float placeholder = 0.0f; // the layer's
      fwrite(&placeholder, sizeof(placeholder), 1, file);
      if (nn->layer_type[L] == LAYER_TYPE_CNN) {
        cnn_t *c = nn->config[L];
        int kernels = c->out_channels * c->in_channels;
        int k_elems = c->kernel_h * c->kernel_w;
        for (int k = 0; k < kernels; ++k) {
          float weight_scale = 0.0f;
          fwrite(&weight_scale, sizeof(weight_scale), 1, file);
          fwrite(nn->weight[L] + k * k_elems, sizeof(float), k_elems, file);
        }
        fwrite(nn->bias[L], sizeof(float), c->out_channels, file);
      } else if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT) {
        // Pooling and dropout both have no weights/bias beyond the placeholder written above
      } else {
        // FC / output / RNN -- see nn_load_model_binary_impl()'s matching
        // read side for why row_len (`prev`) comes from
        // quantized_layer_shape() here instead of a hardcoded width[L-1].
        int rows, prev, bias_count;
        quantized_layer_shape(nn, (int)L, &rows, &prev, &bias_count);
        // `rows` (not width[L]) is the right loop bound -- see the ascii
        // saver's identical comment for why (LSTM's rows == 4*width[L]).
        uint32_t curr = (uint32_t)rows;
        for (uint32_t i = 0; i < curr; i++) {
          float weight_scale = 0.0f;
          fwrite(&weight_scale, sizeof(weight_scale), 1, file);
          fwrite(nn->weight[L] + i * prev, sizeof(float), prev, file);
          fwrite(&nn->bias[L][i], sizeof(float), 1, file);
        }
      }
    }
  } else {
    // Quantized mode: real scales and int8 quantized data
    for (uint32_t L = 1; L < depth; L++) {
      if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT) {
        // Pooling and dropout both have no weights/bias to write
        continue;
      }
      int rows, row_len, bias_count, groups, group_len;
      quantized_layer_shape(nn, L, &rows, &row_len, &bias_count);
      quantized_scale_shape(nn, L, &groups, &group_len);
      for (int g = 0; g < groups; g++) {
        // The scale group's (a neuron, or a CNN output channel) scale
        fwrite(&nn->weight_scale[L][g], sizeof(float), 1, file);
        // Quantized weights
        fwrite(nn->weight_quantized[L] + (size_t)g * group_len, sizeof(int8_t), group_len, file);
      }
      // Float biases (one per output channel for CNN, one per row for the rest)
      fwrite(nn->bias[L], sizeof(float), bias_count, file);
    }
  }
  return nn_close_written_file(file);
}

// Peeks a model file's first few bytes to report which format it's in
// (see nn_model_format_t in nn.h), without loading the model.
nn_model_format_t nn_model_format(const char *path)
{
  FILE *file = fopen(path, "rb");
  if (!file)
    return NN_MODEL_FORMAT_UNKNOWN;
  uint8_t magic[4]; // NN_BINARY_MAGIC_LEN == NN_INPLACE_MAGIC_LEN == 4
  size_t n = fread(magic, 1, sizeof(magic), file);
  fclose(file);
  if (n == NN_BINARY_MAGIC_LEN && memcmp(magic, NN_BINARY_MAGIC, NN_BINARY_MAGIC_LEN) == 0)
    return NN_MODEL_FORMAT_BINARY;
  if (n == NN_INPLACE_MAGIC_LEN && memcmp(magic, NN_INPLACE_MAGIC, NN_INPLACE_MAGIC_LEN) == 0)
    return NN_MODEL_FORMAT_INPLACE;
  return NN_MODEL_FORMAT_ASCII;
}

// Loads an inplace-format model file through nn_load_model_inplace_copy():
// reads the whole file into a temporary buffer, which the copy no longer
// needs once loaded.
static nn_t *nn_load_model_inplace_file(const char *path)
{
  FILE *file = fopen(path, "rb");
  if (!file)
    return NULL;
  long size = nn_file_size(file);
  uint8_t *buf = size > 0 ? (uint8_t *)malloc((size_t)size) : NULL; // a positive long fits in size_t
  bool ok = buf && fread(buf, 1, (size_t)size, file) == (size_t)size;
  fclose(file);
  nn_t *nn = ok ? nn_load_model_inplace_copy(buf, (size_t)size) : NULL;
  free(buf);
  return nn;
}

// Loads a model file in any of the three formats, as nn_model_format()
// identifies it.
nn_t *nn_load_model(const char *path)
{
  switch (nn_model_format(path)) {
    case NN_MODEL_FORMAT_ASCII:   return nn_load_model_ascii(path);
    case NN_MODEL_FORMAT_BINARY:  return nn_load_model_binary(path);
    case NN_MODEL_FORMAT_INPLACE: return nn_load_model_inplace_file(path);
    default:                      return NULL;
  }
}

// The format nn_save_model() writes to `path`: binary if it ends in ".bin"
// (case-insensitive), ascii otherwise.
static nn_model_format_t nn_format_for_path(const char *path)
{
  size_t path_len = strlen(path);
  static const char ext[] = ".bin";
  size_t ext_len = sizeof(ext) - 1;
  bool is_binary = path_len >= ext_len;
  for (size_t i = 0; is_binary && i < ext_len; i++)
    is_binary = tolower((unsigned char)path[path_len - ext_len + i]) == ext[i];
  return is_binary ? NN_MODEL_FORMAT_BINARY : NN_MODEL_FORMAT_ASCII;
}

// Saves a model file, writing binary format if `path` ends in ".bin"
// (case-insensitive) and ascii format otherwise.
nn_error_t nn_save_model(nn_t *nn, const char *path)
{
  return nn_format_for_path(path) == NN_MODEL_FORMAT_BINARY ? nn_save_model_binary(nn, path)
                                                             : nn_save_model_ascii(nn, path);
}

// See the comment on this in nn.h.
nn_error_t nn_save_model_format(nn_t *nn, const char *path, nn_model_format_t format)
{
  switch (format) {
    case NN_MODEL_FORMAT_ASCII:
      return nn_save_model_ascii(nn, path);
    case NN_MODEL_FORMAT_BINARY:
      return nn_save_model_binary(nn, path);
    case NN_MODEL_FORMAT_INPLACE:
      return nn_save_model_inplace(nn, path);
    case NN_MODEL_FORMAT_UNKNOWN:
      return nn_save_model(nn, path);
  }
  return NN_ERROR_INVALID_ARGUMENT;
}

// See the comment on this in nn.h.
nn_error_t nn_save_model_replace(nn_t *nn, const char *path, nn_model_format_t format)
{
  if (!path)
    return NN_ERROR_INVALID_ARGUMENT;
  // Chosen from `path` itself: the temporary file's name doesn't end in
  // ".bin" even when `path` does.
  if (format == NN_MODEL_FORMAT_UNKNOWN)
    format = nn_format_for_path(path);
  size_t path_len = strlen(path);
  static const char suffix[] = ".tmp";
  char *temp_path = malloc(path_len + sizeof(suffix));
  if (!temp_path)
    return NN_ERROR_OUT_OF_MEMORY;
  memcpy(temp_path, path, path_len);
  memcpy(temp_path + path_len, suffix, sizeof(suffix));
  nn_error_t err = nn_save_model_format(nn, temp_path, format);
  // rename() within one directory replaces `path` in a single step on
  // POSIX systems: a reader sees the old file or the new one, never part
  // of either.
  if (err == NN_ERROR_NONE && rename(temp_path, path) != 0)
    err = NN_ERROR_FILE_WRITE;
  if (err != NN_ERROR_NONE)
    remove(temp_path);
  free(temp_path);
  return err;
}

// True for the layer types nn_remove_neuron() can't remove a neuron from,
// or remove a neuron through when they come next -- see the comment in
// nn_remove_neuron() for why each one is excluded.
static bool nn_layer_blocks_neuron_removal(uint8_t layer_type)
{
  return layer_type == LAYER_TYPE_CNN || layer_type == LAYER_TYPE_POOL ||
         layer_type == LAYER_TYPE_DROPOUT || layer_type == LAYER_TYPE_RNN ||
         layer_type == LAYER_TYPE_LSTM || layer_type == LAYER_TYPE_GRU;
}

// Shrinks a block to `size` (> 0) bytes. If realloc() fails, the old block
// is still valid -- just larger than needed -- so it's kept rather than
// lost. That makes shrinking an array infallible, which lets
// nn_remove_neuron() reshape a model without being able to fail halfway.
static void *nn_shrink(void *p, size_t size)
{
  void *q = size ? realloc(p, size) : NULL;
  return q ? q : p;
}

nn_error_t nn_remove_neuron(nn_t *nn, int layer, int neuron_index)
{
  if (nn == NULL || layer <= 0 || layer >= (int)nn->depth || neuron_index < 0 || neuron_index >= (int)nn->width[layer]) {
    return NN_ERROR_INVALID_ARGUMENT;
  }
  if (nn->immutable) {
    // Removing a neuron reallocs/shifts weight (or weight_quantized) and
    // bias in place, which is not possible on buffers aliased into the
    // caller's (read-only) buffer for a model loaded with nn_load_model_inplace().
    return NN_ERROR_READ_ONLY_MODEL;
  }
  if (nn->width[layer] <= 1) {
    // Removing a layer's last neuron would leave a zero-width layer that
    // nothing can flow through.
    return NN_ERROR_INVALID_ARGUMENT;
  }
  // A CNN/POOL layer's width is derived entirely from its cnn_t/pool_t
  // config (spatial dims x channels), not a flat list of independent
  // neurons, and its weight array (if any) isn't neuron-indexed -- there is
  // no well-defined way to "remove one neuron" from it without corrupting
  // the layer's structural computation. Likewise, if the NEXT layer is
  // CNN/POOL, its weight array has no per-input-neuron column to shrink.
  // DROPOUT is neuron-indexed (same width as its input, 1:1), so it doesn't
  // have that structural problem, but it introduces a different one: this
  // function only ever adjusts the ONE layer immediately after `layer`
  // (shrinking its input-column count to match). A DROPOUT layer has no
  // weight matrix of its own to shrink, so removing a neuron *through* it
  // would need to cascade the adjustment one hop further, to whatever comes
  // after the DROPOUT layer -- not implemented, so it's rejected the same
  // way CNN/POOL are, for a different reason.
  // RNN is rejected for yet another reason: removing neuron k from an RNN
  // layer would have to shrink both a ROW (like FC/OUTPUT) AND, because the
  // recurrent half of every row is indexed by this same layer's own
  // neurons, a COLUMN of every remaining row (the one at row_len_in + k) --
  // a self-referential shrink this function has no logic for. And if the
  // NEXT layer is RNN, its row layout is [width[layer] input columns |
  // width[layer+1] recurrent columns] rather than the plain
  // width[layer]-wide row the generic column-removal logic below assumes,
  // so that combination is rejected too. LSTM and GRU are rejected for the
  // same two reasons as RNN, just with four (LSTM) or three (GRU) gate rows
  // per hidden unit instead of one (see quantized_layer_shape()) -- the
  // self-referential shrink problem and the wider-than-width[layer]
  // next-layer row both still apply.
  if (nn_layer_blocks_neuron_removal(nn->layer_type[layer]) ||
      (layer + 1 < (int)nn->depth && nn_layer_blocks_neuron_removal(nn->layer_type[layer + 1]))) {
    return NN_ERROR_UNSUPPORTED_LAYER;
  }
  int old_width = nn->width[layer];
  const bool has_next = layer + 1 < (int)nn->depth;
  // Everything that can fail happens here, before the model changes, so
  // an error return always means the model is untouched. That's the new,
  // zeroed optimizer moment buffers for the two reshaped layers: they're
  // reset rather than migrated (see below), so they can be built at their
  // new sizes up front. Only a mutable float model with MOMENTUM/ADAM has
  // any -- a quantized one has none (nn_quantize() already freed them).
  // The shrinks below can't fail: see nn_shrink().
  float *moments[2][4] = {{NULL}}; // [layer, layer + 1][weight_moment1, weight_moment2, bias_moment1, bias_moment2]
  if (!nn->quantized && nn->optimizer != NN_OPTIMIZER_SGD) {
    // Both layers are FC/OUTPUT (checked above): rows x previous width
    // weights, one bias per row.
    const size_t weights[2] = {(size_t)(old_width - 1) * nn->width[layer - 1],
                               has_next ? (size_t)nn->width[layer + 1] * (old_width - 1) : 0};
    const size_t biases[2] = {(size_t)old_width - 1, has_next ? nn->width[layer + 1] : 0};
    const bool adam = nn->optimizer == NN_OPTIMIZER_ADAM;
    bool ok = true;
    for (int l = 0; l < (has_next ? 2 : 1); l++) {
      moments[l][0] = (float *)calloc(weights[l], sizeof(float));
      moments[l][2] = (float *)calloc(biases[l], sizeof(float));
      ok = ok && moments[l][0] && moments[l][2];
      if (adam) {
        moments[l][1] = (float *)calloc(weights[l], sizeof(float));
        moments[l][3] = (float *)calloc(biases[l], sizeof(float));
        ok = ok && moments[l][1] && moments[l][3];
      }
    }
    if (!ok) {
      for (int l = 0; l < 2; l++)
        for (int m = 0; m < 4; m++)
          free(moments[l][m]);
      return NN_ERROR_OUT_OF_MEMORY;
    }
  }
  // Any partial mini-batch or BPTT history is shaped to the layers being
  // resized; drop it.
  nn_batch_free(nn);
  nn_bptt_free(nn);
  // Both `layer` and (if present) `layer + 1` are guaranteed FC/OUTPUT by
  // the guards above, so their weight buffers are always the generic flat,
  // row-major [width[L] x width[L-1]] layout -- no CNN/POOL shape to worry
  // about here.
  int in_row_len = (int)nn->width[layer - 1]; // this layer's row length (unaffected by removing a row)
  // Shift out neuron / preact / loss in this layer
  memmove(&nn->neuron[layer][neuron_index], &nn->neuron[layer][neuron_index + 1], sizeof(float) * (old_width - neuron_index - 1));
  memmove(&nn->preact[layer][neuron_index], &nn->preact[layer][neuron_index + 1], sizeof(float) * (old_width - neuron_index - 1));
  memmove(&nn->loss[layer][neuron_index], &nn->loss[layer][neuron_index + 1], sizeof(float) * (old_width - neuron_index - 1));
  // Remove row `neuron_index` (in_row_len elements) from this layer's own
  // flat weight buffer, then shrink the buffer to match.
  if (nn->quantized) {
    int8_t *wq = nn->weight_quantized[layer];
    memmove(wq + neuron_index * in_row_len, wq + (neuron_index + 1) * in_row_len,
            sizeof(int8_t) * (size_t)(old_width - neuron_index - 1) * in_row_len);
    nn->weight_quantized[layer] = (int8_t *)nn_shrink(wq, sizeof(int8_t) * (size_t)(old_width - 1) * in_row_len);
    // Each row has its own scale, so the row's scale goes with it.
    // Otherwise every later row would be dequantized with the next row's.
    memmove(&nn->weight_scale[layer][neuron_index], &nn->weight_scale[layer][neuron_index + 1], sizeof(float) * (old_width - neuron_index - 1));
    nn->weight_scale[layer] = (float *)nn_shrink(nn->weight_scale[layer], sizeof(float) * (old_width - 1));
    // The float side arrays (weight[layer], weight_adj[layer]) are NULL here, so we must NOT touch them in quantized mode.
  } else {
    float *w = nn->weight[layer];
    memmove(w + neuron_index * in_row_len, w + (neuron_index + 1) * in_row_len,
            sizeof(float) * (size_t)(old_width - neuron_index - 1) * in_row_len);
    nn->weight[layer] = (float *)nn_shrink(w, sizeof(float) * (size_t)(old_width - 1) * in_row_len);
    // Only FC and OUTPUT layers get this far, and they have no weight_adj
    // (see nn_layer_uses_weight_adj()).
  }
  // Shift the biases in bias[layer], float in either mode.
  memmove(&nn->bias[layer][neuron_index], &nn->bias[layer][neuron_index + 1], sizeof(float) * (old_width - neuron_index - 1));
  nn->bias[layer] = (float *)nn_shrink(nn->bias[layer], sizeof(float) * (old_width - 1));
  // Update next layer's weights to remove the input connection from this
  // neuron: every row of layer+1's weight matrix must have column
  // `neuron_index` removed, shrinking its stride from old_width to
  // old_width-1. Since the buffer is row-major and the new stride is
  // smaller, this is done in place, row by row in increasing order: first
  // splice the column out of the row (in place, at its old offset), then
  // slide the now-shorter row down to its new tighter offset. Processing in
  // increasing order guarantees the slide-down for earlier rows never
  // reaches into a later row's not-yet-read data (row r's old data starts
  // at r*old_width, while all earlier rows' slides finish by r*(old_width-1),
  // which is always <= r*old_width).
  if (has_next) {
    int old_prev_width = old_width;
    int new_prev_width = old_width - 1;
    int next_width = nn->width[layer + 1];
    if (nn->quantized) {
      int8_t *wq_next = nn->weight_quantized[layer + 1];
      for (int r = 0; r < next_width; r++) {
        int8_t *old_row = wq_next + (size_t)r * old_prev_width;
        memmove(old_row + neuron_index, old_row + neuron_index + 1, sizeof(int8_t) * (old_prev_width - neuron_index - 1));
        memmove(wq_next + (size_t)r * new_prev_width, old_row, sizeof(int8_t) * new_prev_width);
      }
      nn->weight_quantized[layer + 1] = (int8_t *)nn_shrink(wq_next, sizeof(int8_t) * (size_t)next_width * new_prev_width);
      // Do NOT touch any biases in layer+1.
    } else {
      float *w_next = nn->weight[layer + 1];
      for (int r = 0; r < next_width; r++) {
        float *old_row = w_next + (size_t)r * old_prev_width;
        memmove(old_row + neuron_index, old_row + neuron_index + 1, sizeof(float) * (old_prev_width - neuron_index - 1));
        memmove(w_next + (size_t)r * new_prev_width, old_row, sizeof(float) * new_prev_width);
      }
      nn->weight[layer + 1] = (float *)nn_shrink(w_next, sizeof(float) * (size_t)next_width * new_prev_width);
      // Do NOT touch any biases in layer+1.
    }
  }
  // Decrement the width of this layer
  nn->width[layer] = old_width - 1;
  // A quantized model's row sums (see weight_sum in nn.h): this layer has
  // a row fewer, and each of the next layer's rows a weight fewer. Summed
  // again, into the arrays they already have, which are big enough: no
  // layer got wider. (Nor did any layer's inputs, so input_quantized is
  // still big enough too.)
  if (nn->quantized) {
    for (int l = layer; l <= layer + (has_next ? 1 : 0); l++)
      if (nn->weight_sum[l])
        nn_sum_weight_rows(nn, nn->weight_quantized, nn->weight_sum, l);
  }
  // Reset (not migrate) this layer's and layer+1's optimizer moment
  // buffers to match their new shape, swapping in the zeroed ones
  // allocated above: unlike weight/bias themselves, this state has no
  // well-defined per-weight correspondence to preserve across a reshape
  // (see nn_optimizer_alloc_layer()'s comment) -- restarting a few steps of
  // momentum/Adam warmup right after a prune is a negligible, one-time cost
  // next to the alternative of migrating it element-by-element.
  if (!nn->quantized) {
    for (int l = 0; l < (has_next ? 2 : 1); l++) {
      free(nn->weight_moment1[layer + l]); nn->weight_moment1[layer + l] = moments[l][0];
      free(nn->weight_moment2[layer + l]); nn->weight_moment2[layer + l] = moments[l][1];
      free(nn->bias_moment1[layer + l]); nn->bias_moment1[layer + l] = moments[l][2];
      free(nn->bias_moment2[layer + l]); nn->bias_moment2[layer + l] = moments[l][3];
    }
  }
  return NN_ERROR_NONE;
}

// Returns the total weight associated with a given neuron, defined as the sum
// of the absolute values of both: Input weights (weights feeding into the
// neuron from the previous layer) Output weights (weights going out from the
// neuron to the next layer)
float nn_get_total_neuron_weight(nn_t *nn, int layer, int neuron_index)
{
  if (nn == NULL || layer <= 0 || layer >= (int)nn->depth || neuron_index < 0 ||
      neuron_index >= (int)nn->width[layer]) {
    return 0.0f;
  }
  // CNN/POOL layers aren't neuron-indexed the way this function assumes
  // (see nn_remove_neuron() for why), DROPOUT has no weight matrix at all,
  // and RNN's row mixes input and recurrent columns in a layout this
  // function doesn't account for (and is rejected by nn_remove_neuron()
  // regardless) -- there's no meaningful "neuron weight" to report for any
  // of them.
  if (nn->layer_type[layer] == LAYER_TYPE_CNN || nn->layer_type[layer] == LAYER_TYPE_POOL ||
      nn->layer_type[layer] == LAYER_TYPE_DROPOUT || nn->layer_type[layer] == LAYER_TYPE_RNN ||
      nn->layer_type[layer] == LAYER_TYPE_LSTM || nn->layer_type[layer] == LAYER_TYPE_GRU) {
    return 0.0f;
  }
  float total = 0.0f;
  // Sum absolute values of input weights (previous layer to this neuron)
  int in_row_len = (int)nn->width[layer - 1];
  for (int i = 0; i < in_row_len; i++) {
    if (nn->quantized) {
      // For quantized models, we use the quantized weights
      total += fabsf((float)nn->weight_quantized[layer][neuron_index * in_row_len + i] * nn->weight_scale[layer][neuron_index]);
    } else {
      // For float models, we use the float weights directly
      total += fabsf(nn->weight[layer][neuron_index * in_row_len + i]);
    }
  }
  // Sum absolute values of output weights (this neuron to next layer), only
  // when the next layer's weight array is itself neuron-indexed with a
  // plain width[layer]-wide row (FC/OUTPUT) -- an RNN next layer's row is
  // width[layer]+width[layer+1] wide (input columns followed by its own
  // recurrent columns), which next_row_len below does not account for.
  if (layer + 1 < (int)nn->depth &&
      nn->layer_type[layer + 1] != LAYER_TYPE_CNN && nn->layer_type[layer + 1] != LAYER_TYPE_POOL &&
      nn->layer_type[layer + 1] != LAYER_TYPE_DROPOUT && nn->layer_type[layer + 1] != LAYER_TYPE_RNN &&
      nn->layer_type[layer + 1] != LAYER_TYPE_LSTM && nn->layer_type[layer + 1] != LAYER_TYPE_GRU) {
    int next_row_len = (int)nn->width[layer]; // layer+1's row length == this layer's width
    for (int i = 0; i < (int)nn->width[layer + 1]; i++) {
      if (nn->quantized) {
        // For quantized models, we use the quantized weights
        total += fabsf((float)nn->weight_quantized[layer + 1][i * next_row_len + neuron_index] * nn->weight_scale[layer + 1][i]);
      } else {
        // For float models, we use the float weights directly
        total += fabsf(nn->weight[layer + 1][i * next_row_len + neuron_index]);
      }
    }
  }
  return total;
}

bool nn_prune_lightest_neuron(nn_t *nn)
{
  if (nn == NULL || nn->depth < 2) {
    // Invalid or uninitialized network
    return false;
  }
  if (nn->immutable) {
    // nn_remove_neuron() below would refuse anyway; checking first just
    // skips the search.
    return false;
  }
  int lightest_layer = -1;
  int lightest_index = -1;
  float min_weight = FLT_MAX;
  // Search all hidden layers (1..depth-2), skipping every layer
  // nn_remove_neuron() would refuse: a CNN/POOL/DROPOUT/RNN/LSTM/GRU layer,
  // a layer followed by one, or a layer already down to its last neuron.
  // This isn't just an optimization: a refused layer's neuron could
  // otherwise win the search below (nn_get_total_neuron_weight() returns
  // 0.0f for all six layer types), and every prune attempt would then fail
  // even though other layers still had neurons to remove.
  for (int layer = 1; layer < (int)nn->depth - 1; layer++) {
    if (nn_layer_blocks_neuron_removal(nn->layer_type[layer]) ||
        nn_layer_blocks_neuron_removal(nn->layer_type[layer + 1]) ||
        nn->width[layer] <= 1) {
      continue;
    }
    for (int neuron = 0; neuron < (int)nn->width[layer]; neuron++) {
      float tot = nn_get_total_neuron_weight(nn, layer, neuron);
      if (tot < min_weight) {
        min_weight = tot;
        lightest_layer = layer;
        lightest_index = neuron;
      }
    }
  }
  if (lightest_layer < 0) {
    return false;
  }
  return nn_remove_neuron(nn, lightest_layer, lightest_index) == NN_ERROR_NONE;
}

// nn_quantize_inputs() for a CNN layer with padding: its inputs x
// (in_channels planes of in_h x in_w) quantized the same way, into qp,
// each plane with a border of the zero point, which stands for 0, around
// it, padding_h bytes above and below and padding_w left and right:
// (in_h + 2 padding_h) x (in_w + 2 padding_w) bytes a channel. Then every receptive field lies wholly inside qp, and
// nn_conv_field() copies it without checking each byte for the border,
// which on a Cortex-M33 made a field touching it over 4 times slower
// than one inside. Returns the scale, and the zero point in *zero_point.
static float nn_quantize_padded(const cnn_t *cnn, const float *x, uint8_t *qp, int32_t *zero_point)
{
    const int ph = cnn->padding_h, p = cnn->padding_w, in_w = cnn->in_w, pw = in_w + 2 * p;
    float scale, inv;
    if (!nn_quantize_range(x, cnn->in_channels * cnn->in_h * in_w, &scale, &inv, zero_point)) {
        memset(qp, 0, nn_conv_padded_len(cnn)); // every q 0, and the zero point too
        return scale;
    }
    const int32_t z = *zero_point;
    const uint8_t pad = (uint8_t)z;
    for (int ic = 0; ic < cnn->in_channels; ++ic) {
        for (int t = 0; t < ph * pw; ++t)
            *qp++ = pad; // the top border
        for (int y = 0; y < cnn->in_h; ++y, x += in_w) {
            for (int t = 0; t < p; ++t)
                *qp++ = pad;
            nn_quantize_row(x, in_w, qp, inv, z);
            qp += in_w;
            for (int t = 0; t < p; ++t)
                *qp++ = pad;
        }
        for (int t = 0; t < ph * pw; ++t)
            *qp++ = pad; // the bottom border
    }
    return scale;
}

#if !NN_CONV_PAIRS
// Copies output pixel (oy, ox)'s receptive field from a CNN layer's
// padded quantized inputs qp (see nn_quantize_padded(); with no padding, the
// inputs themselves) into `field`, contiguous, in the weights' own order:
// every input channel's kernel_h x kernel_w window. The rows are a few
// bytes each (5, for a 5x5 kernel), too short for memcpy(): on a
// Cortex-M33 its calls took 66 cycles a row. So each row copies 4 bytes at
// a time, then the rest. kh and k are the kernel's height and width,
// constants where nn_conv_field() below can make them so, so that a row's
// copy is a load and store or two rather than a loop.
static NN_ALWAYS_INLINE void nn_conv_field_k(const cnn_t *cnn, const uint8_t *qp, uint8_t *field, int oy, int ox,
                                             const int kh, const int k)
{
    const int pw = cnn->in_w + 2 * cnn->padding_w, pplane = (cnn->in_h + 2 * cnn->padding_h) * pw;
    const uint8_t *src = qp + oy * cnn->stride_h * pw + ox * cnn->stride_w;
    for (int ic = 0; ic < cnn->in_channels; ++ic, src += pplane) {
        const uint8_t *row = src;
        for (int ky = 0; ky < kh; ++ky, row += pw, field += k) {
            int kx = 0;
            for (; kx + 4 <= k; kx += 4) {
                uint32_t v;
                memcpy(&v, row + kx, 4);
                memcpy(field + kx, &v, 4);
            }
            for (; kx < k; ++kx)
                field[kx] = row[kx];
        }
    }
}

// nn_conv_field_k() with a constant kernel size for the common ones: 2
// to 3 times faster on a Cortex-M33 than with a variable one. A square
// 3x3 or 5x5 kernel gets both constant, another 3 or 5 wide (a 1x5 kernel
// of a 1-D convolution, say) its width.
static NN_ALWAYS_INLINE void nn_conv_field(const cnn_t *cnn, const uint8_t *qp, uint8_t *field, int oy, int ox)
{
    const int kh = cnn->kernel_h, kw = cnn->kernel_w;
    if (kw == 3) {
        if (kh == 3)
            nn_conv_field_k(cnn, qp, field, oy, ox, 3, 3);
        else
            nn_conv_field_k(cnn, qp, field, oy, ox, kh, 3);
    } else if (kw == 5) {
        if (kh == 5)
            nn_conv_field_k(cnn, qp, field, oy, ox, 5, 5);
        else
            nn_conv_field_k(cnn, qp, field, oy, ox, kh, 5);
    } else {
        nn_conv_field_k(cnn, qp, field, oy, ox, kh, kw);
    }
}
#else
// nn_conv_field_k() for two pixels of a row, (oy, ox) and (oy, ox1), into
// field and field1, in one pass over the kernel's rows: on a Cortex-M33 a
// fifth faster than two passes, and smaller.
static NN_ALWAYS_INLINE void nn_conv_field2_k(const cnn_t *cnn, const uint8_t *qp, uint8_t *field, uint8_t *field1,
                                              int oy, int ox, int ox1, const int kh, const int k)
{
    const int pw = cnn->in_w + 2 * cnn->padding_w, pplane = (cnn->in_h + 2 * cnn->padding_h) * pw;
    const uint8_t *src = qp + oy * cnn->stride_h * pw + ox * cnn->stride_w;
    const int d = (ox1 - ox) * cnn->stride_w;
    for (int ic = 0; ic < cnn->in_channels; ++ic, src += pplane) {
        const uint8_t *row = src;
        for (int ky = 0; ky < kh; ++ky, row += pw, field += k, field1 += k) {
            int kx = 0;
            for (; kx + 4 <= k; kx += 4) {
                uint32_t v, u;
                memcpy(&v, row + kx, 4);
                memcpy(&u, row + d + kx, 4);
                memcpy(field + kx, &v, 4);
                memcpy(field1 + kx, &u, 4);
            }
            for (; kx < k; ++kx) {
                field[kx] = row[kx];
                field1[kx] = row[d + kx];
            }
        }
    }
}

static NN_ALWAYS_INLINE void nn_conv_field2(const cnn_t *cnn, const uint8_t *qp, uint8_t *field, uint8_t *field1,
                                            int oy, int ox, int ox1)
{
    const int kh = cnn->kernel_h, kw = cnn->kernel_w;
    if (kw == 3) {
        if (kh == 3)
            nn_conv_field2_k(cnn, qp, field, field1, oy, ox, ox1, 3, 3);
        else
            nn_conv_field2_k(cnn, qp, field, field1, oy, ox, ox1, kh, 3);
    } else if (kw == 5) {
        if (kh == 5)
            nn_conv_field2_k(cnn, qp, field, field1, oy, ox, ox1, 5, 5);
        else
            nn_conv_field2_k(cnn, qp, field, field1, oy, ox, ox1, kh, 5);
    } else {
        nn_conv_field2_k(cnn, qp, field, field1, oy, ox, ox1, kh, kw);
    }
}
#endif

#if NN_CONV_PAIRS
// UXTB16 of a word rotated right by 8 bits, as the one instruction it is,
// where gcc emits two (see nn_sxtb16_ror8()).
static NN_ALWAYS_INLINE uint32_t nn_uxtb16_ror8(uint32_t x)
{
#if defined(__GNUC__) || defined(__clang__)
  uint32_t r;
  __asm__("uxtb16 %0, %1, ror #8" : "=r"(r) : "r"(x));
  return r;
#else
  return __uxtb16(nn_ror8(x));
#endif
}

// Widens two fields of len bytes, b and c, to 16 bits, two to a word, in
// the order SXTB16 splits a word of weights, and interleaved: for each 4
// bytes, a word of b's (b0, b2), one of (b1, b3), then c's two, so that
// one pointer serves both and SMLAD pairs them up with weights. The last
// group of 4 is padded with zeros, which add nothing to a sum: its 1 to 3
// bytes are read as a word, and the rest masked off (the bytes past b's
// are c's, and past c's, still nn->input_quantized: see nn_conv2d()). A
// function of its own, not inlined: inside nn_conv2d()'s loops, the
// compiler reloaded its pointers from the stack every 4 bytes, and took
// the last few bytes one at a time; this way it widens a field 2 to 3
// times faster on a Cortex-M33.
static __attribute__((noinline)) void nn_widen_pair_u8(const uint8_t *b, const uint8_t *c, int len, uint32_t *wide)
{
    const int n4 = len / 4 * 4;
    for (int k = 0; k < n4; k += 4, wide += 4) {
        uint32_t x, y;
        memcpy(&x, b + k, 4);
        memcpy(&y, c + k, 4);
        wide[0] = __uxtb16(x);
        wide[1] = nn_uxtb16_ror8(x);
        wide[2] = __uxtb16(y);
        wide[3] = nn_uxtb16_ror8(y);
    }
    if (n4 < len) {
        const uint32_t mask = 0xFFFFFFFFu >> (8 * (4 - (len - n4)));
        uint32_t x, y;
        memcpy(&x, b + n4, 4);
        memcpy(&y, c + n4, 4);
        x &= mask;
        y &= mask;
        wide[0] = __uxtb16(x);
        wide[1] = nn_uxtb16_ror8(x);
        wide[2] = __uxtb16(y);
        wide[3] = nn_uxtb16_ror8(y);
    }
}

#if NN_DOT4_ASM
// One group of nn_dot2x2_q15()'s assembly loop: 4 bytes of each weight
// row against 4 widened inputs of each field. Optimizing with gcc, the
// fields' words two at a time, in 13 registers. Clang with a frame
// pointer, and gcc at -O0, have only 12 for it, so there one word at a
// time, with the two rows split while the first loads.
#if defined(__clang__) || !defined(__OPTIMIZE__)
#define NN_DOT2X2_REGS12 1
#define NN_DOT2X2_GROUP                              \
  "ldr    %[t], [%[pr]], #4\n\t"                     \
  "ldr    %[b13], [%[w0], %[rl]]\n\t"                \
  "ldr    %[a13], [%[w0]], #4\n\t"                   \
  "sxtb16 %[a02], %[a13]\n\t"                        \
  "sxtb16 %[b02], %[b13]\n\t"                        \
  "smlad  %[s00], %[a02], %[t], %[s00]\n\t"          \
  "smlad  %[s10], %[b02], %[t], %[s10]\n\t"          \
  "ldr    %[t], [%[pr]], #4\n\t"                     \
  "sxtb16 %[a13], %[a13], ror #8\n\t"                \
  "sxtb16 %[b13], %[b13], ror #8\n\t"                \
  "smlad  %[s00], %[a13], %[t], %[s00]\n\t"          \
  "smlad  %[s10], %[b13], %[t], %[s10]\n\t"          \
  "ldr    %[t], [%[pr]], #4\n\t"                     \
  "smlad  %[s01], %[a02], %[t], %[s01]\n\t"          \
  "smlad  %[s11], %[b02], %[t], %[s11]\n\t"          \
  "ldr    %[t], [%[pr]], #4\n\t"                     \
  "smlad  %[s01], %[a13], %[t], %[s01]\n\t"          \
  "smlad  %[s11], %[b13], %[t], %[s11]\n\t"
#else
#define NN_DOT2X2_REGS12 0
#define NN_DOT2X2_GROUP                              \
  "ldr    %[b13], [%[w0], %[rl]]\n\t"                \
  "ldr    %[a13], [%[w0]], #4\n\t"                   \
  "ldrd   %[t], %[u], [%[pr]], #8\n\t"               \
  "sxtb16 %[a02], %[a13]\n\t"                        \
  "sxtb16 %[b02], %[b13]\n\t"                        \
  "smlad  %[s00], %[a02], %[t], %[s00]\n\t"          \
  "smlad  %[s10], %[b02], %[t], %[s10]\n\t"          \
  "sxtb16 %[a13], %[a13], ror #8\n\t"                \
  "sxtb16 %[b13], %[b13], ror #8\n\t"                \
  "smlad  %[s00], %[a13], %[u], %[s00]\n\t"          \
  "smlad  %[s10], %[b13], %[u], %[s10]\n\t"          \
  "ldrd   %[t], %[u], [%[pr]], #8\n\t"               \
  "smlad  %[s01], %[a02], %[t], %[s01]\n\t"          \
  "smlad  %[s11], %[b02], %[t], %[s11]\n\t"          \
  "smlad  %[s01], %[a13], %[u], %[s01]\n\t"          \
  "smlad  %[s11], %[b13], %[u], %[s11]\n\t"
#endif
#endif

// The integer dot products of two weight rows w0 and w1 with two fields p
// and r, widened together by nn_widen_pair_u8(), over their first n bytes
// (a multiple of 4): s = {w0.p, w0.r, w1.p, w1.r}. Each word of weights is
// loaded and split once and feeds two SMLADs, and each widened word feeds
// two. With gcc or clang in Thumb-2, the loop is assembly (see
// nn_dot4_q15()), two groups of 4 bytes a pass (an odd one first, in C):
// in C, gcc reloaded the rows' distance from the stack, and the core
// waited for each word it loaded. The same sums, on a Cortex-M33 1.36
// cycles a multiply-add optimized with gcc (1.54 in 12 registers) against
// C's 1.71.
static NN_ALWAYS_INLINE void nn_dot2x2_q15(const uint32_t *pr, const int8_t *w0, const int8_t *w1, int n, int32_t s[4])
{
    int32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0;
    int k = 0;
#if NN_DOT4_ASM
    if (n & 4) {
        uint32_t a, b;
        memcpy(&a, w0, 4);
        memcpy(&b, w1, 4);
        const uint32_t a02 = __sxtb16(a), a13 = nn_sxtb16_ror8(a);
        const uint32_t b02 = __sxtb16(b), b13 = nn_sxtb16_ror8(b);
        s00 = __smlad(a13, pr[1], __smlad(a02, pr[0], s00));
        s01 = __smlad(a13, pr[3], __smlad(a02, pr[2], s01));
        s10 = __smlad(b13, pr[1], __smlad(b02, pr[0], s10));
        s11 = __smlad(b13, pr[3], __smlad(b02, pr[2], s11));
        k = 4;
        pr += 4;
    }
    if (k < n) {
        const int8_t *a = w0 + k, *const end = w0 + n;
        const int rl = (int)(w1 - w0);
        uint32_t t, a02, a13, b02, b13;
#if !NN_DOT2X2_REGS12
        uint32_t u;
#endif
        __asm__("1:\n\t" NN_DOT2X2_GROUP NN_DOT2X2_GROUP
                "ldr    %[t], %[end]\n\t"
                "cmp    %[w0], %[t]\n\t"
                "bne    1b"
                : [pr] "+r"(pr), [w0] "+r"(a), [s00] "+r"(s00), [s01] "+r"(s01), [s10] "+r"(s10),
                  [s11] "+r"(s11), [t] "=&r"(t),
#if !NN_DOT2X2_REGS12
                  [u] "=&r"(u),
#endif
                  [a02] "=&r"(a02), [a13] "=&r"(a13), [b02] "=&r"(b02), [b13] "=&r"(b13)
                : [rl] "r"(rl), [end] "m"(end)
                : "cc", "memory");
    }
#else
    for (; k < n; k += 4, pr += 4) {
        uint32_t a, b;
        memcpy(&a, w0 + k, 4);
        memcpy(&b, w1 + k, 4);
        const uint32_t a02 = __sxtb16(a), a13 = __sxtb16(nn_ror8(a));
        const uint32_t b02 = __sxtb16(b), b13 = __sxtb16(nn_ror8(b));
        const uint32_t p02 = pr[0], p13 = pr[1], r02 = pr[2], r13 = pr[3];
        s00 = __smlad(a13, p13, __smlad(a02, p02, s00));
        s01 = __smlad(a13, r13, __smlad(a02, r02, s01));
        s10 = __smlad(b13, p13, __smlad(b02, p02, s10));
        s11 = __smlad(b13, r13, __smlad(b02, r02, s11));
    }
#endif
    s[0] = s00;
    s[1] = s01;
    s[2] = s10;
    s[3] = s11;
}

// What nn_conv_pair_channels() needs of a quantized CNN layer, fixed for
// one call of nn_conv2d(): the two pixels' fields, widened and not, and
// the layer's weights, scales, and outputs. n4 is field_len rounded down
// to a multiple of 4, n4up up.
typedef struct {
    const uint32_t *wide;
    const uint8_t *field0, *field1;
    const int8_t *wq;
    const int32_t *weight_sum;
    const float *weight_scale, *bias;
    float *preact;
    float in_scale;
    int32_t zero_point;
    int field_len, n4, n4up, out_c, plane_out;
} nn_conv_pairs_t;

// Channels oc and oc1's outputs for pixels o0 and o1, from their integer
// sums s = {oc.o0, oc.o1, oc1.o0, oc1.o1}. Channel oc1 last, so a repeated
// channel or pixel writes the same value twice.
static NN_ALWAYS_INLINE void nn_conv_pair_store(const nn_conv_pairs_t *c, int oc, int oc1, int o0, int o1,
                                                const int32_t s[4])
{
    const int32_t z0 = c->zero_point * c->weight_sum[oc], z1 = c->zero_point * c->weight_sum[oc1];
    const float k0 = c->in_scale * c->weight_scale[oc], b0 = c->bias[oc];
    const float k1 = c->in_scale * c->weight_scale[oc1], b1 = c->bias[oc1];
    float *p0 = c->preact + oc * c->plane_out, *p1 = c->preact + oc1 * c->plane_out;
    p0[o0] = (float)(s[0] - z0) * k0 + b0;
    p0[o1] = (float)(s[1] - z0) * k0 + b0;
    p1[o0] = (float)(s[2] - z1) * k1 + b1;
    p1[o1] = (float)(s[3] - z1) * k1 + b1;
}

// Every output channel of two output pixels, o0 and o1, two channels at a
// time (the last one twice, if their number is odd). A function of its
// own, not inlined: inside nn_conv2d()'s loops, with their variables
// live too, the compiler kept more of this one's on the stack. The pairs
// before the last run in a loop of their own, with nothing to decide:
// with a short field (25 bytes, a 5x5 kernel on one input channel), 4%
// faster on a Cortex-M33.
static __attribute__((noinline)) void nn_conv_pair_channels(const nn_conv_pairs_t *c, int o0, int o1)
{
    const int field_len = c->field_len, out_c = c->out_c;
    const uint32_t *const wide = c->wide;
    const int8_t *w = c->wq;
    int oc = 0;
    // Up to the next multiple of 4: the weights past each row are the
    // next row's, and meet the field's zero padding.
    for (const int n4up = c->n4up; oc + 2 < out_c; oc += 2, w += 2 * (size_t)field_len) {
        int32_t s[4];
        nn_dot2x2_q15(wide, w, w + field_len, n4up, s);
        nn_conv_pair_store(c, oc, oc + 1, o0, o1, s);
    }
    // The last pair, or the last channel twice: not past the end of the
    // weights.
    const int oc1 = oc + 1 < out_c ? oc + 1 : oc;
    const int8_t *w1 = c->wq + (size_t)oc1 * field_len;
    const int n4 = c->n4;
    int32_t s[4];
    nn_dot2x2_q15(wide, w, w1, n4, s);
    for (int t = n4; t < field_len; ++t) {
        s[0] += (int32_t)c->field0[t] * w[t];
        s[1] += (int32_t)c->field1[t] * w[t];
        s[2] += (int32_t)c->field0[t] * w1[t];
        s[3] += (int32_t)c->field1[t] * w1[t];
    }
    nn_conv_pair_store(c, oc, oc1, o0, o1, s);
}
#endif

// 2D convolution
void nn_conv2d(nn_t *nn, int layer)
{
    // Derive channel counts from previous bookkeeping
    cnn_t *cnn = nn->config[layer];
    const int in_c = cnn->in_channels;
    const int x_out = cnn->out_w;
    const int y_out = cnn->out_h;
    const int plane_out = y_out * x_out;
    const int out_c = cnn->out_channels;
    const int kh = cnn->kernel_h, kw = cnn->kernel_w;
    const int stride_h = cnn->stride_h, stride_w = cnn->stride_w, pad_h = cnn->padding_h, pad_w = cnn->padding_w;
    const int row_len = kh * kw; // flat weight buffer stride per kernel
    // Sanity‑check shapes
    if ((in_c <= 0) || (out_c <= 0) ||
        ((uint32_t)out_c * plane_out != nn->width[layer])) {
        fprintf(stderr, "conv2d: inconsistent shape (in_c=%d, out_c=%d, plane_out=%d, width[%d]=%" PRIu32 ")\n", in_c, out_c, plane_out, layer, nn->width[layer]);
        return;
    }
    // Perform the convolution. The quantized/float branch is hoisted out to
    // once per layer call (instead of once per output-channel/pixel/input-
    // channel).
    //
    // Padding is handled without ever allocating a padded copy of the input:
    // for a given output position, (in_y0, in_x0) is where the kernel window
    // would start in the *unpadded* input if padding were physically
    // prepended, which is negative/out-of-bounds by up to `padding` near the
    // borders. ky_start/ky_end (and kx_start/kx_end) clip the kernel-tap
    // loop to just the sub-range that lands on a real input pixel -- taps
    // outside that range multiply an implicit zero (the padding) and are
    // simply skipped rather than read. With padding == 0 this range is
    // always the full [0, kernel_h) (and [0, kernel_w)), so the loop bodies below are
    // identical to the pre-padding behavior in that case.
    if (nn->quantized) {
        // 8-bit inputs by 8-bit weights (see nn_quantize() in nn.h): the
        // layer's inputs are quantized once, with one scale and zero point.
        // Then, for each output pixel, its receptive field -- every input
        // channel's kernel_h x kernel_w window, in the weights' own order -- is
        // copied into `field`, contiguous, so that each output channel is
        // one integer dot product over in_c * kernel_h * kernel_w bytes. A
        // padding tap gets the zero point, which stands for 0, so the zero
        // point correction below, by the full weight sum, holds there too.
        // With padding, the inputs are quantized into a plane with a
        // border of the zero point (see nn_quantize_padded()). Then the
        // field: nn_int8_buffer_size() makes room.
        const int field_len = in_c * row_len;
        const uint8_t *qp = nn->input_quantized;
        int32_t zero_point;
        float in_scale;
        uint8_t *field;
        if (pad_h || pad_w) {
            in_scale = nn_quantize_padded(cnn, nn->neuron[layer - 1], nn->input_quantized, &zero_point);
            field = nn->input_quantized + nn_conv_padded_len(cnn);
        } else {
            const int n_in = in_c * cnn->in_h * cnn->in_w;
            in_scale = nn_quantize_inputs(nn->neuron[layer - 1], n_in, nn->input_quantized, &zero_point);
            field = nn->input_quantized + n_in;
        }
        const int8_t *wq = nn->weight_quantized[layer];
#if NN_CONV_PAIRS
        // Two pixels of a row (the last one twice, if the row's odd) by two
        // output channels (the last one twice, if their number is odd) at a
        // time: see NN_CONV_PAIRS. Both fields are widened together, the
        // last group of 4 bytes padded with zeros.
        uint8_t *field1 = field + field_len;
        uint32_t *wide = (uint32_t *)(((uintptr_t)(field1 + field_len) + 3) & ~(uintptr_t)3);
        const nn_conv_pairs_t pc = {wide, field, field1, wq, nn->weight_sum[layer], nn->weight_scale[layer],
                                    nn->bias[layer], nn->preact[layer], in_scale, zero_point, field_len,
                                    field_len / 4 * 4, (field_len + 3) / 4 * 4, out_c, plane_out};
        for (int oy = 0; oy < y_out; ++oy) {
            for (int ox = 0; ox < x_out; ox += 2) {
                const int ox1 = ox + 1 < x_out ? ox + 1 : ox;
                nn_conv_field2(cnn, qp, field, field1, oy, ox, ox1);
                nn_widen_pair_u8(field, field1, field_len, wide);
                nn_conv_pair_channels(&pc, oy * x_out + ox, oy * x_out + ox1);
            }
        }
#else
        for (int oy = 0; oy < y_out; ++oy) {
            for (int ox = 0; ox < x_out; ++ox) {
                nn_conv_field(cnn, qp, field, oy, ox);
                const int oidx = oy * x_out + ox;
                for (int oc = 0; oc < out_c; ++oc) {
                    const int32_t acc = nn_dot_u8_s8(field, wq + (size_t)oc * field_len, field_len) -
                                        zero_point * nn->weight_sum[layer][oc];
                    const float sum = (float)acc * (in_scale * nn->weight_scale[layer][oc]) + nn->bias[layer][oc];
                    nn->preact[layer][oc * plane_out + oidx] = sum;
                }
            }
        }
#endif
        nn_activate(nn->activation[layer], nn->preact[layer], nn->neuron[layer], out_c * plane_out);
    } else {
#if NN_CONV_ROWS
        if (nn_conv2d_padded(nn, layer))
            return;
        // Another stride (or no scratch space): each kernel tap in turn
        // adds its weight times the input it reads to a whole row of
        // outputs at once, over only the outputs whose input is real, not
        // padding (see nn_conv_tap_range()), so the inner loop vectorizes,
        // where one output's taps, a kernel row at a time, are too few
        // (see NN_CONV_ROWS). The sums build up in preact. Output channels
        // go 4 at a time (the last few 1 at a time), so each input read
        // serves 4 of them: see nn_conv_fwd4().
        for (int oc = 0; oc < out_c;) {
            const int nb = out_c - oc >= 4 ? 4 : 1;
            float *pre = nn->preact[layer] + oc * plane_out;
            for (int b = 0; b < nb; ++b) {
                const float bias = nn->bias[layer][oc + b];
                for (int o = 0; o < plane_out; ++o)
                    pre[b * plane_out + o] = bias;
            }
            for (int ic = 0; ic < in_c; ++ic) {
                const float *base = nn->neuron[layer - 1] + ic * cnn->in_h * cnn->in_w;
                for (int ky = 0; ky < kh; ++ky) {
                    int oy_lo, oy_hi;
                    nn_conv_tap_range(ky, stride_h, pad_h, cnn->in_h, y_out, &oy_lo, &oy_hi);
                    for (int kx = 0; kx < kw; ++kx) {
                        int ox_lo, ox_hi;
                        nn_conv_tap_range(kx, stride_w, pad_w, cnn->in_w, x_out, &ox_lo, &ox_hi);
                        float w[4];
                        for (int b = 0; b < nb; ++b)
                            w[b] = nn->weight[layer][((oc + b) * in_c + ic) * row_len + ky * kw + kx];
                        const int n = ox_hi - ox_lo, in_x = ox_lo * stride_w - pad_w + kx;
                        for (int oy = oy_lo; oy < oy_hi; ++oy) {
                            // Where this tap's input is for output row oy,
                            // from column ox_lo on.
                            const float *src = base + (oy * stride_h - pad_h + ky) * cnn->in_w + in_x;
                            float *out = pre + oy * x_out + ox_lo;
                            if (nb == 4)
                                nn_conv_fwd4(out, out + plane_out, out + 2 * plane_out, out + 3 * plane_out, src, w,
                                             n, stride_w);
                            else
                                nn_conv_fwd1(out, src, w[0], n, stride_w);
                        }
                    }
                }
            }
            nn_activate(nn->activation[layer], pre, nn->neuron[layer] + oc * plane_out, nb * plane_out);
            oc += nb;
        }
#else
        // Each output's sum stays in a register (see NN_CONV_ROWS), over
        // its input channels, kernel rows and taps in turn, then the bias.
        // Away from the padding, outputs go 4 output channels by 4 of a
        // row at a time (see nn_conv_block()); the rest, 1 by 1.
        const nn_conv_block_t c = nn_conv_block_of(nn, layer);
        // The outputs along a row whose taps all land on the input.
        int ox_lo = (pad_w + stride_w - 1) / stride_w;
        int ox_hi = cnn->in_w + pad_w >= kw ? (cnn->in_w + pad_w - kw) / stride_w + 1 : 0;
        if (ox_hi > x_out)
            ox_hi = x_out;
        if (ox_lo > ox_hi)
            ox_lo = ox_hi;
        for (int oy = 0; oy < y_out; ++oy) {
            const int in_y0 = oy * stride_h - pad_h;
            const int ky_start = in_y0 < 0 ? -in_y0 : 0;
            const int ky_end = (in_y0 + kh > cnn->in_h) ? (cnn->in_h - in_y0) : kh;
            int oc = 0;
            for (; oc + 4 <= out_c; oc += 4) {
                int ox = 0;
                for (; ox < ox_lo; ++ox)
                    nn_conv_block_edge(&c, oc, oy, ox, in_y0, ky_start, ky_end);
                for (; ox + 4 <= ox_hi; ox += 4)
                    nn_conv_block_main(&c, oc, oy, ox, in_y0, ky_start, ky_end);
                for (; ox < x_out; ++ox)
                    nn_conv_block_edge(&c, oc, oy, ox, in_y0, ky_start, ky_end);
            }
            for (; oc < out_c; ++oc) {
                int ox = 0;
                for (; ox < ox_lo; ++ox)
                    nn_conv_block_one(&c, oc, oy, ox, in_y0, ky_start, ky_end, 1);
                for (; ox + 4 <= ox_hi; ox += 4)
                    nn_conv_block_one(&c, oc, oy, ox, in_y0, ky_start, ky_end, 4);
                for (; ox < x_out; ++ox)
                    nn_conv_block_one(&c, oc, oy, ox, in_y0, ky_start, ky_end, 1);
            }
        }
        nn_activate(nn->activation[layer], nn->preact[layer], nn->neuron[layer], out_c * plane_out);
#endif
    }
}

// Rounds v to the nearest int8_t, saturating at -128 and 127. NaN gives 0.
// Clamps before converting, since lroundf() of NaN, infinity, or anything
// outside long's range returns an unspecified value.
static int8_t quantize_to_int8(float v)
{
  if (nn_isnan_checked(v))
    return 0;
  if (v >= 127.0f)
    return 127;
  if (v <= -128.0f)
    return -128;
  return (int8_t)lroundf(v);
}

// In-place quantization of nn_t (see nn.h). The quantized arrays are built
// on the side and swapped in only once every allocation has succeeded, so
// on NN_ERROR_OUT_OF_MEMORY the network is left exactly as it was: still a
// valid float model, safe to use or nn_free().
nn_error_t nn_quantize(nn_t *nn)
{
  if (!nn || nn->quantized) {
    return NN_ERROR_INVALID_ARGUMENT;
  }
  if (nn->immutable) {
    // Quantizing replaces weight/weight_scale in place, which would require
    // freeing/reallocating buffers aliased into the caller's (read-only)
    // buffer for a model loaded with nn_load_model_inplace().
    return NN_ERROR_READ_ONLY_MODEL;
  }
  const int depth = (int)nn->depth;
  // calloc (not malloc) so every per-layer slot starts NULL, which is what
  // layer 0 and POOL/DROPOUT layers keep -- a partially built set can then
  // be freed uniformly on failure.
  int8_t **weight_quantized = calloc(depth, sizeof(*weight_quantized));
  float **weight_scale = calloc(depth, sizeof(*weight_scale));
  int32_t **weight_sum = NULL;
  uint8_t *input_quantized = NULL;
  if (!weight_quantized || !weight_scale) {
    goto out_of_memory;
  }
  for (int L = 1; L < depth; L++) {
    if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT) {
      // Pooling and dropout both have no weights to quantize
      continue;
    }
    int groups, group_len;
    quantized_scale_shape(nn, L, &groups, &group_len);
    // One flat, row-major buffer for the weights, and a scale per group.
    weight_quantized[L] = malloc((size_t)groups * group_len * sizeof(int8_t));
    weight_scale[L] = malloc(groups * sizeof(float));
    if (!weight_quantized[L] || !weight_scale[L]) {
      goto out_of_memory;
    }
    // For each group (a neuron, or a CNN output channel): the scale that
    // makes its largest weight 127 or -127, then each weight to the
    // nearest step.
    for (int g = 0; g < groups; g++) {
      float *wrow = nn->weight[L] + (size_t)g * group_len;
      int8_t *qrow = weight_quantized[L] + (size_t)g * group_len;
      float min_w = wrow[0], max_w = min_w;
      for (int k = 1; k < group_len; k++) {
        if (wrow[k] < min_w)
          min_w = wrow[k];
        if (wrow[k] > max_w)
          max_w = wrow[k];
      }
      float row_scale = fmaxf(fabsf(min_w), fabsf(max_w)) / 127.0f;
      if (row_scale == 0.0f)
        row_scale = 1e-8f;
      weight_scale[L][g] = row_scale;
      for (int k = 0; k < group_len; k++) {
        qrow[k] = quantize_to_int8(wrow[k] / row_scale);
      }
    }
  }
  // What the 8-bit layers need besides their weights.
  if (!nn_build_int8_state(nn, weight_quantized, &weight_sum, &input_quantized))
    goto out_of_memory;
  // Everything is allocated; nothing below can fail. A quantized model
  // can't train, so a partial mini-batch or BPTT history has nowhere to go.
  nn_batch_free(nn);
  nn_bptt_free(nn);
  // Free the float weights and what training needs: weight/weight_adj are
  // each one flat buffer per layer (or NULL for POOL/DROPOUT, where they
  // were never allocated). Optimizer moment buffers go too: a quantized
  // model can't train (nn_train() dequantizes first), so there's nothing
  // left to hold this state for. nn_dequantize() reallocates fresh, zeroed
  // buffers if `optimizer` still calls for them. weight_scale is the
  // float-mode placeholder (allocated by nn_add_layer), replaced below by
  // the real scales. The biases stay as they are.
  free_float_arrays(nn->weight, depth);
  free_float_arrays(nn->weight_adj, depth);
  free_float_arrays(nn->weight_moment1, depth);
  free_float_arrays(nn->weight_moment2, depth);
  free_float_arrays(nn->bias_moment1, depth);
  free_float_arrays(nn->bias_moment2, depth);
  free_float_arrays(nn->weight_scale, depth);
  nn->weight = NULL;
  nn->weight_adj = NULL;
  nn->weight_moment1 = NULL;
  nn->weight_moment2 = NULL;
  nn->bias_moment1 = NULL;
  nn->bias_moment2 = NULL;
  nn->weight_quantized = weight_quantized;
  nn->weight_scale = weight_scale;
  nn->weight_sum = weight_sum;
  nn->input_quantized = input_quantized;
  nn->quantized = true;
  return NN_ERROR_NONE;
out_of_memory:
  free_int8_arrays(weight_quantized, depth);
  free_float_arrays(weight_scale, depth);
  return NN_ERROR_OUT_OF_MEMORY;
}

// Dequantize in-place: rebuild float weights from the fixed-point model
// (its biases are float already). As in nn_quantize(), the float arrays
// are built on the side and swapped in only once every allocation has
// succeeded, so on NN_ERROR_OUT_OF_MEMORY the network is left exactly as
// it was: still a valid quantized model, safe to use or nn_free().
nn_error_t nn_dequantize(nn_t *nn)
{
  if (!nn || !nn->quantized) {
    return NN_ERROR_INVALID_ARGUMENT;
  }
  if (nn->immutable) {
    // As in nn_quantize(): dequantizing rewrites weight/weight_adj and
    // frees the quantized-side buffers, which are aliased into the caller's
    // (read-only) buffer for a model loaded with nn_load_model_inplace().
    return NN_ERROR_READ_ONLY_MODEL;
  }
  const int depth = (int)nn->depth;
  // calloc (not malloc) so every per-layer slot starts NULL -- a partially
  // built set can then be freed uniformly on failure. weight_scale here is
  // the float-mode placeholder, matching what nn_add_layer sets up when a
  // layer is first constructed. The optimizer moment buffers stay NULL
  // unless nn_optimizer_alloc_layer_into() below finds `optimizer` calls
  // for them, same as a freshly-added layer.
  float **weight = calloc(depth, sizeof(*weight));
  float **weight_adj = calloc(depth, sizeof(*weight_adj));
  float **weight_scale = calloc(depth, sizeof(*weight_scale));
  float **weight_moment1 = calloc(depth, sizeof(*weight_moment1));
  float **weight_moment2 = calloc(depth, sizeof(*weight_moment2));
  float **bias_moment1 = calloc(depth, sizeof(*bias_moment1));
  float **bias_moment2 = calloc(depth, sizeof(*bias_moment2));
  if (!weight || !weight_adj || !weight_scale || !weight_moment1 || !weight_moment2 || !bias_moment1 ||
      !bias_moment2) {
    goto out_of_memory;
  }
  // For each layer >=1, rebuild float weight and weight_adj
  for (int L = 1; L < depth; L++) {
    if (nn->layer_type[L] == LAYER_TYPE_POOL || nn->layer_type[L] == LAYER_TYPE_DROPOUT) {
      // Pooling and dropout both have no weights; nothing was quantized
      // for either.
      continue;
    }
    int rows, row_len, bias_count;
    quantized_layer_shape(nn, L, &rows, &row_len, &bias_count);
    // Allocate one flat, row-major float buffer per layer. weight_adj
    // (only CNN and recurrent layers have one) was never meaningful in
    // quantized mode, and the placeholder weight_scale is unused in float
    // mode, so calloc both to zero.
    const bool uses_adj = nn_layer_uses_weight_adj(nn->layer_type[L]);
    weight[L] = malloc((size_t)rows * row_len * sizeof(*weight[L]));
    weight_adj[L] = uses_adj ? calloc((size_t)rows * row_len, sizeof(*weight_adj[L])) : NULL;
    weight_scale[L] = calloc(rows, sizeof(*weight_scale[L]));
    if (!weight[L] || (uses_adj && !weight_adj[L]) || !weight_scale[L]) {
      goto out_of_memory;
    }
    // Dequantize each weight, by its group's scale.
    int groups, group_len;
    quantized_scale_shape(nn, L, &groups, &group_len);
    for (int g = 0; g < groups; g++) {
      float wscale = nn->weight_scale[L][g];
      for (int c = 0; c < group_len; c++) {
        size_t idx = (size_t)g * group_len + c;
        weight[L][idx] = nn->weight_quantized[L][idx] * wscale;
      }
    }
    // Give this layer fresh, zeroed optimizer moment buffers if `optimizer`
    // still calls for them -- a no-op under NN_OPTIMIZER_SGD.
    if (!nn_optimizer_alloc_layer_into(nn, L, weight_moment1, weight_moment2, bias_moment1, bias_moment2))
      goto out_of_memory;
  }
  // Everything is allocated; nothing below can fail. Free the quantized
  // side, and any moment arrays the quantized model still carried (a model
  // loaded from a quantized file has them from nn_add_layer, every entry
  // NULL; one from nn_quantize() has none).
  free_int8_arrays(nn->weight_quantized, depth);
  free_float_arrays(nn->weight_scale, depth);
  nn_free_int8_state(nn->weight_sum, nn->input_quantized, depth);
  free_float_arrays(nn->weight_moment1, depth);
  free_float_arrays(nn->weight_moment2, depth);
  free_float_arrays(nn->bias_moment1, depth);
  free_float_arrays(nn->bias_moment2, depth);
  nn->weight_quantized = NULL;
  nn->weight_sum = NULL;
  nn->input_quantized = NULL;
  nn->weight = weight;
  nn->weight_adj = weight_adj;
  nn->weight_scale = weight_scale;
  nn->weight_moment1 = weight_moment1;
  nn->weight_moment2 = weight_moment2;
  nn->bias_moment1 = bias_moment1;
  nn->bias_moment2 = bias_moment2;
  nn->quantized = false;
  return NN_ERROR_NONE;
out_of_memory:
  free_float_arrays(weight, depth);
  free_float_arrays(weight_adj, depth);
  free_float_arrays(weight_scale, depth);
  free_float_arrays(weight_moment1, depth);
  free_float_arrays(weight_moment2, depth);
  free_float_arrays(bias_moment1, depth);
  free_float_arrays(bias_moment2, depth);
  return NN_ERROR_OUT_OF_MEMORY;
}
