/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include "fft.h"

// Local, not M_PI -- see audio_features.c's identical constant.
static const float PI = 3.14159265358979323846f;

// Twiddle factors are recomputed with cosf() and sinf() every this many
// steps along a stage; see fft().
#define FFT_TWIDDLE_RESYNC 32

// Iterative radix-2 Cooley-Tukey FFT (decimation in time): standard
// bit-reversal permutation followed by log2(n) butterfly stages; no
// allocation.
//
// Each stage's butterflies are taken twiddle by twiddle, every block that
// uses a twiddle in turn, so each twiddle is computed once per stage. Each
// is the last one rotated by the stage's angle, by Singleton's recurrence,
// which adds a small correction (alpha = -2 sin^2(angle/2), beta =
// sin(angle)) rather than multiplying by cos(angle), whose rounding
// would build up step after step; and every FFT_TWIDDLE_RESYNC steps it
// is recomputed exactly, so what does build up can't grow with the
// length. At 4096 points that keeps the error near what cosf() and sinf()
// for every twiddle give (about 1.5e-5 of the transform's root-mean-
// square on pure tones, against 1.1e-3 for plain repeated rotation), for
// n/32 calls to each per transform.
void fft(float *real, float *imag, int n)
{
  for (int i = 1, j = 0; i < n; i++) {
    int bit = n >> 1;
    for (; j & bit; bit >>= 1)
      j ^= bit;
    j ^= bit;
    if (i < j) {
      float tmp = real[i];
      real[i] = real[j];
      real[j] = tmp;
      tmp = imag[i];
      imag[i] = imag[j];
      imag[j] = tmp;
    }
  }
  for (int len = 2; len <= n; len <<= 1) {
    const int half = len / 2;
    const float ang = -2.0f * PI / (float)len;
    const float s = sinf(0.5f * ang);
    const float alpha = -2.0f * s * s, beta = sinf(ang);
    float wr = 1.0f, wi = 0.0f;
    for (int k = 0; k < half; k++) {
      if (k % FFT_TWIDDLE_RESYNC == 0 && k > 0) {
        wr = cosf(ang * (float)k);
        wi = sinf(ang * (float)k);
      }
      for (int i = k; i < n; i += len) {
        const int b = i + half;
        const float ur = real[i], ui = imag[i];
        const float vr = real[b] * wr - imag[b] * wi;
        const float vi = real[b] * wi + imag[b] * wr;
        real[i] = ur + vr;
        imag[i] = ui + vi;
        real[b] = ur - vr;
        imag[b] = ui - vi;
      }
      const float dr = alpha * wr - beta * wi;
      const float di = alpha * wi + beta * wr;
      wr += dr;
      wi += di;
    }
  }
}

// ifft(x) = conj(fft(conj(x))) / n -- reuses the forward transform rather
// than duplicating its butterflies with the twiddle sign flipped.
void ifft(float *real, float *imag, int n)
{
  for (int i = 0; i < n; i++)
    imag[i] = -imag[i];
  fft(real, imag, n);
  float scale = 1.0f / (float)n;
  for (int i = 0; i < n; i++) {
    real[i] *= scale;
    imag[i] = -imag[i] * scale;
  }
}
