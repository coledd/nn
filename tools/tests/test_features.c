/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The on-device feature extractors' shared parts: fft.c, and
// audio_features.c, wake word detection's log-mel front end. Both ship
// into firmware, so `make test` also runs this on a Cortex-M33 in QEMU
// (test_features_m33), with newlib's sinf(), cosf() and logf().
//
// 1. fft() against a DFT written out in double, for every power of 2
//    from 1 to 1024 points; at 2048 and 4096 (predictive maintenance's
//    frame), against complex tones, whose transforms are known exactly, as
//    a full DFT would be too slow in QEMU. ifft(fft(x)) must give x back
//    at every size, to within what float allows (see FFT_TOL).
// 2. The mel filterbank: one row per mel bin, none empty, each a
//    triangle rising from 0 to 1 at its center and back, the centers in
//    increasing order.
// 3. audio_features_frame() against the same steps written out in
//    double: a Hann window, the power spectrum, the filterbank, and
//    log(energy + 1e-6). audio_features_num_frames() at its edges, and
//    audio_features_extract_sequence() must leave its rows at zero mean
//    and unit variance. A window stepped by whole hops, from a ring of
//    its frames computed one at a time and audio_features_normalize(),
//    must give what audio_features_extract_sequence() does.

#include <math.h>
#include <stdbool.h>
#include <string.h>
#include "audio_features.h"
#include "fft.h"
#include "test.h"

#define PI_D 3.14159265358979323846
#define MAX_N 4096
#define DFT_MAX_N 1024
// fft()'s largest error allowed, over the transform's root-mean-square:
// measured at up to 1.4e-6 through 1024 points and 2.3e-5 at 4096, on
// the desktop and in QEMU. A real mistake, a wrong butterfly, bit
// reversal, direction or twiddle, is off by about 1, or by far more than
// this at the larger sizes: plain repeated rotation of the twiddles, as
// fft() once did, was off by 1.3e-3 at 4096.
#define FFT_TOL(n) ((n) <= 1024 ? 1e-5 : 1e-4)

// The wake word example's settings (examples/wake_word_detection/
// wake_word_data.h).
#define SAMPLE_RATE 16000
#define FRAME_LEN 512
#define HOP_LEN 320
#define NUM_MEL_BINS 20

// The same inputs on every platform, unlike rand().
static unsigned int lcg_state;
static float lcg(void)
{
  lcg_state = lcg_state * 1664525u + 1013904223u;
  return (float)(lcg_state >> 8) / 16777216.0f - 0.5f;
}

static float re[MAX_N], im[MAX_N], x_re[MAX_N], x_im[MAX_N];
static double cos_t[MAX_N], sin_t[MAX_N];

// cos and sin of 2*pi*i/n for every i, so the DFT's angles are exact.
static void twiddles(int n)
{
  for (int i = 0; i < n; i++) {
    cos_t[i] = cos(2.0 * PI_D * i / n);
    sin_t[i] = sin(2.0 * PI_D * i / n);
  }
}

static double rms(const float *a, const float *b, int n)
{
  double s = 0.0;
  for (int i = 0; i < n; i++)
    s += (double)a[i] * a[i] + (double)b[i] * b[i];
  return sqrt(s / n);
}

static void check_fft(void)
{
  for (int n = 1; n <= MAX_N; n *= 2) {
    lcg_state = (unsigned int)n;
    for (int i = 0; i < n; i++) {
      x_re[i] = re[i] = lcg();
      x_im[i] = im[i] = lcg();
    }
    const double scale = rms(x_re, x_im, n);
    double worst = 0.0;
    fft(re, im, n);
    if (n <= DFT_MAX_N) {
      // X[k] = sum_t x[t] * exp(-2*pi*i*k*t/n). X's root-mean-square is
      // sqrt(n) times x's.
      twiddles(n);
      for (int k = 0; k < n; k++) {
        double sr = 0.0, si = 0.0;
        for (int t = 0; t < n; t++) {
          const int a = (int)(((long)k * t) % n);
          sr += x_re[t] * cos_t[a] + x_im[t] * sin_t[a];
          si += x_im[t] * cos_t[a] - x_re[t] * sin_t[a];
        }
        worst = fmax(worst, hypot(re[k] - sr, im[k] - si) / (sqrt((double)n) * scale));
      }
      CHECK(worst <= FFT_TOL(n), "fft of %d points: %.3g off a DFT, more than %.3g", n, worst, FFT_TOL(n));
    }
    ifft(re, im, n);
    double back = 0.0;
    for (int i = 0; i < n; i++)
      back = fmax(back, hypot(re[i] - x_re[i], im[i] - x_im[i]) / scale);
    CHECK(back <= FFT_TOL(n), "ifft(fft()) of %d points: %.3g off the input, more than %.3g", n, back, FFT_TOL(n));
  }
  // Pure tones at the sizes too long for a DFT here: exp(2*pi*i*f*t/n)
  // transforms to n at bin f, and 0 everywhere else. (A real cosine
  // wouldn't do: its transform is the same in either direction.)
  static const int tones[] = {1, 3, 100, 511, 1000, 2047};
  for (int n = 2 * DFT_MAX_N; n <= MAX_N; n *= 2)
    for (size_t ti = 0; ti < sizeof(tones) / sizeof(tones[0]); ti++) {
      const int f = tones[ti];
      for (int t = 0; t < n; t++) {
        const double a = 2.0 * PI_D * (double)(((long)f * t) % n) / n;
        re[t] = (float)cos(a);
        im[t] = (float)sin(a);
      }
      fft(re, im, n);
      double worst = 0.0;
      for (int k = 0; k < n; k++) {
        const double want = k == f ? n : 0.0;
        worst = fmax(worst, hypot(re[k] - want, im[k]) / sqrt((double)n));
      }
      CHECK(worst <= FFT_TOL(n), "fft of a %d-cycle tone over %d points: %.3g off, more than %.3g", f, n, worst,
            FFT_TOL(n));
    }
}

static void check_filterbank(const audio_features_t *af)
{
  int last_center = -1;
  for (int m = 0; m < af->num_mel_bins; m++) {
    const float *row = af->mel_weights + m * af->num_fft_bins;
    int center = 0, nonzero = 0;
    bool shaped = true;
    for (int k = 0; k < af->num_fft_bins; k++) {
      shaped = shaped && row[k] >= 0.0f && row[k] <= 1.0f;
      nonzero += row[k] > 0.0f;
      if (row[k] > row[center])
        center = k;
    }
    // Rising to the center, falling after it.
    for (int k = 1; k <= center; k++)
      shaped = shaped && row[k] >= row[k - 1];
    for (int k = center + 1; k < af->num_fft_bins; k++)
      shaped = shaped && row[k] <= row[k - 1];
    CHECK(nonzero > 0 && row[center] == 1.0f && shaped && center > last_center,
          "mel bin %d: not a triangle peaking at 1, after the last one's (%d bins nonzero, peak %g at bin %d)", m,
          nonzero, (double)row[center], center);
    last_center = center;
  }
}

static void check_audio_features(void)
{
  CHECK(audio_features_init(SAMPLE_RATE, 500, NUM_MEL_BINS) == NULL, "audio_features_init() took 500-sample frames");
  CHECK(audio_features_init(0, FRAME_LEN, NUM_MEL_BINS) == NULL, "audio_features_init() took a 0 Hz sample rate");
  CHECK(audio_features_init(SAMPLE_RATE, FRAME_LEN, 0) == NULL, "audio_features_init() took 0 mel bins");
  audio_features_t *af = audio_features_init(SAMPLE_RATE, FRAME_LEN, NUM_MEL_BINS);
  CHECK(af != NULL && af->num_fft_bins == FRAME_LEN / 2 + 1, "audio_features_init() failed");
  if (!af)
    return;
  check_filterbank(af);

  // Two tones and some noise, about as loud as speech.
  static float pcm[SAMPLE_RATE];
  lcg_state = 1;
  for (int t = 0; t < SAMPLE_RATE; t++)
    pcm[t] = (float)(0.3 * sin(2.0 * PI_D * 440.0 * t / SAMPLE_RATE) + 0.1 * sin(2.0 * PI_D * 3100.0 * t / SAMPLE_RATE)) +
             0.05f * lcg();
  float out[NUM_MEL_BINS];
  twiddles(FRAME_LEN);
  double worst = 0.0;
  for (int start = 0; start < 3 * HOP_LEN; start += HOP_LEN) {
    const float *frame = pcm + start;
    audio_features_frame(af, frame, out);
    static double power[FRAME_LEN / 2 + 1];
    for (int k = 0; k <= FRAME_LEN / 2; k++) {
      double sr = 0.0, si = 0.0;
      for (int t = 0; t < FRAME_LEN; t++) {
        const double w = 0.5 - 0.5 * cos(2.0 * PI_D * t / (FRAME_LEN - 1));
        const int a = (k * t) % FRAME_LEN;
        sr += frame[t] * w * cos_t[a];
        si -= frame[t] * w * sin_t[a];
      }
      power[k] = sr * sr + si * si;
    }
    for (int m = 0; m < NUM_MEL_BINS; m++) {
      double energy = 0.0;
      for (int k = 0; k <= FRAME_LEN / 2; k++)
        energy += af->mel_weights[m * af->num_fft_bins + k] * power[k];
      worst = fmax(worst, fabs(out[m] - log(energy + 1e-6)));
    }
  }
  CHECK(worst <= 1e-3, "audio_features_frame(): %.3g off the log-mel energies computed directly", worst);

  CHECK(audio_features_num_frames(af, FRAME_LEN - 1, HOP_LEN) == 0 &&
            audio_features_num_frames(af, FRAME_LEN, HOP_LEN) == 1 &&
            audio_features_num_frames(af, FRAME_LEN + HOP_LEN - 1, HOP_LEN) == 1 &&
            audio_features_num_frames(af, FRAME_LEN + HOP_LEN, HOP_LEN) == 2,
        "audio_features_num_frames(): wrong at the edges");
  const int frames = audio_features_num_frames(af, SAMPLE_RATE, HOP_LEN);
  static float seq[SAMPLE_RATE / HOP_LEN * NUM_MEL_BINS];
  CHECK(frames == 1 + (SAMPLE_RATE - FRAME_LEN) / HOP_LEN && frames * NUM_MEL_BINS <= (int)(sizeof(seq) / sizeof(seq[0])),
        "audio_features_num_frames(): %d frames in a second", frames);
  audio_features_extract_sequence(af, pcm, SAMPLE_RATE, HOP_LEN, seq);
  double mean = 0.0, var = 0.0;
  const int n = frames * NUM_MEL_BINS;
  for (int i = 0; i < n; i++)
    mean += seq[i];
  mean /= n;
  for (int i = 0; i < n; i++)
    var += (seq[i] - mean) * (seq[i] - mean);
  var /= n;
  CHECK(fabs(mean) <= 1e-4 && fabs(var - 1.0) <= 1e-3,
        "audio_features_extract_sequence(): mean %.3g and variance %.5f, not 0 and 1", mean, var);
  // Its first row is the first frame's energies, normalized.
  audio_features_frame(af, pcm, out);
  bool same_order = true;
  for (int m = 1; m < NUM_MEL_BINS; m++)
    same_order = same_order && ((out[m] > out[m - 1]) == (seq[m] > seq[m - 1]));
  CHECK(same_order, "audio_features_extract_sequence(): its first row isn't the first frame's, rescaled");

  // A listener's way: the window steps 5 hops; the frames it already had
  // sit in a ring, only the new ones are computed, and a copy is
  // normalized. It must give the next window's sequence, to within the
  // rounding -flto's differently compiled sums leave (7e-7 measured), and
  // exactly on the Cortex-M33.
  enum { STEP = 5 };
  const int frames2 = audio_features_num_frames(af, SAMPLE_RATE - STEP * HOP_LEN, HOP_LEN);
  static float ring[SAMPLE_RATE / HOP_LEN][NUM_MEL_BINS], step_seq[SAMPLE_RATE / HOP_LEN * NUM_MEL_BINS];
  for (int t = 0; t < frames2; t++)
    audio_features_frame(af, pcm + t * HOP_LEN, ring[t % frames2]);
  for (int t = frames2; t < frames2 + STEP; t++) // the window moves STEP hops
    audio_features_frame(af, pcm + t * HOP_LEN, ring[t % frames2]);
  for (int t = 0; t < frames2; t++)
    memcpy(step_seq + t * NUM_MEL_BINS, ring[(STEP + t) % frames2], sizeof ring[0]);
  audio_features_normalize(step_seq, frames2 * NUM_MEL_BINS);
  audio_features_extract_sequence(af, pcm + STEP * HOP_LEN, SAMPLE_RATE - STEP * HOP_LEN, HOP_LEN, seq);
  double step_worst = 0.0;
  for (int i = 0; i < frames2 * NUM_MEL_BINS; i++)
    step_worst = fmax(step_worst, fabs(step_seq[i] - seq[i]));
  CHECK(frames2 == frames - STEP && step_worst <= 1e-5,
        "audio_features_normalize() over a ring stepped %d hops: %.3g off audio_features_extract_sequence()", STEP,
        step_worst);
  audio_features_free(af);
}

int main(int argc, char *argv[])
{
  (void)argc;
  check_fft();
  check_audio_features();
  return test_finish(argv[0]);
}
