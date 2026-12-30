/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The on-device half: a heart rhythm monitor that labels every heartbeat in
// a single-lead ECG as it arrives.
//
// It takes the ECG at 360 samples a second, one sample per call, in
// millivolts. The front end halves the rate to 180 Hz, removes the drifting
// baseline with two median filters (200 ms, then 600 ms), and finds each
// beat's R peak with a Pan-Tompkins detector (5-15 Hz band-pass,
// derivative, square, 150 ms moving integral, adaptive thresholds). Once
// the next beat has been found, each beat is classified from:
//
//   - its shape: ECG_BEFORE samples before the R peak to ECG_AFTER after
//     (0.25 s to 0.45 s), baseline-free, scaled by the size of the wearer's
//     usual beat;
//   - its difference from that usual beat: a template, the running mean of
//     the beats that resemble it, so ectopic beats don't join it;
//   - its timing: the RR intervals before and after it and the mean of the
//     last 8, each relative to this wearer's long-run mean RR, and that mean
//     itself.
//
// The classes are the AAMI EC57 groups: N (normal and bundle branch block
// beats), S (supraventricular ectopic), V (ventricular ectopic), F (fusion
// of ventricular and normal).
//
//   ecg_monitor_t m;
//   ecg_monitor_init(&m, model);         // nn_load_model*() of train.c's
//   every sample (360 Hz):
//     ecg_beat_t beat;
//     if (ecg_monitor_step(&m, millivolts, &beat))
//       ... beat.r is its R peak (input sample index), beat.label its class
//
// The network, from ecg_classifier_new(), reads the beat as a 1-D signal, 1
// row by ECG_BEAT_LEN samples, in ECG_CHANNELS channels: the beat, its
// difference from the template, then one channel per timing feature
// holding that value all along the row. The
// first convolution, unpadded, sees each timing feature as a constant it
// adds to every position, so the beat's shape and timing are judged
// together from the first layer on.
//
//   Input 6 x 1 x 126
//   CNN 1x7, 8 channels, GELU (unpadded: 1 x 120), max pool 1x2 (1 x 60)
//   CNN 1x5, 16 channels, GELU, max pool 1x2 (1 x 30)
//   CNN 1x5, 16 channels, GELU, max pool 1x2 (1 x 15)
//   FC 32, GELU
//   Dropout 0.2 (training only)
//   Output 4, softmax: N, S, V, F
//
// 10,140 parameters. ecg_monitor_fine_tune() adapts it to the wearer.

#ifndef ECG_MONITOR_H
#define ECG_MONITOR_H

#include <stdbool.h>
#include <stdint.h>
#include "nn.h"

#define ECG_INPUT_RATE 360 // Hz, what ecg_monitor_step() takes
#define ECG_RATE 180       // Hz, after decimation: everything below is at this rate
#define ECG_BEFORE 45      // samples before the R peak (0.25 s)
#define ECG_AFTER 81       // samples from the R peak on (0.45 s)
#define ECG_BEAT_LEN (ECG_BEFORE + ECG_AFTER)
#define ECG_RHYTHM_FEATURES 4
#define ECG_WAVES 2 // the beat, and its difference from the wearer's usual beat
#define ECG_WAVE_LEN (ECG_WAVES * ECG_BEAT_LEN)
#define ECG_CHANNELS (ECG_WAVES + ECG_RHYTHM_FEATURES)
#define ECG_INPUTS (ECG_CHANNELS * ECG_BEAT_LEN)
#define ECG_CLASSES 4

typedef enum { ECG_N = 0, ECG_S, ECG_V, ECG_F } ecg_class_t;
extern const char ecg_class_name[ECG_CLASSES];

// Lengths of the two median filters, in samples at ECG_RATE (odd).
#define ECG_MEDIAN1 37  // 200 ms: removes the QRS and P waves
#define ECG_MEDIAN2 109 // 600 ms: removes the T wave, leaving the baseline
#define ECG_RING 512    // samples of signal history kept, a power of 2
#define ECG_LOCAL_RR 8  // RR intervals in the local mean
#define ECG_QUEUE 4     // beats found but not yet classified

typedef struct {
  float window[ECG_MEDIAN1 > ECG_MEDIAN2 ? ECG_MEDIAN1 : ECG_MEDIAN2]; // arrival order (a ring)
  float sorted[ECG_MEDIAN1 > ECG_MEDIAN2 ? ECG_MEDIAN1 : ECG_MEDIAN2];
  int len, count, next;
} ecg_median_t;

typedef struct {
  float b0, b1, b2, a1, a2, z1, z2;
} ecg_biquad_t;

// A beat found but not yet classified: its window and timing are filled in
// once the baseline-free signal reaches ECG_AFTER past its R peak.
typedef struct {
  int64_t q;                    // where the detector found it (the band-passed peak), at ECG_RATE
  int64_t r;                    // its R peak, at ECG_RATE, once located
  bool located;
  float wave[ECG_WAVE_LEN];     // see ecg_beat_input()
  float rr_pre, rr_local, rr_mean; // seconds
} ecg_pending_t;

typedef struct {
  int64_t r;                     // R peak, as an index into the input samples (ECG_INPUT_RATE)
  float window[ECG_WAVE_LEN];     // its shape (see ecg_beat_input())
  float feature[ECG_RHYTHM_FEATURES]; // its timing
  float input[ECG_INPUTS];       // what the network read
  float probability[ECG_CLASSES];
  ecg_class_t label;             // the most probable class
} ecg_beat_t;

typedef struct {
  nn_t *nn;
  // Decimation
  float last_input, prev_odd; // the last even and odd input samples
  int phase;
  int64_t n; // samples at ECG_RATE so far
  // Baseline removal: raw[] and clean[] are rings indexed by n
  float raw[ECG_RING], clean[ECG_RING];
  ecg_median_t median1, median2;
  // QRS detection (Pan-Tompkins)
  ecg_biquad_t highpass, lowpass;
  float band[ECG_RING];   // the band-passed signal, a ring indexed by n
  float integral_window[27]; // the last 150 ms of squared slope
  float mwi_prev, mwi_prev2;
  float signal_level, noise_level, threshold;
  float peak_slope;       // the last QRS's steepest band-passed slope
  int64_t last_qrs;       // its R peak, or -1
  float det_rr;           // mean RR between detections, samples, for the search back
  // Timing, from located R peaks
  int64_t last_r;         // the last located R peak, or -1
  float rr_recent[ECG_LOCAL_RR];
  int rr_count;
  float rr_mean;          // long-run mean RR, seconds
  int64_t rr_beats;
  int learning;           // samples of the start-up period left
  float learn_max, learn_sum;
  int64_t learn_count;
  // Search back: the largest peak passed over since the last QRS
  float sb_peak;
  int64_t sb_index;
  // The wearer's usual beat: a running mean of every beat's window
  float template[ECG_BEAT_LEN];
  int64_t template_beats;
  int template_misses;    // unlike beats in a row
  // Beats found, awaiting their next beat and the end of their window
  ecg_pending_t queue[ECG_QUEUE];
  int queued;
} ecg_monitor_t;

// A labelled beat to train on: what the monitor found, and its class, in
// 16-bit fixed point (ECG_EXAMPLE_SCALE steps to 1, so -8 to 8), half the
// size of floats: 5 minutes of beats come to under 200 KB.
#define ECG_EXAMPLE_SCALE 4096.0f
typedef struct {
  int16_t window[ECG_WAVE_LEN];
  int16_t feature[ECG_RHYTHM_FEATURES];
  int8_t label; // ecg_class_t
} ecg_example_t;

// Fills an example from a beat's waves and features (as ecg_beat_t holds
// them) and its class.
void ecg_example(const float window[ECG_WAVE_LEN], const float feature[ECG_RHYTHM_FEATURES], ecg_class_t label, ecg_example_t *e);

// ecg_monitor_fine_tune()'s schedule, chosen on the validation patients:
// short and gentle. The first minutes of a recording are nearly all normal
// beats, and longer or faster fine-tuning teaches the network that nearly
// everything is.
#define ECG_FINE_TUNE_EPOCHS 5
#define ECG_FINE_TUNE_RATE 0.0002f
#define ECG_FINE_TUNE_BATCH 16
// Beats of each ectopic class (S, V, F) from the training patients that
// the firmware keeps in flash, to mix into fine-tuning for the same reason.
#define ECG_KEPT_PER_CLASS 16
#define ECG_KEPT (3 * ECG_KEPT_PER_CLASS)

// A new, untrained network of the shape above (desktop training).
nn_t *ecg_classifier_new(void);

// Starts the monitor on a model (or NULL to find beats without classifying
// them), with no history.
void ecg_monitor_init(ecg_monitor_t *m, nn_t *model);

// One input sample, in millivolts. Returns true when a beat has been
// classified, filling *beat. The beat's R peak is about 0.9 s back; the
// last beat of a recording is never classified, having no next beat.
bool ecg_monitor_step(ecg_monitor_t *m, float millivolts, ecg_beat_t *beat);

// The timing features from a beat's RR intervals and means (seconds): the
// intervals before and after it and the local mean, each relative to the
// long-run mean, and the long-run mean itself, all scaled to about -1..1.
void ecg_rhythm_features(float rr_pre, float rr_post, float rr_local, float rr_mean, float feature[ECG_RHYTHM_FEATURES]);

// Fills the network's input from a beat's two waves (ECG_WAVE_LEN samples,
// as ecg_beat_t's window holds them) and its timing features.
void ecg_beat_input(const float *window, const float feature[ECG_RHYTHM_FEATURES], float input[ECG_INPUTS]);

// A varied copy of a labelled beat, as the network's input: its amplitude
// scaled by 0.7-1.3, a baseline offset and tilt of up to 0.1 mV, 0.02 mV
// of noise, and its intervals scaled by up to 5%. Uses rand().
void ecg_augment(const ecg_example_t *e, float input[ECG_INPUTS]);

// Fine-tunes `nn` to one wearer on `n` of their beats, labelled (on the
// device, from a technician's review of the first minutes of a recording),
// mixed with `k` kept beats from other people (ECG_KEPT of them, or none):
// `epochs` passes of n + k draws each, at `rate` (ECG_FINE_TUNE_EPOCHS and
// ECG_FINE_TUNE_RATE). Leaves the model trainable, with plain SGD one beat
// at a time (which frees Adam's buffers).
nn_error_t ecg_monitor_fine_tune(nn_t *nn, const ecg_example_t *beats, int n, const ecg_example_t *kept, int k, int epochs,
                                 float rate);

#endif
