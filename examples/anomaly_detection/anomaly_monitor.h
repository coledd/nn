/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef ANOMALY_MONITOR_H
#define ANOMALY_MONITOR_H
// The firmware-side application of this example: everything between "a
// frame of accelerometer samples arrived" and "raise a maintenance alert",
// for a monitor that has only ever seen its own machine running normally.
// Built on ../predictive_maintenance/vibration_features.[ch] (the same
// 64-band fingerprint that example classifies) and nn.[ch], and nothing
// else, so it ships to the target unchanged; train.c and test.c drive
// this same code on the desktop.
//
// Lifecycle on the target:
//
//   1. Commissioning. The first AM_COMMISSIONING_SNAPSHOTS snapshots after
//      the sensor is installed (on a machine assumed healthy, as in
//      predictive maintenance) are kept, spread over the machine's first
//      week or so, so that they cover its normal range of load and speed.
//
//   2. Calibration, once, on the device: anomaly_monitor_commission().
//      The first AM_TRAINING_SNAPSHOTS of them give each fingerprint band
//      this machine's own mean and spread, and fine-tune the autoencoder
//      (a network trained to reproduce its input through a narrow middle
//      layer) to this machine. The rest, which neither saw, set each
//      detector's alarm threshold: the highest score any of them got,
//      times a safety margin. Everything calibration produces (the band
//      statistics, the thresholds and the fine-tuned weights) is what the
//      firmware saves to flash.
//
//   3. Monitoring. Each snapshot's fingerprint is standardized with the
//      machine's band statistics and scored two ways:
//        - the autoencoder's reconstruction error: how much of the
//          fingerprint the network can't explain as this machine's normal
//          variation;
//        - the z-score: how far each band is from its own normal mean, in
//          its own normal spread, with no network at all. The baseline
//          the autoencoder has to beat to be worth its flash.
//      A detector alerts once it has scored above its threshold
//      AM_ALERT_STREAK snapshots in a row, the rule predictive
//      maintenance uses, so one noisy snapshot never pages anybody.
//
//   4. Refreshing (refresh_interval > 0; recommended: a day's worth of
//      snapshots, 36 at one every 40 minutes). A real machine's normal
//      vibration drifts over weeks, and a monitor that only remembers its
//      first days ends up alarming on the drift. After commissioning, the
//      commissioning buffer becomes a ring of the most recent snapshots
//      taken while no alert was raised, and every refresh_interval
//      snapshots the monitor recalibrates from it as in step 2,
//      fine-tuning from its current weights. The cost: a fault that grows
//      slowly enough, below the threshold, is folded into "normal" too.
//      So a third detector never refreshes: the z-score against the
//      commissioning statistics, frozen, with a wider threshold
//      (AM_MARGIN_FROZEN) to ride out the drift. It is what still sees
//      wear that grows over months. Without refreshing it is the z-score
//      with a wider threshold, and adds nothing.
//
// Neither detector can name a fault. What it can say is which part of the
// fingerprint changed most (am_group_t), which narrows it down to a family.
#include <stdbool.h>
#include "nn.h"
#include "vibration_features.h"

#define AM_COMMISSIONING_SNAPSHOTS 200
#define AM_TRAINING_SNAPSHOTS 150 // the rest set the thresholds
#define AM_ALERT_STREAK 3
// A band whose normal spread is smaller than this (in log10 energy) is
// treated as having this spread: otherwise a band that happens to barely
// move during commissioning would turn any later wobble into an alarm.
#define AM_MIN_SPREAD 0.02f

// Each detector's threshold is this many times the highest score among the
// held-out commissioning snapshots. Both were set the same way, on
// simulated machines that train.c and test.c's published runs never use
// (test.c's NN_SEED=101): 1.1 times the smallest margin that kept every
// one of 5,858 days of healthy running under the threshold, without
// counting on the alert streak. The z-score needs more because its
// healthy scores spread wider.
#define AM_MARGIN_AE 1.5f
#define AM_MARGIN_Z 2.1f
// The frozen z-score's, against the same held-out commissioning snapshots.
// Wider, because it has to ride out months of drift that the other two
// follow by refreshing. Simulated machines don't drift, and never came
// near it (0.63 of it at worst, test.c --refresh 36 --per-day 36), so it
// was set on the real IMS bearings (ims.c): going from 3x to 4x cut the
// alerts the two noisiest bearings raised before their last 96 hours from
// 150 snapshots to 38, and 5x would have let simulated imbalance grow
// about a quarter further before warning (test.c's NN_SEED=101).
#define AM_MARGIN_FROZEN 4.0f

// The parts of the fingerprint a change can be in, and the faults each
// points to.
typedef enum {
  AM_GROUP_LOW,      // vibration spectrum below AM_GROUP_SPLIT_HZ: shaft harmonics, gear mesh (imbalance, misalignment, looseness, gears)
  AM_GROUP_HIGH,     // vibration spectrum above it: the resonances that impacts and friction excite (bearings, lubrication)
  AM_GROUP_ENVELOPE, // envelope spectrum: periodic impacts (bearing races, a damaged tooth)
  AM_GROUP_COUNT
} am_group_t;
#define AM_GROUP_SPLIT_HZ 1000.0f
extern const char *am_group_names[AM_GROUP_COUNT];

enum {
  AM_DETECTOR_NN,     // the autoencoder (refreshed, if refreshing)
  AM_DETECTOR_Z,      // the z-score (refreshed, if refreshing)
  AM_DETECTOR_FROZEN, // the z-score against the commissioning statistics, never refreshed
  AM_DETECTOR_COUNT
};

// Fine-tuning settings for anomaly_monitor_commission().
typedef struct {
  int epochs;      // passes over the AM_TRAINING_SNAPSHOTS; 0 keeps the pretrained weights
  float rate;      // Adam's learning rate
  int batch;       // snapshots per weight update
  float margin[AM_DETECTOR_COUNT]; // threshold = margin x the highest held-out score
  int refresh_epochs; // fine-tuning passes at each refresh
} am_calibration_t;

typedef struct {
  vibration_features_t vf;
  float commissioning[AM_COMMISSIONING_SNAPSHOTS][VF_FINGERPRINT_LEN]; // ~51KB; once commissioned, the ring of recent snapshots (if refreshing)
  int snapshots;                         // commissioning snapshots kept so far
  bool commissioned;
  float mean[VF_FINGERPRINT_LEN];        // each band's normal level on this machine
  float inv_spread[VF_FINGERPRINT_LEN];  // 1 / its normal spread
  float frozen_mean[VF_FINGERPRINT_LEN]; // mean and inv_spread as commissioning set them, for AM_DETECTOR_FROZEN
  float frozen_inv_spread[VF_FINGERPRINT_LEN];
  float threshold[AM_DETECTOR_COUNT];
  int streak[AM_DETECTOR_COUNT];
  int group_start[AM_GROUP_COUNT + 1];   // group g is bands [group_start[g], group_start[g + 1])
  float fingerprint[VF_FINGERPRINT_LEN]; // most recent snapshot's
  float input[VF_FINGERPRINT_LEN];       // ... standardized
  int refresh_interval;                  // snapshots between refreshes; 0 (the default) never refreshes
  int since_refresh;                     // snapshots since commissioning or the last refresh
  int ring_next;                         // once commissioned: the oldest snapshot in `commissioning`, overwritten next
  am_calibration_t cal;                  // the settings commissioning used, for the refreshes
  float scratch[2 * VF_FINGERPRINT_LEN];
} anomaly_monitor_t;

typedef struct {
  bool commissioning;                 // this snapshot was kept for calibration; nothing below is valid
  float velocity_rms;                 // ISO 10816 overall RMS velocity, mm/s
  const float *fingerprint;           // the snapshot's raw fingerprint
  float score[AM_DETECTOR_COUNT];     // reconstruction error / mean squared z-score / the same, frozen
  bool anomalous[AM_DETECTOR_COUNT];  // score above threshold
  bool alert[AM_DETECTOR_COUNT];      // anomalous AM_ALERT_STREAK snapshots in a row, this one included
  am_group_t group[AM_DETECTOR_COUNT]; // where most of the score came from
} anomaly_report_t;


// Starts a monitor in the commissioning phase.
void anomaly_monitor_init(anomaly_monitor_t *am);
// Adds one frame of VF_FRAME_LEN accelerometer samples (in g).
void anomaly_monitor_add_frame(anomaly_monitor_t *am, const float *frame);
// Ends the current snapshot. While commissioning, keeps its fingerprint
// (once all AM_COMMISSIONING_SNAPSHOTS are in, call
// anomaly_monitor_commission()). Once commissioned, scores it with `nn`
// (an autoencoder, or NULL to run the z-score alone) and updates the alert
// streaks. Fills `report`.
void anomaly_monitor_end_snapshot(anomaly_monitor_t *am, nn_t *nn, anomaly_report_t *report);
// The scoring half of anomaly_monitor_end_snapshot(), for a fingerprint
// computed elsewhere: scores it, updates the streaks and fills everything
// in `report` but velocity_rms, then, if refreshing is on, keeps it (if no
// alert is raised) and refreshes when due, which can fine-tune `nn`. `am`
// must be commissioned.
void anomaly_monitor_check(anomaly_monitor_t *am, nn_t *nn, const float *fingerprint, anomaly_report_t *report);
// Whether every commissioning snapshot is in and calibration can run.
bool anomaly_monitor_ready(const anomaly_monitor_t *am);
// Calibrates from the commissioning snapshots: this machine's band
// statistics, then (if `nn` isn't NULL and cal->epochs > 0) fine-tunes
// `nn`, a trainable autoencoder, then sets the thresholds. `scratch`
// holds 2 * VF_FINGERPRINT_LEN floats. Returns any training error, with
// the monitor left uncommissioned.
nn_error_t anomaly_monitor_commission(anomaly_monitor_t *am, nn_t *nn, const am_calibration_t *cal, float *scratch);
// Standardizes a raw fingerprint with the monitor's band statistics.
void anomaly_monitor_standardize(const anomaly_monitor_t *am, const float *fingerprint, float *out);
// Scores one standardized fingerprint: `nn`'s mean squared reconstruction
// error (or the mean squared z-score if `nn` is NULL), and, if `group` isn't
// NULL, which group most of it came from.
float anomaly_monitor_score(const anomaly_monitor_t *am, nn_t *nn, const float *input, am_group_t *group);

#endif /* ANOMALY_MONITOR_H */
