/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "anomaly_monitor.h"

const char *am_group_names[AM_GROUP_COUNT] = {"low spectrum", "high spectrum", "envelope"};

void anomaly_monitor_init(anomaly_monitor_t *am)
{
  vibration_features_init(&am->vf);
  am->snapshots = 0;
  am->commissioned = false;
  am->refresh_interval = 0;
  am->since_refresh = 0;
  am->ring_next = 0;
  memset(am->streak, 0, sizeof(am->streak));
  // The vibration-spectrum bands below AM_GROUP_SPLIT_HZ, those above, and
  // the envelope bands, which follow them.
  float bin_hz = VF_SAMPLE_RATE / (float)VF_FRAME_LEN;
  int split = 0;
  while (split < VF_SPECTRUM_BANDS && am->vf.spectrum_edges[split] * bin_hz < AM_GROUP_SPLIT_HZ)
    split++;
  am->group_start[AM_GROUP_LOW] = 0;
  am->group_start[AM_GROUP_HIGH] = split;
  am->group_start[AM_GROUP_ENVELOPE] = VF_SPECTRUM_BANDS;
  am->group_start[AM_GROUP_COUNT] = VF_FINGERPRINT_LEN;
}

void anomaly_monitor_add_frame(anomaly_monitor_t *am, const float *frame)
{
  vibration_features_add_frame(&am->vf, frame);
}

bool anomaly_monitor_ready(const anomaly_monitor_t *am)
{
  return !am->commissioned && am->snapshots == AM_COMMISSIONING_SNAPSHOTS;
}

void anomaly_monitor_standardize(const anomaly_monitor_t *am, const float *fingerprint, float *out)
{
  for (int i = 0; i < VF_FINGERPRINT_LEN; i++)
    out[i] = (fingerprint[i] - am->mean[i]) * am->inv_spread[i];
}

float anomaly_monitor_score(const anomaly_monitor_t *am, nn_t *nn, const float *input, am_group_t *group)
{
  // The squared error of each band: against the network's reconstruction,
  // or against the band's normal mean (0, once standardized).
  const float *reference = NULL;
  if (nn != NULL)
    reference = nn_predict(nn, (float *)input);
  float group_sum[AM_GROUP_COUNT] = {0.0f};
  float total = 0.0f;
  for (int g = 0; g < AM_GROUP_COUNT; g++) {
    for (int i = am->group_start[g]; i < am->group_start[g + 1]; i++) {
      float d = reference != NULL ? input[i] - reference[i] : input[i];
      group_sum[g] += d * d;
    }
    total += group_sum[g];
  }
  if (group != NULL) {
    // Per band, so the 16 envelope bands aren't outweighed by the 48
    // vibration-spectrum bands just by number.
    int best = 0;
    float best_mean = -1.0f;
    for (int g = 0; g < AM_GROUP_COUNT; g++) {
      float mean = group_sum[g] / (float)(am->group_start[g + 1] - am->group_start[g]);
      if (mean > best_mean) {
        best_mean = mean;
        best = g;
      }
    }
    *group = (am_group_t)best;
  }
  return total / (float)VF_FINGERPRINT_LEN;
}

// Fine-tunes `nn` to reproduce this machine's standardized training
// snapshots, with Adam, a weight update per `cal->batch` of them, the way
// ../prosthetic_hand/intent_decoder.c fine-tunes to a new wearer.
static nn_error_t fine_tune(const anomaly_monitor_t *am, nn_t *nn, const am_calibration_t *cal, int epochs, float *scratch)
{
  float *input = scratch, *target = scratch + VF_FINGERPRINT_LEN;
  const int n = AM_TRAINING_SNAPSHOTS;
  nn_error_t err = nn_set_optimizer(nn, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f);
  if (err == NN_ERROR_NONE)
    err = nn_set_batch_size(nn, cal->batch);
  for (int e = 0; e < epochs && err == NN_ERROR_NONE; e++) {
    // A fresh random order each pass, without an index array: stepping
    // through 0..n-1 by a random stride coprime with n visits every
    // snapshot exactly once.
    int start = rand() % n, stride;
    do {
      stride = 1 + rand() % n;
      int a = stride, b = n;
      while (b != 0) {
        int t = a % b;
        a = b;
        b = t;
      }
      if (a == 1)
        break;
    } while (1);
    for (int k = 0; k < n; k++) {
      int r = (int)(((long long)start + (long long)k * stride) % n);
      anomaly_monitor_standardize(am, am->commissioning[r], input);
      memcpy(target, input, VF_FINGERPRINT_LEN * sizeof(float));
      err = nn_train_checked(nn, input, target, cal->rate, NULL);
      if (err != NN_ERROR_NONE)
        break;
    }
  }
  if (err == NN_ERROR_NONE)
    err = nn_train_flush(nn, cal->rate);
  // Back to one snapshot at a time and plain SGD, which frees the batch's
  // gradient sums and Adam's moment buffers for the rest of the session.
  nn_set_batch_size(nn, 1);
  nn_set_optimizer(nn, NN_OPTIMIZER_SGD, 0.0f, 0.0f, 0.0f);
  return err;
}

// Calibrates from `commissioning`, oldest snapshot first, fine-tuning
// `nn` for `epochs` passes.
static nn_error_t calibrate(anomaly_monitor_t *am, nn_t *nn, const am_calibration_t *cal, int epochs, float *scratch)
{
  // This machine's normal level and spread in each band, from the
  // training snapshots only.
  const int n = AM_TRAINING_SNAPSHOTS;
  for (int i = 0; i < VF_FINGERPRINT_LEN; i++) {
    float mean = 0.0f;
    for (int s = 0; s < n; s++)
      mean += am->commissioning[s][i];
    mean /= (float)n;
    float variance = 0.0f;
    for (int s = 0; s < n; s++) {
      float d = am->commissioning[s][i] - mean;
      variance += d * d;
    }
    float spread = sqrtf(variance / (float)n);
    am->mean[i] = mean;
    am->inv_spread[i] = 1.0f / (spread > AM_MIN_SPREAD ? spread : AM_MIN_SPREAD);
  }

  if (nn != NULL && epochs > 0) {
    nn_error_t err = fine_tune(am, nn, cal, epochs, scratch);
    if (err != NN_ERROR_NONE)
      return err;
  }

  // Each threshold: the highest score among the snapshots held out from
  // both the statistics and the fine-tuning, times the margin.
  float highest[AM_DETECTOR_COUNT] = {0.0f};
  for (int s = n; s < AM_COMMISSIONING_SNAPSHOTS; s++) {
    anomaly_monitor_standardize(am, am->commissioning[s], scratch);
    if (nn != NULL) {
      float score = anomaly_monitor_score(am, nn, scratch, NULL);
      if (score > highest[AM_DETECTOR_NN])
        highest[AM_DETECTOR_NN] = score;
    }
    float z = anomaly_monitor_score(am, NULL, scratch, NULL);
    if (z > highest[AM_DETECTOR_Z])
      highest[AM_DETECTOR_Z] = z;
  }
  am->threshold[AM_DETECTOR_NN] = highest[AM_DETECTOR_NN] * cal->margin[AM_DETECTOR_NN];
  am->threshold[AM_DETECTOR_Z] = highest[AM_DETECTOR_Z] * cal->margin[AM_DETECTOR_Z];
  // Commissioning's z-score threshold is the frozen detector's for good.
  if (!am->commissioned)
    am->threshold[AM_DETECTOR_FROZEN] = highest[AM_DETECTOR_Z] * cal->margin[AM_DETECTOR_FROZEN];
  return NN_ERROR_NONE;
}

nn_error_t anomaly_monitor_commission(anomaly_monitor_t *am, nn_t *nn, const am_calibration_t *cal, float *scratch)
{
  nn_error_t err = calibrate(am, nn, cal, cal->epochs, scratch);
  if (err != NN_ERROR_NONE)
    return err;
  memcpy(am->frozen_mean, am->mean, sizeof(am->mean));
  memcpy(am->frozen_inv_spread, am->inv_spread, sizeof(am->inv_spread));
  am->cal = *cal;
  am->commissioned = true;
  am->since_refresh = 0;
  am->ring_next = 0;
  memset(am->streak, 0, sizeof(am->streak));
  return NN_ERROR_NONE;
}

// Reverses rows [from, to) of the commissioning buffer.
static void reverse_rows(anomaly_monitor_t *am, int from, int to)
{
  for (to--; from < to; from++, to--)
    for (int i = 0; i < VF_FINGERPRINT_LEN; i++) {
      float t = am->commissioning[from][i];
      am->commissioning[from][i] = am->commissioning[to][i];
      am->commissioning[to][i] = t;
    }
}

// Recalibrates from the ring of recent snapshots: rotated in place to put
// the oldest first, then as at commissioning, but with
// cal.refresh_epochs of fine-tuning. Streaks carry on.
static void refresh(anomaly_monitor_t *am, nn_t *nn)
{
  reverse_rows(am, 0, am->ring_next);
  reverse_rows(am, am->ring_next, AM_COMMISSIONING_SNAPSHOTS);
  reverse_rows(am, 0, AM_COMMISSIONING_SNAPSHOTS);
  am->ring_next = 0;
  am->since_refresh = 0;
  // A failed fine-tuning step leaves the weights as they were then; the
  // statistics and thresholds are set either way, so the monitor goes on.
  calibrate(am, nn, &am->cal, am->cal.refresh_epochs, am->scratch);
}

void anomaly_monitor_end_snapshot(anomaly_monitor_t *am, nn_t *nn, anomaly_report_t *report)
{
  memset(report, 0, sizeof(*report));
  report->velocity_rms = vibration_features_finish(&am->vf, am->fingerprint);
  report->fingerprint = am->fingerprint;

  if (!am->commissioned) {
    if (am->snapshots < AM_COMMISSIONING_SNAPSHOTS)
      memcpy(am->commissioning[am->snapshots++], am->fingerprint, sizeof(am->fingerprint));
    report->commissioning = true;
    return;
  }

  anomaly_monitor_check(am, nn, am->fingerprint, report);
}

void anomaly_monitor_check(anomaly_monitor_t *am, nn_t *nn, const float *fingerprint, anomaly_report_t *report)
{
  report->commissioning = false;
  report->fingerprint = fingerprint;
  anomaly_monitor_standardize(am, fingerprint, am->input);
  for (int d = 0; d < AM_DETECTOR_COUNT; d++) {
    report->score[d] = 0.0f;
    report->anomalous[d] = report->alert[d] = false;
    report->group[d] = AM_GROUP_LOW;
    if (d == AM_DETECTOR_NN && nn == NULL)
      continue;
    if (d == AM_DETECTOR_FROZEN) {
      float *frozen = am->scratch;
      for (int i = 0; i < VF_FINGERPRINT_LEN; i++)
        frozen[i] = (fingerprint[i] - am->frozen_mean[i]) * am->frozen_inv_spread[i];
      report->score[d] = anomaly_monitor_score(am, NULL, frozen, &report->group[d]);
    } else
      report->score[d] = anomaly_monitor_score(am, d == AM_DETECTOR_NN ? nn : NULL, am->input, &report->group[d]);
    report->anomalous[d] = report->score[d] > am->threshold[d];
    am->streak[d] = report->anomalous[d] ? am->streak[d] + 1 : 0;
    report->alert[d] = am->streak[d] >= AM_ALERT_STREAK;
  }
  if (am->refresh_interval <= 0)
    return;
  // The frozen detector doesn't count: it may be alerting on drift the
  // refreshes are there to follow.
  if (!report->alert[AM_DETECTOR_NN] && !report->alert[AM_DETECTOR_Z]) {
    memcpy(am->commissioning[am->ring_next], fingerprint, sizeof(am->commissioning[0]));
    am->ring_next = (am->ring_next + 1) % AM_COMMISSIONING_SNAPSHOTS;
  }
  if (++am->since_refresh >= am->refresh_interval)
    refresh(am, nn);
}
