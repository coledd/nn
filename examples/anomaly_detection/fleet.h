/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef FLEET_H
#define FLEET_H
// What train.c and test.c share: simulated machines from
// ../predictive_maintenance/machine_sim.[ch], observed through this
// example's anomaly monitor and, for comparison, predictive maintenance's
// health monitor, both fed the very same samples.

#include <stdio.h>
#include <stdlib.h>
#include "anomaly_monitor.h"
#include "machine_sim.h"

// Takes one snapshot of `m` and feeds it, frame by frame, to `am` and (if
// not NULL) `hm`, then ends the snapshot on each, scoring with `ae` and
// classifying with `pm` (either may be NULL). Not reentrant.
static inline void fleet_observe(anomaly_monitor_t *am, nn_t *ae, health_monitor_t *hm, nn_t *pm, const machine_t *m,
                                 machine_condition_t condition, float severity, anomaly_report_t *ar, health_report_t *hr)
{
  static float samples[VF_SNAPSHOT_SAMPLES];
  machine_snapshot(m, condition, severity, samples);
  for (int f = 0; f < VF_FRAMES_PER_SNAPSHOT; f++) {
    anomaly_monitor_add_frame(am, samples + f * VF_FRAME_LEN);
    if (hm != NULL)
      health_monitor_add_frame(hm, samples + f * VF_FRAME_LEN);
  }
  anomaly_monitor_end_snapshot(am, ae, ar);
  if (hm != NULL)
    health_monitor_end_snapshot(hm, pm, hr);
}

// Runs `am` through commissioning on `m` while it's healthy, the first
// HM_COMMISSIONING_SNAPSHOTS of the same snapshots commissioning `hm` too
// (if not NULL). Leaves `am` ready for anomaly_monitor_commission().
static inline void fleet_collect(anomaly_monitor_t *am, health_monitor_t *hm, const machine_t *m)
{
  anomaly_report_t ar;
  health_report_t hr;
  for (int s = 0; s < AM_COMMISSIONING_SNAPSHOTS; s++)
    fleet_observe(am, NULL, s < HM_COMMISSIONING_SNAPSHOTS ? hm : NULL, NULL, m, CONDITION_HEALTHY, 0.0f, &ar, &hr);
}

// The autoencoder: 64 standardized bands in, the same 64 out, through an
// 8-wide middle layer. Normal variation is the few patterns it has room to
// learn; what a fault adds isn't one of them, so it comes out of the
// network missing, and the difference is the anomaly score. NULL if out of
// memory.
#define FLEET_BOTTLENECK 8
static inline nn_t *fleet_new_autoencoder(void)
{
  nn_t *nn = nn_init();
  if (nn == NULL)
    return NULL;
  if (nn_add_layer(nn, LAYER_TYPE_INPUT, VF_FINGERPRINT_LEN, ACTIVATION_FUNCTION_TYPE_NONE, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_FC, 32, ACTIVATION_FUNCTION_TYPE_GELU, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_FC, FLEET_BOTTLENECK, ACTIVATION_FUNCTION_TYPE_GELU, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_FC, 32, ACTIVATION_FUNCTION_TYPE_GELU, NULL) != NN_ERROR_NONE ||
      // Linear: a standardized band can be any real number. With a linear
      // output the library trains on mean squared error, which is the
      // anomaly score.
      nn_add_layer(nn, LAYER_TYPE_OUTPUT, VF_FINGERPRINT_LEN, ACTIVATION_FUNCTION_TYPE_LINEAR, NULL) != NN_ERROR_NONE) {
    nn_free(nn);
    return NULL;
  }
  return nn;
}

static inline void *fleet_alloc(size_t bytes)
{
  void *p = malloc(bytes);
  if (p == NULL) {
    fprintf(stderr, "Error: out of memory.\n");
    exit(1);
  }
  return p;
}

static inline void *fleet_realloc(void *p, size_t bytes)
{
  p = realloc(p, bytes);
  if (p == NULL) {
    fprintf(stderr, "Error: out of memory.\n");
    exit(1);
  }
  return p;
}

#endif /* FLEET_H */
