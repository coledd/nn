/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs simulated machines to failure, as ../predictive_maintenance/test.c
// does, and watches each with every detector at once, on the very same
// snapshots:
//
//   AE          the pretrained autoencoder from train.c, fine-tuned to the
//               machine on its commissioning snapshots: what the
//               firmware does
//   AE pre      the pretrained autoencoder as is, without fine-tuning
//   AE own      an autoencoder trained from scratch on the commissioning
//               snapshots alone, with no pretraining
//   z-score     each band's distance from its normal mean, in its normal
//               spread: no network
//   z frozen    the same against the commissioning statistics, never
//               refreshed, with a wider threshold
//   PM          predictive maintenance's classifier, which was trained on
//               simulated faults (only if its model is given)
//   2x trend    overall RMS velocity at twice its first-week level
//   ISO         overall RMS velocity at the ISO 10816-3 2.8 mm/s limit
//
// Every machine is commissioned on AM_COMMISSIONING_SNAPSHOTS healthy
// snapshots (predictive maintenance's monitor gets the first
// HM_COMMISSIONING_SNAPSHOTS of them, all it uses), then runs one
// snapshot a day (or --per-day N) until it fails on day FAILURE_DAY. Every alarm holds for
// the same AM_ALERT_STREAK days before it counts. Machines that stay
// healthy run the same number of days to count false alarms.

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "fleet.h"
#include "example_seed.h"
#include "nn.h"

#define RUNS_PER_CONDITION 20
#define FAILURE_DAY 120
#define EARLIEST_ONSET_DAY 10
#define LATEST_ONSET_DAY 40
#define ISO_ALARM_MM_S 2.8f    // see ../predictive_maintenance/test.c
#define TREND_ALARM_RATIO 2.0f
#define TREND_REFERENCE_DAYS 7

// How each autoencoder is calibrated on the device.
#define FINE_TUNE_EPOCHS 20
#define FINE_TUNE_RATE 0.001f
#define OWN_EPOCHS 200
#define OWN_RATE 0.003f
#define CALIBRATION_BATCH 16
#define REFRESH_EPOCHS 5
static int refresh_interval; // --refresh
static int per_day = 1;      // --per-day: snapshots a day
static FILE *trace;          // --trace: every snapshot's frozen z-score, for choosing its margin

enum { DET_AE, DET_AE_PRE, DET_AE_OWN, DET_Z, DET_FROZEN, DET_PM, DET_TREND, DET_ISO, DET_COUNT };
static const char *det_names[DET_COUNT] = {"AE", "AE pre", "AE own", "z-score", "z frozen", "PM", "2x trend", "ISO"};
#define AE_VARIANTS 3 // DET_AE..DET_AE_OWN: one monitor each

// The monitors: one per autoencoder variant (the first also carries the
// z-score), plus predictive maintenance's. ~120KB each, so static.
static anomaly_monitor_t monitors[AE_VARIANTS];
static health_monitor_t hm;

typedef struct {
  int streak;
  int day;        // first day it fired with a fault present (and before failure); -1 if never
  float severity; // the fault's severity that day
  bool false_alarm;
} alarm_t;

typedef struct {
  int warned;
  int warning[RUNS_PER_CONDITION];    // days before failure, for the runs it warned on
  float severity[RUNS_PER_CONDITION]; // severity at warning, every run; 2 if it never warned
  int false_alarm_runs, false_alarm_days;
} alarm_stats_t;

static int compare_ints(const void *a, const void *b)
{
  return *(const int *)a - *(const int *)b;
}

static int compare_floats(const void *a, const void *b)
{
  float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

// Records one day of an alarm that is `firing`; returns true if that was a
// false alarm (before any fault existed). Same rule as
// ../predictive_maintenance/test.c: a warning has to come at least a day
// before the failure.
static bool alarm_update(alarm_t *a, bool firing, int day, float severity)
{
  if (!firing)
    return false;
  if (severity == 0.0f) {
    a->false_alarm = true;
    return true;
  }
  if (a->day < 0 && day < FAILURE_DAY) {
    a->day = day;
    a->severity = severity;
  }
  return false;
}

static bool level_alarm_firing(alarm_t *a, bool over)
{
  a->streak = over ? a->streak + 1 : 0;
  return a->streak >= AM_ALERT_STREAK;
}

static void format_warning(char *out, size_t size, alarm_stats_t *st)
{
  if (st->warned == 0) {
    snprintf(out, size, "-");
    return;
  }
  qsort(st->warning, (size_t)st->warned, sizeof(int), compare_ints);
  snprintf(out, size, "%d/%d %3dd", st->warned, RUNS_PER_CONDITION, st->warning[st->warned / 2]);
}

static void format_severity(char *out, size_t size, alarm_stats_t *st)
{
  qsort(st->severity, RUNS_PER_CONDITION, sizeof(float), compare_floats);
  float med = st->severity[RUNS_PER_CONDITION / 2];
  snprintf(out, size, med > 1.0f ? "failed" : "%.3f", med);
}

// Calibrates monitor `v` from the commissioning snapshots monitor 0
// collected, with its own copy of an autoencoder.
static nn_t *calibrate(int v, const char *pretrained_path, const float margin[AM_DETECTOR_COUNT])
{
  nn_t *nn = v == DET_AE_OWN ? fleet_new_autoencoder() : nn_load_model(pretrained_path);
  if (nn == NULL) {
    fprintf(stderr, "Error: could not create or load the autoencoder.\n");
    exit(1);
  }
  am_calibration_t cal = {.batch = CALIBRATION_BATCH, .margin = {margin[0], margin[1], margin[2]}, .refresh_epochs = REFRESH_EPOCHS};
  if (v == DET_AE) {
    cal.epochs = FINE_TUNE_EPOCHS;
    cal.rate = FINE_TUNE_RATE;
  } else if (v == DET_AE_OWN) {
    cal.epochs = OWN_EPOCHS;
    cal.rate = OWN_RATE;
  }
  if (v != 0)
    memcpy(&monitors[v], &monitors[0], sizeof(monitors[0]));
  float scratch[2 * VF_FINGERPRINT_LEN];
  nn_error_t err = anomaly_monitor_commission(&monitors[v], nn, &cal, scratch);
  if (err != NN_ERROR_NONE) {
    fprintf(stderr, "Error: calibration failed (error %d).\n", (int)err);
    exit(1);
  }
  monitors[v].refresh_interval = refresh_interval;
  return nn;
}

int main(int argc, char *argv[]) {
  fault_growth_t growth = FAULT_GROWTH_QUADRATIC;
  float margin[AM_DETECTOR_COUNT] = {AM_MARGIN_AE, AM_MARGIN_Z, AM_MARGIN_FROZEN};
  int only = 0; // with --only, just that fault (and healthy machines)
  int arg = 1;
  while (arg < argc && argv[arg][0] == '-' && argv[arg][1] == '-') {
    if (strcmp(argv[arg], "--exponential") == 0)
      growth = FAULT_GROWTH_EXPONENTIAL;
    else if (strcmp(argv[arg], "--only") == 0 && arg + 1 < argc) {
      only = -1;
      for (int c = 1; c < CONDITION_COUNT; c++)
        if (strcmp(argv[arg + 1], condition_names[c]) == 0)
          only = c;
      if (only < 0) {
        fprintf(stderr, "Error: no fault called %s.\n", argv[arg + 1]);
        return 1;
      }
      arg++;
    } else if (strcmp(argv[arg], "--refresh") == 0 && arg + 1 < argc) {
      refresh_interval = atoi(argv[++arg]);
    } else if (strcmp(argv[arg], "--per-day") == 0 && arg + 1 < argc) {
      per_day = atoi(argv[++arg]);
      if (per_day < 1)
        per_day = 1;
    } else if (strcmp(argv[arg], "--trace") == 0 && arg + 1 < argc) {
      trace = fopen(argv[++arg], "w");
      if (trace == NULL) {
        fprintf(stderr, "Error: could not write %s.\n", argv[arg]);
        return 1;
      }
    } else if (strcmp(argv[arg], "--margin-frozen") == 0 && arg + 1 < argc)
      margin[AM_DETECTOR_FROZEN] = strtof(argv[++arg], NULL);
    else if (strcmp(argv[arg], "--margin-ae") == 0 && arg + 1 < argc)
      margin[AM_DETECTOR_NN] = strtof(argv[++arg], NULL);
    else if (strcmp(argv[arg], "--margin-z") == 0 && arg + 1 < argc)
      margin[AM_DETECTOR_Z] = strtof(argv[++arg], NULL);
    else
      break;
    arg++;
  }
  if (argc - arg < 1 || argc - arg > 2) {
    printf("Usage: %s [--exponential] [--only FAULT] [--refresh N] [--per-day N] [--margin-ae M] [--margin-z M] [--margin-frozen M] [--trace FILE] <autoencoder> [<pm-model>]\n", argv[0]);
    printf("  --exponential : grow faults exponentially, not quadratically\n");
    printf("  --only FAULT  : run machines with that fault only (and the healthy ones)\n");
    printf("  --refresh N   : recalibrate every N snapshots from the recent ones (see anomaly_monitor.h)\n");
    printf("  --per-day N   : take N snapshots a day, not 1\n");
    printf("  --margin-ae M, --margin-z M, --margin-frozen M : threshold = M x the highest held-out commissioning score (defaults %.1f, %.1f and %.1f)\n", AM_MARGIN_AE, AM_MARGIN_Z, AM_MARGIN_FROZEN);
    printf("  --trace FILE  : write each snapshot's condition, run, day, severity and frozen z-score / its margin-1 threshold\n");
    printf("  <autoencoder> : a model saved by train.c\n");
    printf("  <pm-model>    : optionally, a model saved by ../predictive_maintenance/train, to compare with\n");
    return 1;
  }
  const char *ae_path = argv[arg];
  nn_t *pm = NULL;
  if (argc - arg == 2) {
    pm = nn_load_model(argv[arg + 1]);
    if (pm == NULL || pm->width[0] != HM_INPUTS_WITH_BASELINE || pm->width[pm->depth - 1] != CONDITION_COUNT) {
      fprintf(stderr, "Error: %s isn't a predictive maintenance model with a baseline.\n", argv[arg + 1]);
      return 1;
    }
  }
  nn_t *probe = nn_load_model(ae_path);
  if (probe == NULL || probe->width[0] != VF_FINGERPRINT_LEN || probe->width[probe->depth - 1] != VF_FINGERPRINT_LEN) {
    fprintf(stderr, "Error: missing or invalid autoencoder: %s\n", ae_path);
    return 1;
  }
  nn_free(probe);
  example_seed();
  printf("Run to failure: %d machines per condition, failing on day %d (onset day %d-%d), %d snapshot%s a day, %s fault growth.\n",
         RUNS_PER_CONDITION, FAILURE_DAY, EARLIEST_ONSET_DAY, LATEST_ONSET_DAY, per_day, per_day == 1 ? "" : "s",
         growth == FAULT_GROWTH_EXPONENTIAL ? "exponential" : "quadratic");
  if (refresh_interval > 0)
    printf("Refreshing every %d snapshots from the last %d without an alert.\n", refresh_interval, AM_COMMISSIONING_SNAPSHOTS);
  printf("Thresholds: %.2fx (AE), %.2fx (z-score) and %.2fx (z frozen) the highest of %d held-out commissioning snapshots.\n\n",
         margin[AM_DETECTOR_NN], margin[AM_DETECTOR_Z], margin[AM_DETECTOR_FROZEN], AM_COMMISSIONING_SNAPSHOTS - AM_TRAINING_SNAPSHOTS);

  int first = 0, last = pm != NULL ? DET_PM : DET_FROZEN;
  alarm_stats_t healthy[DET_COUNT] = {{0}};
  int healthy_days = 0;
  char severity_lines[CONDITION_COUNT][160];
  int group_counts[CONDITION_COUNT][2][AM_GROUP_COUNT] = {{{0}}}; // [condition][AE, z][group at first alert]
  // How far each autoencoder's and the z-score's healthy-day scores reach,
  // as a multiple of its threshold: the largest seen.
  float worst_healthy[AE_VARIANTS + 2] = {0.0f}; // the AEs, z-score, z frozen
  printf("%-14s", "warned, median days of warning");
  printf("\n%-14s", "");
  for (int d = 0; d < DET_COUNT; d++)
    if ((d <= last && d >= first) || d >= DET_TREND)
      printf(" %10s", det_names[d]);
  printf("\n");
  for (int c = 0; c < CONDITION_COUNT; c++) {
    if (only > 0 && c != 0 && c != only)
      continue;
    alarm_stats_t stats[DET_COUNT] = {{0}};
    for (int run = 0; run < RUNS_PER_CONDITION; run++) {
      machine_t m;
      machine_create(&m);
      anomaly_monitor_init(&monitors[0]);
      health_monitor_init(&hm, HM_INPUTS_WITH_BASELINE);
      fleet_collect(&monitors[0], &hm, &m);
      nn_t *ae[AE_VARIANTS];
      // Monitor 0 last: the others copy its commissioning snapshots.
      for (int v = AE_VARIANTS - 1; v >= 0; v--)
        ae[v] = calibrate(v, ae_path, margin);
      int onset = EARLIEST_ONSET_DAY + rand() % (LATEST_ONSET_DAY - EARLIEST_ONSET_DAY + 1);
      alarm_t alarms[DET_COUNT];
      for (int d = 0; d < DET_COUNT; d++)
        alarms[d] = (alarm_t){.streak = 0, .day = -1, .severity = 0.0f, .false_alarm = false};
      float trend_reference = 0.0f;
      am_group_t first_group[2] = {AM_GROUP_LOW, AM_GROUP_LOW};
      for (int day = 1; day <= FAILURE_DAY; day++)
      for (int snap = 0; snap < per_day; snap++) {
        float severity = c == CONDITION_HEALTHY ? 0.0f : fault_severity_on_day(day, onset, FAILURE_DAY, growth);
        anomaly_report_t ar[AE_VARIANTS];
        health_report_t hr;
        fleet_observe(&monitors[0], ae[0], &hm, pm, &m, (machine_condition_t)c, severity, &ar[0], &hr);
        for (int v = 1; v < AE_VARIANTS; v++)
          anomaly_monitor_check(&monitors[v], ae[v], monitors[0].fingerprint, &ar[v]);
        if (severity == 0.0f) {
          healthy_days++;
          for (int v = 0; v < AE_VARIANTS; v++)
            worst_healthy[v] = fmaxf(worst_healthy[v], ar[v].score[AM_DETECTOR_NN] / monitors[v].threshold[AM_DETECTOR_NN]);
          worst_healthy[AE_VARIANTS] = fmaxf(worst_healthy[AE_VARIANTS], ar[0].score[AM_DETECTOR_Z] / monitors[0].threshold[AM_DETECTOR_Z]);
          worst_healthy[AE_VARIANTS + 1] = fmaxf(worst_healthy[AE_VARIANTS + 1], ar[0].score[AM_DETECTOR_FROZEN] / monitors[0].threshold[AM_DETECTOR_FROZEN]);
        }
        if (trace != NULL)
          fprintf(trace, "%d %d %d %.5f %.4f\n", c, run, day, severity,
                  ar[0].score[AM_DETECTOR_FROZEN] / monitors[0].threshold[AM_DETECTOR_FROZEN] * margin[AM_DETECTOR_FROZEN]);
        bool trend_over = false;
        if (day <= TREND_REFERENCE_DAYS)
          trend_reference += ar[0].velocity_rms / (TREND_REFERENCE_DAYS * per_day);
        else
          trend_over = ar[0].velocity_rms >= TREND_ALARM_RATIO * trend_reference;
        bool firing[DET_COUNT] = {
          [DET_AE] = ar[0].alert[AM_DETECTOR_NN],
          [DET_AE_PRE] = ar[1].alert[AM_DETECTOR_NN],
          [DET_AE_OWN] = ar[2].alert[AM_DETECTOR_NN],
          [DET_Z] = ar[0].alert[AM_DETECTOR_Z],
          [DET_FROZEN] = ar[0].alert[AM_DETECTOR_FROZEN],
          [DET_PM] = pm != NULL && hr.alert,
          [DET_TREND] = level_alarm_firing(&alarms[DET_TREND], trend_over),
          [DET_ISO] = level_alarm_firing(&alarms[DET_ISO], ar[0].velocity_rms >= ISO_ALARM_MM_S),
        };
        for (int d = 0; d < DET_COUNT; d++) {
          bool was_silent = alarms[d].day < 0;
          if (alarm_update(&alarms[d], firing[d], day, severity))
            (c == CONDITION_HEALTHY ? &healthy[d] : &stats[d])->false_alarm_days++;
          if (was_silent && alarms[d].day > 0) {
            if (d == DET_AE)
              first_group[0] = ar[0].group[AM_DETECTOR_NN];
            else if (d == DET_Z)
              first_group[1] = ar[0].group[AM_DETECTOR_Z];
          }
        }
      }
      for (int v = 0; v < AE_VARIANTS; v++)
        nn_free(ae[v]);
      for (int d = 0; d < DET_COUNT; d++) {
        alarm_stats_t *st = c == CONDITION_HEALTHY ? &healthy[d] : &stats[d];
        if (alarms[d].false_alarm)
          st->false_alarm_runs++;
        if (c == CONDITION_HEALTHY)
          continue;
        st->severity[run] = alarms[d].day > 0 ? alarms[d].severity : 2.0f;
        if (alarms[d].day > 0)
          st->warning[st->warned++] = FAILURE_DAY - alarms[d].day;
      }
      if (c != CONDITION_HEALTHY) {
        if (alarms[DET_AE].day > 0)
          group_counts[c][0][first_group[0]]++;
        if (alarms[DET_Z].day > 0)
          group_counts[c][1][first_group[1]]++;
      }
    }
    if (c == CONDITION_HEALTHY)
      continue;
    for (int d = 0; d < DET_COUNT; d++) {
      healthy[d].false_alarm_runs += stats[d].false_alarm_runs;
      healthy[d].false_alarm_days += stats[d].false_alarm_days;
    }
    printf("%-14s", condition_names[c]);
    int len = snprintf(severity_lines[c], sizeof(severity_lines[c]), "%-14s", condition_names[c]);
    for (int d = 0; d < DET_COUNT; d++) {
      if (!((d <= last && d >= first) || d >= DET_TREND))
        continue;
      char w[24], s[16];
      format_warning(w, sizeof(w), &stats[d]);
      format_severity(s, sizeof(s), &stats[d]);
      printf(" %10s", w);
      len += snprintf(severity_lines[c] + len, sizeof(severity_lines[c]) - (size_t)len, " %10s", s);
    }
    printf("\n");
    fflush(stdout);
  }
  printf("\nFault severity when each first warned (median over all %d machines; \"failed\" = most failed first):\n",
         RUNS_PER_CONDITION);
  printf("%-14s", "");
  for (int d = 0; d < DET_COUNT; d++)
    if ((d <= last && d >= first) || d >= DET_TREND)
      printf(" %10s", det_names[d]);
  printf("\n");
  for (int c = 1; c < CONDITION_COUNT; c++)
    if (only == 0 || c == only)
      printf("%s\n", severity_lines[c]);
  printf("\nFalse alarms (fired before any fault existed), over %d machine-days of healthy running on %d machines:\n",
         healthy_days / per_day, (only > 0 ? 2 : CONDITION_COUNT) * RUNS_PER_CONDITION);
  for (int d = 0; d < DET_COUNT; d++)
    if ((d <= last && d >= first) || d >= DET_TREND)
      printf("  %-9s %d machine%s, %d alarm snapshot%s\n", det_names[d], healthy[d].false_alarm_runs,
             healthy[d].false_alarm_runs == 1 ? "" : "s", healthy[d].false_alarm_days,
             healthy[d].false_alarm_days == 1 ? "" : "s");
  printf("\nHighest healthy-day score, as a multiple of its threshold:");
  for (int v = 0; v < AE_VARIANTS; v++)
    printf(" %s %.2f,", det_names[v], worst_healthy[v]);
  printf(" z-score %.2f, z frozen %.2f\n", worst_healthy[AE_VARIANTS], worst_healthy[AE_VARIANTS + 1]);
  printf("\nWhere the score came from at the first alert (%s / %s / %s), AE then z-score:\n",
         am_group_names[0], am_group_names[1], am_group_names[2]);
  for (int c = 1; c < CONDITION_COUNT; c++)
    if (only == 0 || c == only)
      printf("  %-14s %2d/%2d/%2d   %2d/%2d/%2d\n", condition_names[c],
           group_counts[c][0][0], group_counts[c][0][1], group_counts[c][0][2],
           group_counts[c][1][0], group_counts[c][1][1], group_counts[c][1][2]);
  nn_free(pm);
  if (trace != NULL)
    fclose(trace);
  return 0;
}
