/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Independently evaluates a model saved by train.c on freshly simulated
// machines it has never seen, two ways:
//
//   1. Snapshot accuracy: a confusion matrix over single snapshots at
//      random severities, then accuracy broken down by severity -- how
//      early in a fault's life the model can name it.
//
//   2. Run to failure: the question predictive maintenance actually asks.
//      Each simulated machine is commissioned, runs healthy for a while,
//      then develops a fault that grows until it fails on day FAILURE_DAY,
//      with one snapshot a day through health_monitor.[ch] -- the same
//      alert logic (HM_ALERT_STREAK days in a row) the firmware uses. The
//      model's warning is compared with two traditional overall-vibration
//      alarms on the same machine and the same days, held for the same
//      HM_ALERT_STREAK days: a fixed ISO 10816-3 / 20816-3 limit (RMS
//      velocity at or above ISO_ALARM_MM_S), and a trend alarm (RMS
//      velocity at or above TREND_ALARM_RATIO times the machine's own
//      first-week level). For each it reports days of warning and the
//      fault severity it fired at; the days depend on how fast faults grow
//      (--exponential tries a second curve), the severity doesn't. Healthy
//      machines run the same number of days to count false alarms.
//
// Works with either input layout train.c produces (with or without
// --present-only), detected from the model's input width.

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "machine_sim.h"
#include "example_seed.h"
#include "nn.h"

#define TEST_MACHINES 100
#define SNAPSHOTS_PER_MACHINE 16
#define MIN_TEST_SEVERITY 0.05f // same range train.c draws from

#define RUNS_PER_CONDITION 20
#define FAILURE_DAY 120
#define EARLIEST_ONSET_DAY 10
#define LATEST_ONSET_DAY 40
// ISO 10816-3 (since 2022 ISO 20816-3, with the same zones), group 2
// machines (15-300kW) on rigid foundations: the zone B/C boundary --
// "unsatisfactory for long-term continuous operation" -- is the usual
// alert setpoint for a threshold-based vibration monitor.
#define ISO_ALARM_MM_S 2.8f
// The other classical alarm: the same overall level, but against the
// machine's own normal level rather than a fixed limit -- what a
// threshold monitor with trending does. Doubling (+6 dB) is a common
// alert ratio in vibration trending.
#define TREND_ALARM_RATIO 2.0f
#define TREND_REFERENCE_DAYS 7 // before EARLIEST_ONSET_DAY, so always healthy

static const float severity_edges[] = {0.05f, 0.1f, 0.2f, 0.4f, 0.7f, 1.0f};
#define NUM_SEVERITY_BUCKETS ((int)(sizeof(severity_edges) / sizeof(severity_edges[0])) - 1)

static health_monitor_t hm; // ~70KB: static rather than on the stack

static void snapshot_accuracy(nn_t *model, int num_inputs)
{
  int confusion[CONDITION_COUNT][CONDITION_COUNT] = {{0}}; // [actual][predicted]
  int bucket_correct[NUM_SEVERITY_BUCKETS] = {0}, bucket_total[NUM_SEVERITY_BUCKETS] = {0};
  for (int i = 0; i < TEST_MACHINES; i++) {
    machine_t m;
    machine_create(&m);
    health_monitor_init(&hm, num_inputs);
    machine_commission(&hm, &m);
    for (int j = 0; j < SNAPSHOTS_PER_MACHINE; j++) {
      machine_condition_t actual = (machine_condition_t)(rand() % CONDITION_COUNT);
#if !MACHINE_HAS_GEARBOX
      while (!MACHINE_HAS_CONDITION(actual))
        actual = (machine_condition_t)(rand() % CONDITION_COUNT);
#endif
      float severity = sim_uniform(MIN_TEST_SEVERITY, 1.0f);
      health_report_t report;
      machine_observe(&hm, model, &m, actual, severity, &report);
      confusion[actual][report.condition]++;
      if (actual != CONDITION_HEALTHY) {
        int b = 0;
        while (b < NUM_SEVERITY_BUCKETS - 1 && severity >= severity_edges[b + 1])
          b++;
        bucket_total[b]++;
        if (report.condition == actual)
          bucket_correct[b]++;
      }
    }
  }

  printf("Snapshot accuracy: %d unseen machines, %d snapshots each, fault severity %.2f-1.00\n",
         TEST_MACHINES, SNAPSHOTS_PER_MACHINE, MIN_TEST_SEVERITY);
  printf("Confusion matrix (rows = actual, columns = predicted):\n");
  printf("%-14s", "");
  for (int p = 0; p < CONDITION_COUNT; p++)
    printf("%6.6s ", condition_names[p]);
  printf("\n");
  int total_correct = 0, total = 0;
  for (int a = 0; a < CONDITION_COUNT; a++) {
    int class_total = 0;
    printf("%-14s", condition_names[a]);
    for (int p = 0; p < CONDITION_COUNT; p++) {
      printf("%6d ", confusion[a][p]);
      class_total += confusion[a][p];
    }
    total += class_total;
    total_correct += confusion[a][a];
    printf(" (%5.1f%%)\n", 100.0f * confusion[a][a] / (float)class_total);
  }
  printf("Overall accuracy: %d/%d = %.2f%%\n\n", total_correct, total, 100.0f * total_correct / (float)total);
  printf("Fault accuracy by severity (0 = no fault, 1 = failing):\n");
  for (int b = 0; b < NUM_SEVERITY_BUCKETS; b++)
    printf("  %.2f-%.2f: %4d/%-4d = %5.1f%%\n", severity_edges[b], severity_edges[b + 1],
           bucket_correct[b], bucket_total[b], 100.0f * bucket_correct[b] / (float)bucket_total[b]);
  printf("\n");
}

static int compare_ints(const void *a, const void *b)
{
  return *(const int *)a - *(const int *)b;
}

static int compare_floats(const void *a, const void *b)
{
  float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

// Median of the first `n` entries of `values`, which it sorts; -1 if n == 0.
static int median(int *values, int n)
{
  if (n == 0)
    return -1;
  qsort(values, (size_t)n, sizeof(int), compare_ints);
  return values[n / 2];
}

// One alarm watching a run to failure: the model's alert, or a classical
// alarm on the overall RMS velocity that fires once its condition has held
// for HM_ALERT_STREAK days in a row, the same rule as the model's.
typedef struct {
  int streak;
  int day;        // first day it fired with a fault present (and before failure); -1 if it never did
  float severity; // the fault's severity that day
  bool false_alarm;
} alarm_t;

static void alarm_reset(alarm_t *a)
{
  a->streak = 0;
  a->day = -1;
  a->severity = 0.0f;
  a->false_alarm = false;
}

// Advances `a` by one day on which it is `firing`; returns true if that was
// a false alarm (firing before any fault existed).
static bool alarm_update(alarm_t *a, bool firing, int day, float severity)
{
  if (!firing)
    return false;
  if (severity == 0.0f) {
    a->false_alarm = true;
    return true;
  }
  // An alarm counts as a warning only if it comes at least a day before
  // the failure itself. Keep going after a false alarm: a real alarm later
  // still counts as the warning.
  if (a->day < 0 && day < FAILURE_DAY) {
    a->day = day;
    a->severity = severity;
  }
  return false;
}

static bool level_alarm_firing(alarm_t *a, bool over_threshold)
{
  a->streak = over_threshold ? a->streak + 1 : 0;
  return a->streak >= HM_ALERT_STREAK;
}

enum { ALARM_NN, ALARM_TREND, ALARM_ISO, ALARM_COUNT };
static const char *alarm_names[ALARM_COUNT] = {"Model", "2x trend", "ISO"};

typedef struct {
  int warned;
  int warning[RUNS_PER_CONDITION];    // days before failure, for the runs it warned on
  float severity[RUNS_PER_CONDITION]; // severity at warning, every run; 2 if it never warned
  int false_alarm_runs, false_alarm_days;
} alarm_stats_t;

// "N days" median warning over the runs an alarm warned on.
static void format_warning(char *out, size_t size, alarm_stats_t *st)
{
  int med = median(st->warning, st->warned);
  if (med < 0)
    snprintf(out, size, "-");
  else
    snprintf(out, size, "%d day%s", med, med == 1 ? "" : "s");
}

// Median severity at warning over all runs, counting a run the alarm never
// warned on as later than any severity: "failed" if most of the machines
// failed before it warned.
static void format_severity(char *out, size_t size, alarm_stats_t *st)
{
  qsort(st->severity, RUNS_PER_CONDITION, sizeof(float), compare_floats);
  float med = st->severity[RUNS_PER_CONDITION / 2];
  snprintf(out, size, med > 1.0f ? "failed" : "%.3f", med);
}

static void run_to_failure(nn_t *model, int num_inputs, fault_growth_t growth)
{
  printf("Run to failure: %d unseen machines per condition, failing on day %d (onset day %d-%d), one snapshot a day, %s fault growth.\n",
         RUNS_PER_CONDITION, FAILURE_DAY, EARLIEST_ONSET_DAY, LATEST_ONSET_DAY,
         growth == FAULT_GROWTH_EXPONENTIAL ? "exponential" : "quadratic");
  printf("Each alarm fires once its condition has held %d days, and counts as a warning at least a day before failure.\n"
         "  2x trend: RMS velocity >= %.0fx its day 1-%d average.  ISO: RMS velocity >= %.1f mm/s.\n",
         HM_ALERT_STREAK, TREND_ALARM_RATIO, TREND_REFERENCE_DAYS, ISO_ALARM_MM_S);
  printf("%-14s %9s %9s %10s %10s %10s %10s %10s\n", "", "Model", "diagnosis", "Model", "2x trend", "2x trend", "ISO", "ISO");
  printf("%-14s %9s %9s %10s %10s %10s %10s %10s\n", "", "warned", "correct", "warning", "warned", "warning", "warned", "warning");
  char severity_lines[CONDITION_COUNT][96];
  alarm_stats_t healthy[ALARM_COUNT] = {{0}};
  int healthy_days = 0;
  for (int c = 0; c < CONDITION_COUNT; c++) {
#if !MACHINE_HAS_GEARBOX
    if (!MACHINE_HAS_CONDITION(c))
      continue;
#endif
    alarm_stats_t stats[ALARM_COUNT] = {{0}};
    int correct = 0;
    int misdiagnosed[CONDITION_COUNT] = {0};
    for (int run = 0; run < RUNS_PER_CONDITION; run++) {
      machine_t m;
      machine_create(&m);
      health_monitor_init(&hm, num_inputs);
      machine_commission(&hm, &m);
      int onset = EARLIEST_ONSET_DAY + rand() % (LATEST_ONSET_DAY - EARLIEST_ONSET_DAY + 1);
      alarm_t alarms[ALARM_COUNT];
      for (int a = 0; a < ALARM_COUNT; a++)
        alarm_reset(&alarms[a]);
      machine_condition_t nn_condition = CONDITION_HEALTHY;
      float trend_reference = 0.0f;
      for (int day = 1; day <= FAILURE_DAY; day++) {
        float severity = c == CONDITION_HEALTHY ? 0.0f : fault_severity_on_day(day, onset, FAILURE_DAY, growth);
        health_report_t report;
        machine_observe(&hm, model, &m, (machine_condition_t)c, severity, &report);
        if (severity == 0.0f)
          healthy_days++;
        // The trend alarm learns the machine's normal level over its first
        // week (always before onset), then watches for it doubling.
        bool trend_over = false;
        if (day <= TREND_REFERENCE_DAYS)
          trend_reference += report.velocity_rms / TREND_REFERENCE_DAYS;
        else
          trend_over = report.velocity_rms >= TREND_ALARM_RATIO * trend_reference;
        bool firing[ALARM_COUNT] = {
          [ALARM_NN] = report.alert,
          [ALARM_TREND] = level_alarm_firing(&alarms[ALARM_TREND], trend_over),
          [ALARM_ISO] = level_alarm_firing(&alarms[ALARM_ISO], report.velocity_rms >= ISO_ALARM_MM_S),
        };
        for (int a = 0; a < ALARM_COUNT; a++) {
          bool nn_first = a == ALARM_NN && alarms[a].day < 0;
          if (alarm_update(&alarms[a], firing[a], day, severity)) {
            if (c == CONDITION_HEALTHY)
              healthy[a].false_alarm_days++;
            else
              stats[a].false_alarm_days++;
          }
          if (nn_first && alarms[a].day > 0)
            nn_condition = report.condition;
        }
      }
      for (int a = 0; a < ALARM_COUNT; a++) {
        alarm_stats_t *st = c == CONDITION_HEALTHY ? &healthy[a] : &stats[a];
        if (alarms[a].false_alarm)
          st->false_alarm_runs++;
        if (c == CONDITION_HEALTHY)
          continue;
        st->severity[run] = alarms[a].day > 0 ? alarms[a].severity : 2.0f;
        if (alarms[a].day > 0)
          st->warning[st->warned++] = FAILURE_DAY - alarms[a].day;
      }
      if (c != CONDITION_HEALTHY && alarms[ALARM_NN].day > 0) {
        if (nn_condition == (machine_condition_t)c)
          correct++;
        else
          misdiagnosed[nn_condition]++;
      }
    }
    if (c == CONDITION_HEALTHY)
      continue;
    // Faulty runs' days before onset count towards the false alarm totals.
    for (int a = 0; a < ALARM_COUNT; a++) {
      healthy[a].false_alarm_runs += stats[a].false_alarm_runs;
      healthy[a].false_alarm_days += stats[a].false_alarm_days;
    }
    char warning[ALARM_COUNT][16], severity[ALARM_COUNT][16];
    for (int a = 0; a < ALARM_COUNT; a++) {
      format_warning(warning[a], sizeof(warning[a]), &stats[a]);
      format_severity(severity[a], sizeof(severity[a]), &stats[a]);
    }
    printf("%-14s %6d/%-2d %6d/%-2d %10s %7d/%-2d %10s %7d/%-2d %10s", condition_names[c],
           stats[ALARM_NN].warned, RUNS_PER_CONDITION, correct, stats[ALARM_NN].warned, warning[ALARM_NN],
           stats[ALARM_TREND].warned, RUNS_PER_CONDITION, warning[ALARM_TREND],
           stats[ALARM_ISO].warned, RUNS_PER_CONDITION, warning[ALARM_ISO]);
    for (int w = 0; w < CONDITION_COUNT; w++)
      if (misdiagnosed[w])
        printf("  (%d first called %s)", misdiagnosed[w], condition_names[w]);
    printf("\n");
    snprintf(severity_lines[c], sizeof(severity_lines[c]), "%-14s %10s %10s %10s", condition_names[c],
             severity[ALARM_NN], severity[ALARM_TREND], severity[ALARM_ISO]);
  }
  printf("\nFault severity when each alarm first warned (0 = no fault, 1 = failing; median over all %d machines,\n"
         "\"failed\" = most of them failed before it warned):\n", RUNS_PER_CONDITION);
  printf("%-14s %10s %10s %10s\n", "", alarm_names[ALARM_NN], alarm_names[ALARM_TREND], alarm_names[ALARM_ISO]);
  for (int c = 1; c < CONDITION_COUNT; c++)
    if (MACHINE_HAS_CONDITION(c))
      printf("%s\n", severity_lines[c]);
  printf("\nFalse alarms (fired before any fault existed), over %d machine-days of healthy running on %d machines:\n",
         healthy_days, (CONDITION_COUNT - !MACHINE_HAS_GEARBOX) * RUNS_PER_CONDITION);
  for (int a = 0; a < ALARM_COUNT; a++)
    printf("  %-9s %d machine%s, %d alarm-day%s\n", alarm_names[a], healthy[a].false_alarm_runs,
           healthy[a].false_alarm_runs == 1 ? "" : "s", healthy[a].false_alarm_days, healthy[a].false_alarm_days == 1 ? "" : "s");
}

int main(int argc, char *argv[]) {
  fault_growth_t growth = FAULT_GROWTH_QUADRATIC;
  if (argc == 3 && strcmp(argv[1], "--exponential") == 0)
    growth = FAULT_GROWTH_EXPONENTIAL;
  else if (argc != 2) {
    printf("Usage: %s [--exponential] <model-file>\n", argv[0]);
    printf("  --exponential : Grow faults exponentially in the run-to-failure test, not quadratically\n");
    printf("  <model-file>  : Path to a model saved by train.c (ascii, binary, or inplace)\n");
    return 1;
  }
  const char *model_path = argv[argc - 1];
  nn_t *model = nn_load_model(model_path); // ascii, binary, or inplace
  if (model == NULL) {
    fprintf(stderr, "Error: Missing or invalid model file: %s\n", model_path);
    return 1;
  }
  int num_inputs = (int)model->width[0];
  if (!health_monitor_init(&hm, num_inputs) || model->width[model->depth - 1] != (uint32_t)CONDITION_COUNT) {
    fprintf(stderr, "Error: Model dimensions (%u inputs, %u outputs) don't match this task (%d or %d inputs, %d outputs) -- is this a train.c model?\n",
            model->width[0], model->width[model->depth - 1], HM_INPUTS_WITH_BASELINE, HM_INPUTS_PRESENT_ONLY, CONDITION_COUNT);
    nn_free(model);
    return 1;
  }
#ifdef MACHINE_IMS_RIG
  printf("Machine: %s\n", MACHINE_DESCRIPTION);
#endif
  printf("Model inputs: %s\n\n", num_inputs == HM_INPUTS_WITH_BASELINE ? "present fingerprint + change from baseline" : "present fingerprint only (--present-only)");
  // NN_SEED, or the clock (see example_seed.h).
  example_seed();
  snapshot_accuracy(model, num_inputs);
  run_to_failure(model, num_inputs, growth);
  nn_free(model);
  return 0;
}
