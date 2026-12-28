/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs the anomaly monitor on real run-to-failure recordings: the IMS
// bearing dataset, which ../predictive_maintenance/ims.c also uses (see
// its top-of-file comment and README section 5.4 for the rig and the three
// tests). Here there is no training on other bearings, real or simulated
// faults: each bearing's monitor commissions on that bearing's own first
// day and a half, exactly as it would on the device, and watches the rest.
//
// Recordings are 1 second every 10 minutes. Each is resampled to
// VF_SAMPLE_RATE and gives two overlapping frames, and four consecutive
// recordings (40 minutes) make one snapshot of VF_FRAMES_PER_SNAPSHOT
// frames, all as in ../predictive_maintenance/ims.c. Commissioning needs
// AM_COMMISSIONING_SNAPSHOTS snapshots, which at one per 40 minutes would
// take 5.5 days, most of test 2's 7. So the commissioning snapshots
// overlap, one starting at every recording: the first
// AM_COMMISSIONING_SNAPSHOTS + 3 recordings, about 34 hours. Monitoring
// then takes non-overlapping snapshots, as predictive maintenance does.
//
// Detectors: the autoencoder pretrained by train.c (on simulated
// machines, not this rig) and fine-tuned on the bearing's commissioning;
// an autoencoder trained on the commissioning alone; the z-score; and the
// same overall-vibration trend and ISO alarms as
// ../predictive_maintenance/ims.c, all held AM_ALERT_STREAK snapshots.
//
//   ./ims <autoencoder> <data-dir> [<test> [<bearing>]]
//
// With a bearing, prints its snapshots one by one. <data-dir> is where the
// dataset's archives were extracted (see ../predictive_maintenance/README.md).

#include <dirent.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "example_seed.h"
#include "fleet.h"

// The recording format and resampling, as in ../predictive_maintenance/ims.c.
#define RECORDING_LEN 20480       // 1 second at 20kHz
#define RECORDING_RATE 20000.0f
#define DECIMATION 3              // 20kHz / 3 = 6.667kHz, VF_SAMPLE_RATE to within 0.002%
#define FIR_TAPS 121
#define RESAMPLED_LEN ((RECORDING_LEN - FIR_TAPS + 1 + DECIMATION - 1) / DECIMATION)
#define RECORDINGS_PER_SNAPSHOT (VF_FRAMES_PER_SNAPSHOT / 2) // two frames from each
#define COMMISSIONING_RECORDINGS (AM_COMMISSIONING_SNAPSHOTS + RECORDINGS_PER_SNAPSHOT - 1)

#define ISO_ALARM_MM_S 2.8f
#define TREND_ALARM_RATIO 2.0f
#define TREND_REFERENCE_SNAPSHOTS 7
// The windows ../predictive_maintenance/README.md section 5.4 reports.
#define LATE_HOURS 96.0  // alerts before this are false (no failure's early signs yet)
#define LAST_HOURS 48.0

// How each autoencoder is calibrated, as in test.c.
#define FINE_TUNE_EPOCHS 20
#define FINE_TUNE_RATE 0.001f
#define OWN_EPOCHS 200
#define OWN_RATE 0.003f
#define CALIBRATION_BATCH 16
#define REFRESH_EPOCHS 5
static int refresh_interval; // --refresh
static float margin_ae = AM_MARGIN_AE;         // --margin-ae
static float margin_z = AM_MARGIN_Z;           // --margin-z
static float margin_frozen = AM_MARGIN_FROZEN; // --margin-frozen
static FILE *trace;          // --trace: every snapshot's frozen z-score, for choosing its margin

typedef struct {
  int number;
  const char *dirs[2];     // the directory under <data-dir>, as the archives unpack it
  int channels;            // columns per recording
  int channels_per_bearing;
  const char *failure[4];  // per bearing, how the dataset's documentation says it ended, or NULL
} ims_test_t;

static const ims_test_t tests[] = {
  {1, {"1st_test", NULL}, 8, 2, {NULL, NULL, "inner race", "roller"}},
  {2, {"2nd_test", NULL}, 4, 1, {"outer race", NULL, NULL, NULL}},
  {3, {"3rd_test", "4th_test/txt"}, 4, 1, {NULL, NULL, "outer race", NULL}},
};
#define NUM_TESTS ((int)(sizeof(tests) / sizeof(tests[0])))
#define BEARINGS 4

enum { DET_AE, DET_AE_OWN, DET_Z, DET_FROZEN, DET_TREND, DET_ISO, DET_COUNT };
static const char *det_names[DET_COUNT] = {"AE", "AE own", "z-score", "z frozen", "2x trend", "ISO"};
#define AE_VARIANTS 2

static float fir[FIR_TAPS];

// Low-pass for the decimation: a Blackman-windowed sinc, cut off at 2.9kHz.
static void fir_init(void)
{
  const double pi = 3.14159265358979323846, fc = 2900.0 / RECORDING_RATE;
  double sum = 0.0;
  for (int i = 0; i < FIR_TAPS; i++) {
    double n = i - (FIR_TAPS - 1) / 2.0;
    double sinc = n == 0.0 ? 2.0 * fc : sin(2.0 * pi * fc * n) / (pi * n);
    double w = 0.42 - 0.5 * cos(2.0 * pi * i / (FIR_TAPS - 1)) + 0.08 * cos(4.0 * pi * i / (FIR_TAPS - 1));
    fir[i] = (float)(sinc * w);
    sum += sinc * w;
  }
  for (int i = 0; i < FIR_TAPS; i++)
    fir[i] /= (float)sum;
}

typedef struct {
  char **names; // recording file names, in time order (the names are timestamps)
  int count;
  char dir[1024];
} recordings_t;

static int compare_names(const void *a, const void *b)
{
  return strcmp(*(char *const *)a, *(char *const *)b);
}

static bool list_recordings(const char *data_dir, const ims_test_t *t, recordings_t *r)
{
  r->names = NULL;
  r->count = 0;
  for (int d = 0; d < 2 && t->dirs[d] && r->count == 0; d++) {
    snprintf(r->dir, sizeof(r->dir), "%s/%s", data_dir, t->dirs[d]);
    DIR *dir = opendir(r->dir);
    if (dir == NULL)
      continue;
    struct dirent *e;
    int capacity = 0;
    while ((e = readdir(dir)) != NULL) {
      if (e->d_name[0] < '0' || e->d_name[0] > '9') // recordings are named yyyy.mm.dd.hh.mm.ss
        continue;
      if (r->count == capacity) {
        capacity = capacity ? 2 * capacity : 1024;
        r->names = fleet_realloc(r->names, (size_t)capacity * sizeof(char *));
      }
      r->names[r->count++] = strdup(e->d_name);
    }
    closedir(dir);
  }
  if (r->count == 0)
    return false;
  qsort(r->names, (size_t)r->count, sizeof(char *), compare_names);
  return true;
}

static void free_recordings(recordings_t *r)
{
  for (int i = 0; i < r->count; i++)
    free(r->names[i]);
  free(r->names);
}

// A recording's timestamp, in hours (only differences are used).
static double recording_hours(const char *name)
{
  struct tm tm = {0};
  if (sscanf(name, "%d.%d.%d.%d.%d.%d", &tm.tm_year, &tm.tm_mon, &tm.tm_mday, &tm.tm_hour, &tm.tm_min, &tm.tm_sec) != 6)
    return 0.0;
  tm.tm_year -= 1900;
  tm.tm_mon -= 1;
  tm.tm_isdst = -1;
  return (double)mktime(&tm) / 3600.0;
}

// Reads one recording and, for each bearing, its first (x) column with
// the mean removed, low-passed and decimated into out[b] (RESAMPLED_LEN
// samples each).
static bool read_recording(const char *path, const ims_test_t *t, float *out[BEARINGS])
{
  static float x[BEARINGS][RECORDING_LEN];
  FILE *f = fopen(path, "r");
  if (f == NULL)
    return false;
  char line[256];
  int n = 0;
  while (n < RECORDING_LEN && fgets(line, sizeof(line), f)) {
    char *p = line, *end;
    for (int c = 0; c < t->channels; c++) {
      float v = strtof(p, &end);
      if (end == p)
        break;
      p = end;
      if (c % t->channels_per_bearing == 0)
        x[c / t->channels_per_bearing][n] = v;
    }
    n++;
  }
  fclose(f);
  if (n != RECORDING_LEN)
    return false;
  for (int b = 0; b < BEARINGS; b++) {
    double mean = 0.0;
    for (int i = 0; i < n; i++)
      mean += x[b][i];
    mean /= n;
    for (int i = 0; i < n; i++)
      x[b][i] -= (float)mean;
    for (int k = 0; k < RESAMPLED_LEN; k++) {
      const float *in = x[b] + k * DECIMATION;
      float acc = 0.0f;
      for (int i = 0; i < FIR_TAPS; i++)
        acc += fir[i] * in[FIR_TAPS - 1 - i];
      out[b][k] = acc;
    }
  }
  return true;
}

// One bearing being watched.
typedef struct {
  anomaly_monitor_t am[AE_VARIANTS]; // the fine-tuned autoencoder's (which also runs the z-score), the own one's
  nn_t *ae[AE_VARIANTS];
  float recent[RECORDINGS_PER_SNAPSHOT][RESAMPLED_LEN]; // the last recordings, oldest first
  int streak[DET_COUNT];
  int first[DET_COUNT];       // snapshot it first alerted at, or -1
  int false_alerts[DET_COUNT]; // alert snapshots before the last LATE_HOURS
  int last_alerts[DET_COUNT];  // alert snapshots in the last LAST_HOURS
  int group_counts[AM_GROUP_COUNT]; // the AE's group on its alert snapshots
  float trend_reference;
  int reference_count;
} bearing_t;

static bearing_t bearings[BEARINGS]; // ~1MB: static

static void feed_snapshot(anomaly_monitor_t *am, const bearing_t *b)
{
  for (int k = 0; k < RECORDINGS_PER_SNAPSHOT; k++) {
    // Two frames per recording, overlapping by 60% (Welch's method).
    anomaly_monitor_add_frame(am, b->recent[k]);
    anomaly_monitor_add_frame(am, b->recent[k] + RESAMPLED_LEN - VF_FRAME_LEN);
  }
}

static void calibrate(bearing_t *b, const char *ae_path)
{
  float scratch[2 * VF_FINGERPRINT_LEN];
  for (int v = AE_VARIANTS - 1; v >= 0; v--) {
    b->ae[v] = v == DET_AE ? nn_load_model(ae_path) : fleet_new_autoencoder();
    if (b->ae[v] == NULL) {
      fprintf(stderr, "Error: could not load or create the autoencoder.\n");
      exit(1);
    }
    am_calibration_t cal = {.epochs = v == DET_AE ? FINE_TUNE_EPOCHS : OWN_EPOCHS,
                            .rate = v == DET_AE ? FINE_TUNE_RATE : OWN_RATE,
                            .batch = CALIBRATION_BATCH,
                            .margin = {margin_ae, margin_z, margin_frozen},
                            .refresh_epochs = REFRESH_EPOCHS};
    if (v != 0)
      memcpy(&b->am[v], &b->am[0], sizeof(b->am[0]));
    nn_error_t err = anomaly_monitor_commission(&b->am[v], b->ae[v], &cal, scratch);
    if (err != NN_ERROR_NONE) {
      fprintf(stderr, "Error: calibration failed (error %d).\n", (int)err);
      exit(1);
    }
    b->am[v].refresh_interval = refresh_interval;
  }
}

static void format_alarm(char *out, size_t size, int first, const double *end_hours)
{
  if (first < 0)
    snprintf(out, size, "never");
  else
    snprintf(out, size, "%.1fh", end_hours[first]);
}

static int run_test(const ims_test_t *t, const char *data_dir, const char *ae_path, int only_bearing)
{
  recordings_t r;
  if (!list_recordings(data_dir, t, &r)) {
    fprintf(stderr, "Error: no recordings for test %d under %s (expected %s/%s)\n", t->number, data_dir, data_dir, t->dirs[0]);
    return 1;
  }
  if (r.count < COMMISSIONING_RECORDINGS + RECORDINGS_PER_SNAPSHOT) {
    fprintf(stderr, "Error: test %d has too few recordings (%d).\n", t->number, r.count);
    free_recordings(&r);
    return 1;
  }
  double end = recording_hours(r.names[r.count - 1]);
  int snapshots = (r.count - COMMISSIONING_RECORDINGS) / RECORDINGS_PER_SNAPSHOT;
  double *end_hours = fleet_alloc((size_t)snapshots * sizeof(double));
  for (int b = 0; b < BEARINGS; b++) {
    bearing_t *bb = &bearings[b];
    anomaly_monitor_init(&bb->am[0]);
    for (int d = 0; d < DET_COUNT; d++) {
      bb->streak[d] = bb->false_alerts[d] = bb->last_alerts[d] = 0;
      bb->first[d] = -1;
    }
    memset(bb->group_counts, 0, sizeof(bb->group_counts));
    bb->trend_reference = 0.0f;
    bb->reference_count = 0;
  }
  printf("Test %d: %d recordings, %.0f hours; commissioning on the first %.1f hours, then %d snapshots.\n", t->number,
         r.count, end - recording_hours(r.names[0]), recording_hours(r.names[COMMISSIONING_RECORDINGS - 1]) - recording_hours(r.names[0]),
         snapshots);
  fflush(stdout);
  if (only_bearing)
    printf("snapshot  hours to end  velocity  AE score/threshold     z-score/threshold  frozen  alerts\n");
  float *out[BEARINGS];
  int used = COMMISSIONING_RECORDINGS + snapshots * RECORDINGS_PER_SNAPSHOT;
  for (int i = 0; i < used; i++) {
    char path[2048];
    snprintf(path, sizeof(path), "%s/%s", r.dir, r.names[i]);
    // Shift the window of recent recordings, reading into its newest slot.
    for (int b = 0; b < BEARINGS; b++) {
      memmove(bearings[b].recent[0], bearings[b].recent[1], (RECORDINGS_PER_SNAPSHOT - 1) * sizeof(bearings[b].recent[0]));
      out[b] = bearings[b].recent[RECORDINGS_PER_SNAPSHOT - 1];
    }
    if (!read_recording(path, t, out)) {
      fprintf(stderr, "Error: can't read %s (%d columns of %d rows expected)\n", path, t->channels, RECORDING_LEN);
      free(end_hours);
      free_recordings(&r);
      return 1;
    }
    bool commissioning = i < COMMISSIONING_RECORDINGS;
    if (commissioning && i < RECORDINGS_PER_SNAPSHOT - 1)
      continue; // the first window isn't full yet
    if (!commissioning && (i - COMMISSIONING_RECORDINGS) % RECORDINGS_PER_SNAPSHOT != RECORDINGS_PER_SNAPSHOT - 1)
      continue;
    int s = commissioning ? -1 : (i - COMMISSIONING_RECORDINGS) / RECORDINGS_PER_SNAPSHOT;
    if (s >= 0)
      end_hours[s] = end - recording_hours(r.names[i - RECORDINGS_PER_SNAPSHOT + 1]);
    for (int b = 0; b < BEARINGS; b++) {
      bearing_t *bb = &bearings[b];
      anomaly_report_t ar[AE_VARIANTS];
      feed_snapshot(&bb->am[0], bb);
      anomaly_monitor_end_snapshot(&bb->am[0], s >= 0 ? bb->ae[0] : NULL, &ar[0]);
      if (commissioning) {
        if (anomaly_monitor_ready(&bb->am[0]))
          calibrate(bb, ae_path);
        continue;
      }
      anomaly_monitor_check(&bb->am[1], bb->ae[1], bb->am[0].fingerprint, &ar[1]);
      float v = ar[0].velocity_rms;
      bool trend_over = false;
      if (bb->reference_count < TREND_REFERENCE_SNAPSHOTS) {
        bb->trend_reference += v;
        if (++bb->reference_count == TREND_REFERENCE_SNAPSHOTS)
          bb->trend_reference /= TREND_REFERENCE_SNAPSHOTS;
      } else {
        trend_over = v >= TREND_ALARM_RATIO * bb->trend_reference;
      }
      bb->streak[DET_TREND] = trend_over ? bb->streak[DET_TREND] + 1 : 0;
      bb->streak[DET_ISO] = v >= ISO_ALARM_MM_S ? bb->streak[DET_ISO] + 1 : 0;
      bool alert[DET_COUNT] = {
        [DET_AE] = ar[0].alert[AM_DETECTOR_NN],
        [DET_AE_OWN] = ar[1].alert[AM_DETECTOR_NN],
        [DET_Z] = ar[0].alert[AM_DETECTOR_Z],
        [DET_FROZEN] = ar[0].alert[AM_DETECTOR_FROZEN],
        [DET_TREND] = bb->streak[DET_TREND] >= AM_ALERT_STREAK,
        [DET_ISO] = bb->streak[DET_ISO] >= AM_ALERT_STREAK,
      };
      for (int d = 0; d < DET_COUNT; d++) {
        if (!alert[d])
          continue;
        if (bb->first[d] < 0)
          bb->first[d] = s;
        if (end_hours[s] > LATE_HOURS)
          bb->false_alerts[d]++;
        if (end_hours[s] <= LAST_HOURS)
          bb->last_alerts[d]++;
      }
      if (trace != NULL)
        fprintf(trace, "%d %d %d %.2f %.4f\n", t->number, b + 1, s, end_hours[s],
                ar[0].score[AM_DETECTOR_FROZEN] / bb->am[0].threshold[AM_DETECTOR_FROZEN] * margin_frozen);
      if (alert[DET_AE])
        bb->group_counts[ar[0].group[AM_DETECTOR_NN]]++;
      if (only_bearing == b + 1)
        printf("%8d  %10.1fh  %5.2f mm/s  %8.2f %-13s  %8.2f %8s  %6.2f  %s%s%s%s\n", s, end_hours[s], v,
               ar[0].score[AM_DETECTOR_NN] / bb->am[0].threshold[AM_DETECTOR_NN], am_group_names[ar[0].group[AM_DETECTOR_NN]],
               ar[0].score[AM_DETECTOR_Z] / bb->am[0].threshold[AM_DETECTOR_Z], "",
               ar[0].score[AM_DETECTOR_FROZEN] / bb->am[0].threshold[AM_DETECTOR_FROZEN],
               alert[DET_AE] ? "AE " : "", alert[DET_Z] ? "z " : "", alert[DET_FROZEN] ? "frozen " : "",
               alert[DET_TREND] ? "trend" : alert[DET_ISO] ? "ISO" : "");
    }
  }
  int early = 0, late = 0;
  for (int s = 0; s < snapshots; s++) {
    early += end_hours[s] > LATE_HOURS;
    late += end_hours[s] <= LAST_HOURS;
  }
  printf("  %-20s", "first alert (hours before the end); alert snapshots before the last 96h / in the last 48h");
  printf("\n  %-20s", "");
  for (int d = 0; d < DET_COUNT; d++)
    printf(" %19s", det_names[d]);
  printf("\n");
  for (int b = 0; b < BEARINGS; b++) {
    if (only_bearing && b + 1 != only_bearing)
      continue;
    bearing_t *bb = &bearings[b];
    char label[32];
    snprintf(label, sizeof(label), "bearing %d %s", b + 1, t->failure[b] ? t->failure[b] : "(no failure)");
    printf("  %-20s", label);
    for (int d = 0; d < DET_COUNT; d++) {
      char first[24], cell[48];
      format_alarm(first, sizeof(first), bb->first[d], end_hours);
      snprintf(cell, sizeof(cell), "%s %d/%d %d/%d", first, bb->false_alerts[d], early, bb->last_alerts[d], late);
      printf(" %19s", cell);
    }
    printf("   AE alerts by part: %d/%d/%d\n", bb->group_counts[0], bb->group_counts[1], bb->group_counts[2]);
    for (int v = 0; v < AE_VARIANTS; v++)
      nn_free(bb->ae[v]);
  }
  printf("\n");
  free(end_hours);
  free_recordings(&r);
  return 0;
}

int main(int argc, char *argv[]) {
  while (argc >= 3 && argv[1][0] == '-' && argv[1][1] == '-') {
    if (strcmp(argv[1], "--refresh") == 0)
      refresh_interval = atoi(argv[2]);
    else if (strcmp(argv[1], "--margin-frozen") == 0)
      margin_frozen = strtof(argv[2], NULL);
    else if (strcmp(argv[1], "--margin-ae") == 0)
      margin_ae = strtof(argv[2], NULL);
    else if (strcmp(argv[1], "--margin-z") == 0)
      margin_z = strtof(argv[2], NULL);
    else if (strcmp(argv[1], "--trace") == 0) {
      trace = fopen(argv[2], "w");
      if (trace == NULL) {
        fprintf(stderr, "Error: could not write %s.\n", argv[2]);
        return 1;
      }
    } else
      break;
    argc -= 2;
    argv += 2;
  }
  if (argc < 3 || argc > 5) {
    printf("Usage: %s [--refresh N] [--margin-ae M] [--margin-z M] [--margin-frozen M] [--trace FILE] <autoencoder> <data-dir> [<test> [<bearing>]]\n", argv[0]);
    printf("  --refresh N   : recalibrate every N snapshots from the recent ones (see anomaly_monitor.h)\n");
    printf("  --margin-ae M, --margin-z M, --margin-frozen M : threshold = M x the highest held-out commissioning score (defaults %.1f, %.1f and %.1f)\n", AM_MARGIN_AE, AM_MARGIN_Z, AM_MARGIN_FROZEN);
    printf("  --trace FILE  : write each snapshot's test, bearing, index, hours before the end and frozen z-score / its margin-1 threshold\n");
    printf("  <autoencoder> : a model saved by train.c\n");
    printf("  <data-dir>    : where the IMS dataset's archives were extracted (see ../predictive_maintenance/README.md)\n");
    printf("  <test>, <bearing> : one test (1-%d), or one bearing (1-4) snapshot by snapshot\n", NUM_TESTS);
    return 1;
  }
  int only_test = argc >= 4 ? atoi(argv[3]) : 0, only_bearing = argc == 5 ? atoi(argv[4]) : 0;
  if (only_test < 0 || only_test > NUM_TESTS || only_bearing < 0 || only_bearing > BEARINGS) {
    fprintf(stderr, "Error: test must be 1-%d and bearing 1-%d.\n", NUM_TESTS, BEARINGS);
    return 1;
  }
  nn_t *probe = nn_load_model(argv[1]);
  if (probe == NULL || probe->width[0] != VF_FINGERPRINT_LEN || probe->width[probe->depth - 1] != VF_FINGERPRINT_LEN) {
    fprintf(stderr, "Error: missing or invalid autoencoder: %s\n", argv[1]);
    return 1;
  }
  nn_free(probe);
  fir_init();
  example_seed();
  printf("IMS bearing dataset: each bearing commissions on its own first %d recordings, then %d recordings per snapshot.\n",
         COMMISSIONING_RECORDINGS, RECORDINGS_PER_SNAPSHOT);
  if (refresh_interval > 0)
    printf("Refreshing every %d snapshots from the last %d without an alert.\n", refresh_interval, AM_COMMISSIONING_SNAPSHOTS);
  printf("Alerts held %d snapshots. Trend: RMS velocity >= %.0fx its average over the first %d monitored snapshots. ISO: >= %.1f mm/s.\n\n",
         AM_ALERT_STREAK, TREND_ALARM_RATIO, TREND_REFERENCE_SNAPSHOTS, ISO_ALARM_MM_S);
  int status = 0;
  for (int ti = 0; ti < NUM_TESTS; ti++)
    if (!only_test || tests[ti].number == only_test)
      status |= run_test(&tests[ti], argv[2], argv[1], only_bearing);
  if (trace != NULL)
    fclose(trace);
  return status;
}
