/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs real run-to-failure recordings through the device code: the IMS
// bearing dataset (Center for Intelligent Maintenance Systems, University
// of Cincinnati, via the NASA prognostics data repository). Four bearings
// on one shaft at 2000rpm, under a 6000lb radial load, recorded for 1
// second every 10 minutes until one or two of them failed; three tests:
//
//   test 1: 35 days; bearing 3 developed an inner-race defect, bearing 4 a
//           roller defect (a fault the model has no class for)
//   test 2: 7 days; bearing 1 developed an outer-race defect
//   test 3: 44 days; bearing 3 developed an outer-race defect
//
// The test is leave-one-test-out: the model scoring a test is trained
// without any of that test's recordings. It's trained on two kinds of
// snapshots, half each:
//
//   - real: healthy recordings from the other two tests' bearings that
//     never failed (up to HEALTHY_MARGIN_HOURS before each test's end, so
//     no failure's early signs leak in), each bearing compared with its
//     own first snapshots as the baseline -- as is, for "healthy", or with
//     a synthetic fault added to the raw samples (inject_fault()): defect
//     impacts at the ZA-2115's outer- or inner-race rate ringing a random
//     resonance, friction bursts, or shaft-rate tones;
//   - simulated: machines from machine_sim.c built for this rig
//     (MACHINE_IMS_RIG; see machine_sim.h).
//
// That's what a deployment on a new kind of machine would have: healthy
// running from a few machines of the type, and no failures. Each recording
// is resampled to VF_SAMPLE_RATE (20kHz / 3, a low-pass FIR then every
// third sample) and gives two overlapping frames; four consecutive
// recordings (40 minutes) make one snapshot of VF_FRAMES_PER_SNAPSHOT
// frames, which goes through health_monitor.[ch] exactly as on the device.
// The first HM_COMMISSIONING_SNAPSHOTS are the bearing's baseline. The
// same two traditional alarms as test.c's watch the same snapshots: RMS
// velocity at or above ISO_ALARM_MM_S, and at or above TREND_ALARM_RATIO
// times its average over the first TREND_REFERENCE_SNAPSHOTS after
// commissioning, each held for HM_ALERT_STREAK snapshots like the model's
// alert.
//
//   ./ims crossval <data-dir> [model-prefix]   train a model per test, without it, and score that test
//   ./ims train <data-dir> <test> <model-file> train the model for <test> (1-3) only
//   ./ims score <model-file> <data-dir> [<test> [<bearing>]]
//                                              score every bearing of every test, or one, snapshot by snapshot
//
// <data-dir> is where the dataset's three archives were extracted: it
// holds 1st_test/, 2nd_test/ and 4th_test/txt/ (the third test's archive
// unpacks under that name) or 3rd_test/. Download and layout: README.md.

#include <dirent.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "example_seed.h"
#include "machine_sim.h"
#include "nn.h"

#define RECORDING_LEN 20480       // 1 second at 20kHz
#define RECORDING_RATE 20000.0f
#define DECIMATION 3              // 20kHz / 3 = 6.667kHz, VF_SAMPLE_RATE to within 0.002%
#define FIR_TAPS 121
#define RESAMPLED_LEN ((RECORDING_LEN - FIR_TAPS + 1 + DECIMATION - 1) / DECIMATION)
#define RECORDINGS_PER_SNAPSHOT (VF_FRAMES_PER_SNAPSHOT / 2) // two frames from each

#define ISO_ALARM_MM_S 2.8f       // same alarms as test.c's
#define TREND_ALARM_RATIO 2.0f
#define TREND_REFERENCE_SNAPSHOTS 7

#define HEALTHY_MARGIN_HOURS 96.0 // recordings this close to a test's end aren't used as healthy
#define BANK_SNAPSHOTS 100        // healthy snapshots kept per training bearing, spread over its run
#define RIG_SHAFT_HZ (2000.0f / 60.0f) // nominal; the belt slips 0-5% (machine_sim.c)
#define RIG_BPFO_ORDER 7.09f
#define RIG_BPFI_ORDER 8.91f
#define HYBRID_MACHINES 300       // training "machines" built from real bearings (and as many simulated)
#define VALIDATION_MACHINES 60
#define SNAPSHOTS_PER_MACHINE 16
#define MIN_SEVERITY 0.05f
#define EARLY_STOPPING_PATIENCE 10
#define MAX_EPOCHS 300

typedef struct {
  int number;
  const char *dirs[2];     // the directory under <data-dir>, as the archives unpack it
  int channels;            // columns per recording
  int channels_per_bearing;
  machine_condition_t failed[4]; // per bearing: the defect it ended the test with, or CONDITION_HEALTHY
  const char *failure[4];  // the same, as the dataset's documentation describes it
} ims_test_t;

static const ims_test_t tests[] = {
  {1, {"1st_test", NULL}, 8, 2,
   {CONDITION_HEALTHY, CONDITION_HEALTHY, CONDITION_BEARING_INNER_RACE, CONDITION_COUNT},
   {NULL, NULL, "inner race", "roller (no model class)"}},
  {2, {"2nd_test", NULL}, 4, 1,
   {CONDITION_BEARING_OUTER_RACE, CONDITION_HEALTHY, CONDITION_HEALTHY, CONDITION_HEALTHY},
   {"outer race", NULL, NULL, NULL}},
  {3, {"3rd_test", "4th_test/txt"}, 4, 1,
   {CONDITION_HEALTHY, CONDITION_HEALTHY, CONDITION_BEARING_OUTER_RACE, CONDITION_HEALTHY},
   {NULL, NULL, "outer race", NULL}},
};
#define NUM_TESTS ((int)(sizeof(tests) / sizeof(tests[0])))

static health_monitor_t hm;
static float fir[FIR_TAPS];
static const float PI = 3.14159265358979323846f;

// Low-pass for the decimation: a Blackman-windowed sinc, cut off at 2.9kHz
// (the new Nyquist frequency is 3.33kHz; the fingerprint stops at 3.2kHz).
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
        r->names = realloc(r->names, (size_t)capacity * sizeof(char *));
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

// A recording's timestamp, in hours since the epoch (as local time; only
// differences are used).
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

// Reads column `channel` of one recording, removes its mean, low-passes
// and decimates it into `out` (RESAMPLED_LEN samples).
static bool read_recording(const char *path, int channels, int channel, float *out)
{
  static float x[RECORDING_LEN];
  FILE *f = fopen(path, "r");
  if (f == NULL)
    return false;
  char line[256];
  int n = 0;
  while (n < RECORDING_LEN && fgets(line, sizeof(line), f)) {
    char *p = line, *end;
    float v = 0.0f;
    for (int c = 0; c <= channel && c < channels; c++) {
      v = strtof(p, &end);
      if (end == p)
        break;
      p = end;
    }
    x[n++] = v;
  }
  fclose(f);
  if (n != RECORDING_LEN)
    return false;
  double mean = 0.0;
  for (int i = 0; i < n; i++)
    mean += x[i];
  mean /= n;
  for (int i = 0; i < n; i++)
    x[i] -= (float)mean;
  for (int k = 0; k < RESAMPLED_LEN; k++) {
    const float *in = x + k * DECIMATION;
    float acc = 0.0f;
    for (int t = 0; t < FIR_TAPS; t++)
      acc += fir[t] * in[FIR_TAPS - 1 - t];
    out[k] = acc;
  }
  return true;
}

// One traditional alarm on the RMS velocity, held HM_ALERT_STREAK snapshots.
typedef struct {
  int streak;
  int first; // snapshot it first fired at, or -1
} level_alarm_t;

static void level_alarm_step(level_alarm_t *a, bool over, int snapshot)
{
  a->streak = over ? a->streak + 1 : 0;
  if (a->first < 0 && a->streak >= HM_ALERT_STREAK)
    a->first = snapshot;
}

typedef struct {
  int snapshots;
  double hours;            // from the first recording to the last
  int model_first;         // snapshot of the model's first alert, or -1
  machine_condition_t model_condition; // what it said then
  int alert_snapshots;     // snapshots with the alert raised
  int named[CONDITION_COUNT]; // how often each condition was the alert's diagnosis
  level_alarm_t trend, iso;
  double *end_hours;       // per snapshot: hours before the last recording
} bearing_result_t;

// Runs one bearing's recordings through the health monitor. With
// `timeline`, prints every snapshot.
static bool run_bearing(nn_t *nn, const recordings_t *r, const ims_test_t *t, int bearing, bool timeline,
                        bearing_result_t *res)
{
  static float resampled[RESAMPLED_LEN];
  int channel = (bearing - 1) * t->channels_per_bearing; // the first (x) axis where there are two
  int snapshots = r->count / RECORDINGS_PER_SNAPSHOT;
  double end = recording_hours(r->names[r->count - 1]);
  memset(res, 0, sizeof(*res));
  res->model_first = -1;
  res->trend.first = res->iso.first = -1;
  res->snapshots = snapshots;
  res->hours = end - recording_hours(r->names[0]);
  res->end_hours = malloc((size_t)snapshots * sizeof(double));
  health_monitor_init(&hm, (int)nn->width[0]);
  float trend_reference = 0.0f;
  int reference_count = 0;
  if (timeline)
    printf("snapshot  hours to end  velocity        model says             alert\n");
  for (int s = 0; s < snapshots; s++) {
    const char *first = r->names[s * RECORDINGS_PER_SNAPSHOT];
    res->end_hours[s] = end - recording_hours(first);
    for (int k = 0; k < RECORDINGS_PER_SNAPSHOT; k++) {
      char path[2048];
      snprintf(path, sizeof(path), "%s/%s", r->dir, r->names[s * RECORDINGS_PER_SNAPSHOT + k]);
      if (!read_recording(path, t->channels, channel, resampled)) {
        fprintf(stderr, "Error: can't read %s (%d columns of %d rows expected)\n", path, t->channels, RECORDING_LEN);
        free(res->end_hours);
        return false;
      }
      // Two frames per recording, overlapping by 60% (Welch's method).
      health_monitor_add_frame(&hm, resampled);
      health_monitor_add_frame(&hm, resampled + RESAMPLED_LEN - VF_FRAME_LEN);
    }
    health_report_t report;
    health_monitor_end_snapshot(&hm, nn, &report);
    if (report.commissioning) {
      if (timeline)
        printf("%8d  %10.1fh  (commissioning: baseline snapshot %d)\n", s, res->end_hours[s], s + 1);
      continue;
    }
    bool trend_over = false;
    if (reference_count < TREND_REFERENCE_SNAPSHOTS) {
      trend_reference += report.velocity_rms;
      if (++reference_count == TREND_REFERENCE_SNAPSHOTS)
        trend_reference /= TREND_REFERENCE_SNAPSHOTS;
    } else {
      trend_over = report.velocity_rms >= TREND_ALARM_RATIO * trend_reference;
    }
    level_alarm_step(&res->trend, trend_over, s);
    level_alarm_step(&res->iso, report.velocity_rms >= ISO_ALARM_MM_S, s);
    if (report.alert) {
      res->alert_snapshots++;
      res->named[report.condition]++;
      if (res->model_first < 0) {
        res->model_first = s;
        res->model_condition = report.condition;
      }
    }
    if (timeline)
      printf("%8d  %10.1fh  %5.2f mm/s %-6s %-14s %4.0f%%   %s\n", s, res->end_hours[s], report.velocity_rms,
             res->iso.first == s ? "ISO" : res->trend.first == s ? "TREND" : "", condition_names[report.condition],
             100.0f * report.confidence, report.alert ? (res->model_first == s ? "ALERT raised" : "ALERT") : "");
  }
  return true;
}

// --- Training -------------------------------------------------------------

// One bearing's healthy recordings, resampled, as snapshots of
// RECORDINGS_PER_SNAPSHOT recordings: its commissioning snapshots (the
// baseline) and up to BANK_SNAPSHOTS more, spread over the rest of its
// healthy run.
typedef struct {
  float baseline[VF_FINGERPRINT_LEN];
  int snapshots;
  float *samples; // snapshots x RECORDINGS_PER_SNAPSHOT x RESAMPLED_LEN
} bank_t;

static float *bank_snapshot(const bank_t *b, int s)
{
  return b->samples + (size_t)s * RECORDINGS_PER_SNAPSHOT * RESAMPLED_LEN;
}

static bool load_snapshot(const recordings_t *r, const ims_test_t *t, int channel, int s, float *out)
{
  for (int k = 0; k < RECORDINGS_PER_SNAPSHOT; k++) {
    char path[2048];
    snprintf(path, sizeof(path), "%s/%s", r->dir, r->names[s * RECORDINGS_PER_SNAPSHOT + k]);
    if (!read_recording(path, t->channels, channel, out + (size_t)k * RESAMPLED_LEN)) {
      fprintf(stderr, "Error: can't read %s\n", path);
      return false;
    }
  }
  return true;
}

// Feeds one snapshot's recordings (two frames each) to `hm`.
static void feed_snapshot(health_monitor_t *h, const float *snapshot)
{
  for (int k = 0; k < RECORDINGS_PER_SNAPSHOT; k++) {
    const float *x = snapshot + (size_t)k * RESAMPLED_LEN;
    health_monitor_add_frame(h, x);
    health_monitor_add_frame(h, x + RESAMPLED_LEN - VF_FRAME_LEN);
  }
}

static bool load_bank(const recordings_t *r, const ims_test_t *t, int bearing, bank_t *b)
{
  static float commissioning[RECORDINGS_PER_SNAPSHOT * RESAMPLED_LEN];
  int channel = (bearing - 1) * t->channels_per_bearing;
  double end = recording_hours(r->names[r->count - 1]);
  int usable = 0;
  while ((usable + 1) * RECORDINGS_PER_SNAPSHOT <= r->count &&
         end - recording_hours(r->names[(usable + 1) * RECORDINGS_PER_SNAPSHOT - 1]) >= HEALTHY_MARGIN_HOURS)
    usable++;
  int kept = usable - HM_COMMISSIONING_SNAPSHOTS < BANK_SNAPSHOTS ? usable - HM_COMMISSIONING_SNAPSHOTS : BANK_SNAPSHOTS;
  if (kept < 20) {
    fprintf(stderr, "Error: test %d bearing %d has only %d healthy snapshots\n", t->number, bearing, kept);
    return false;
  }
  health_monitor_init(&hm, HM_INPUTS_WITH_BASELINE);
  for (int s = 0; s < HM_COMMISSIONING_SNAPSHOTS; s++) {
    health_report_t report;
    if (!load_snapshot(r, t, channel, s, commissioning))
      return false;
    feed_snapshot(&hm, commissioning);
    health_monitor_end_snapshot(&hm, NULL, &report);
  }
  memcpy(b->baseline, hm.baseline, sizeof(b->baseline));
  b->snapshots = kept;
  b->samples = malloc((size_t)kept * RECORDINGS_PER_SNAPSHOT * RESAMPLED_LEN * sizeof(float));
  for (int i = 0; i < kept; i++) {
    int s = HM_COMMISSIONING_SNAPSHOTS + (int)((long)i * (usable - HM_COMMISSIONING_SNAPSHOTS) / kept);
    if (!load_snapshot(r, t, channel, s, bank_snapshot(b, i)))
      return false;
  }
  return true;
}

static float uniform(float lo, float hi)
{
  return lo + (hi - lo) * ((float)rand() / ((float)RAND_MAX + 1.0f));
}

static float gauss(void)
{
  float sum = 0.0f;
  for (int i = 0; i < 4; i++)
    sum += (float)rand() / (float)RAND_MAX;
  return (sum - 2.0f) * 1.7320508f;
}

#define IMPULSE_LEN 160

// Adds `condition` at `severity` to one snapshot of real healthy samples.
// The physics is machine_sim.c's, scaled to the recording itself rather
// than to absolute levels: shaft-rate tones relative to its RMS, impacts
// and friction relative to its high-frequency content. One draw of the
// fault's parameters (running speed, the resonance its impacts ring) for
// the whole snapshot.
static void inject_fault(float *snapshot, machine_condition_t condition, float severity)
{
  int n = RECORDINGS_PER_SNAPSHOT * RESAMPLED_LEN;
  double power = 0.0, hf_power = 0.0;
  for (int i = 1; i < n; i++) {
    power += (double)snapshot[i] * snapshot[i];
    double d = snapshot[i] - snapshot[i - 1];
    hf_power += d * d / 2.0; // a first difference: mostly the high frequencies
  }
  float rms = (float)sqrt(power / n), hf_rms = (float)sqrt(hf_power / n);
  float s = severity, fs = VF_SAMPLE_RATE;
  float shaft_hz = RIG_SHAFT_HZ * (1.0f - uniform(0.0f, 0.05f));
  float impulse[IMPULSE_LEN], peak = 0.0f;
  float res_hz = uniform(1200.0f, 3000.0f), damping = uniform(0.03f, 0.08f);
  for (int i = 0; i < IMPULSE_LEN; i++) {
    float t = (float)i / fs, w = 2.0f * PI * res_hz;
    impulse[i] = expf(-damping * w * t) * sinf(w * t);
    if (fabsf(impulse[i]) > peak)
      peak = fabsf(impulse[i]);
  }
  for (int i = 0; i < IMPULSE_LEN; i++)
    impulse[i] /= peak;
  float tone_hz[24], tone_amp[24];
  int tones = 0;
  float impact_rate = 0.0f, impact_amp = 0.0f, modulation_hz = 0.0f, friction_rate = 0.0f;
  switch (condition) {
    case CONDITION_IMBALANCE:
      tone_hz[tones] = shaft_hz, tone_amp[tones++] = s * uniform(1.5f, 4.0f) * rms;
      break;
    case CONDITION_MISALIGNMENT:
      tone_hz[tones] = 2.0f * shaft_hz, tone_amp[tones++] = s * uniform(1.0f, 3.0f) * rms;
      tone_hz[tones] = 3.0f * shaft_hz, tone_amp[tones++] = s * uniform(0.5f, 2.0f) * rms;
      break;
    case CONDITION_LOOSENESS:
      for (int k = 1; k <= 10; k++) {
        tone_hz[tones] = k * shaft_hz, tone_amp[tones++] = s * uniform(1.0f, 3.0f) * rms * powf(0.75f, (float)(k - 1));
        tone_hz[tones] = (k - 0.5f) * shaft_hz, tone_amp[tones++] = s * uniform(0.5f, 1.5f) * rms * powf(0.7f, (float)(k - 1));
      }
      break;
    case CONDITION_BEARING_OUTER_RACE:
      impact_rate = RIG_BPFO_ORDER * shaft_hz;
      impact_amp = s * uniform(40.0f, 100.0f) * hf_rms;
      break;
    case CONDITION_BEARING_INNER_RACE:
      impact_rate = RIG_BPFI_ORDER * shaft_hz;
      impact_amp = s * uniform(40.0f, 100.0f) * hf_rms;
      modulation_hz = shaft_hz;
      break;
    case CONDITION_LUBRICATION:
      friction_rate = 400.0f * s;
      break;
    default:
      return;
  }
  for (int k = 0; k < RECORDINGS_PER_SNAPSHOT; k++) {
    float *x = snapshot + (size_t)k * RESAMPLED_LEN;
    for (int j = 0; j < tones; j++) {
      float phase = uniform(0.0f, 2.0f * PI), w = 2.0f * PI * tone_hz[j] / fs;
      for (int i = 0; i < RESAMPLED_LEN; i++)
        x[i] += tone_amp[j] * sinf(w * (float)i + phase);
    }
    if (impact_rate > 0.0f) {
      float period = fs / impact_rate, mod_phase = uniform(0.0f, 2.0f * PI);
      for (float t = uniform(0.0f, period); t < (float)RESAMPLED_LEN; t += period * uniform(0.99f, 1.01f)) {
        float a = impact_amp * uniform(0.85f, 1.15f);
        if (modulation_hz > 0.0f)
          a *= 0.2f + 0.8f * (0.5f + 0.5f * cosf(2.0f * PI * modulation_hz * t / fs + mod_phase));
        for (int i = 0; i < IMPULSE_LEN && (int)t + i < RESAMPLED_LEN; i++)
          x[(int)t + i] += a * impulse[i];
      }
    }
    if (friction_rate > 0.0f) {
      // Random bursts, and the high-frequency floor rising with them.
      for (float t = 0.0f; t < (float)RESAMPLED_LEN;) {
        t += -logf(uniform(1e-6f, 1.0f)) * fs / friction_rate;
        float a = s * uniform(4.0f, 20.0f) * hf_rms * (rand() & 1 ? 1.0f : -1.0f);
        for (int i = 0; i < IMPULSE_LEN && (int)t + i < RESAMPLED_LEN; i++)
          x[(int)t + i] += a * impulse[i];
      }
      float y1 = 0.0f, y2 = 0.0f, w = 2.0f * PI * res_hz / fs, radius = expf(-damping * w);
      float a1 = 2.0f * radius * cosf(w), a2 = radius * radius, level = s * uniform(1.0f, 3.0f) * hf_rms * (1.0f - radius);
      for (int i = 0; i < RESAMPLED_LEN; i++) {
        float y = gauss() + a1 * y1 - a2 * y2;
        y2 = y1;
        y1 = y;
        x[i] += level * y;
      }
    }
  }
}

typedef struct {
  int rows;
  float *input;  // rows x HM_INPUTS_WITH_BASELINE
  float *target; // rows x CONDITION_COUNT
  int *label;
} dataset_t;

static machine_condition_t random_condition(void)
{
  machine_condition_t c;
  do
    c = (machine_condition_t)(rand() % CONDITION_COUNT);
  while (!MACHINE_HAS_CONDITION(c));
  return c;
}

static void add_row(dataset_t *d, const float *input, machine_condition_t c)
{
  memcpy(d->input + (size_t)d->rows * HM_INPUTS_WITH_BASELINE, input, HM_INPUTS_WITH_BASELINE * sizeof(float));
  d->target[(size_t)d->rows * CONDITION_COUNT + c] = 1.0f;
  d->label[d->rows++] = c;
}

// `machines` real ones (a random training bearing each, its snapshots
// drawn from the fraction [from, to) of its bank, in time order) and as
// many simulated ones.
static dataset_t make_dataset(bank_t *banks, int num_banks, int machines, float from, float to)
{
  static float work[RECORDINGS_PER_SNAPSHOT * RESAMPLED_LEN];
  dataset_t d;
  int rows = 2 * machines * SNAPSHOTS_PER_MACHINE;
  d.rows = 0;
  d.input = malloc((size_t)rows * HM_INPUTS_WITH_BASELINE * sizeof(float));
  d.target = calloc((size_t)rows * CONDITION_COUNT, sizeof(float));
  d.label = malloc((size_t)rows * sizeof(int));
  for (int i = 0; i < machines; i++) {
    bank_t *b = &banks[rand() % num_banks];
    health_monitor_init(&hm, HM_INPUTS_WITH_BASELINE);
    health_monitor_set_baseline(&hm, b->baseline);
    for (int j = 0; j < SNAPSHOTS_PER_MACHINE; j++) {
      machine_condition_t c = random_condition();
      int first = (int)(from * b->snapshots), last = (int)(to * b->snapshots);
      memcpy(work, bank_snapshot(b, first + rand() % (last - first)), sizeof(work));
      inject_fault(work, c, uniform(MIN_SEVERITY, 1.0f));
      feed_snapshot(&hm, work);
      health_report_t report;
      health_monitor_end_snapshot(&hm, NULL, &report);
      add_row(&d, report.model_input, c);
    }
  }
  for (int i = 0; i < machines; i++) {
    machine_t m;
    machine_create(&m);
    health_monitor_init(&hm, HM_INPUTS_WITH_BASELINE);
    machine_commission(&hm, &m);
    for (int j = 0; j < SNAPSHOTS_PER_MACHINE; j++) {
      machine_condition_t c = random_condition();
      health_report_t report;
      machine_observe(&hm, NULL, &m, c, uniform(MIN_SEVERITY, 1.0f), &report);
      add_row(&d, report.model_input, c);
    }
  }
  return d;
}

static void dataset_free(dataset_t *d)
{
  free(d->input);
  free(d->target);
  free(d->label);
}

static float dataset_error(nn_t *nn, const dataset_t *d)
{
  float total = 0.0f;
  for (int i = 0; i < d->rows; i++)
    total += nn_error(nn, d->input + (size_t)i * HM_INPUTS_WITH_BASELINE, d->target + (size_t)i * CONDITION_COUNT);
  return total / (float)d->rows;
}

// Trains the model for `held_out` (a test number) from the other tests'
// bearings that never failed. Same network and training as train.c.
static bool train_without(const char *data_dir, int held_out, const char *model_path)
{
  bank_t banks[12];
  int num_banks = 0;
  printf("Model for test %d: healthy recordings from", held_out);
  for (int ti = 0; ti < NUM_TESTS; ti++) {
    const ims_test_t *t = &tests[ti];
    if (t->number == held_out)
      continue;
    recordings_t r;
    if (!list_recordings(data_dir, t, &r)) {
      fprintf(stderr, "\nError: no recordings for test %d under %s\n", t->number, data_dir);
      return false;
    }
    for (int b = 1; b <= 4; b++) {
      if (t->failed[b - 1] != CONDITION_HEALTHY)
        continue;
      if (!load_bank(&r, t, b, &banks[num_banks])) {
        fprintf(stderr, "Error: can't load test %d bearing %d's healthy recordings\n", t->number, b);
        free_recordings(&r);
        return false;
      }
      printf(" %d.%d", t->number, b);
      num_banks++;
    }
    free_recordings(&r);
  }
  printf(" (test.bearing), plus simulated rig machines\n");
  fflush(stdout);
  // The last fifth of each bearing's healthy run validates.
  dataset_t train = make_dataset(banks, num_banks, HYBRID_MACHINES, 0.0f, 0.8f);
  dataset_t validation = make_dataset(banks, num_banks, VALIDATION_MACHINES, 0.8f, 1.0f);
  for (int i = 0; i < num_banks; i++)
    free(banks[i].samples);

  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, HM_INPUTS_WITH_BASELINE, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  nn_add_layer(nn, LAYER_TYPE_FC, 32, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  nn_add_layer(nn, LAYER_TYPE_FC, 16, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, CONDITION_COUNT, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  int *order = malloc((size_t)train.rows * sizeof(int));
  for (int i = 0; i < train.rows; i++)
    order[i] = i;
  float best = 1e30f;
  int since = 0, epochs = 0;
  while (epochs < MAX_EPOCHS && since < EARLY_STOPPING_PATIENCE) {
    for (int i = train.rows - 1; i > 0; i--) {
      int j = rand() % (i + 1), tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    for (int i = 0; i < train.rows; i++)
      nn_train(nn, train.input + (size_t)order[i] * HM_INPUTS_WITH_BASELINE,
               train.target + (size_t)order[i] * CONDITION_COUNT, 0.01f);
    float err = dataset_error(nn, &validation);
    epochs++;
    if (err < best) {
      best = err;
      since = 0;
      if (nn_save_model_replace(nn, model_path, NN_MODEL_FORMAT_UNKNOWN) != NN_ERROR_NONE) {
        fprintf(stderr, "Error: could not save the model to %s\n", model_path);
        return false;
      }
    } else {
      since++;
    }
  }
  printf("  %d training snapshots, %d epochs, best validation error %.4f: %s\n", train.rows, epochs, best, model_path);
  free(order);
  dataset_free(&train);
  dataset_free(&validation);
  nn_free(nn);
  return true;
}

// --- Scoring --------------------------------------------------------------

static void format_alarm(char *out, size_t size, const bearing_result_t *res, int first)
{
  if (first < 0)
    snprintf(out, size, "never");
  else
    snprintf(out, size, "%.1fh before end", res->end_hours[first]);
}

// Scores every bearing of test `only_test` (0 = every test) with the model
// at `model_path`, or with `only_bearing` too, prints that bearing snapshot
// by snapshot.
static int score(const char *model_path, const char *data_dir, int only_test, int only_bearing)
{
  nn_t *nn = nn_load_model(model_path);
  if (nn == NULL || nn->width[0] != HM_INPUTS_WITH_BASELINE || nn->width[nn->depth - 1] != CONDITION_COUNT) {
    fprintf(stderr, "Error: Missing or invalid model file (or not an ims model): %s\n", model_path);
    nn_free(nn);
    return 1;
  }
  bool timeline = only_bearing != 0;
  printf("IMS bearing dataset: %d recordings per snapshot (%d frames), baseline = first %d snapshots.\n",
         RECORDINGS_PER_SNAPSHOT, VF_FRAMES_PER_SNAPSHOT, HM_COMMISSIONING_SNAPSHOTS);
  printf("Alarms held %d snapshots. Trend: RMS velocity >= %.0fx its average over the %d snapshots after the baseline. ISO: >= %.1f mm/s.\n\n",
         HM_ALERT_STREAK, TREND_ALARM_RATIO, TREND_REFERENCE_SNAPSHOTS, ISO_ALARM_MM_S);
  int status = 0;
  for (int ti = 0; ti < NUM_TESTS; ti++) {
    const ims_test_t *t = &tests[ti];
    if (only_test && t->number != only_test)
      continue;
    recordings_t r;
    if (!list_recordings(data_dir, t, &r)) {
      fprintf(stderr, "Error: no recordings for test %d under %s (expected %s/%s)\n", t->number, data_dir, data_dir, t->dirs[0]);
      status = 1;
      continue;
    }
    for (int b = 1; b <= 4; b++) {
      if (only_bearing && b != only_bearing)
        continue;
      bearing_result_t res;
      if (!run_bearing(nn, &r, t, b, timeline, &res)) {
        status = 1;
        continue;
      }
      if (b == 1 || only_bearing)
        printf("Test %d: %d recordings, %.0f hours, %d snapshots\n", t->number, r.count, res.hours, res.snapshots);
      const char *failure = t->failure[b - 1];
      printf("  bearing %d %-24s", b, failure ? failure : "(no failure)");
      char model[64], trend[64], iso[64];
      format_alarm(model, sizeof(model), &res, res.model_first);
      format_alarm(trend, sizeof(trend), &res, res.trend.first);
      format_alarm(iso, sizeof(iso), &res, res.iso.first);
      printf("  model: %-18s", model);
      if (res.model_first >= 0)
        printf(" first said %-14s", condition_names[res.model_condition]);
      else
        printf(" %-25s", "");
      printf("  trend: %-18s  ISO: %s\n", trend, iso);
      if (res.alert_snapshots) {
        printf("  %35s alert on %d of %d snapshots, naming", "", res.alert_snapshots, res.snapshots - HM_COMMISSIONING_SNAPSHOTS);
        for (int c = 1; c < CONDITION_COUNT; c++)
          if (res.named[c])
            printf(" %s %d", condition_names[c], res.named[c]);
        printf("\n");
      }
      free(res.end_hours);
    }
    printf("\n");
    free_recordings(&r);
  }
  nn_free(nn);
  return status;
}

int main(int argc, char *argv[]) {
  fir_init();
  if (argc >= 3 && strcmp(argv[1], "crossval") == 0 && argc <= 4) {
    const char *prefix = argc == 4 ? argv[3] : "model_ims";
    example_seed();
    int status = 0;
    for (int test = 1; test <= NUM_TESTS && status == 0; test++) {
      char path[1024];
      snprintf(path, sizeof(path), "%s_test%d.txt", prefix, test);
      if (!train_without(argv[2], test, path))
        return 1;
      status = score(path, argv[2], test, 0);
    }
    return status;
  }
  if (argc == 5 && strcmp(argv[1], "train") == 0) {
    example_seed();
    return train_without(argv[2], atoi(argv[3]), argv[4]) ? 0 : 1;
  }
  if (argc >= 4 && argc <= 6 && strcmp(argv[1], "score") == 0) {
    int test = argc >= 5 ? atoi(argv[4]) : 0, bearing = argc == 6 ? atoi(argv[5]) : 0;
    if (test < 0 || test > NUM_TESTS || bearing < 0 || bearing > 4) {
      fprintf(stderr, "Error: test must be 1-%d and bearing 1-4.\n", NUM_TESTS);
      return 1;
    }
    return score(argv[2], argv[3], test, bearing);
  }
  printf("Usage: %s crossval <data-dir> [model-prefix]\n", argv[0]);
  printf("       %s train <data-dir> <test> <model-file>\n", argv[0]);
  printf("       %s score <model-file> <data-dir> [<test> [<bearing>]]\n", argv[0]);
  printf("  crossval : for each test, train a model without it, then score its bearings (models: <prefix>_test<N>.txt)\n");
  printf("  train    : train the model for <test> (1-%d) only\n", NUM_TESTS);
  printf("  score    : score every bearing of every test, one test, or one bearing snapshot by snapshot\n");
  printf("  <data-dir> : where the IMS dataset's archives were extracted (see README.md)\n");
  return 1;
}
