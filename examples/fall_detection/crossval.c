/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Trains and tests fall detectors on real recordings, leaving one subject
// out at a time, so every result is on a person the model has never seen.
//
//   crossval run <recordings> <rnn|gru|lstm> [<model-prefix>]
//       for each subject: trains a model on the others (two of them held
//       out of training, to choose the epoch), then streams all of that
//       subject's recordings through it, shuffled and back to back, as
//       the device would see them. Prints the results by activity.
//   crossval deploy <recordings> <rnn|gru|lstm> <model-file>
//       trains the model to deploy, on every subject
//
// <recordings> is prepare_uci.py's output (replay.c's format): the chest
// sensor of the UCI "Simulated Falls and Daily Living Activities" dataset.
// Each subject's recordings are turned so that standing upright reads
// +1 g on z: the average of the first second of their forward-walking
// recordings (activity 801) is rotated onto +z, as the device calibrates
// itself when it's put on. A fall's label is 0 before its impact (the
// recording's largest acceleration) and 1 from there on; daily activities
// are 0 throughout. The alert rule is the firmware's (stwinbx1/
// fall_monitor.c): an output at or above 0.5 for HOLD_SAMPLES in a row,
// after which the state is reset.

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "example_seed.h"
#include "nn.h"

#define MAX_RECORDINGS 4000
#define MAX_SUBJECTS 32
#define MAX_SAMPLES 4096
#define RATE_HZ 25                  // the UCI recordings' sample rate
#define HOLD_SAMPLES 13             // about half a second; the firmware's HOLD_SAMPLES
#define EARLY_SAMPLES (RATE_HZ / 2) // an alert up to 0.5 s before the impact still counts
#define HIDDEN_UNITS 16
#define LEARNING_RATE 0.05f
#define MAX_EPOCHS 100
#define PATIENCE 10
#define VALIDATION_SUBJECTS 2

typedef struct {
  int subject; // index into subjects[]
  int activity;
  char trial[16];
  int samples;
  int impact; // index of the largest |a| (falls), or -1
  float *xyz; // samples * 3, calibrated
} recording_t;

static recording_t recs[MAX_RECORDINGS];
static int num_recs;
static char subjects[MAX_SUBJECTS][16];
static int num_subjects;

static float uniform(float lo, float hi)
{
  return lo + (hi - lo) * ((float)rand() / (float)RAND_MAX);
}

static int subject_index(const char *name)
{
  for (int i = 0; i < num_subjects; i++)
    if (strcmp(subjects[i], name) == 0)
      return i;
  if (num_subjects == MAX_SUBJECTS) {
    fprintf(stderr, "Error: too many subjects\n");
    exit(1);
  }
  strcpy(subjects[num_subjects], name);
  return num_subjects++;
}

// Rotation taking unit vector g onto +z (Rodrigues), applied in place.
static void rotate_onto_z(float g[3], float *xyz, int n)
{
  float norm = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  float u[3] = {g[0] / norm, g[1] / norm, g[2] / norm};
  // axis = u x z = (u1, -u0, 0); cos = u2
  float ax = u[1], ay = -u[0];
  float s = sqrtf(ax * ax + ay * ay), c = u[2];
  if (s < 1e-6f) {
    // Already up, or exactly upside down: half a turn about x.
    if (c < 0)
      for (int t = 0; t < n; t++) {
        xyz[3 * t + 1] = -xyz[3 * t + 1];
        xyz[3 * t + 2] = -xyz[3 * t + 2];
      }
    return;
  }
  ax /= s;
  ay /= s;
  float k = 1.0f - c;
  float r[3][3] = {
    {c + ax * ax * k, ax * ay * k, ay * s},
    {ay * ax * k, c + ay * ay * k, -ax * s},
    {-ay * s, ax * s, c},
  };
  for (int t = 0; t < n; t++) {
    float *p = xyz + 3 * t;
    float q[3];
    for (int i = 0; i < 3; i++)
      q[i] = r[i][0] * p[0] + r[i][1] * p[1] + r[i][2] * p[2];
    memcpy(p, q, sizeof(q));
  }
}

static void load(const char *path)
{
  FILE *f = fopen(path, "r");
  if (f == NULL) {
    fprintf(stderr, "Error: can't open %s\n", path);
    exit(1);
  }
  char subject[32];
  recording_t r;
  while (fscanf(f, " recording %31s %d %15s %d", subject, &r.activity, r.trial, &r.samples) == 4) {
    r.subject = subject_index(subject);
    r.xyz = malloc((size_t)r.samples * 3 * sizeof(float));
    float peak = -1.0f;
    r.impact = -1;
    for (int t = 0; t < r.samples; t++) {
      float *p = r.xyz + 3 * t;
      if (fscanf(f, "%f %f %f", &p[0], &p[1], &p[2]) != 3) {
        fprintf(stderr, "Error: short recording in %s\n", path);
        exit(1);
      }
      float m = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
      if (r.activity >= 900 && m > peak) {
        peak = m;
        r.impact = t;
      }
    }
    if (num_recs == MAX_RECORDINGS) {
      fprintf(stderr, "Error: too many recordings\n");
      exit(1);
    }
    recs[num_recs++] = r;
  }
  fclose(f);
  // Each subject's upright posture onto +z.
  for (int s = 0; s < num_subjects; s++) {
    float g[3] = {0};
    for (int i = 0; i < num_recs; i++)
      if (recs[i].subject == s && recs[i].activity == 801)
        for (int t = 0; t < RATE_HZ && t < recs[i].samples; t++)
          for (int k = 0; k < 3; k++)
            g[k] += recs[i].xyz[3 * t + k];
    if (g[0] == 0.0f && g[1] == 0.0f && g[2] == 0.0f)
      g[2] = 1.0f;
    for (int i = 0; i < num_recs; i++)
      if (recs[i].subject == s)
        rotate_onto_z(g, recs[i].xyz, recs[i].samples);
  }
}

// One recording, augmented for training: turned by a random angle about
// the vertical (a pendant can face any way), tilted by up to 10 degrees,
// and stretched in time by up to 10% either way (sensors' sample rates
// differ from their nominal ones). Writes at most `max` samples to out and
// the label to label; returns the number of samples.
static int augment(const recording_t *r, float *out, float *label, int max)
{
  float yaw = uniform(0.0f, 6.2831853f), tilt = uniform(-0.17f, 0.17f), tilt_dir = uniform(0.0f, 6.2831853f);
  float stretch = uniform(0.9f, 1.1f);
  int n = (int)((float)r->samples * stretch);
  if (n > max)
    n = max;
  float cy = cosf(yaw), sy = sinf(yaw);
  // A small tilt about a horizontal axis at angle tilt_dir.
  float ax = cosf(tilt_dir), ay = sinf(tilt_dir), c = cosf(tilt), s = sinf(tilt), k = 1.0f - c;
  float rt[3][3] = {
    {c + ax * ax * k, ax * ay * k, ay * s},
    {ay * ax * k, c + ay * ay * k, -ax * s},
    {-ay * s, ax * s, c},
  };
  int impact = r->impact < 0 ? -1 : (int)((float)r->impact * stretch);
  for (int t = 0; t < n; t++) {
    float src = (float)t / stretch;
    int i = (int)src;
    if (i >= r->samples - 1)
      i = r->samples - 2;
    float w = src - (float)i;
    float p[3], q[3];
    for (int d = 0; d < 3; d++)
      p[d] = r->xyz[3 * i + d] * (1.0f - w) + r->xyz[3 * (i + 1) + d] * w;
    q[0] = cy * p[0] - sy * p[1];
    q[1] = sy * p[0] + cy * p[1];
    q[2] = p[2];
    for (int d = 0; d < 3; d++)
      out[3 * t + d] = rt[d][0] * q[0] + rt[d][1] * q[1] + rt[d][2] * q[2];
    label[t] = (impact >= 0 && t >= impact) ? 1.0f : 0.0f;
  }
  return n;
}

// Runs one recording through the network, continuing from its present
// state, as part of a stream. An alert is raised once the output has been
// at or above 0.5 for HOLD_SAMPLES in a row (*run carries the count from
// one recording to the next); the state is then reset, as the device does
// once an alert has been handled. Returns the sample of the recording's
// first alert, or -1. With `error`, also adds up the error against the
// recording's labels.
static int stream_recording(nn_t *nn, const recording_t *r, int *run, float *error)
{
  int first = -1;
  for (int t = 0; t < r->samples; t++) {
    float out;
    if (error) {
      float target[1] = {(r->impact >= 0 && t >= r->impact) ? 1.0f : 0.0f};
      *error += nn_error(nn, r->xyz + 3 * t, target);
      out = nn->neuron[nn->depth - 1][0];
    } else
      out = nn_predict(nn, r->xyz + 3 * t)[0];
    *run = out >= 0.5f ? *run + 1 : 0;
    if (*run >= HOLD_SAMPLES) {
      if (first < 0)
        first = t;
      *run = 0;
      nn_reset_state(nn);
    }
  }
  return first;
}

// A fall counts as detected if its first alert came no more than
// EARLY_SAMPLES before the impact (an alert well before it was raised by
// something else); a daily activity counts as correct if it never alerted.
static bool correct(const recording_t *r, int alert)
{
  if (r->activity >= 900)
    return alert >= 0 && alert >= r->impact - EARLY_SAMPLES;
  return alert < 0;
}

static void shuffle(int *idx, int n)
{
  for (int i = n - 1; i > 0; i--) {
    int j = rand() % (i + 1), tmp = idx[i];
    idx[i] = idx[j];
    idx[j] = tmp;
  }
}

// Trains a model on every subject but `test` (-1: none), with the next
// VALIDATION_SUBJECTS after it held out to choose the epoch: the one with
// the fewest missed falls plus alerted daily activities, then the lowest
// error. Saves it to model_path.
static bool train(layer_type_t type, int test, const char *model_path, bool verbose)
{
  bool validation[MAX_SUBJECTS] = {false};
  for (int k = 1; k <= VALIDATION_SUBJECTS; k++)
    validation[(test + k + num_subjects) % num_subjects] = true;
  static int train_idx[MAX_RECORDINGS];
  int num_train = 0;
  for (int i = 0; i < num_recs; i++)
    if (recs[i].subject != test && !validation[recs[i].subject])
      train_idx[num_train++] = i;

  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  // A plain RNN applies its activation; the gated layers' are fixed.
  nn_add_layer(nn, type, HIDDEN_UNITS,
               type == LAYER_TYPE_RNN ? ACTIVATION_FUNCTION_TYPE_TANH : ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);

  static float xyz[3 * MAX_SAMPLES], label[MAX_SAMPLES];
  int best_mistakes = 1 << 30, since = 0, epoch;
  float best_error = FLT_MAX;
  for (epoch = 1; epoch <= MAX_EPOCHS; epoch++) {
    shuffle(train_idx, num_train);
    float train_error = 0.0f;
    long steps = 0;
    for (int i = 0; i < num_train; i++) {
      int n = augment(&recs[train_idx[i]], xyz, label, MAX_SAMPLES);
      nn_reset_state(nn);
      for (int t = 0; t < n; t++) {
        float target[1] = {label[t]};
        train_error += nn_train(nn, xyz + 3 * t, target, LEARNING_RATE);
      }
      steps += n;
    }
    // Validation recordings are each scored from a reset state.
    int falls = 0, missed = 0, adls = 0, alerted = 0;
    float error = 0.0f;
    long vsteps = 0;
    for (int i = 0; i < num_recs; i++) {
      if (!validation[recs[i].subject])
        continue;
      nn_reset_state(nn);
      int run = 0;
      bool ok = correct(&recs[i], stream_recording(nn, &recs[i], &run, &error));
      vsteps += recs[i].samples;
      if (recs[i].activity >= 900) {
        falls++;
        missed += !ok;
      } else {
        adls++;
        alerted += !ok;
      }
    }
    error /= (float)vsteps;
    if (verbose)
      printf("epoch %3d  train error %.4f  validation error %.4f  missed falls %d/%d  alerted daily activities %d/%d\n",
             epoch, train_error / (float)steps, error, missed, falls, alerted, adls);
    int mistakes = missed + alerted;
    if (mistakes < best_mistakes || (mistakes == best_mistakes && error < best_error)) {
      best_mistakes = mistakes;
      best_error = error;
      since = 0;
      if (nn_save_model(nn, model_path) != NN_ERROR_NONE) {
        fprintf(stderr, "Error: can't save %s\n", model_path);
        nn_free(nn);
        return false;
      }
    } else if (++since >= PATIENCE)
      break;
  }
  if (verbose)
    printf("Best validation: %d mistakes, error %.4f: %s\n", best_mistakes, best_error, model_path);
  nn_free(nn);
  return true;
}

// Every test subject's recordings, shuffled into one continuous stream,
// through the model trained without them. Fills alert[] (the first alert
// in each recording, or -1) for that subject's recordings.
static bool score(const char *model_path, int test, int *alert)
{
  nn_t *nn = nn_load_model(model_path);
  if (nn == NULL) {
    fprintf(stderr, "Error: can't load %s\n", model_path);
    return false;
  }
  static int idx[MAX_RECORDINGS];
  int n = 0;
  for (int i = 0; i < num_recs; i++)
    if (recs[i].subject == test)
      idx[n++] = i;
  shuffle(idx, n);
  nn_reset_state(nn);
  int run = 0;
  for (int k = 0; k < n; k++)
    alert[idx[k]] = stream_recording(nn, &recs[idx[k]], &run, NULL);
  nn_free(nn);
  return true;
}

static const struct {
  int activity;
  const char *name;
} activity_names[] = {
  {801, "walking forward"}, {802, "walking backward"}, {803, "jogging"}, {804, "squatting down, standing up"},
  {805, "bending 90 degrees"}, {806, "bending to pick up an object"}, {807, "walking with a limp"},
  {808, "stumbling, recovering"}, {809, "tripping, walking on"}, {810, "coughing or sneezing"},
  {811, "sitting down hard on a chair"}, {812, "sitting down hard on a sofa"}, {813, "squatting as if to sit"},
  {814, "sitting down hard on a bed"}, {815, "lying down on a bed"}, {816, "rising from a bed"},
  {901, "forward, onto the floor"}, {902, "forward, arms out to protect"}, {903, "forward, onto the knees"},
  {904, "forward, knees then lying"}, {905, "forward, quick recovery"}, {906, "forward, slow recovery"},
  {907, "forward, ending on the right side"}, {908, "forward, ending on the left side"}, {909, "backward, ending sitting"},
  {910, "backward, ending lying"}, {911, "backward, ending on the right side"}, {912, "backward, ending on the left side"},
  {913, "sideways to the right"}, {914, "sideways to the right, recovering"}, {915, "sideways to the left"},
  {916, "sideways to the left, recovering"}, {917, "rolling out of bed"}, {918, "off a podium"},
  {919, "fainting"}, {920, "fainting, sliding down a wall"},
};

static const char *activity_name(int activity)
{
  for (size_t i = 0; i < sizeof(activity_names) / sizeof(activity_names[0]); i++)
    if (activity_names[i].activity == activity)
      return activity_names[i].name;
  return "";
}

// Leave-one-subject-out: a model per subject, trained without them and
// scored on them, then the totals.
static int run_all(layer_type_t type, const char *prefix)
{
  static int alert[MAX_RECORDINGS];
  for (int s = 0; s < num_subjects; s++) {
    char path[512];
    snprintf(path, sizeof(path), "%s_%s.txt", prefix, subjects[s]);
    printf("Subject %s (%d of %d): training without them...", subjects[s], s + 1, num_subjects);
    fflush(stdout);
    if (!train(type, s, path, false) || !score(path, s, alert))
      return 1;
    int falls = 0, detected = 0, adls = 0, alerted = 0;
    for (int i = 0; i < num_recs; i++) {
      if (recs[i].subject != s)
        continue;
      bool ok = correct(&recs[i], alert[i]);
      if (recs[i].activity >= 900) {
        falls++;
        detected += ok;
      } else {
        adls++;
        alerted += !ok;
      }
    }
    printf(" falls detected %d/%d, daily activities alerted %d/%d\n", detected, falls, alerted, adls);
  }
  printf("\n%-8s %-38s %10s %8s\n", "", "", "recordings", "alerted");
  int falls = 0, detected = 0, adls = 0, alerted = 0;
  long adl_samples = 0;
  static float delays[MAX_RECORDINGS];
  int num_delays = 0;
  for (int a = 800; a < 1000; a++) {
    int count = 0, hits = 0;
    for (int i = 0; i < num_recs; i++) {
      if (recs[i].activity != a)
        continue;
      count++;
      hits += alert[i] >= 0 && (a < 900 || correct(&recs[i], alert[i]));
      if (a < 900)
        adl_samples += recs[i].samples;
      else if (correct(&recs[i], alert[i]))
        delays[num_delays++] = (float)(alert[i] - recs[i].impact) / RATE_HZ;
    }
    if (count == 0)
      continue;
    if (a == 801 || a == 901)
      printf("%s\n", a == 801 ? "Daily activities (should never alert):" : "Falls (should alert):");
    printf("%8d %-38s %10d %7.1f%%\n", a, activity_name(a), count, 100.0f * hits / count);
    if (a < 900) {
      adls += count;
      alerted += hits;
    } else {
      falls += count;
      detected += hits;
    }
  }
  float hours = (float)adl_samples / RATE_HZ / 3600.0f;
  printf("\nFalls detected: %d/%d = %.1f%%\n", detected, falls, 100.0f * detected / falls);
  printf("Daily activities that raised an alert: %d/%d = %.1f%% (%.1f an hour, over %.1f hours of them)\n", alerted,
         adls, 100.0f * alerted / adls, alerted / hours, hours);
  if (num_delays > 0) {
    for (int i = 1; i < num_delays; i++)
      for (int j = i; j > 0 && delays[j] < delays[j - 1]; j--) {
        float tmp = delays[j];
        delays[j] = delays[j - 1];
        delays[j - 1] = tmp;
      }
    printf("Alert after the impact: median %.2f s, 90th percentile %.2f s\n", (double)delays[num_delays / 2],
           (double)delays[num_delays * 9 / 10]);
  }
  return 0;
}

// The recurrent layer named on the command line, or LAYER_TYPE_INPUT
// (never a recurrent one) for anything else.
static layer_type_t architecture(const char *name)
{
  return strcmp(name, "rnn") == 0 ? LAYER_TYPE_RNN : strcmp(name, "gru") == 0 ? LAYER_TYPE_GRU :
         strcmp(name, "lstm") == 0 ? LAYER_TYPE_LSTM : LAYER_TYPE_INPUT;
}

int main(int argc, char *argv[])
{
  if (argc >= 4 && argc <= 5 && strcmp(argv[1], "run") == 0) {
    layer_type_t type = architecture(argv[3]);
    if (type == LAYER_TYPE_INPUT) {
      fprintf(stderr, "Error: architecture must be rnn, gru or lstm\n");
      return 1;
    }
    example_seed();
    load(argv[2]);
    return run_all(type, argc == 5 ? argv[4] : "model_crossval");
  }
  if (argc == 5 && strcmp(argv[1], "deploy") == 0) {
    if (architecture(argv[3]) == LAYER_TYPE_INPUT) {
      fprintf(stderr, "Error: architecture must be rnn, gru or lstm\n");
      return 1;
    }
    example_seed();
    load(argv[2]);
    printf("Training on all %d subjects; validation subjects %s and %s\n", num_subjects, subjects[0], subjects[1]);
    return train(architecture(argv[3]), -1, argv[4], true) ? 0 : 1;
  }
  printf("Usage: %s run <recordings> <rnn|gru|lstm> [<model-prefix>]\n", argv[0]);
  printf("       %s deploy <recordings> <rnn|gru|lstm> <model-file>\n", argv[0]);
  printf("  run    : for each subject, trains a model without them and scores it on them\n");
  printf("  deploy : trains the model to deploy, on every subject\n");
  return 1;
}
