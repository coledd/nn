/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Streams recorded accelerometer data through a fall detector, sample by
// sample as the device would, and reports, for each kind of activity, how
// many recordings raised an alert. The alert rule is the firmware's
// (stwinbx1/fall_monitor.c): an output at or above 0.5 for HOLD_SAMPLES
// in a row, about half a second. Falls should alert; nothing else should.
// Each recording starts from a reset state.
//
//   replay <model-file> <recordings-file>
//
// The recordings file is text: a line "recording <subject> <activity>
// <trial> <samples>", then that many lines of x y z in g, with z pointing
// up when the wearer stands. Activities 900 and above are falls, below 900
// daily activities (the UCI "Simulated Falls and Daily Living Activities"
// dataset's numbering; see README).

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include "nn.h"

#define MAX_ACTIVITY 1000
#define HOLD_SAMPLES 13

int main(int argc, char *argv[])
{
  if (argc != 3) {
    printf("Usage: %s <model-file> <recordings-file>\n", argv[0]);
    return 1;
  }
  nn_t *model = nn_load_model(argv[1]);
  if (model == NULL || model->width[0] != 3 || model->width[model->depth - 1] != 1) {
    fprintf(stderr, "Error: Missing or invalid model file: %s\n", argv[1]);
    return 1;
  }
  FILE *f = fopen(argv[2], "r");
  if (f == NULL) {
    fprintf(stderr, "Error: can't open %s\n", argv[2]);
    return 1;
  }
  static int count[MAX_ACTIVITY], alerted[MAX_ACTIVITY];
  char subject[32], trial[32];
  int activity, samples;
  while (fscanf(f, " recording %31s %d %31s %d", subject, &activity, trial, &samples) == 4) {
    if (activity < 0 || activity >= MAX_ACTIVITY) {
      fprintf(stderr, "Error: activity %d out of range\n", activity);
      return 1;
    }
    nn_reset_state(model);
    bool alert = false;
    int run = 0;
    for (int t = 0; t < samples; t++) {
      float x[3];
      if (fscanf(f, "%f %f %f", &x[0], &x[1], &x[2]) != 3) {
        fprintf(stderr, "Error: recording %s %d %s is short\n", subject, activity, trial);
        return 1;
      }
      run = nn_predict(model, x)[0] >= 0.5f ? run + 1 : 0;
      if (run >= HOLD_SAMPLES)
        alert = true;
    }
    count[activity]++;
    alerted[activity] += alert;
  }
  fclose(f);
  int falls = 0, falls_alerted = 0, adls = 0, adls_alerted = 0;
  printf("activity  recordings  alerted\n");
  for (int a = 0; a < MAX_ACTIVITY; a++) {
    if (count[a] == 0)
      continue;
    printf("%8d  %10d  %7d  %5.1f%%\n", a, count[a], alerted[a], 100.0f * alerted[a] / count[a]);
    if (a >= 900) {
      falls += count[a];
      falls_alerted += alerted[a];
    } else {
      adls += count[a];
      adls_alerted += alerted[a];
    }
  }
  printf("Falls detected: %d/%d = %.1f%%\n", falls_alerted, falls, 100.0f * falls_alerted / (falls ? falls : 1));
  printf("Daily activities that raised an alert: %d/%d = %.1f%%\n", adls_alerted, adls, 100.0f * adls_alerted / (adls ? adls : 1));
  nn_free(model);
  return 0;
}
