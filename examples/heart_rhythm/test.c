/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Example: testing the beat classifier on the MIT-BIH DS2 records, 22
// patients it never saw, scored as ANSI/AAMI EC57 scores a beat classifier:
// sensitivity (Se) and positive predictivity (+P) per class, beat by beat.
// A beat the monitor missed counts against its class's sensitivity; a beat
// it found where there was none counts against the positive predictivity
// of whatever it was called.
//
//   ./test model.txt dataset
//
// With --adapt, each record's first ADAPT_SECONDS are used to fine-tune a
// copy of the model to that patient (ecg_monitor_fine_tune(), from the
// cardiologists' labels for those beats, as a technician would confirm
// them), and both the shared and the adapted model are scored on the rest
// of the record.

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ecg_monitor.h"
#include "example_seed.h"
#include "mitdb.h"
#include "nn.h"

#define ADAPT_SECONDS 300

// Rows: the annotated class, then a row for false detections. Columns: the
// class it was called, then a column for beats the monitor missed.
#define ROWS (ECG_CLASSES + 1)
#define COLS (ECG_CLASSES + 1)
typedef struct {
  long count[ROWS][COLS];
} confusion_t;

static void print_confusion(const char *title, const confusion_t *m)
{
  printf("%s\n", title);
  printf("            called N  called S  called V  called F    missed      Se\n");
  for (int r = 0; r < ROWS; r++) {
    long total = 0;
    for (int c = 0; c < COLS; c++)
      total += m->count[r][c];
    if (r < ECG_CLASSES)
      printf("  %c beats", ecg_class_name[r]);
    else
      printf("  no beat");
    for (int c = 0; c < COLS; c++) {
      if (r == ECG_CLASSES && c == ECG_CLASSES)
        printf("          ");
      else
        printf(" %9ld", m->count[r][c]);
    }
    if (r < ECG_CLASSES)
      printf("  %6.2f%%", total ? 100.0 * m->count[r][r] / total : 0.0);
    printf("\n");
  }
  printf("  +P      ");
  for (int c = 0; c < ECG_CLASSES; c++) {
    long called = 0;
    for (int r = 0; r < ROWS; r++)
      called += m->count[r][c];
    printf("  %6.2f%% ", called ? 100.0 * m->count[c][c] / called : 0.0);
  }
  long right = 0, all = 0;
  for (int r = 0; r < ECG_CLASSES; r++)
    for (int c = 0; c < COLS; c++) {
      all += m->count[r][c];
      if (r == c)
        right += m->count[r][c];
    }
  printf("\n  Accuracy (of annotated beats): %.2f%%\n", all ? 100.0 * right / all : 0.0);
}

// Scores the beats from `from` (input sample index) on, with `nn`.
static void score(nn_t *nn, const mitdb_record_t *r, const mitdb_beats_t *b, int from, confusion_t *m, float *input)
{
  bool *found = calloc((size_t)r->beats + 1, sizeof(bool));
  for (int k = 0; k < b->count; k++) {
    const mitdb_beat_t *o = &b->beat[k];
    if (o->annotation >= 0)
      found[o->annotation] = true;
    if (o->sample < from)
      continue;
    if (o->annotation >= 0 && o->label == MITDB_UNCLASSED)
      continue; // a Q beat: not scored
    ecg_beat_input(o->window, o->feature, input);
    const float *p = nn_predict(nn, input);
    int called = 0;
    for (int c = 1; c < ECG_CLASSES; c++)
      if (p[c] > p[called])
        called = c;
    m->count[o->annotation >= 0 ? o->label : ECG_CLASSES][called]++;
  }
  // Missed beats, over the span the monitor classifies (see mitdb.h).
  const int first = b->count ? b->beat[0].sample : r->n, last = b->count ? b->beat[b->count - 1].sample : 0;
  for (int j = 0; j < r->beats; j++)
    if (!found[j] && r->beat_class[j] >= 0 && r->beat_sample[j] >= from && r->beat_sample[j] > first &&
        r->beat_sample[j] < last)
      m->count[r->beat_class[j]][ECG_CLASSES]++;
  free(found);
}

int main(int argc, char *argv[])
{
  bool adapt = false, validation = false;
  unsigned without = 0;
  int epochs = ECG_FINE_TUNE_EPOCHS, arg = 1;
  float rate = ECG_FINE_TUNE_RATE;
  bool use_kept = true;
  for (; arg < argc && strncmp(argv[arg], "--", 2) == 0; arg++) {
    if (strcmp(argv[arg], "--adapt") == 0)
      adapt = true;
    else if (strcmp(argv[arg], "--validation") == 0)
      validation = true;
    else if (strcmp(argv[arg], "--without") == 0 && arg + 1 < argc && mitdb_without_flag(argv[arg + 1]))
      without |= mitdb_without_flag(argv[++arg]);
    else if (strcmp(argv[arg], "--epochs") == 0 && arg + 1 < argc)
      epochs = atoi(argv[++arg]);
    else if (strcmp(argv[arg], "--rate") == 0 && arg + 1 < argc)
      rate = (float)atof(argv[++arg]);
    else if (strcmp(argv[arg], "--kept") == 0 && arg + 1 < argc)
      use_kept = atoi(argv[++arg]) != 0;
    else
      break;
  }
  if (argc - arg != 2) {
    printf("Usage: %s [options] <model-file> <data-dir>\n", argv[0]);
    printf("  --adapt      : fine-tune to each patient on their first %d s, and score the rest\n", ADAPT_SECONDS);
    printf("  --validation : test on the DS1 validation patients instead of DS2\n");
    printf("  --without X  : as the model was trained (template or rhythm)\n");
    printf("  --epochs N, --rate R : fine-tuning's schedule (default %d, %g)\n", ECG_FINE_TUNE_EPOCHS, ECG_FINE_TUNE_RATE);
    printf("  --kept 0     : fine-tune without the %d kept beats from other patients\n", ECG_KEPT);
    printf("  <model-file> : the model train.c saved\n");
    printf("  <data-dir>   : the extracted MIT-BIH Arrhythmia Database (see README.md)\n");
    return 1;
  }
  const char *model_path = argv[argc - 2], *data_dir = argv[argc - 1];
  example_seed();
  nn_t *nn = nn_load_model(model_path);
  if (nn == NULL || nn->width[0] != ECG_INPUTS || nn->width[nn->depth - 1] != ECG_CLASSES) {
    fprintf(stderr, "Error: can't load a beat classifier from %s.\n", model_path);
    return 1;
  }
  // The beats from other patients the firmware keeps, mixed into each
  // patient's fine-tuning (--kept 0 leaves them out).
  static ecg_example_t kept[ECG_KEPT];
  if (adapt && use_kept && mitdb_kept_beats(data_dir, without, kept) != 0)
    return 1;
  float input[ECG_INPUTS];
  confusion_t shared = { 0 }, adapted = { 0 };
  long annotated = 0, found = 0, false_detections = 0;
  printf("Each record's beats found, and the %s model's sensitivity per class (%%), and normal beats called S and V:\n",
         adapt ? "fine-tuned" : "shared");
  printf("record   beats   missed  false      N      S      V      F   N->S   N->V\n");
  const int records = validation ? MITDB_VALIDATION : MITDB_RECORDS;
  for (int i = 0; i < records; i++) {
    mitdb_record_t r;
    mitdb_beats_t b;
    if (mitdb_load(data_dir, validation ? mitdb_validation[i] : mitdb_ds2[i], &r) != 0)
      return 1;
    if (mitdb_find_beats(&r, &b) != 0) {
      fprintf(stderr, "Error: out of memory.\n");
      return 1;
    }
    mitdb_without(&b, without);
    annotated += b.annotated;
    found += b.found;
    false_detections += b.false_detections;
    const int from = adapt ? ADAPT_SECONDS * MITDB_RATE : 0;
    confusion_t one = { 0 }, a = { 0 };
    score(nn, &r, &b, from, &one, input);
    if (adapt) {
      nn_t *copy = nn_load_model(model_path);
      // The labelled beats of the first minutes, as the device would keep them.
      ecg_example_t *examples = malloc((size_t)(b.count + 1) * sizeof(*examples));
      int n = 0;
      for (int k = 0; examples && k < b.count && b.beat[k].sample < from; k++) {
        if (b.beat[k].label < 0)
          continue;
        ecg_example(b.beat[k].window, b.beat[k].feature, (ecg_class_t)b.beat[k].label, &examples[n++]);
      }
      const bool tuned = copy && examples && ecg_monitor_fine_tune(copy, examples, n, kept, use_kept ? ECG_KEPT : 0, epochs, rate) == NN_ERROR_NONE;
      free(examples);
      if (!tuned) {
        fprintf(stderr, "Error: fine-tuning failed.\n");
        return 1;
      }
      score(copy, &r, &b, from, &a, input);
      for (int x = 0; x < ROWS; x++)
        for (int y = 0; y < COLS; y++)
          adapted.count[x][y] += a.count[x][y];
      nn_free(copy);
    }
    for (int x = 0; x < ROWS; x++)
      for (int y = 0; y < COLS; y++)
        shared.count[x][y] += one.count[x][y];
    // The record's line: the adapted model's, with --adapt.
    const confusion_t *shown = adapt ? &a : &one;
    long row[ECG_CLASSES] = { 0 };
    for (int x = 0; x < ECG_CLASSES; x++)
      for (int y = 0; y < COLS; y++)
        row[x] += shown->count[x][y];
    printf("%-6s %7d %8d %6d", r.name, b.annotated, b.annotated - b.found, b.false_detections);
    for (int c = 0; c < ECG_CLASSES; c++)
      printf(row[c] ? " %6.1f" : "      -", row[c] ? 100.0 * shown->count[c][c] / row[c] : 0.0);
    printf(" %6ld %6ld\n", shown->count[ECG_N][ECG_S], shown->count[ECG_N][ECG_V]);
    mitdb_beats_free(&b);
    mitdb_free(&r);
  }
  printf("\nBeat detection: Se %.2f%%, +P %.2f%% (%ld of %ld beats missed, %ld false detections)\n\n", 100.0 * found / annotated,
         100.0 * found / (found + false_detections), annotated - found, annotated, false_detections);
  print_confusion(adapt ? "Shared model, after each record's first 5 minutes:" : "Shared model:", &shared);
  if (adapt) {
    printf("\n");
    print_confusion("Fine-tuned to each patient on their first 5 minutes, scored on the rest:", &adapted);
  }
  nn_free(nn);
  return 0;
}
