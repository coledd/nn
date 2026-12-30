/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The MIT-BIH Arrhythmia Database (desktop only): 48 half-hour two-lead
// ECG recordings from 47 people, sampled at 360 Hz, every beat labelled by
// two cardiologists. It reads PhysioNet's WFDB files directly (format 212
// signals, MIT annotations), takes the MLII lead, and maps the beat labels
// to the AAMI EC57 classes.
//
// The four records with pacemakers (102, 104, 107, 217) are left out, as
// EC57 recommends. The other 44 are split by patient into de Chazal et
// al.'s DS1 (training) and DS2 (test), 22 records each, the usual split for
// a model that has to work on people it has never seen.

#ifndef MITDB_H
#define MITDB_H

#include <stdbool.h>
#include <stdint.h>
#include "ecg_monitor.h"

#define MITDB_RECORDS 22
extern const char *const mitdb_ds1[MITDB_RECORDS];
extern const char *const mitdb_ds2[MITDB_RECORDS];

// The DS1 patients train.c holds out, to choose when to stop training and
// how to fine-tune.
#define MITDB_VALIDATION 4
extern const char *const mitdb_validation[MITDB_VALIDATION];
bool mitdb_is_validation(const char *name);

#define MITDB_RATE 360
#define MITDB_UNCLASSED (-1) // a beat outside N, S, V and F (Q: unclassifiable)

typedef struct {
  char name[8];
  int n;                // samples
  float *mv;            // the MLII lead, millivolts
  int beats;            // annotated beats
  int *beat_sample;     // where each is (sample index)
  int8_t *beat_class;   // its AAMI class (ecg_class_t), or MITDB_UNCLASSED
} mitdb_record_t;

// Loads record `name` (e.g. "100") from the extracted database's directory.
// Returns 0, or -1 having printed why.
int mitdb_load(const char *dir, const char *name, mitdb_record_t *r);
void mitdb_free(mitdb_record_t *r);

// The beats the monitor finds in a record, each matched to the annotated
// beat within 150 ms of it, if any.
typedef struct {
  float window[ECG_WAVE_LEN];
  float feature[ECG_RHYTHM_FEATURES];
  int sample;           // its R peak (input sample index)
  int8_t label;         // the matched beat's class; MITDB_UNCLASSED for a Q beat or a false detection
  int annotation;       // the matched annotated beat's index, or -1 for a false detection
} mitdb_beat_t;

typedef struct {
  int count;
  mitdb_beat_t *beat;
  // Detection, over the annotated beats the monitor can classify (those
  // after its first 5 s and before its last 2 s):
  int annotated;        // annotated beats
  int found;            // of them, matched by a classified beat
  int false_detections; // classified beats matching none
} mitdb_beats_t;

// Runs the monitor (without a network) over a record.
int mitdb_find_beats(const mitdb_record_t *r, mitdb_beats_t *b);
void mitdb_beats_free(mitdb_beats_t *b);

// The ECG_KEPT beats the firmware keeps for fine-tuning: ECG_KEPT_PER_CLASS
// each of S, V and F, evenly spaced through the training records' beats of
// that class (DS1 less the validation patients), so the same ones every
// time. `without` as for mitdb_without(). Returns 0, or -1 having printed
// why.
int mitdb_kept_beats(const char *dir, unsigned without, ecg_example_t kept[ECG_KEPT]);

// For measuring what each part of the input is worth (train.c's and
// test.c's --without): zeroes the difference from the usual beat
// (MITDB_WITHOUT_TEMPLATE) or the timing features (MITDB_WITHOUT_RHYTHM)
// of every beat found.
#define MITDB_WITHOUT_TEMPLATE 1u
#define MITDB_WITHOUT_RHYTHM 2u
// The flag for "template" or "rhythm"; 0 for anything else.
unsigned mitdb_without_flag(const char *name);
void mitdb_without(mitdb_beats_t *b, unsigned without);

#endif
