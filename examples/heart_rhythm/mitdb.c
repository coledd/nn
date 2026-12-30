/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mitdb.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// de Chazal, O'Dwyer and Reilly (2004), Table I.
const char *const mitdb_ds1[MITDB_RECORDS] = {
  "101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122",
  "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230",
};
const char *const mitdb_ds2[MITDB_RECORDS] = {
  "100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210",
  "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234",
};

const char *const mitdb_validation[MITDB_VALIDATION] = { "118", "124", "205", "220" };

bool mitdb_is_validation(const char *name)
{
  for (int v = 0; v < MITDB_VALIDATION; v++)
    if (strcmp(name, mitdb_validation[v]) == 0)
      return true;
  return false;
}

unsigned mitdb_without_flag(const char *name)
{
  if (strcmp(name, "template") == 0)
    return MITDB_WITHOUT_TEMPLATE;
  if (strcmp(name, "rhythm") == 0)
    return MITDB_WITHOUT_RHYTHM;
  return 0;
}

void mitdb_without(mitdb_beats_t *b, unsigned without)
{
  for (int k = 0; k < b->count; k++) {
    if (without & MITDB_WITHOUT_TEMPLATE)
      memset(b->beat[k].window + ECG_BEAT_LEN, 0, ECG_BEAT_LEN * sizeof(float));
    if (without & MITDB_WITHOUT_RHYTHM)
      memset(b->beat[k].feature, 0, sizeof(b->beat[k].feature));
  }
}

#define MATCH_WINDOW 54 // 150 ms, EC57's beat-matching window
#define SKIP_START (5 * MITDB_RATE)
#define SKIP_END (2 * MITDB_RATE)

// WFDB annotation codes (ecgcodes.h) to AAMI classes: -2 for an annotation
// that isn't a beat at all.
static int aami_class(int code)
{
  switch (code) {
  case 1:  // N normal
  case 2:  // L left bundle branch block
  case 3:  // R right bundle branch block
  case 11: // j nodal (junctional) escape
  case 34: // e atrial escape
    return ECG_N;
  case 4:  // a aberrated atrial premature
  case 7:  // J nodal (junctional) premature
  case 8:  // A atrial premature
  case 9:  // S supraventricular premature
    return ECG_S;
  case 5:  // V premature ventricular contraction
  case 10: // E ventricular escape
    return ECG_V;
  case 6:  // F fusion of ventricular and normal
    return ECG_F;
  case 12: // / paced
  case 13: // Q unclassifiable
  case 38: // f fusion of paced and normal
    return MITDB_UNCLASSED;
  default:
    return -2;
  }
}

static uint8_t *read_file(const char *path, long *size)
{
  FILE *f = fopen(path, "rb");
  if (f == NULL)
    return NULL;
  fseek(f, 0, SEEK_END);
  *size = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *data = malloc((size_t)*size + 1);
  if (data && fread(data, 1, (size_t)*size, f) != (size_t)*size) {
    free(data);
    data = NULL;
  }
  fclose(f);
  return data;
}

int mitdb_load(const char *dir, const char *name, mitdb_record_t *r)
{
  memset(r, 0, sizeof(*r));
  snprintf(r->name, sizeof(r->name), "%s", name);
  char path[1024];

  // The header: which signal is MLII, and its gain and baseline.
  snprintf(path, sizeof(path), "%s/%s.hea", dir, name);
  FILE *f = fopen(path, "r");
  if (f == NULL) {
    fprintf(stderr, "Error: can't open %s (see README.md for the dataset).\n", path);
    return -1;
  }
  char line[256];
  int signals = 0, samples = 0, lead = -1;
  float gain = 200.0f, zero = 1024.0f;
  if (fgets(line, sizeof(line), f) == NULL || sscanf(line, "%*s %d %*d %d", &signals, &samples) != 2 || signals != 2) {
    fprintf(stderr, "Error: %s isn't a two-signal MIT-BIH header.\n", path);
    fclose(f);
    return -1;
  }
  for (int s = 0; s < signals && fgets(line, sizeof(line), f); s++) {
    char file[64], desc[64];
    int format, bits, adc_zero;
    float g;
    if (sscanf(line, "%63s %d %f %d %d %*d %*d %*d %63s", file, &format, &g, &bits, &adc_zero, desc) == 6 && format == 212 &&
        strcmp(desc, "MLII") == 0) {
      lead = s;
      gain = g;
      zero = (float)adc_zero;
    }
  }
  fclose(f);
  if (lead < 0) {
    fprintf(stderr, "Error: record %s has no MLII lead.\n", name);
    return -1;
  }

  // The signals: format 212, two 12-bit samples in three bytes.
  long size;
  snprintf(path, sizeof(path), "%s/%s.dat", dir, name);
  uint8_t *dat = read_file(path, &size);
  if (dat == NULL || size < (long)samples * 3) {
    fprintf(stderr, "Error: can't read %s.\n", path);
    free(dat);
    return -1;
  }
  r->n = samples;
  r->mv = malloc((size_t)samples * sizeof(float));
  if (r->mv == NULL) {
    free(dat);
    return -1;
  }
  for (int i = 0; i < samples; i++) {
    const uint8_t *p = dat + 3 * (size_t)i;
    int v = lead == 0 ? p[0] | ((p[1] & 0x0F) << 8) : p[2] | ((p[1] & 0xF0) << 4);
    if (v & 0x800)
      v -= 0x1000;
    r->mv[i] = ((float)v - zero) / gain;
  }
  free(dat);

  // The annotations: 16-bit words, a 6-bit code over a 10-bit time step.
  snprintf(path, sizeof(path), "%s/%s.atr", dir, name);
  uint8_t *atr = read_file(path, &size);
  if (atr == NULL) {
    fprintf(stderr, "Error: can't read %s.\n", path);
    mitdb_free(r);
    return -1;
  }
  r->beat_sample = malloc((size_t)(size / 2 + 1) * sizeof(int));
  r->beat_class = malloc((size_t)(size / 2 + 1));
  if (r->beat_sample == NULL || r->beat_class == NULL) {
    free(atr);
    mitdb_free(r);
    return -1;
  }
  long t = 0;
  for (long i = 0; i + 1 < size;) {
    const int word = atr[i] | (atr[i + 1] << 8), code = word >> 10, step = word & 0x3FF;
    i += 2;
    if (code == 0 && step == 0)
      break;
    if (code == 59) { // SKIP: a 32-bit step follows, high half first
      if (i + 4 > size)
        break;
      t += (long)(int32_t)((uint32_t)(atr[i] | (atr[i + 1] << 8)) << 16 | (uint32_t)(atr[i + 2] | (atr[i + 3] << 8)));
      i += 4;
    } else if (code == 63) { // AUX: `step` bytes of text, padded to even
      i += (step + 1) & ~1;
    } else if (code >= 60) { // NUM, SUB, CHN
    } else {
      t += step;
      const int c = aami_class(code);
      if (c != -2) {
        r->beat_sample[r->beats] = (int)t;
        r->beat_class[r->beats] = (int8_t)c;
        r->beats++;
      }
    }
  }
  free(atr);
  return 0;
}

void mitdb_free(mitdb_record_t *r)
{
  free(r->mv);
  free(r->beat_sample);
  free(r->beat_class);
  memset(r, 0, sizeof(*r));
}

int mitdb_find_beats(const mitdb_record_t *r, mitdb_beats_t *b)
{
  memset(b, 0, sizeof(*b));
  int capacity = r->beats + 1024;
  b->beat = malloc((size_t)capacity * sizeof(mitdb_beat_t));
  if (b->beat == NULL)
    return -1;
  ecg_monitor_t *m = malloc(sizeof(*m));
  ecg_beat_t *beat = malloc(sizeof(*beat));
  if (m == NULL || beat == NULL) {
    free(m);
    free(beat);
    return -1;
  }
  ecg_monitor_init(m, NULL);
  for (int i = 0; i < r->n; i++) {
    if (!ecg_monitor_step(m, r->mv[i], beat))
      continue;
    if (b->count == capacity) {
      capacity *= 2;
      mitdb_beat_t *grown = realloc(b->beat, (size_t)capacity * sizeof(mitdb_beat_t));
      if (grown == NULL) {
        free(m);
        free(beat);
        return -1;
      }
      b->beat = grown;
    }
    mitdb_beat_t *o = &b->beat[b->count++];
    memcpy(o->window, beat->window, sizeof(o->window));
    memcpy(o->feature, beat->feature, sizeof(o->feature));
    o->sample = (int)beat->r;
    o->label = MITDB_UNCLASSED;
    o->annotation = -1;
  }
  free(m);
  free(beat);

  // Match each found beat to the nearest annotated beat within 150 ms that
  // no earlier found beat has taken (both lists are in time order).
  int a = 0;
  for (int k = 0; k < b->count; k++) {
    mitdb_beat_t *o = &b->beat[k];
    while (a < r->beats && r->beat_sample[a] < o->sample - MATCH_WINDOW)
      a++;
    int best = -1, best_d = MATCH_WINDOW + 1;
    for (int j = a; j < r->beats && r->beat_sample[j] <= o->sample + MATCH_WINDOW; j++) {
      const int d = abs(r->beat_sample[j] - o->sample);
      if (d < best_d) {
        best_d = d;
        best = j;
      }
    }
    if (best >= 0) {
      o->annotation = best;
      o->label = r->beat_class[best];
      a = best + 1;
    }
  }

  // Detection statistics over the span the monitor classifies.
  for (int j = 0; j < r->beats; j++)
    if (r->beat_sample[j] >= SKIP_START && r->beat_sample[j] < r->n - SKIP_END)
      b->annotated++;
  for (int k = 0; k < b->count; k++) {
    const mitdb_beat_t *o = &b->beat[k];
    if (o->sample < SKIP_START || o->sample >= r->n - SKIP_END)
      continue;
    if (o->annotation >= 0) {
      const int s = r->beat_sample[o->annotation];
      if (s >= SKIP_START && s < r->n - SKIP_END)
        b->found++;
    } else {
      b->false_detections++;
    }
  }
  return 0;
}

int mitdb_kept_beats(const char *dir, unsigned without, ecg_example_t kept[ECG_KEPT])
{
  // Two passes over the records: count each class, then take evenly spaced ones.
  int total[ECG_CLASSES] = { 0 }, seen[ECG_CLASSES] = { 0 }, taken[ECG_CLASSES] = { 0 };
  for (int pass = 0; pass < 2; pass++) {
    for (int i = 0; i < MITDB_RECORDS; i++) {
      mitdb_record_t r;
      mitdb_beats_t b;
      if (mitdb_is_validation(mitdb_ds1[i]))
        continue;
      if (mitdb_load(dir, mitdb_ds1[i], &r) != 0)
        return -1;
      if (mitdb_find_beats(&r, &b) != 0) {
        mitdb_free(&r);
        return -1;
      }
      mitdb_without(&b, without);
      for (int k = 0; k < b.count; k++) {
        const int c = b.beat[k].label;
        if (c <= ECG_N)
          continue;
        if (pass == 0) {
          total[c]++;
        } else if (taken[c] < ECG_KEPT_PER_CLASS && seen[c]++ == (int)((long)taken[c] * total[c] / ECG_KEPT_PER_CLASS)) {
          ecg_example(b.beat[k].window, b.beat[k].feature, (ecg_class_t)c, &kept[(c - 1) * ECG_KEPT_PER_CLASS + taken[c]++]);
        }
      }
      mitdb_beats_free(&b);
      mitdb_free(&r);
    }
  }
  for (int c = ECG_S; c < ECG_CLASSES; c++)
    if (taken[c] < ECG_KEPT_PER_CLASS) {
      fprintf(stderr, "Error: only %d %c beats to keep.\n", taken[c], ecg_class_name[c]);
      return -1;
    }
  return 0;
}

void mitdb_beats_free(mitdb_beats_t *b)
{
  free(b->beat);
  memset(b, 0, sizeof(*b));
}
