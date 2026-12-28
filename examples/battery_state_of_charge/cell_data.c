/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cell_data.h"
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

const int cell_temperatures[CELL_TEMPERATURES] = {-20, -10, 0, 10, 25, 40};
static const char *const folder_names[CELL_TEMPERATURES] = {"n20degC", "n10degC", "0degC", "10degC", "25degC", "40degC"};
static const char *const cycle_names[] = {"UDDS", "HWFET", "LA92", "US06", "Mixed1", "Mixed2", "Mixed3", "Mixed4", "Mixed5", "Mixed6", "Mixed7", "Mixed8"};
#define CYCLE_NAMES (int)(sizeof(cycle_names) / sizeof(cycle_names[0]))
#define STANDARD_CYCLES 4 // the first four: the test set
#define VALIDATION_CYCLE "Mixed2"

static int is_dir(const char *path)
{
  struct stat st;
  return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

// Splits a CSV line in place into up to max fields, keeping empty ones.
static int split_fields(char *line, char **field, int max)
{
  int n = 0;
  char *p = line;
  while (n < max) {
    field[n++] = p;
    char *comma = strchr(p, ',');
    if (comma == NULL)
      break;
    *comma = '\0';
    p = comma + 1;
  }
  return n;
}

// "hh:mm:ss.sss" to seconds; -1 if it isn't one.
static double parse_clock(const char *s)
{
  int h, m;
  double sec;
  if (sscanf(s, "%d:%d:%lf", &h, &m, &sec) != 3)
    return -1.0;
  return h * 3600.0 + m * 60.0 + sec;
}

typedef struct {
  double t;
  float v, i, temp, ah;
  char status; // the cycler's step status: 'D'ischarge, 'C'harge, 'P'ause, ...
} raw_t;

// Reads one cycler CSV: the header ends at the "Time Stamp" line and the
// units line after it. Rows with a field missing are skipped.
static raw_t *read_csv(const char *path, int *count)
{
  FILE *f = fopen(path, "r");
  if (f == NULL)
    return NULL;
  int cap = 1 << 16, n = 0, in_data = 0, skip_units = 0;
  raw_t *r = malloc((size_t)cap * sizeof(raw_t));
  char line[512];
  char *field[16];
  while (r != NULL && fgets(line, sizeof line, f)) {
    if (!in_data) {
      if (strncmp(line, "Time Stamp,", 11) == 0)
        in_data = skip_units = 1;
      continue;
    }
    if (skip_units) {
      skip_units = 0;
      continue;
    }
    if (split_fields(line, field, 16) < 12)
      continue;
    const double t = parse_clock(field[3]);
    if (t < 0.0 || !*field[8] || !*field[9] || !*field[10] || !*field[11])
      continue;
    if (n == cap) {
      cap *= 2;
      raw_t *grown = realloc(r, (size_t)cap * sizeof(raw_t));
      if (grown == NULL) {
        free(r);
        r = NULL;
        break;
      }
      r = grown;
    }
    r[n++] = (raw_t){t, strtof(field[8], NULL), strtof(field[9], NULL), strtof(field[10], NULL), strtof(field[11], NULL), field[2][0]};
  }
  fclose(f);
  *count = n;
  return r;
}

// Averages each second's samples (the recordings are at 10 Hz). Across a
// gap in the logging (a few recordings stop for up to 7 minutes), voltage
// and temperature are interpolated, and the current is the steady one that
// matches the amp-hours the tester counted across the gap.
static int resample(const raw_t *r, int count, cell_cycle_t *c)
{
  const double t0 = r[0].t;
  const int n = (int)(r[count - 1].t - t0) + 1;
  c->n = n;
  c->voltage = calloc((size_t)n, sizeof(float));
  c->current = calloc((size_t)n, sizeof(float));
  c->temperature = calloc((size_t)n, sizeof(float));
  c->soc = calloc((size_t)n, sizeof(float));
  int *samples = calloc((size_t)n, sizeof(int));
  if (!c->voltage || !c->current || !c->temperature || !c->soc || !samples) {
    free(samples);
    return -1;
  }
  for (int k = 0; k < count; k++) {
    int s = (int)(r[k].t - t0);
    if (s < 0)
      s = 0;
    if (s >= n)
      s = n - 1;
    c->voltage[s] += r[k].v;
    c->current[s] += r[k].i;
    c->temperature[s] += r[k].temp;
    c->soc[s] = 1.0f + r[k].ah / CELL_CAPACITY_AH; // the last sample of the second
    samples[s]++;
  }
  for (int s = 0; s < n; s++)
    if (samples[s]) {
      c->voltage[s] /= samples[s];
      c->current[s] /= samples[s];
      c->temperature[s] /= samples[s];
    }
  // The first and last seconds always have samples.
  for (int s = 1; s < n; s++) {
    if (samples[s])
      continue;
    int e = s;
    while (!samples[e])
      e++;
    const int p = s - 1, span = e - p;
    const float current = (c->soc[e] - c->soc[p]) * 3600.0f * CELL_CAPACITY_AH / span;
    for (int g = s; g < e; g++) {
      const float f = (float)(g - p) / span;
      c->voltage[g] = c->voltage[p] + f * (c->voltage[e] - c->voltage[p]);
      c->temperature[g] = c->temperature[p] + f * (c->temperature[e] - c->temperature[p]);
      c->current[g] = current;
      c->soc[g] = c->soc[p] + f * (c->soc[e] - c->soc[p]);
    }
    s = e;
  }
  free(samples);
  return 0;
}

static int compare_cycles(const void *a, const void *b)
{
  const cell_cycle_t *x = a, *y = b;
  if (x->ambient != y->ambient)
    return x->ambient - y->ambient;
  int ix = 0, iy = 0;
  for (int k = 0; k < CYCLE_NAMES; k++) {
    if (strcmp(x->name, cycle_names[k]) == 0)
      ix = k;
    if (strcmp(y->name, cycle_names[k]) == 0)
      iy = k;
  }
  return ix - iy;
}

// The file in `dir` whose name ends, after the test number, in `suffix`
// ("<test number>_<suffix>", e.g. "551_UDDS.csv"), into `file`; -1 if
// there's none.
static int find_file(const char *dir, const char *suffix, char *file, size_t size)
{
  DIR *d = opendir(dir);
  if (d == NULL)
    return -1;
  int found = -1;
  struct dirent *e;
  while (found != 0 && (e = readdir(d)) != NULL) {
    const char *u = strchr(e->d_name, '_');
    if (u != NULL && strcmp(u, suffix) == 0) {
      snprintf(file, size, "%s/%s", dir, e->d_name);
      found = 0;
    }
  }
  closedir(d);
  return found;
}

// The folder holding the per-temperature folders, given the dataset's top
// folder or that folder itself.
static int find_root(const char *dir, char *root, size_t size)
{
  char path[2048];
  snprintf(root, size, "%s/LG_HG2_Original_Dataset_McMasterUniversity_Jan_2020", dir);
  if (!is_dir(root))
    snprintf(root, size, "%s", dir);
  snprintf(path, sizeof path, "%s/%s", root, folder_names[0]);
  if (!is_dir(path)) {
    fprintf(stderr, "Error: no %s folder under %s (see README.md for the dataset).\n", folder_names[0], dir);
    return -1;
  }
  return 0;
}

int cell_data_load(const char *dir, cell_data_t *data)
{
  char root[1024], path[2048];
  if (find_root(dir, root, sizeof root) != 0)
    return -1;
  data->count = 0;
  data->cycle = calloc((size_t)CELL_TEMPERATURES * CYCLE_NAMES, sizeof(cell_cycle_t));
  if (data->cycle == NULL)
    return -1;
  for (int t = 0; t < CELL_TEMPERATURES; t++) {
    snprintf(path, sizeof path, "%s/%s", root, folder_names[t]);
    // In a fixed order, not the directory's, so that the output is the
    // same on every machine.
    for (int k = 0; k < CYCLE_NAMES; k++) {
      const char *name = cycle_names[k];
      char suffix[32], file[3072];
      snprintf(suffix, sizeof suffix, "_%s.csv", name);
      if (find_file(path, suffix, file, sizeof file) != 0)
        continue; // not every temperature has every mixed cycle
      int count;
      raw_t *r = read_csv(file, &count);
      if (r == NULL || count < 2) {
        fprintf(stderr, "Error: can't read %s.\n", file);
        free(r);
        cell_data_free(data);
        return -1;
      }
      double temp_sum = 0.0;
      float min_ah = 0.0f;
      for (int i = 0; i < count; i++) {
        temp_sum += r[i].temp;
        if (r[i].ah < min_ah)
          min_ah = r[i].ah;
      }
      // Not -min_ah, which prints -0.00 when nothing was discharged.
      const float discharged = min_ah < 0.0f ? -min_ah : 0.0f;
      const float mean_temp = (float)(temp_sum / count);
      if (discharged < CELL_MIN_DISCHARGE_AH || fabsf(mean_temp - (float)cell_temperatures[t]) > CELL_MAX_TEMPERATURE_ERROR) {
        printf("Left out %s at %d degC: %.2f Ah discharged, cell at %.1f degC.\n", name, cell_temperatures[t], discharged, mean_temp);
        free(r);
        continue;
      }
      cell_cycle_t *c = &data->cycle[data->count];
      snprintf(c->name, sizeof c->name, "%s", name);
      c->ambient = cell_temperatures[t];
      c->split = k < STANDARD_CYCLES ? CELL_TEST : strcmp(name, VALIDATION_CYCLE) == 0 ? CELL_VALIDATION : CELL_TRAIN;
      const int ok = resample(r, count, c);
      free(r);
      data->count++;
      if (ok != 0) {
        cell_data_free(data);
        return -1;
      }
    }
  }
  qsort(data->cycle, (size_t)data->count, sizeof(cell_cycle_t), compare_cycles);
  return 0;
}

void cell_data_free(cell_data_t *data)
{
  for (int k = 0; k < data->count; k++) {
    free(data->cycle[k].voltage);
    free(data->cycle[k].current);
    free(data->cycle[k].temperature);
    free(data->cycle[k].soc);
  }
  free(data->cycle);
  data->cycle = NULL;
  data->count = 0;
}

// Voltage at state of charge `soc` along one branch of the C/20 test,
// interpolated between its samples, in *voltage; 0 if the branch doesn't
// reach it. (Flags rather than NaN: the examples build with -Ofast, which
// assumes no NaN exists and deletes isnan() tests.)
static int branch_voltage(const float *soc, const float *v, int n, float at, float *voltage)
{
  for (int k = 1; k < n; k++) {
    const float a = soc[k - 1], b = soc[k];
    if ((at - a) * (at - b) <= 0.0f && a != b) {
      *voltage = v[k - 1] + (v[k] - v[k - 1]) * (at - a) / (b - a);
      return 1;
    }
  }
  return 0;
}

int cell_ocv_load(const char *dir, cell_ocv_t *ocv)
{
  char root[1024], path[2048];
  if (find_root(dir, root, sizeof root) != 0)
    return -1;
  for (int t = 0; t < CELL_TEMPERATURES; t++) {
    snprintf(path, sizeof path, "%s/%s", root, folder_names[t]);
    char file[3072];
    int count = 0;
    raw_t *r = find_file(path, "_C20DisCh.csv", file, sizeof file) == 0 ? read_csv(file, &count) : NULL;
    if (r == NULL || count < 2) {
      fprintf(stderr, "Error: no C/20 test (*_C20DisCh.csv) in %s.\n", path);
      free(r);
      return -1;
    }
    // Discharge from full: SOC = 1 + Ah / capacity. The charge ends full
    // (4.2 V, then held until the current falls to 50 mA), so its SOC is
    // counted back from its end, which leaves out the charge the cell
    // takes in and doesn't give back.
    float *ds = malloc((size_t)count * sizeof(float)), *dv = malloc((size_t)count * sizeof(float));
    float *cs = malloc((size_t)count * sizeof(float)), *cv = malloc((size_t)count * sizeof(float));
    if (!ds || !dv || !cs || !cv) {
      free(ds), free(dv), free(cs), free(cv), free(r);
      return -1;
    }
    int nd = 0, nc = 0;
    float charge_end_ah = 0.0f;
    for (int k = 0; k < count; k++)
      if (r[k].status == 'C')
        charge_end_ah = r[k].ah;
    for (int k = 0; k < count; k++) {
      if (r[k].status == 'D') {
        ds[nd] = 1.0f + r[k].ah / CELL_CAPACITY_AH;
        dv[nd++] = r[k].v;
      } else if (r[k].status == 'C') {
        cs[nc] = 1.0f + (r[k].ah - charge_end_ah) / CELL_CAPACITY_AH;
        cv[nc++] = r[k].v;
      }
    }
    free(r);
    // Where only one branch reaches, offset it by half the mean gap
    // between the two where both do.
    float vd[CELL_OCV_POINTS], vc[CELL_OCV_POINTS];
    int has_d[CELL_OCV_POINTS], has_c[CELL_OCV_POINTS];
    double gap = 0.0;
    int both = 0;
    for (int p = 0; p < CELL_OCV_POINTS; p++) {
      const float soc = (float)p / (CELL_OCV_POINTS - 1);
      has_d[p] = branch_voltage(ds, dv, nd, soc, &vd[p]);
      has_c[p] = branch_voltage(cs, cv, nc, soc, &vc[p]);
      if (has_d[p] && has_c[p]) {
        gap += vc[p] - vd[p];
        both++;
      }
    }
    free(ds), free(dv), free(cs), free(cv);
    if (both == 0) {
      fprintf(stderr, "Error: the C/20 test in %s has no discharge and charge at the same state of charge.\n", path);
      return -1;
    }
    const float half_gap = (float)(gap / both) / 2.0f;
    int first = -1, last = -1;
    for (int p = 0; p < CELL_OCV_POINTS; p++) {
      float v = 0.0f;
      if (has_d[p] && has_c[p])
        v = (vd[p] + vc[p]) / 2.0f;
      else if (has_d[p])
        v = vd[p] + half_gap;
      else if (has_c[p])
        v = vc[p] - half_gap;
      ocv->voltage[t][p] = v;
      if (has_d[p] || has_c[p]) {
        if (first < 0)
          first = p;
        last = p;
      }
    }
    for (int p = 0; p < first; p++)
      ocv->voltage[t][p] = ocv->voltage[t][first];
    for (int p = last + 1; p < CELL_OCV_POINTS; p++)
      ocv->voltage[t][p] = ocv->voltage[t][last];
  }
  return 0;
}

void cell_bracket(float temperature, int *lo, float *w)
{
  if (temperature <= cell_temperatures[0]) {
    *lo = 0, *w = 0.0f;
    return;
  }
  for (int t = 1; t < CELL_TEMPERATURES; t++)
    if (temperature <= cell_temperatures[t]) {
      *lo = t - 1;
      *w = (temperature - cell_temperatures[t - 1]) / (float)(cell_temperatures[t] - cell_temperatures[t - 1]);
      return;
    }
  *lo = CELL_TEMPERATURES - 2, *w = 1.0f;
}

float cell_ocv(const cell_ocv_t *ocv, float soc, float temperature)
{
  float x = soc * (CELL_OCV_POINTS - 1);
  if (x < 0.0f)
    x = 0.0f;
  if (x > CELL_OCV_POINTS - 1)
    x = CELL_OCV_POINTS - 1;
  int p = (int)x;
  if (p > CELL_OCV_POINTS - 2)
    p = CELL_OCV_POINTS - 2;
  const float f = x - p;
  int lo;
  float w;
  cell_bracket(temperature, &lo, &w);
  const float a = ocv->voltage[lo][p] + f * (ocv->voltage[lo][p + 1] - ocv->voltage[lo][p]);
  const float b = ocv->voltage[lo + 1][p] + f * (ocv->voltage[lo + 1][p + 1] - ocv->voltage[lo + 1][p]);
  return a + w * (b - a);
}

float cell_ocv_slope(const cell_ocv_t *ocv, float soc, float temperature)
{
  const float h = 1.0f / (CELL_OCV_POINTS - 1);
  float lo = soc - h, hi = soc + h;
  if (lo < 0.0f)
    lo = 0.0f;
  if (hi > 1.0f)
    hi = 1.0f;
  return (cell_ocv(ocv, hi, temperature) - cell_ocv(ocv, lo, temperature)) / (hi - lo);
}

float cell_ocv_soc(const cell_ocv_t *ocv, float voltage, float temperature)
{
  // The curve rises with state of charge: bisect.
  float lo = 0.0f, hi = 1.0f;
  for (int k = 0; k < 30; k++) {
    const float mid = 0.5f * (lo + hi);
    if (cell_ocv(ocv, mid, temperature) < voltage)
      lo = mid;
    else
      hi = mid;
  }
  return 0.5f * (lo + hi);
}
