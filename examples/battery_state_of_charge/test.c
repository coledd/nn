/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Example: testing the state-of-charge estimator against the methods a
// battery-management chip uses today, on drive cycles none of them was
// fitted to (the four standard cycles at each temperature, cell_data.h).
//
// Four estimators see the same measurements, one second at a time:
//
//   network   soc_estimator.h, the GRU train.c trained
//   EKF       an extended Kalman filter on a one-RC equivalent circuit
//             (ekf.h), fitted to the training cycles
//   coulomb   coulomb counting: the starting estimate plus the measured
//             current, integrated
//   OCV       the open-circuit-voltage curve, inverted at the measured
//             voltage
//
// under three conditions:
//
//   lab       the tester's own measurements (0.1% accurate) from full
//             charge. Coulomb counting with them is the label itself.
//   field A   a current sensor with a fixed offset and gain error, drawn
//             for each run (uniform within --offset and --gain), starting
//             from rest at full charge
//   field B   the same sensors, with the estimator joining the cycle
//             partway through (10-60% of the way), as after a reset: the
//             network with its memory cleared, the others starting from
//             the OCV curve at the first voltage they see
//
// Coulomb counting and the EKF start from the OCV curve at the first
// voltage, which at rest after a full charge is right. The EKF's noise
// levels are chosen for each condition on the validation cycles, run the
// same way.

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cell_data.h"
#include "ekf.h"
#include "example_seed.h"
#include "nn.h"
#include "soc_estimator.h"

#define DEFAULT_DRAWS 10
#define DEFAULT_OFFSET_MA 50.0f
#define DEFAULT_GAIN_PERCENT 1.0f
#define JOIN_FROM 0.1f // field B joins 10-60% of the way through a cycle
#define JOIN_SPAN 0.5f
#define CONVERGED 0.03f // field B: "converged" once within 3% for the rest of the cycle

enum { NETWORK, EKF, COULOMB, OCV, METHODS };
static const char *const method_names[METHODS] = {"network", "EKF", "coulomb", "OCV"};
enum { LAB, FIELD_A, FIELD_B, CONDITIONS };
static const char *const condition_names[CONDITIONS] = {"lab", "field A", "field B"};

typedef struct {
  float offset, gain; // current sensor: measured = true * (1 + gain) + offset
  int start;          // first second the estimator sees
} run_t;

typedef struct {
  double se;
  long n;
  float worst_end;
  // field B: seconds from joining to within CONVERGED for good
  int converged, never;
  float *convergence;
} score_t;

static cell_data_t data;
static cell_ocv_t ocv;
static ecm_t ecm;
static int draws = DEFAULT_DRAWS; // runs drawn per cycle and condition
static int use_draws;            // of them, how many score_split() runs
static float offset_limit = DEFAULT_OFFSET_MA / 1000.0f, gain_limit = DEFAULT_GAIN_PERCENT / 100.0f;
static FILE *trace;

static float uniform(void)
{
  return 2.0f * (float)rand() / (float)RAND_MAX - 1.0f;
}

// The runs of each cycle under each condition, drawn once, so that every
// estimator sees the same ones.
static run_t *runs[CONDITIONS];

static void draw_runs(void)
{
  for (int c = 0; c < CONDITIONS; c++) {
    runs[c] = calloc((size_t)data.count * draws, sizeof(run_t));
    for (int k = 0; k < data.count; k++)
      for (int r = 0; r < draws; r++) {
        run_t *run = &runs[c][k * draws + r];
        if (c != LAB) {
          run->offset = offset_limit * uniform();
          run->gain = gain_limit * uniform();
        }
        if (c == FIELD_B)
          run->start = (int)(data.cycle[k].n * (JOIN_FROM + JOIN_SPAN * (0.5f + 0.5f * uniform())));
      }
  }
}

typedef struct {
  float q_soc, r;
} ekf_noise_t;

// Runs one estimator over one run of one cycle; adds to *score, and to the
// trace if asked.
static void run_cycle(int method, nn_t *nn, ekf_noise_t noise, const cell_cycle_t *c, const run_t *run, score_t *score, int condition)
{
  const int s0 = run->start;
  const float first = cell_ocv_soc(&ocv, c->voltage[s0], c->temperature[s0]);
  soc_estimator_t net;
  ekf_t f;
  if (method == NETWORK)
    soc_estimator_init(&net, nn);
  if (method == EKF)
    ekf_init(&f, first, condition == FIELD_B ? 0.3f : 0.02f, noise.q_soc, 1e-8f, noise.r);
  float counted = first, error = 0.0f;
  int last_bad = s0 - 1;
  for (int s = s0; s < c->n; s++) {
    const float current = c->current[s] * (1.0f + run->gain) + run->offset;
    float soc;
    switch (method) {
    case NETWORK:
      soc = soc_estimator_step(&net, c->voltage[s], current, c->temperature[s]);
      break;
    case EKF:
      soc = ekf_step(&f, &ecm, &ocv, c->voltage[s], current, c->temperature[s]);
      break;
    case COULOMB:
      if (s > s0)
        counted += current / (3600.0f * CELL_CAPACITY_AH);
      soc = counted;
      break;
    default:
      soc = cell_ocv_soc(&ocv, c->voltage[s], c->temperature[s]);
      break;
    }
    error = soc - c->soc[s];
    score->se += (double)error * error;
    score->n++;
    if (fabsf(error) > CONVERGED)
      last_bad = s;
    if (trace)
      fprintf(trace, "%s,%s,%d,%s,%d,%.4f,%.4f\n", condition_names[condition], method_names[method], c->ambient, c->name, s, c->soc[s], soc);
  }
  if (fabsf(error) > score->worst_end)
    score->worst_end = fabsf(error);
  if (score->convergence) {
    if (last_bad == c->n - 1)
      score->never++;
    else
      score->convergence[score->converged++] = (float)(last_bad + 1 - s0);
  }
}

static void score_split(int method, nn_t *nn, ekf_noise_t noise, int condition, cell_split_t split, int ambient, score_t *score)
{
  for (int k = 0; k < data.count; k++) {
    const cell_cycle_t *c = &data.cycle[k];
    if (c->split != split || (ambient != INT32_MIN && c->ambient != ambient))
      continue;
    for (int r = 0; r < use_draws; r++) {
      run_cycle(method, nn, noise, c, &runs[condition][k * draws + r], score, condition);
      if (condition == LAB)
        break; // nothing is drawn in the lab
    }
  }
}

static float rmse(const score_t *s)
{
  return s->n ? (float)sqrt(s->se / s->n) : 0.0f;
}

static int compare_floats(const void *a, const void *b)
{
  const float x = *(const float *)a, y = *(const float *)b;
  return (x > y) - (x < y);
}

// The EKF's noise levels for a condition: the pair, of a grid, with the
// lowest RMSE on the validation cycles run under it.
static ekf_noise_t tune_ekf(int condition)
{
  static const float q_grid[] = {1e-12f, 1e-11f, 1e-10f, 1e-9f, 1e-8f};
  static const float r_grid[] = {1e-4f, 1e-3f, 1e-2f, 1e-1f};
  ekf_noise_t best = {q_grid[0], r_grid[0]};
  float best_rmse = FLT_MAX;
  for (size_t i = 0; i < sizeof q_grid / sizeof q_grid[0]; i++)
    for (size_t j = 0; j < sizeof r_grid / sizeof r_grid[0]; j++) {
      score_t s = {0};
      const ekf_noise_t noise = {q_grid[i], r_grid[j]};
      score_split(EKF, NULL, noise, condition, CELL_VALIDATION, INT32_MIN, &s);
      if (rmse(&s) < best_rmse) {
        best_rmse = rmse(&s);
        best = noise;
      }
    }
  return best;
}

int main(int argc, char *argv[])
{
  int arg = 1;
  const char *trace_path = NULL;
  while (arg + 1 < argc && strncmp(argv[arg], "--", 2) == 0) {
    if (strcmp(argv[arg], "--draws") == 0)
      draws = atoi(argv[arg + 1]);
    else if (strcmp(argv[arg], "--offset") == 0)
      offset_limit = strtof(argv[arg + 1], NULL) / 1000.0f;
    else if (strcmp(argv[arg], "--gain") == 0)
      gain_limit = strtof(argv[arg + 1], NULL) / 100.0f;
    else if (strcmp(argv[arg], "--trace") == 0)
      trace_path = argv[arg + 1];
    else
      break;
    arg += 2;
  }
  if (argc - arg != 2 || draws < 1) {
    printf("Usage: %s [--draws N] [--offset MA] [--gain PERCENT] [--trace FILE] <model> <data-dir>\n", argv[0]);
    printf("  --draws N       : field runs per test cycle (default %d)\n", DEFAULT_DRAWS);
    printf("  --offset MA     : current-sensor offset, drawn within +-MA milliamps (default %.0f)\n", DEFAULT_OFFSET_MA);
    printf("  --gain PERCENT  : current-sensor gain error, drawn within +-PERCENT (default %.0f)\n", DEFAULT_GAIN_PERCENT);
    printf("  --trace FILE    : write every estimate of the first run of each test cycle (CSV)\n");
    printf("  <model>         : a model saved by train\n");
    printf("  <data-dir>      : the LG 18650HG2 dataset, extracted (see README.md)\n");
    return 1;
  }
  example_seed();
  nn_t *nn = nn_load_model(argv[arg]);
  if (nn == NULL || nn->width[0] != SOC_INPUTS) {
    fprintf(stderr, "Error: %s isn't a state-of-charge estimator saved by train.\n", argv[arg]);
    return 1;
  }
  if (cell_data_load(argv[arg + 1], &data) != 0 || cell_ocv_load(argv[arg + 1], &ocv) != 0)
    return 1;
  ecm_fit(&data, &ocv, &ecm);
  draw_runs();
  use_draws = draws;
  printf("Field current sensor: offset within +-%.0f mA, gain within +-%.1f%%, %d draws per cycle.\n", 1000.0f * offset_limit, 100.0f * gain_limit, draws);

  ekf_noise_t noise[CONDITIONS];
  printf("EKF noise, chosen on the validation cycles:");
  for (int c = 0; c < CONDITIONS; c++) {
    noise[c] = tune_ekf(c);
    printf(" %s q %.0e r %.0e%s", condition_names[c], noise[c].q_soc, noise[c].r, c + 1 < CONDITIONS ? "," : ".\n");
  }

  if (trace_path) {
    trace = fopen(trace_path, "w");
    if (trace == NULL) {
      fprintf(stderr, "Error: could not write %s.\n", trace_path);
      return 1;
    }
    fprintf(trace, "condition,method,ambient,cycle,second,soc,estimate\n");
    use_draws = 1;
    for (int c = 0; c < CONDITIONS; c++)
      for (int m = 0; m < METHODS; m++) {
        score_t s = {0};
        score_split(m, nn, noise[c], c, CELL_TEST, INT32_MIN, &s);
      }
    use_draws = draws;
    fclose(trace);
    trace = NULL;
  }

  // The test cycles, all temperatures.
  printf("\nState-of-charge error on the test cycles (UDDS, HWFET, LA92, US06 at each temperature):\n");
  printf("RMSE over every second, and the worst error at the end of a cycle.\n");
  printf("%-10s", "");
  for (int c = 0; c < CONDITIONS; c++)
    printf("  %-21s", condition_names[c]);
  printf("\n");
  score_t join[METHODS] = {0};
  for (int m = 0; m < METHODS; m++) {
    printf("%-10s", method_names[m]);
    for (int c = 0; c < CONDITIONS; c++) {
      score_t s = {0};
      if (c == FIELD_B) {
        s.convergence = malloc((size_t)data.count * draws * sizeof(float));
      }
      score_split(m, nn, noise[c], c, CELL_TEST, INT32_MIN, &s);
      printf("  %5.2f%%, end %5.2f%%   ", 100.0f * rmse(&s), 100.0f * s.worst_end);
      if (c == FIELD_B)
        join[m] = s;
    }
    printf("\n");
  }

  printf("\nField B, time from joining until within %.0f%% for the rest of the cycle:\n", 100.0f * CONVERGED);
  for (int m = 0; m < METHODS; m++) {
    score_t *s = &join[m];
    printf("  %-8s", method_names[m]);
    if (s->converged) {
      qsort(s->convergence, (size_t)s->converged, sizeof(float), compare_floats);
      printf(" median %5.0f s, slowest %5.0f s", s->convergence[s->converged / 2], s->convergence[s->converged - 1]);
    }
    printf("; never on %d of %d runs\n", s->never, s->converged + s->never);
    free(s->convergence);
  }

  printf("\nBy temperature, field A RMSE (network / EKF / coulomb):\n");
  for (int t = 0; t < CELL_TEMPERATURES; t++) {
    printf("  %3d degC:", cell_temperatures[t]);
    for (int m = 0; m < OCV; m++) {
      score_t s = {0};
      score_split(m, nn, noise[FIELD_A], FIELD_A, CELL_TEST, cell_temperatures[t], &s);
      printf(" %5.2f%%", 100.0f * rmse(&s));
    }
    printf("\n");
  }

  nn_free(nn);
  cell_data_free(&data);
  for (int c = 0; c < CONDITIONS; c++)
    free(runs[c]);
  return 0;
}
