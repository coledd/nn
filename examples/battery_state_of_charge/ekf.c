/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ekf.h"
#include <float.h>
#include <math.h>
#include <stdio.h>

static const float tau_grid[] = {2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000};
#define TAU_GRID (int)(sizeof(tau_grid) / sizeof(tau_grid[0]))

void ecm_fit(const cell_data_t *data, const cell_ocv_t *ocv, ecm_t *ecm)
{
  printf("Equivalent circuit, fitted to the training cycles:\n");
  for (int t = 0; t < CELL_TEMPERATURES; t++) {
    double best_sse = DBL_MAX;
    for (int g = 0; g < TAU_GRID; g++) {
      const double a = exp(-1.0 / tau_grid[g]);
      // Least squares for V - OCV = R0 * I + R1 * x, where x is the
      // current low-pass filtered with time constant tau.
      double sii = 0, six = 0, sxx = 0, siy = 0, sxy = 0, syy = 0;
      for (int k = 0; k < data->count; k++) {
        const cell_cycle_t *c = &data->cycle[k];
        if (c->split != CELL_TRAIN || c->ambient != cell_temperatures[t])
          continue;
        double x = 0.0;
        for (int s = 0; s < c->n; s++) {
          const double i = c->current[s];
          x = a * x + (1.0 - a) * i;
          const double y = c->voltage[s] - cell_ocv(ocv, c->soc[s], c->temperature[s]);
          sii += i * i, six += i * x, sxx += x * x;
          siy += i * y, sxy += x * y, syy += y * y;
        }
      }
      const double det = sii * sxx - six * six;
      if (det <= 0.0)
        continue;
      const double r0 = (siy * sxx - sxy * six) / det;
      const double r1 = (sxy * sii - siy * six) / det;
      const double sse = syy - 2 * (r0 * siy + r1 * sxy) + r0 * r0 * sii + 2 * r0 * r1 * six + r1 * r1 * sxx;
      if (sse < best_sse) {
        best_sse = sse;
        ecm->r0[t] = (float)r0;
        ecm->r1[t] = (float)r1;
        ecm->tau[t] = tau_grid[g];
      }
    }
    printf("  %3d degC: R0 %5.1f mohm, R1 %5.1f mohm, tau %3.0f s\n", cell_temperatures[t], 1000 * ecm->r0[t], 1000 * ecm->r1[t], ecm->tau[t]);
  }
}

void ekf_init(ekf_t *f, float soc, float soc_sd, float q_soc, float q_v1, float r)
{
  f->soc = soc;
  f->v1 = 0.0f;
  f->p[0][0] = soc_sd * soc_sd;
  f->p[0][1] = f->p[1][0] = 0.0f;
  f->p[1][1] = 0.01f * 0.01f;
  f->q_soc = q_soc;
  f->q_v1 = q_v1;
  f->r = r;
}

float ekf_step(ekf_t *f, const ecm_t *ecm, const cell_ocv_t *ocv, float voltage, float current, float temperature)
{
  int lo;
  float w;
  cell_bracket(temperature, &lo, &w);
  const float r0 = ecm->r0[lo] + w * (ecm->r0[lo + 1] - ecm->r0[lo]);
  const float r1 = ecm->r1[lo] + w * (ecm->r1[lo + 1] - ecm->r1[lo]);
  const float tau = ecm->tau[lo] + w * (ecm->tau[lo + 1] - ecm->tau[lo]);
  const float a = expf(-1.0f / tau);

  // Predict: count the charge, and relax v1.
  f->soc += current / (3600.0f * CELL_CAPACITY_AH);
  f->v1 = a * f->v1 + (1.0f - a) * r1 * current;
  // P = F P F' + Q, with F = diag(1, a).
  f->p[0][1] *= a;
  f->p[1][0] *= a;
  f->p[1][1] *= a * a;
  f->p[0][0] += f->q_soc;
  f->p[1][1] += f->q_v1;

  // Correct with the voltage: H = [dOCV/dSOC, 1].
  const float h0 = cell_ocv_slope(ocv, f->soc, temperature);
  const float predicted = cell_ocv(ocv, f->soc, temperature) + r0 * current + f->v1;
  const float ph0 = f->p[0][0] * h0 + f->p[0][1];
  const float ph1 = f->p[1][0] * h0 + f->p[1][1];
  const float s = h0 * ph0 + ph1 + f->r;
  const float k0 = ph0 / s, k1 = ph1 / s;
  const float innovation = voltage - predicted;
  f->soc += k0 * innovation;
  f->v1 += k1 * innovation;
  // P = (I - K H) P
  const float p00 = f->p[0][0] - k0 * ph0, p01 = f->p[0][1] - k0 * ph1;
  const float p10 = f->p[1][0] - k1 * ph0, p11 = f->p[1][1] - k1 * ph1;
  f->p[0][0] = p00, f->p[0][1] = p01, f->p[1][0] = p10, f->p[1][1] = p11;
  if (f->soc < 0.0f)
    f->soc = 0.0f;
  if (f->soc > 1.0f)
    f->soc = 1.0f;
  return f->soc;
}
