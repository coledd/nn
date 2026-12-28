/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Loads the LG 18650HG2 drive-cycle recordings (McMaster University,
// Kollmeyer et al., 2020; CC BY 4.0, see README.md) and resamples them to
// one sample a second, the rate a battery-management chip would run its
// state-of-charge estimate at.
//
// Each drive cycle starts from a full charge, so its state of charge is
// known exactly from the tester's amp-hour counter: SOC = 1 + Ah / 3, with
// Ah negative while discharging and 3 Ah the cell's nominal capacity, as
// the dataset's authors define it. That's the label. The inputs are what a
// battery-management chip measures: terminal voltage, current and the
// cell's case temperature.
//
// The split is by drive cycle. The eight mixed cycles (random mixes of the
// four standard ones) train, Mixed2 of each temperature validates, and the
// four standard cycles (UDDS, HWFET, LA92, US06) test, so the network is
// never tested on a cycle it trained on. A recording is left out if it
// discharged less than CELL_MIN_DISCHARGE_AH, or if the cell's mean
// temperature was more than CELL_MAX_TEMPERATURE_ERROR from the chamber's
// set point: the dataset's 25 degC HWFET recording has no current at all,
// and its 40 degC Mixed4-8 ran with the chamber at room temperature for a
// fifth of an amp-hour.

#ifndef CELL_DATA_H
#define CELL_DATA_H

#define CELL_CAPACITY_AH 3.0f          // nominal, as the dataset's authors use
#define CELL_TEMPERATURES 6
#define CELL_MIN_DISCHARGE_AH 0.5f
#define CELL_MAX_TEMPERATURE_ERROR 8.0f // degC

extern const int cell_temperatures[CELL_TEMPERATURES]; // -20, -10, 0, 10, 25, 40

typedef enum { CELL_TRAIN, CELL_VALIDATION, CELL_TEST } cell_split_t;

typedef struct {
  char name[16];    // "UDDS", "Mixed3", ...
  int ambient;      // chamber set point, degC
  cell_split_t split;
  int n;            // seconds
  float *voltage;   // V
  float *current;   // A, negative discharging
  float *temperature; // degC, cell case
  float *soc;       // 0..1, at the end of each second
} cell_cycle_t;

typedef struct {
  int count;
  cell_cycle_t *cycle;
} cell_data_t;

// Loads every usable drive cycle under `dir`: the dataset's top folder, its
// LG_HG2_Original_Dataset_McMasterUniversity_Jan_2020 folder, or the folder
// holding the per-temperature folders (n20degC ... 40degC). Prints one line
// per recording left out. Returns 0, or -1 with a message on stderr.
int cell_data_load(const char *dir, cell_data_t *data);
void cell_data_free(cell_data_t *data);

// The open-circuit voltage curve, for the baselines: each temperature's
// C/20 discharge and charge (slow enough that the cell is nearly at rest),
// averaged at each state of charge, which cancels most of the voltage
// drop across the cell's resistance. Tabulated at CELL_OCV_POINTS states
// of charge from 0 to 1; held flat beyond what the test covered.
#define CELL_OCV_POINTS 101
typedef struct {
  float voltage[CELL_TEMPERATURES][CELL_OCV_POINTS];
} cell_ocv_t;

int cell_ocv_load(const char *dir, cell_ocv_t *ocv);
// The two tabulated temperatures around `temperature` (*lo and *lo + 1),
// and the weight of the upper one; held at the ends outside -20..40 degC.
void cell_bracket(float temperature, int *lo, float *w);
// Interpolated in state of charge and in temperature (held flat outside
// -20..40 degC).
float cell_ocv(const cell_ocv_t *ocv, float soc, float temperature);
// Its slope, dV/dSOC.
float cell_ocv_slope(const cell_ocv_t *ocv, float soc, float temperature);
// The inverse: the state of charge whose open-circuit voltage is `voltage`.
float cell_ocv_soc(const cell_ocv_t *ocv, float voltage, float temperature);

#endif
