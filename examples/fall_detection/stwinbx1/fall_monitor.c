/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The fall detector, running on the STWIN.box: the ISM330DHCX
// accelerometer at 26 Hz into the recurrent network trained on real
// recordings (../crossval.c), one nn_predict() per sample.
//
//   1. Boot: checks the network computes on the board what it did on the
//      desktop (model_data.h), and prints how long a prediction takes.
//   2. Calibration: the wearer stands still and upright for two seconds
//      (orange LED on). The average acceleration is "up"; every later
//      sample is rotated so that up reads +1 g on z, as in training.
//   3. Monitoring (green LED blinking): an alert once the network's output
//      has been at or above 0.5 for HOLD_SAMPLES in a row, about half a
//      second. The alert is printed and lights the orange LED for ten
//      seconds, and the network's state is reset, as it would be once the
//      alert had been handled.
//
// Every sample is printed as "t x y z p" (calibrated acceleration in g,
// and the network's output), so the console log is also a recording that
// ../replay can run on the desktop.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "board.h"
#include "imu.h"
#include "model_data.h"
#include "nn.h"

#define HOLD_SAMPLES 13           // output >= 0.5 for this many samples in a row: an alert
#define SETTLE_SAMPLES IMU_RATE_HZ // discarded after power-up: the first are stale
#define CALIBRATION_SAMPLES (2 * IMU_RATE_HZ)
#define ALERT_LED_SAMPLES (10 * IMU_RATE_HZ)

static float rotation[3][3];

// The rotation taking vector g onto +z (Rodrigues' formula).
static void set_rotation(const float g[3])
{
  float norm = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  float u[3] = {g[0] / norm, g[1] / norm, g[2] / norm};
  float ax = u[1], ay = -u[0], s = sqrtf(ax * ax + ay * ay), c = u[2];
  if (s < 1e-6f) {
    float identity[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, c < 0 ? -1.0f : 1.0f}};
    memcpy(rotation, identity, sizeof(rotation));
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
  memcpy(rotation, r, sizeof(rotation));
}

int main(void)
{
  uint32_t hz = board_init();
  printf("# fall monitor: %s\n", board_name());
  uint8_t id = 0;
  if (!imu_init(&id)) {
    printf("# ISM330DHCX not found: WHO_AM_I read 0x%02X, expected 0x6B\n", id);
    led_orange(true);
    return 1;
  }
  nn_t *nn = nn_load_model_inplace(model_data, model_size);
  if (nn == NULL) {
    printf("# couldn't load the model\n");
    led_orange(true);
    return 1;
  }
  // The same fixed sequence the desktop ran, timed.
  nn_reset_state(nn);
  float out = 0.0f;
  uint32_t cycles = 0;
  for (int t = 0; t < MODEL_CHECK_STEPS; t++) {
    float x[3];
    model_check_input(t, x);
    uint32_t start = board_cycles();
    out = nn_predict(nn, x)[0];
    cycles += board_cycles() - start;
  }
  bool ok = fabsf(out - model_check_expected) <= 1e-4f;
  printf("# model: %u bytes in flash, check %s (board %.6f, desktop %.6f), %lu cycles per prediction (%.1f us)\n",
         (unsigned)model_size, ok ? "ok" : "MISMATCH", (double)out, (double)model_check_expected,
         (unsigned long)(cycles / MODEL_CHECK_STEPS), 1e6 * (double)cycles / MODEL_CHECK_STEPS / (double)hz);
  printf("# ISM330DHCX at %d Hz (its own clock is %+.1f%% off nominal)\n", IMU_RATE_HZ, 0.15 * imu_freq_fine);

  float a[3];
  for (int t = 0; t < SETTLE_SAMPLES; t++)
    imu_read(a);
  printf("# calibrating: stand still and upright for 2 seconds\n");
  led_orange(true);
  float g[3] = {0};
  for (int t = 0; t < CALIBRATION_SAMPLES; t++) {
    imu_read(a);
    for (int k = 0; k < 3; k++)
      g[k] += a[k] / CALIBRATION_SAMPLES;
  }
  set_rotation(g);
  led_orange(false);
  printf("# up is (%.3f, %.3f, %.3f) g in the sensor's axes; monitoring\n", (double)g[0], (double)g[1], (double)g[2]);
  printf("# t x y z p\n");

  nn_reset_state(nn);
  int run = 0, alert_led = 0, alerts = 0;
  for (unsigned long t = 0;; t++) {
    imu_read(a);
    float x[3];
    for (int i = 0; i < 3; i++)
      x[i] = rotation[i][0] * a[0] + rotation[i][1] * a[1] + rotation[i][2] * a[2];
    float p = nn_predict(nn, x)[0];
    printf("%lu %.3f %.3f %.3f %.3f\n", t, (double)x[0], (double)x[1], (double)x[2], (double)p);
    run = p >= 0.5f ? run + 1 : 0;
    if (run >= HOLD_SAMPLES) {
      printf("# FALL ALERT %d at t=%lu (%.1f s)\n", ++alerts, t, (double)t / IMU_RATE_HZ);
      alert_led = ALERT_LED_SAMPLES;
      run = 0;
      nn_reset_state(nn);
    }
    if (alert_led > 0)
      alert_led--;
    led_orange(alert_led > 0);
    led_green((t / (IMU_RATE_HZ / 2)) % 2 == 0);
  }
}
