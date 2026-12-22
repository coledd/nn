/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The fall detector, running on the STWIN.box: the ISM330DHCX
// accelerometer, resampled to the 25 Hz the network was trained at, into
// the recurrent network trained on real recordings (../crossval.c), one
// nn_predict() per sample.
//
//   1. Boot: checks the network computes on the board what it did on the
//      desktop (model_data.h), and prints how long a prediction takes. If
//      it doesn't, it stops there, orange LED on.
//   2. Calibration: the wearer stands still and upright for two seconds
//      (orange LED on). The average acceleration is "up"; every later
//      sample is rotated so that up reads +1 g on z, as in training. The
//      same samples, timed by the cycle counter, give the sensor's real
//      rate: set to 26 Hz, it can be ten percent off. Two seconds that
//      don't average about 1 g, or that moved, are retried after the
//      orange LED blinks for a second: "up" taken from them would turn
//      every later sample wrongly, for as long as the device is worn.
//   3. Resampling: from that rate to MODEL_RATE_HZ, by linear
//      interpolation between the two samples either side, so the network
//      sees movement at the speed it learned it.
//   4. Monitoring (green LED blinking): an alert once the network's output
//      has been at or above 0.5 for HOLD_SAMPLES in a row, about half a
//      second. The alert is printed and lights the orange LED for ten
//      seconds, and the network's state is reset, as it would be once the
//      alert had been handled.
//
// Every resampled sample is printed as "t x y z p" (calibrated
// acceleration in g, and the network's output), so the console log is
// also a 25 Hz recording that ../replay can run on the desktop.

#include <math.h>
#include <stdio.h>
#include <string.h>
#include "board.h"
#include "imu.h"
#include "model_data.h"
#include "nn.h"

#define MODEL_RATE_HZ 25          // the training recordings' rate
#define HOLD_SAMPLES 13           // output >= 0.5 for this many samples in a row (0.52 s): an alert
#define SETTLE_SAMPLES IMU_RATE_HZ // discarded after power-up: the first are stale
#define CALIBRATION_SAMPLES (2 * IMU_RATE_HZ)
#define ALERT_LED_SAMPLES (10 * MODEL_RATE_HZ)
// Calibration is accepted only if the average acceleration's length is
// within CALIBRATION_G of 1 g (this board's sensor reads 0.96-1.05 g at
// rest, depending on which way up it is), and the samples' spread about
// it, the root of the three axes' variances summed, is at most
// CALIBRATION_STILL_G: lying still, it's under 0.01 g; walking, tenths.
#define CALIBRATION_G 0.15f
#define CALIBRATION_STILL_G 0.05f

static float rotation[3][3];

// The rotation taking vector g onto +z (Rodrigues' formula).
static void set_rotation(const float g[3])
{
  float norm = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  float u[3] = {g[0] / norm, g[1] / norm, g[2] / norm};
  float ax = u[1], ay = -u[0], s = sqrtf(ax * ax + ay * ay), c = u[2];
  if (s < 1e-6f) {
    // Already up, or exactly upside down: half a turn about x.
    const float f = c < 0 ? -1.0f : 1.0f;
    float identity[3][3] = {{1, 0, 0}, {0, f, 0}, {0, 0, f}};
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
  if (!ok) {
    // A model that doesn't compute what it was trained to can't be
    // trusted to detect anything.
    printf("# stopped: the model doesn't compute here what it did on the desktop\n");
    led_orange(true);
    return 1;
  }
  printf("# ISM330DHCX set to %d Hz (its trim register says %+.1f%% off)\n", IMU_RATE_HZ, 0.15 * imu_freq_fine);

  float a[3];
  for (int t = 0; t < SETTLE_SAMPLES; t++)
    imu_read(a);
  // The calibration samples also time the sensor against the cycle
  // counter: its real rate can be several percent off what it was set to.
  float g[3];
  double rate;
  for (;;) {
    printf("# calibrating: stand still and upright for 2 seconds\n");
    led_orange(true);
    float sum[3] = {0}, sum2[3] = {0};
    uint32_t first = 0;
    for (int t = 0; t < CALIBRATION_SAMPLES; t++) {
      imu_read(a);
      if (t == 0)
        first = board_cycles();
      for (int k = 0; k < 3; k++) {
        sum[k] += a[k];
        sum2[k] += a[k] * a[k];
      }
    }
    rate = (double)(CALIBRATION_SAMPLES - 1) * (double)hz / (double)(board_cycles() - first);
    float spread2 = 0.0f;
    for (int k = 0; k < 3; k++) {
      g[k] = sum[k] / CALIBRATION_SAMPLES;
      spread2 += fmaxf(sum2[k] / CALIBRATION_SAMPLES - g[k] * g[k], 0.0f);
    }
    float length = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), spread = sqrtf(spread2);
    if (fabsf(length - 1.0f) <= CALIBRATION_G && spread <= CALIBRATION_STILL_G)
      break;
    printf("# calibration rejected: averaged %.3f g, spread %.3f g (want 1 +- %.2f g, at most %.2f g); again\n",
           (double)length, (double)spread, (double)CALIBRATION_G, (double)CALIBRATION_STILL_G);
    for (int t = 0; t < IMU_RATE_HZ; t++) {
      imu_read(a);
      led_orange((t / (IMU_RATE_HZ / 8)) % 2 == 0);
    }
  }
  set_rotation(g);
  led_orange(false);
  printf("# measured %.2f samples/s (%+.1f%%); resampling to %d\n", rate, 100.0 * (rate / IMU_RATE_HZ - 1.0),
         MODEL_RATE_HZ);
  if (!(rate > 0.5 * IMU_RATE_HZ && rate < 2.0 * IMU_RATE_HZ)) {
    printf("# that can't be right; using the nominal %d\n", IMU_RATE_HZ);
    rate = IMU_RATE_HZ;
  }
  // Sensor samples per resampled one.
  const float step = (float)(rate / MODEL_RATE_HZ);
  printf("# up is (%.3f, %.3f, %.3f) g in the sensor's axes; monitoring\n", (double)g[0], (double)g[1], (double)g[2]);
  printf("# t x y z p\n");

  nn_reset_state(nn);
  int run = 0, alert_led = 0, alerts = 0;
  // The resampler: prev and cur are consecutive sensor samples, and the
  // next resampled one falls at pos between them (0 at prev, 1 at cur).
  float prev[3], cur[3];
  imu_read(prev);
  float pos = 0.0f;
  for (unsigned long t = 0;;) {
    imu_read(cur);
    for (; pos < 1.0f; pos += step, t++) {
      float r[3], x[3];
      for (int i = 0; i < 3; i++)
        r[i] = prev[i] + (cur[i] - prev[i]) * pos;
      for (int i = 0; i < 3; i++)
        x[i] = rotation[i][0] * r[0] + rotation[i][1] * r[1] + rotation[i][2] * r[2];
      float p = nn_predict(nn, x)[0];
      printf("%lu %.3f %.3f %.3f %.3f\n", t, (double)x[0], (double)x[1], (double)x[2], (double)p);
      run = p >= 0.5f ? run + 1 : 0;
      if (run >= HOLD_SAMPLES) {
        printf("# FALL ALERT %d at t=%lu (%.1f s)\n", ++alerts, t, (double)t / MODEL_RATE_HZ);
        alert_led = ALERT_LED_SAMPLES;
        run = 0;
        nn_reset_state(nn);
      }
      if (alert_led > 0)
        alert_led--;
      led_orange(alert_led > 0);
      led_green((t / (MODEL_RATE_HZ / 2)) % 2 == 0);
    }
    pos -= 1.0f;
    memcpy(prev, cur, sizeof(prev));
  }
}
