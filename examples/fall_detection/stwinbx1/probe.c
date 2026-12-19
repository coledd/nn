/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Checks the accelerometer: prints its ID, then each sample (x, y, z and
// magnitude, in g) and the measured sample rate once a second.

#include <math.h>
#include <stdio.h>
#include "board.h"
#include "imu.h"

int main(void)
{
  uint32_t hz = board_init();
  printf("# fall detection probe: %s\n", board_name());
  uint8_t id = 0;
  if (!imu_init(&id)) {
    printf("# ISM330DHCX not found: WHO_AM_I read 0x%02X, expected 0x6B\n", id);
    led_orange(true);
    return 1;
  }
  printf("# ISM330DHCX found (WHO_AM_I 0x%02X), accelerometer at %d Hz, +-16 g\n", id, IMU_RATE_HZ);
  printf("# INTERNAL_FREQ_FINE %d: by its trim register, the sensor's clock is %+.1f%% off nominal\n", imu_freq_fine,
         0.15 * imu_freq_fine);
  uint32_t start = board_cycles();
  for (int n = 1;; n++) {
    float a[3];
    imu_read(a);
    printf("%d %.3f %.3f %.3f %.3f\n", n, a[0], a[1], a[2], sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]));
    led_green(n & 32);
    if (n % IMU_RATE_HZ == 0) {
      uint32_t now = board_cycles();
      printf("# %.2f samples/s\n", (float)IMU_RATE_HZ * (float)hz / (float)(now - start));
      start = now;
    }
  }
}
