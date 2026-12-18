/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef IMU_H
#define IMU_H

#include <stdbool.h>
#include <stdint.h>

// The STWIN.box's ISM330DHCX accelerometer (and gyroscope, unused here),
// read over SPI, and the board's two LEDs. See imu.c.

#define IMU_RATE_HZ 26 // accelerometer output data rate: the sensor's nearest to the training data's 25 Hz

// Sets up the pins and the sensor: accelerometer at IMU_RATE_HZ, +-16 g.
// Returns the WHO_AM_I register (0x6B for an ISM330DHCX), and false if
// that isn't what it read.
bool imu_init(uint8_t *who_am_i);
// Waits for the next sample, then returns it in g (x, y, z, in the
// sensor's own axes).
void imu_read(float accel[3]);
// The sensor's own clock error, from its INTERNAL_FREQ_FINE register: its
// true sample rate is IMU_RATE_HZ * (1 + 0.0015 * imu_freq_fine).
extern int imu_freq_fine;
// The green and orange LEDs.
void led_green(bool on);
void led_orange(bool on);

#endif
