/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The matrix loops.c times dot products over: as wide as the MNIST
// models' first layer, and big enough (100 KB as floats) not to fit in
// the STM32U5's 8 KB instruction cache, which sits on the bus the core
// reads flash over, data included.

#ifndef LOOPS_H
#define LOOPS_H

#include <stdint.h>

#define LOOP_INPUTS 784 // a multiple of 8: the unrolled loops don't handle a tail
#define LOOP_ROWS 32

extern const float loop_weights_float[LOOP_ROWS * LOOP_INPUTS];
extern const int8_t loop_weights_int8[LOOP_ROWS * LOOP_INPUTS];

#endif
