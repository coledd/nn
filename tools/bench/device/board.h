/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// What the device benchmark needs from a board: a clock, a way to print,
// and a cycle counter. board_stwinbx1.c is the STEVAL-STWINBX1;
// board_qemu.c is QEMU's mps2-an505, a Cortex-M33 with no cycle counter,
// for checking the firmware runs without the board.

#ifndef BOARD_H
#define BOARD_H

#include <stdint.h>

// Sets up the clocks, cycle counter, and console. Returns the core clock
// in Hz, or 0 if unknown.
uint32_t board_init(void);
// A short description of the board and how it's clocked.
const char *board_name(void);
// Writes one character to the console.
void board_putc(char c);
// The cycle counter, or 0 on a board without one.
uint32_t board_cycles(void);
// Ends the run: returns to QEMU, or waits forever on a board.
void board_exit(int status);

#endif
