/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// QEMU's mps2-an505, a Cortex-M33, for running the device benchmark
// without the board: `make qemu`. It prints through semihosting and exits
// back to QEMU when done. QEMU doesn't count cycles, so it shows only
// that the firmware starts, loads every model from flash and from RAM,
// and predicts what the desktop does -- not how fast.

#include <stdint.h>
#include "board.h"

// Semihosting: an operation number in r0, its argument in r1.
static int semihost(int op, const void *arg)
{
  register int r0 __asm__("r0") = op;
  register const void *r1 __asm__("r1") = arg;
  __asm__ volatile("bkpt 0xab" : "+r"(r0) : "r"(r1) : "memory");
  return r0;
}

#define SYS_WRITEC 0x03
#define SYS_EXIT 0x18
#define ADP_STOPPED_APPLICATION_EXIT 0x20026

uint32_t board_init(void)
{
  return 0;
}

const char *board_name(void)
{
  return "QEMU mps2-an505 (Cortex-M33), no cycle counter";
}

void board_putc(char c)
{
  semihost(SYS_WRITEC, &c);
}

uint32_t board_cycles(void)
{
  return 0;
}

void board_exit(int status)
{
  // On 32-bit Arm, SYS_EXIT takes the reason itself, not a block; QEMU
  // exits 0 for ADP_Stopped_ApplicationExit, and 1 for anything else.
  semihost(SYS_EXIT, (const void *)(uintptr_t)(status == 0 ? ADP_STOPPED_APPLICATION_EXIT : 0x20023));
  for (;;)
    ;
}
