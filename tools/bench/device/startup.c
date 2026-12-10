/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Reset and faults, for any Cortex-M33. Only the core's own 16 vectors:
// the benchmark enables no interrupts. A fault prints the registers that
// say why, so a crash on the board can be diagnosed from its console.

#include <stdint.h>
#include "board.h"

extern uint32_t _sidata, _sdata, _edata, _sbss, _ebss, _estack;
extern void __libc_init_array(void);
extern int main(void);

#define REG(addr) (*(volatile uint32_t *)(addr))
#define SCB_CPACR REG(0xE000ED88u)

void Reset_Handler(void)
{
  // The FPU first: nn.c is built for it (-mfloat-abi=hard), and the first
  // floating-point instruction faults while it's off.
  SCB_CPACR |= 0xFu << 20; // CP10 and CP11: full access
  __asm__ volatile("dsb\n isb" ::: "memory");
  for (uint32_t *src = &_sidata, *dst = &_sdata; dst < &_edata;)
    *dst++ = *src++;
  for (uint32_t *dst = &_sbss; dst < &_ebss;)
    *dst++ = 0;
  __libc_init_array();
  board_exit(main());
}

static void put_str(const char *s)
{
  while (*s)
    board_putc(*s++);
}

static void put_hex(const char *label, uint32_t v)
{
  put_str(label);
  for (int i = 28; i >= 0; i -= 4)
    board_putc("0123456789abcdef"[(v >> i) & 0xF]);
  put_str("\r\n");
}

// Called with the stack the fault pushed its frame onto: r0-r3, r12, lr,
// pc, xpsr.
void fault_report(const uint32_t *frame)
{
  put_str("\r\nFAULT\r\n");
  put_hex("  pc    0x", frame[6]);
  put_hex("  lr    0x", frame[5]);
  put_hex("  CFSR  0x", REG(0xE000ED28u));
  put_hex("  HFSR  0x", REG(0xE000ED2Cu));
  put_hex("  MMFAR 0x", REG(0xE000ED34u));
  put_hex("  BFAR  0x", REG(0xE000ED38u));
  board_exit(1);
}

__attribute__((naked)) void Fault_Handler(void)
{
  __asm__ volatile("tst lr, #4\n"
                   "ite eq\n"
                   "mrseq r0, msp\n"
                   "mrsne r0, psp\n"
                   "b fault_report\n");
}

void Default_Handler(void)
{
  put_str("\r\nunexpected exception\r\n");
  board_exit(1);
}

__attribute__((section(".isr_vector"), used)) static void (*const vectors[16])(void) = {
    (void (*)(void))(&_estack), // initial stack pointer
    Reset_Handler,
    Default_Handler, // NMI
    Fault_Handler,   // HardFault
    Fault_Handler,   // MemManage
    Fault_Handler,   // BusFault
    Fault_Handler,   // UsageFault
    Fault_Handler,   // SecureFault
    0,
    0,
    0,
    Default_Handler, // SVCall
    Default_Handler, // DebugMonitor
    0,
    Default_Handler, // PendSV
    Default_Handler, // SysTick
};
