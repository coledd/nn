/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The STEVAL-STWINBX1 (STWIN.box): an STM32U585AII6Q, a Cortex-M33 with
// 2 MB of flash and 768 KB of contiguous SRAM (SRAM1-3), run here at its
// full 160 MHz from the PLL, with the instruction cache on, as an
// application would. The console is USART2 on PD5 (TX) and PD6 (RX),
// which solder bridges SB23 and SB24 connect to the STDC14 debug
// connector (CN4), where an STLINK-V3MINIE presents it as a virtual COM
// port: 115200 baud, 8N1.
//
// Registers are written directly, without ST's HAL, to keep the benchmark
// self-contained; addresses and bits are from the STM32U5 reference
// manual (RM0456), at their non-secure addresses, which is all there is
// with TrustZone off (TZEN = 0, as the board ships).

#include <stdbool.h>
#include "board.h"

#define REG(addr) (*(volatile uint32_t *)(addr))

// RCC
#define RCC 0x46020C00u
#define RCC_CR REG(RCC + 0x000)
#define RCC_CFGR1 REG(RCC + 0x01C)
#define RCC_CFGR2 REG(RCC + 0x020)
#define RCC_PLL1CFGR REG(RCC + 0x028)
#define RCC_PLL1DIVR REG(RCC + 0x034)
#define RCC_AHB2ENR1 REG(RCC + 0x08C)
#define RCC_AHB3ENR REG(RCC + 0x094)
#define RCC_APB1ENR1 REG(RCC + 0x09C)
#define RCC_CR_PLL1ON (1u << 24)
#define RCC_CR_PLL1RDY (1u << 25)
#define RCC_AHB2ENR1_GPIODEN (1u << 3)
#define RCC_AHB3ENR_PWREN (1u << 2)
#define RCC_APB1ENR1_USART2EN (1u << 17)

// PWR
#define PWR 0x46020800u
#define PWR_VOSR REG(PWR + 0x0C)
#define PWR_VOSR_BOOSTRDY (1u << 14)
#define PWR_VOSR_VOSRDY (1u << 15)
#define PWR_VOSR_VOS_RANGE1 (3u << 16)
#define PWR_VOSR_BOOSTEN (1u << 18)

// FLASH
#define FLASH_ACR REG(0x40022000u + 0x00)
#define FLASH_ACR_PRFTEN (1u << 8)

// ICACHE
#define ICACHE_CR REG(0x40030400u + 0x00)
#define ICACHE_SR REG(0x40030400u + 0x04)

// GPIOD
#define GPIOD 0x42020C00u
#define GPIOD_MODER REG(GPIOD + 0x00)
#define GPIOD_OSPEEDR REG(GPIOD + 0x08)
#define GPIOD_PUPDR REG(GPIOD + 0x0C)
#define GPIOD_AFRL REG(GPIOD + 0x20)

// USART2
#define USART2 0x40004400u
#define USART2_CR1 REG(USART2 + 0x00)
#define USART2_BRR REG(USART2 + 0x0C)
#define USART2_ISR REG(USART2 + 0x1C)
#define USART2_TDR REG(USART2 + 0x28)
#define USART_CR1_UE (1u << 0)
#define USART_CR1_RE (1u << 2)
#define USART_CR1_TE (1u << 3)
#define USART_ISR_TC (1u << 6)
#define USART_ISR_TXE (1u << 7)

// Cortex-M33 debug: the cycle counter
#define DEMCR REG(0xE000EDFCu)
#define DWT_CTRL REG(0xE0001000u)
#define DWT_CYCCNT REG(0xE0001004u)

#define BAUD 115200u
#define MSIS_HZ 4000000u // the reset clock
#define PLL_HZ 160000000u

static uint32_t core_hz = MSIS_HZ;
static bool cache_on;

// Waits until (reg & mask) == want, for at most about `tries` reads.
static bool wait_for(volatile uint32_t *reg, uint32_t mask, uint32_t want, uint32_t tries)
{
  while (tries--)
    if ((*reg & mask) == want)
      return true;
  return false;
}

// 160 MHz: PLL1 from MSIS (4 MHz) x 80 / 2, which needs voltage range 1
// with the EPOD booster, and 4 flash wait states. Returns false, leaving
// the core on MSIS at 4 MHz, if any step doesn't complete.
static bool clock_160mhz(void)
{
  RCC_AHB3ENR |= RCC_AHB3ENR_PWREN;
  (void)RCC_AHB3ENR;
  // PLL1's source (MSIS, /1, input range 4-8 MHz) first: it also clocks
  // the EPOD booster, through PLL1MBOOST (/1, so 4 MHz).
  RCC_PLL1CFGR = (1u << 0)     // PLL1SRC = MSIS
                 | (0u << 2)   // PLL1RGE = 4-8 MHz
                 | (0u << 8)   // PLL1M = /1
                 | (0u << 12); // PLL1MBOOST = /1
  PWR_VOSR = (PWR_VOSR & ~(3u << 16)) | PWR_VOSR_VOS_RANGE1 | PWR_VOSR_BOOSTEN;
  if (!wait_for(&PWR_VOSR, PWR_VOSR_VOSRDY | PWR_VOSR_BOOSTRDY, PWR_VOSR_VOSRDY | PWR_VOSR_BOOSTRDY, 1000000))
    return false;
  FLASH_ACR = (FLASH_ACR & ~0xFu) | 4u | FLASH_ACR_PRFTEN;
  if ((FLASH_ACR & 0xFu) != 4u)
    return false;
  RCC_PLL1DIVR = (79u << 0)    // PLL1N = 80: VCO 320 MHz
                 | (1u << 9)   // PLL1P = /2
                 | (1u << 16)  // PLL1Q = /2
                 | (1u << 24); // PLL1R = /2: 160 MHz
  RCC_PLL1CFGR |= 1u << 18;    // PLL1REN
  RCC_CR |= RCC_CR_PLL1ON;
  if (!wait_for(&RCC_CR, RCC_CR_PLL1RDY, RCC_CR_PLL1RDY, 1000000))
    return false;
  // Switch through an AHB prescaler of 2, so the current drawn doesn't
  // jump all at once, then run at full speed.
  RCC_CFGR2 = (RCC_CFGR2 & ~0xFu) | 0x8u; // HPRE = /2
  RCC_CFGR1 = (RCC_CFGR1 & ~3u) | 3u;     // SW = PLL1
  if (!wait_for(&RCC_CFGR1, 3u << 2, 3u << 2, 1000000))
    return false;
  for (volatile int i = 0; i < 200; i++)
    ;
  RCC_CFGR2 &= ~0xFu; // HPRE = /1
  core_hz = PLL_HZ;
  return true;
}

static void put_str(const char *s)
{
  while (*s)
    board_putc(*s++);
}

// USART2 at BAUD from a kernel clock of core_hz (PCLK1: the core clock,
// at reset's prescalers of 1), after anything still being sent.
static void uart_baud(void)
{
  if (USART2_CR1 & USART_CR1_UE)
    while (!(USART2_ISR & USART_ISR_TC))
      ;
  USART2_CR1 = 0;
  USART2_BRR = (core_hz + BAUD / 2) / BAUD;
  USART2_CR1 = USART_CR1_TE | USART_CR1_RE | USART_CR1_UE;
}

uint32_t board_init(void)
{
  // The console first, at the reset clock, so that if switching to the
  // PLL hangs, the last line on it says so.
  RCC_AHB2ENR1 |= RCC_AHB2ENR1_GPIODEN;
  RCC_APB1ENR1 |= RCC_APB1ENR1_USART2EN;
  (void)RCC_APB1ENR1;
  // PD5 (TX) and PD6 (RX), alternate function 7: USART2.
  GPIOD_MODER = (GPIOD_MODER & ~((3u << 10) | (3u << 12))) | (2u << 10) | (2u << 12);
  GPIOD_OSPEEDR |= (1u << 10) | (1u << 12);
  GPIOD_PUPDR = (GPIOD_PUPDR & ~(3u << 12)) | (1u << 12); // pull-up on RX
  GPIOD_AFRL = (GPIOD_AFRL & ~((0xFu << 20) | (0xFu << 24))) | (7u << 20) | (7u << 24);
  uart_baud();
  put_str("\r\n# switching to 160 MHz\r\n");
  while (!(USART2_ISR & USART_ISR_TC)) // all of it sent, before the clock changes under it
    ;
  clock_160mhz();
  uart_baud();
  // The instruction cache, which on the STM32U5 also caches data read
  // from flash -- every flash-resident model's weights.
  if (wait_for(&ICACHE_SR, 1u, 0u, 1000000)) {
    ICACHE_CR |= 1u;
    cache_on = true;
  }
  DEMCR |= 1u << 24; // TRCENA
  DWT_CYCCNT = 0;
  DWT_CTRL |= 1u;    // CYCCNTENA
  return core_hz;
}

const char *board_name(void)
{
  if (core_hz == PLL_HZ)
    return cache_on ? "STEVAL-STWINBX1 (STM32U585), 160 MHz, instruction cache on"
                    : "STEVAL-STWINBX1 (STM32U585), 160 MHz, instruction cache OFF";
  return "STEVAL-STWINBX1 (STM32U585), 4 MHz: the PLL didn't start, so timings are at the reset clock";
}

void board_putc(char c)
{
  while (!(USART2_ISR & USART_ISR_TXE))
    ;
  USART2_TDR = (uint8_t)c;
}

uint32_t board_cycles(void)
{
  return DWT_CYCCNT;
}

void board_exit(int status)
{
  (void)status;
  for (;;)
    ;
}
