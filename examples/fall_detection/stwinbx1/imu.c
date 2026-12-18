/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// The STWIN.box's ISM330DHCX, on the board's SPI2 bus, which it shares
// with the IIS2DLPC, IIS3DWB and IIS2ICLX: SCK on PI1, MOSI on PI3, MISO
// on PD3, and a chip select per sensor (ISM330DHCX PH15, IIS2DLPC PH6,
// IIS3DWB PF12, IIS2ICLX PI7), all of which are held high except while
// talking to this one. Pins and SPI mode (3: clock idle high, data
// sampled on the rising edge) are from ST's board support package for
// the STWIN.box (fp-sns-datalog2, Drivers/BSP/STWIN.box).
//
// The bus is driven by toggling the pins directly rather than with the
// SPI peripheral: 52 samples a second of 7 bytes each is nothing, and it
// keeps this file to GPIO registers alone. Register addresses and bits
// are from the STM32U5 reference manual (RM0456) and the ISM330DHCX
// datasheet.

#include "imu.h"

#define REG(addr) (*(volatile uint32_t *)(addr))
#define RCC_AHB2ENR1 REG(0x46020C00u + 0x08C)
#define GPIO(port) (0x42020000u + 0x400u * (uint32_t)((port) - 'A'))
#define MODER(port) REG(GPIO(port) + 0x00)
#define OSPEEDR(port) REG(GPIO(port) + 0x08)
#define PUPDR(port) REG(GPIO(port) + 0x0C)
#define IDR(port) REG(GPIO(port) + 0x10)
#define BSRR(port) REG(GPIO(port) + 0x18)

#define SET(port, pin) (BSRR(port) = 1u << (pin))
#define CLEAR(port, pin) (BSRR(port) = 1u << ((pin) + 16))

// ISM330DHCX registers
#define WHO_AM_I 0x0F
#define CTRL1_XL 0x10
#define CTRL3_C 0x12
#define CTRL4_C 0x13
#define STATUS_REG 0x1E
#define OUTX_L_A 0x28
#define ISM330DHCX_ID 0x6B

static void output(char port, int pin, bool high)
{
  RCC_AHB2ENR1 |= 1u << (port - 'A');
  (void)RCC_AHB2ENR1;
  if (high)
    SET(port, pin);
  else
    CLEAR(port, pin);
  MODER(port) = (MODER(port) & ~(3u << (2 * pin))) | (1u << (2 * pin));
  OSPEEDR(port) |= 1u << (2 * pin); // medium speed
}

static void input(char port, int pin)
{
  RCC_AHB2ENR1 |= 1u << (port - 'A');
  (void)RCC_AHB2ENR1;
  MODER(port) &= ~(3u << (2 * pin));
  PUPDR(port) &= ~(3u << (2 * pin));
}

// A few cycles at 160 MHz between edges keeps the clock well under the
// sensor's 10 MHz limit.
static void spi_delay(void)
{
  for (volatile int i = 0; i < 8; i++)
    ;
}

static uint8_t spi_byte(uint8_t out)
{
  uint8_t in = 0;
  for (int bit = 7; bit >= 0; bit--) {
    CLEAR('I', 1); // SCK falls: put the bit out
    if (out & (1u << bit))
      SET('I', 3);
    else
      CLEAR('I', 3);
    spi_delay();
    SET('I', 1); // SCK rises: both ends sample
    in = (uint8_t)(in << 1 | ((IDR('D') >> 3) & 1u));
    spi_delay();
  }
  return in;
}

static void write_reg(uint8_t reg, uint8_t value)
{
  CLEAR('H', 15);
  spi_byte(reg);
  spi_byte(value);
  SET('H', 15);
  spi_delay();
}

static void read_regs(uint8_t reg, uint8_t *data, int n)
{
  CLEAR('H', 15);
  spi_byte(reg | 0x80u);
  for (int i = 0; i < n; i++)
    data[i] = spi_byte(0);
  SET('H', 15);
  spi_delay();
}

int imu_freq_fine;

bool imu_init(uint8_t *who_am_i)
{
  // Every chip select on the bus high (deselected) before the clock moves.
  output('H', 15, true);
  output('H', 6, true);
  output('F', 12, true);
  output('I', 7, true);
  output('I', 1, true); // SCK idles high
  output('I', 3, true);
  input('D', 3);
  output('H', 12, false); // LEDs
  output('H', 10, false);
  for (volatile int i = 0; i < 100000; i++) // the sensor's boot time, generously
    ;

  write_reg(CTRL4_C, 0x04); // I2C_disable: this is an SPI bus
  read_regs(WHO_AM_I, who_am_i, 1);
  if (*who_am_i != ISM330DHCX_ID)
    return false;
  uint8_t fine;
  read_regs(0x63, &fine, 1); // INTERNAL_FREQ_FINE
  imu_freq_fine = (int8_t)fine;
  write_reg(CTRL3_C, 0x44);           // BDU (the 2 bytes of a sample come from one sample), IF_INC
  write_reg(CTRL1_XL, (2u << 4) | (1u << 2)); // ODR_XL = 26 Hz, FS_XL = +-16 g
  return true;
}

void imu_read(float accel[3])
{
  uint8_t status;
  do
    read_regs(STATUS_REG, &status, 1);
  while (!(status & 1u)); // XLDA: a new accelerometer sample
  uint8_t raw[6];
  read_regs(OUTX_L_A, raw, 6);
  for (int axis = 0; axis < 3; axis++) {
    int16_t value = (int16_t)(raw[2 * axis] | raw[2 * axis + 1] << 8);
    accel[axis] = (float)value * 0.000488f; // 0.488 mg per LSB at +-16 g
  }
}

void led_green(bool on)
{
  if (on)
    SET('H', 12);
  else
    CLEAR('H', 12);
}

void led_orange(bool on)
{
  if (on)
    SET('H', 10);
  else
    CLEAR('H', 10);
}
