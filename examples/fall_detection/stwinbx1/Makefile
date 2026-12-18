# Fall detection on the STEVAL-STWINBX1 (STM32U585, Cortex-M33) with its
# ISM330DHCX accelerometer. Startup code, the clock and the console come
# from the device benchmark, tools/bench/device.
#
#   make flash         flash fall_monitor.elf: the fall detector
#   make probe-flash   flash probe.elf: checks the accelerometer
#   make monitor       print the board's console (the STLINK's virtual COM port)
#
# MODEL= names the trained model to embed (../crossval's); the
# repository's model_data.c is the one the README describes.

BENCH = ../../../tools/bench/device
CC = arm-none-eabi-gcc
CPU = -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard
CFLAGS = $(CPU) -Ofast -g -Wall -Wextra -ffunction-sections -fdata-sections -I../../.. -I$(BENCH) -I.
NANO := $(if $(wildcard $(shell $(CC) $(CPU) -print-file-name=libc_nano.a)),-specs=nano.specs -u _printf_float)
LDFLAGS = $(CPU) $(NANO) -specs=nosys.specs -Wl,--gc-sections -Wl,--no-warn-rwx-segments -L$(BENCH) -T stm32u585.ld
LDLIBS = -lm
BOARD = $(BENCH)/startup.c $(BENCH)/syscalls.c $(BENCH)/board_stwinbx1.c imu.c

PROGRAMMER ?= $(firstword $(shell command -v STM32_Programmer_CLI 2>/dev/null) \
	$(wildcard $(HOME)/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI))
SERIAL ?= $(firstword $(wildcard /dev/serial/by-id/usb-STMicroelectronics_STLINK*))

.PHONY: all flash probe-flash monitor clean

all: fall_monitor.elf probe.elf

embed_model: embed_model.c model_data.h ../../../nn.c ../../../nn.h
	cc -O2 -Wall -Wextra -I../../.. -I. embed_model.c ../../../nn.c -lm -o $@

ifdef MODEL
model_data.c: embed_model $(MODEL)
	./embed_model $(MODEL) > $@.tmp && mv $@.tmp $@
endif

fall_monitor.elf: fall_monitor.c model_data.c model_data.h ../../../nn.c ../../../nn.h $(BOARD) imu.h
	$(CC) $(CFLAGS) fall_monitor.c model_data.c ../../../nn.c $(BOARD) $(LDFLAGS) -Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@
	arm-none-eabi-size $@

probe.elf: probe.c $(BOARD) imu.h
	$(CC) $(CFLAGS) probe.c $(BOARD) $(LDFLAGS) -Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@
	arm-none-eabi-size $@

define program
	@if [ -z "$(PROGRAMMER)" ]; then echo "STM32_Programmer_CLI not found: install STM32CubeProgrammer, or set PROGRAMMER=/path/to/STM32_Programmer_CLI"; exit 1; fi
	"$(PROGRAMMER)" -c port=SWD mode=UR -w $< -v -rst
endef

flash: fall_monitor.elf
	$(program)

probe-flash: probe.elf
	$(program)

monitor:
	@if [ -z "$(SERIAL)" ]; then echo "No STLINK found in /dev/serial/by-id: plug it in, or set SERIAL=/dev/ttyACMn"; exit 1; fi
	stty -F $(SERIAL) 115200 raw -echo
	cat $(SERIAL)

clean:
	$(RM) *.elf *.map embed_model
