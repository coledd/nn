# Benchmarks nn_predict() on a microcontroller: the STEVAL-STWINBX1
# (STM32U585, Cortex-M33). See README.md.
#
#   make           build bench_stwinbx1.elf
#   make flash     build, and flash it through the STLINK-V3 (STM32CubeProgrammer)
#   make monitor   print the board's console (the STLINK's virtual COM port)
#   make qemu      run the same benchmark on QEMU's Cortex-M33: checks it
#                  works, without the board (and without timings)

CC = arm-none-eabi-gcc
CPU = -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard
# nn.c's optimization, as on the desktop (common.mk); try OPT=-Os or -O2
# to measure others.
OPT ?= -Ofast
CFLAGS = $(CPU) $(OPT) -g -Wall -Wextra -ffunction-sections -fdata-sections -I../../.. -I.
# newlib-nano, the smaller C library, if the toolchain has it (some builds
# don't); newlib otherwise. -u _printf_float: nano leaves %f out of
# printf() unless asked.
NANO := $(if $(wildcard $(shell $(CC) $(CPU) -print-file-name=libc_nano.a)),-specs=nano.specs -u _printf_float)
LDFLAGS = $(CPU) $(NANO) -specs=nosys.specs -Wl,--gc-sections -Wl,--no-warn-rwx-segments
LDLIBS = -lm

# STM32CubeProgrammer's command-line tool: from the PATH, or where its
# installer puts it.
PROGRAMMER ?= $(firstword $(shell command -v STM32_Programmer_CLI 2>/dev/null) \
	$(wildcard $(HOME)/STMicroelectronics/STM32Cube/STM32CubeProgrammer/bin/STM32_Programmer_CLI))
# The STLINK-V3's virtual COM port.
SERIAL ?= /dev/ttyACM0

COMMON = bench_device.c startup.c syscalls.c models.c ../../../nn.c
HEADERS = board.h bench_models.h ../../../nn.h

.PHONY: all flash monitor qemu clean

all: bench_stwinbx1.elf

# The models, built on the desktop with the library as it is now.
make_models: make_models.c bench_models.h ../../../nn.c ../../../nn.h
	cc -O2 -Wall -Wextra -I../../.. -I. make_models.c ../../../nn.c -lm -o $@

models.c: make_models
	./make_models make_models.tmp > $@.tmp && mv $@.tmp $@

bench_stwinbx1.elf: $(COMMON) board_stwinbx1.c $(HEADERS) stm32u585.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(COMMON) board_stwinbx1.c $(LDFLAGS) -T stm32u585.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@
	arm-none-eabi-size $@

bench_qemu.elf: $(COMMON) board_qemu.c $(HEADERS) qemu_an505.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(COMMON) board_qemu.c $(LDFLAGS) -T qemu_an505.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@

flash: bench_stwinbx1.elf
	@if [ -z "$(PROGRAMMER)" ]; then echo "STM32_Programmer_CLI not found: install STM32CubeProgrammer, or set PROGRAMMER=/path/to/STM32_Programmer_CLI"; exit 1; fi
	"$(PROGRAMMER)" -c port=SWD mode=UR -w $< -v -rst

# Raw 115200 8N1; Ctrl-C to stop. Start it before `make flash`, or press
# the board's reset button after, to see the whole run.
monitor:
	stty -F $(SERIAL) 115200 raw -echo
	cat $(SERIAL)

qemu: bench_qemu.elf
	qemu-system-arm -M mps2-an505 -nographic -semihosting -kernel $<

clean:
	$(RM) make_models models.c models.c.tmp make_models.tmp *.elf *.map
