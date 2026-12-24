# Benchmarks nn_predict() on a microcontroller: the STEVAL-STWINBX1
# (STM32U585, Cortex-M33). See README.md.
#
#   make           build bench_stwinbx1.elf
#   make flash     build, and flash it through the STLINK-V3 (STM32CubeProgrammer)
#   make monitor   print the board's console (the STLINK's virtual COM port)
#   make qemu      run the same benchmark on QEMU's Cortex-M33: checks it
#                  works, without the board (and without timings)
#   make flash-loops, make qemu-loops
#                  the same for loops.c: one dot product's inner loop,
#                  written several ways, in cycles per weight
#   make flash-examples
#                  times the examples' own trained models (bench_examples.c),
#                  from an example_models.c that make_example_models writes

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
# The STLINK's virtual COM port, by its stable name under
# /dev/serial/by-id: a /dev/ttyACM number depends on the order USB
# devices were plugged in, and may be another device's port. Empty if no
# STLINK is plugged in; set SERIAL= to name one.
SERIAL ?= $(firstword $(wildcard /dev/serial/by-id/usb-STMicroelectronics_STLINK*))

COMMON = bench_device.c startup.c syscalls.c models.c ../../../nn.c
HEADERS = board.h bench_models.h ../../../nn.h

.PHONY: all flash flash-loops flash-examples monitor qemu qemu-loops clean

all: bench_stwinbx1.elf loops_stwinbx1.elf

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

# loops.c's weights, as constants in flash.
make_loop_data: make_loop_data.c loops.h
	cc -O2 -Wall -Wextra -I. make_loop_data.c -o $@

loop_data.c: make_loop_data
	./make_loop_data > $@.tmp && mv $@.tmp $@

LOOPS = loops.c loop_data.c startup.c syscalls.c

loops_stwinbx1.elf: $(LOOPS) board_stwinbx1.c board.h loops.h stm32u585.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(LOOPS) board_stwinbx1.c $(LDFLAGS) -T stm32u585.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@

loops_qemu.elf: $(LOOPS) board_qemu.c board.h loops.h qemu_an505.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(LOOPS) board_qemu.c $(LDFLAGS) -T qemu_an505.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@

# The examples' trained models: example_models.c comes from
#   ./make_example_models NAME MODEL.inplace TEST.csv ROWS FRAME_INPUTS FRAMES ... > example_models.c
make_example_models: make_example_models.c example_models.h ../../../nn.c ../../../nn.h
	cc -O2 -Wall -Wextra -I../../.. -I. make_example_models.c ../../../nn.c -lm -o $@

EXAMPLES = bench_examples.c startup.c syscalls.c example_models.c ../../../nn.c

bench_examples_stwinbx1.elf: $(EXAMPLES) board_stwinbx1.c board.h example_models.h ../../../nn.h stm32u585.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(EXAMPLES) board_stwinbx1.c $(LDFLAGS) -T stm32u585.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@
	arm-none-eabi-size $@

define program
	@if [ -z "$(PROGRAMMER)" ]; then echo "STM32_Programmer_CLI not found: install STM32CubeProgrammer, or set PROGRAMMER=/path/to/STM32_Programmer_CLI"; exit 1; fi
	"$(PROGRAMMER)" -c port=SWD mode=UR -w $< -v -rst
endef

flash: bench_stwinbx1.elf
	$(program)

flash-loops: loops_stwinbx1.elf
	$(program)

flash-examples: bench_examples_stwinbx1.elf
	$(program)

# Raw 115200 8N1; Ctrl-C to stop. Start it before `make flash`, or press
# the board's reset button after, to see the whole run.
monitor:
	@if [ -z "$(SERIAL)" ]; then echo "No STLINK found in /dev/serial/by-id: plug it in, or set SERIAL=/dev/ttyACMn"; exit 1; fi
	stty -F $(SERIAL) 115200 raw -echo
	cat $(SERIAL)

qemu: bench_qemu.elf
	qemu-system-arm -M mps2-an505 -nographic -semihosting -kernel $<

qemu-loops: loops_qemu.elf
	qemu-system-arm -M mps2-an505 -nographic -semihosting -kernel $<

clean:
	$(RM) make_models models.c models.c.tmp make_models.tmp make_loop_data loop_data.c loop_data.c.tmp *.elf *.map \
		make_example_models example_models.c
