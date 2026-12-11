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
#   make flash-int8, make qemu-int8, make int8-accuracy
#                  the int8 x int8 prototype (int8_fc.h) on the MNIST FC
#                  model INT8_MODEL: on the board, and its accuracy on
#                  MNIST's test set, on the desktop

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

.PHONY: all flash flash-loops flash-int8 monitor qemu qemu-loops qemu-int8 int8-accuracy clean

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

# The int8 x int8 prototype. INT8_MODEL is a float, fully-connected MNIST
# model, such as the character_recognition example's train_fc writes.
EXAMPLE = ../../../examples/character_recognition
INT8_MODEL ?= $(EXAMPLE)/runs/F_fc_5.txt
INT8_HOST = int8_fc.c int8_fc.h int8_from_nn.h ../../../nn.c ../../../nn.h

make_int8_data: make_int8_data.c int8_data.h bench_models.h $(INT8_HOST)
	cc -O2 -Wall -Wextra -I../../.. -I. make_int8_data.c int8_fc.c ../../../nn.c -lm -o $@

int8_data.c: make_int8_data $(INT8_MODEL)
	./make_int8_data $(INT8_MODEL) make_int8_data.tmp > $@.tmp && mv $@.tmp $@

INT8 = int8_bench.c int8_fc.c int8_data.c startup.c syscalls.c ../../../nn.c
INT8_HEADERS = board.h int8_fc.h int8_data.h bench_models.h ../../../nn.h

int8_stwinbx1.elf: $(INT8) board_stwinbx1.c $(INT8_HEADERS) stm32u585.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(INT8) board_stwinbx1.c $(LDFLAGS) -T stm32u585.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@

int8_qemu.elf: $(INT8) board_qemu.c $(INT8_HEADERS) qemu_an505.ld sections.ld
	$(CC) $(CFLAGS) -DBENCH_CFLAGS='"$(OPT)"' $(INT8) board_qemu.c $(LDFLAGS) -T qemu_an505.ld \
		-Wl,-Map=$(@:.elf=.map) $(LDLIBS) -o $@

int8_fc_accuracy: int8_fc_accuracy.c $(INT8_HOST) ../../../data_prep.c ../../../data_prep.h
	cc -O2 -Wall -Wextra -I../../.. -I. int8_fc_accuracy.c int8_fc.c ../../../data_prep.c ../../../nn.c -lm -o $@

# Scores it on MNIST's 10,000 test digits (the example's test.csv, which
# its Makefile makes, downloading MNIST if it isn't there).
int8-accuracy: int8_fc_accuracy $(INT8_MODEL)
	$(MAKE) -C $(EXAMPLE) test.csv
	./int8_fc_accuracy $(INT8_MODEL) $(EXAMPLE)/test.csv

define program
	@if [ -z "$(PROGRAMMER)" ]; then echo "STM32_Programmer_CLI not found: install STM32CubeProgrammer, or set PROGRAMMER=/path/to/STM32_Programmer_CLI"; exit 1; fi
	"$(PROGRAMMER)" -c port=SWD mode=UR -w $< -v -rst
endef

flash: bench_stwinbx1.elf
	$(program)

flash-loops: loops_stwinbx1.elf
	$(program)

flash-int8: int8_stwinbx1.elf
	$(program)

# Raw 115200 8N1; Ctrl-C to stop. Start it before `make flash`, or press
# the board's reset button after, to see the whole run.
monitor:
	stty -F $(SERIAL) 115200 raw -echo
	cat $(SERIAL)

qemu: bench_qemu.elf
	qemu-system-arm -M mps2-an505 -nographic -semihosting -kernel $<

qemu-loops: loops_qemu.elf
	qemu-system-arm -M mps2-an505 -nographic -semihosting -kernel $<

qemu-int8: int8_qemu.elf
	qemu-system-arm -M mps2-an505 -nographic -semihosting -kernel $<

clean:
	$(RM) make_models models.c models.c.tmp make_models.tmp make_loop_data loop_data.c loop_data.c.tmp \
		make_int8_data int8_data.c int8_data.c.tmp make_int8_data.tmp int8_fc_accuracy *.elf *.map
