include ../../common.mk

.PHONY: all clean stm32

all: train test

../../libnn.a: FORCE
	$(MAKE) -C ../.. libnn.a

# FORCE runs the recursion every time, so the top-level Makefile, which
# knows what libnn.a is built from, can rebuild it when that has changed.
FORCE:

# The on-device half: what ships to the STM32 alongside nn.c.
DEVICE_OBJS := soc_estimator.o
# Desktop only: the dataset, and the Kalman filter baseline.
DESKTOP_OBJS := cell_data.o ekf.o

soc_estimator.o: soc_estimator.c soc_estimator.h ../../nn.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

cell_data.o: cell_data.c cell_data.h
	$(CC) $(CFLAGS) -c $< -o $@

ekf.o: ekf.c ekf.h cell_data.h
	$(CC) $(CFLAGS) -c $< -o $@

train test: %: %.c $(DESKTOP_OBJS) $(DEVICE_OBJS) ../../libnn.a
	$(CC) $(CFLAGS) -I../.. $< $(DESKTOP_OBJS) $(DEVICE_OBJS) ../../libnn.a $(LDFLAGS) -o $@

# Cross-compiles the on-device half (plus nn.c) for the STM32U585 and
# reports its flash and RAM, as ../anomaly_detection's stm32 target does.
ARM_CC ?= arm-none-eabi-gcc
ARM_SIZE ?= $(patsubst %gcc,%size,$(ARM_CC))
ARM_CFLAGS := -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os -ffunction-sections -fdata-sections -Wall -I../..
ARM_SOURCES := soc_estimator.c ../../nn.c

stm32:
	mkdir -p stm32
	for f in $(ARM_SOURCES); do $(ARM_CC) $(ARM_CFLAGS) -c $$f -o stm32/$$(basename $${f%.c}).o || exit 1; done
	$(ARM_SIZE) -t stm32/*.o

clean:
	$(RM) $(DESKTOP_OBJS) $(DEVICE_OBJS) train test model*.txt model*.bin
	$(RM) -r stm32
