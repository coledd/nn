include ../../common.mk

.PHONY: all clean stm32

all: train test train_classifier ims

PM := ../predictive_maintenance

../../libnn.a: FORCE
	$(MAKE) -C ../.. libnn.a

../../fft.o: FORCE
	$(MAKE) -C ../.. fft.o

# FORCE runs the recursion every time, so the top-level Makefile, which
# knows what each of these is built from, can rebuild it when that has
# changed.
FORCE:

# The fingerprint, the simulated machine and predictive maintenance's
# health monitor (for the comparison with its classifier) come from
# ../predictive_maintenance, compiled here into this directory's own
# objects, so that building this example never touches that one's.
# The on-device half: what ships to the STM32 alongside nn.c and fft.c.
DEVICE_OBJS := anomaly_monitor.o vibration_features.o ../../fft.o
# Desktop only: the simulator, and predictive maintenance's monitor.
SIM_OBJS := machine_sim.o health_monitor.o

vibration_features.o: $(PM)/vibration_features.c $(PM)/vibration_features.h ../../fft.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

health_monitor.o: $(PM)/health_monitor.c $(PM)/health_monitor.h $(PM)/vibration_features.h ../../nn.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

machine_sim.o: $(PM)/machine_sim.c $(PM)/machine_sim.h $(PM)/health_monitor.h $(PM)/vibration_features.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

anomaly_monitor.o: anomaly_monitor.c anomaly_monitor.h $(PM)/vibration_features.h ../../nn.h
	$(CC) $(CFLAGS) -I../.. -I$(PM) -c $< -o $@

train test train_classifier ims: %: %.c fleet.h $(SIM_OBJS) $(DEVICE_OBJS) ../../libnn.a
	$(CC) $(CFLAGS) -I../.. -I$(PM) $< $(SIM_OBJS) $(DEVICE_OBJS) ../../libnn.a $(LDFLAGS) -o $@

# Cross-compiles the on-device half (plus nn.c and fft.c) for the
# STM32U585 and reports its flash and RAM, as ../predictive_maintenance's
# stm32 target does.
ARM_CC ?= arm-none-eabi-gcc
ARM_SIZE ?= $(patsubst %gcc,%size,$(ARM_CC))
ARM_CFLAGS := -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os -ffunction-sections -fdata-sections -Wall -I../.. -I$(PM)
ARM_SOURCES := anomaly_monitor.c $(PM)/vibration_features.c ../../fft.c ../../nn.c

stm32:
	mkdir -p stm32
	for f in $(ARM_SOURCES); do $(ARM_CC) $(ARM_CFLAGS) -c $$f -o stm32/$$(basename $${f%.c}).o || exit 1; done
	$(ARM_SIZE) -t stm32/*.o

clean:
	$(RM) $(SIM_OBJS) $(DEVICE_OBJS:../../fft.o=) train test train_classifier ims model*.txt model*.bin
	$(RM) -r stm32
