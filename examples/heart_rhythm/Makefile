include ../../common.mk

.PHONY: all clean stm32

all: train test dataset

../../libnn.a: FORCE
	$(MAKE) -C ../.. libnn.a

# FORCE runs the recursion every time, so the top-level Makefile, which
# knows what libnn.a is built from, can rebuild it when that has changed.
FORCE:

# The MIT-BIH Arrhythmia Database, from PhysioNet (Open Data Commons
# Attribution License v1.0): a 77 MB zip, of which the 48 records' .hea,
# .dat and .atr files are kept, in dataset/.
MITDB_VERSION := 1.0.0
MITDB_ZIP := mit-bih-arrhythmia-database-$(MITDB_VERSION).zip
MITDB_URL := https://physionet.org/static/published-projects/mitdb/$(MITDB_ZIP)

$(MITDB_ZIP):
	curl -s -S -L -f $(MITDB_URL) -o $@.part
	mv $@.part $@

dataset: | $(MITDB_ZIP)
	unzip -q -o $(MITDB_ZIP) 'mit-bih-arrhythmia-database-$(MITDB_VERSION)/[0-9]*.hea' 'mit-bih-arrhythmia-database-$(MITDB_VERSION)/[0-9]*.dat' 'mit-bih-arrhythmia-database-$(MITDB_VERSION)/[0-9]*.atr' -d dataset.part
	mv dataset.part/mit-bih-arrhythmia-database-$(MITDB_VERSION) $@
	rmdir dataset.part

# The on-device half: what ships to the STM32 alongside nn.c.
DEVICE_OBJS := ecg_monitor.o
# Desktop only: the database.
DESKTOP_OBJS := mitdb.o

ecg_monitor.o: ecg_monitor.c ecg_monitor.h ../../nn.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

mitdb.o: mitdb.c mitdb.h ecg_monitor.h ../../nn.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

train test: %: %.c $(DESKTOP_OBJS) $(DEVICE_OBJS) ../../libnn.a
	$(CC) $(CFLAGS) -I../.. $< $(DESKTOP_OBJS) $(DEVICE_OBJS) ../../libnn.a $(LDFLAGS) -o $@

# Cross-compiles the on-device half (plus nn.c) for the STM32U585 and
# reports its flash and RAM, as ../anomaly_detection's stm32 target does.
ARM_CC ?= arm-none-eabi-gcc
ARM_SIZE ?= $(patsubst %gcc,%size,$(ARM_CC))
ARM_CFLAGS := -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os -ffunction-sections -fdata-sections -Wall -I../..
ARM_SOURCES := ecg_monitor.c ../../nn.c

stm32:
	mkdir -p stm32
	for f in $(ARM_SOURCES); do $(ARM_CC) $(ARM_CFLAGS) -c $$f -o stm32/$$(basename $${f%.c}).o || exit 1; done
	$(ARM_SIZE) -t stm32/*.o

clean:
	$(RM) $(DESKTOP_OBJS) $(DEVICE_OBJS) train test model*.txt model*.bin
	$(RM) -r stm32
