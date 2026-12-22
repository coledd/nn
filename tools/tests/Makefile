# Regression tests: `make test` here or in the repository root. See README.md.

include ../../common.mk

# nn.c, data_prep.c, and prepare_data.c are built with the library's usual
# CFLAGS (from common.mk), so they're tested as they ship. The test
# programs themselves are built without -Ofast, so their own isnan() and
# float comparisons work; -flto because nn.o is an LTO object.
TEST_CFLAGS = -Wall -Wextra -O2 -g -march=native -flto -I../..
TEST_LDFLAGS = -lm -lmvec

PROGRAMS = test_models test_models_short test_models_pixels test_alloc test_grad test_grad_pixels test_data \
           test_mnist prepare_mnist test_features

# test_models and test_grad again, against an nn.c built the way a
# microcontroller without float vector instructions gets it: with
# NN_CONV_ROWS=0, float convolution loops that run one output at a time,
# where this desktop gets loops along rows of outputs, and with
# NN_FAST_EXP=1, nn.c's own exp() where this desktop uses the C library's
# (see both in nn.c). Built without -flto, so its objects never meet
# nn.o's.
PIXEL_FLAGS = -DNN_CONV_ROWS=0 -DNN_FAST_EXP=1

# test_models again, with nn.c and the test built with -fshort-enums, the
# default for arm-none-eabi-gcc: every enum is one byte, so cnn_t and pool_t
# are smaller than x86's. `make test` also has both builds write the same
# models (--write) and checks the files are byte for byte the same, so a
# model saved on the desktop loads on the device and back.
SHORT_ENUM_FLAGS = -fshort-enums -DTEST_SHORT_ENUMS

# With clang installed, test_models and test_grad run a second time against an nn.o
# built by clang: under -Ofast, clang deletes NaN and infinity tests that
# gcc keeps, so the library's own checks have to be written to survive it.
# Its warning that -Ofast is deprecated is silenced, since there's nothing
# for a test run to do about it. -ftrivial-auto-var-init=pattern fills
# every uninitialized local with 0xAA bytes, so a value nn.c forgets to set
# shows up the same way every run, rather than as whatever the stack held.
# Built without -flto, so its objects never meet gcc's.
CLANG := $(shell command -v clang 2>/dev/null)
ifneq ($(CLANG),)
PROGRAMS += test_models_clang test_grad_clang
CLANG_CFLAGS = $(filter-out -flto,$(CFLAGS)) -Wno-deprecated-ofast -ftrivial-auto-var-init=pattern
endif

# Compiler warnings: every library source compiled with -Wall -Wextra
# -Werror by gcc and, if installed, clang (with the library's CFLAGS, so
# the same optimizations run that produce warnings), and every source that
# ships into firmware compiled the same way by the GNU Arm Embedded
# toolchain, if installed, with the examples' Cortex-M33 flags (see their
# `make stm32`). ARM catches what the host can't: there uint32_t is
# unsigned long, and int and float sizes differ from x86's. -flto is
# dropped because it defers optimization, and the warnings that come out of
# it, to link time. Nothing is linked or kept; the objects go to /dev/null.
WARN_FLAGS = -Wall -Wextra -Werror
HOST_SOURCES = $(addprefix ../../,nn.c data_prep.c audio_features.c fft.c wav_reader.c)
DEVICE_SOURCES = $(addprefix ../../,nn.c audio_features.c fft.c) \
	$(addprefix ../../examples/prosthetic_hand/,emg_features.c intent_decoder.c) \
	$(addprefix ../../examples/predictive_maintenance/,vibration_features.c health_monitor.c)
ARM_CC ?= arm-none-eabi-gcc
ARM_CFLAGS = -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard -Os -I../..
HAVE_ARM_CC := $(shell command -v $(ARM_CC) 2>/dev/null)

# test_dsp: quantized inference on a Cortex-M33 in QEMU, built with the
# Arm DSP extension (nn.c's NN_CONV_PAIRS and NN_ROW_QUADS paths) and
# without it (+nodsp, one row and pixel at a time), each at -Os and -O2;
# the two builds at each must print the same hashes of every layer's
# outputs. Not at -Ofast, which lets the compiler order each build's
# float scaling after the integer sums its own way, so equal sums can
# round differently in the last bit. Needs $(ARM_CC) and QEMU; skipped
# without either. It uses tools/bench/device's startup code and QEMU board.
QEMU ?= qemu-system-arm
M33_CPU = -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard
HAVE_QEMU := $(shell command -v $(QEMU) 2>/dev/null)
DEVICE = ../bench/device
DSP_ELFS = test_dsp_Os_dsp.elf test_dsp_Os_nodsp.elf test_dsp_O2_dsp.elf test_dsp_O2_nodsp.elf
# test_grad_m33: test_grad itself, training's gradients against finite
# differences, on a Cortex-M33 in QEMU: nn.c built as firmware gets it
# (single-precision FPU, -fshort-enums by default, newlib, one output at a
# time in convolutions, nn.c's own exp()), at -Ofast as the device
# benchmark builds it and at -Os as the prosthetic hand's make stm32 does.
# Built with glibc_rand.c, so it trains the same models as on the desktop.
GRAD_M33_ELFS = test_grad_m33_Ofast.elf test_grad_m33_Os.elf
# test_features_m33: test_features, the FFT and wake word's log-mel
# features, on a Cortex-M33 in QEMU, with fft.c and audio_features.c
# built as firmware gets them, at -Ofast and -Os like test_grad_m33.
FEATURES_M33_ELFS = test_features_m33_Ofast.elf test_features_m33_Os.elf
ifneq ($(HAVE_ARM_CC),)
ifneq ($(HAVE_QEMU),)
PROGRAMS += $(DSP_ELFS) $(GRAD_M33_ELFS) $(FEATURES_M33_ELFS)
# newlib-nano if the toolchain has it, as tools/bench/device does.
DSP_NANO := $(if $(wildcard $(shell $(ARM_CC) -mcpu=cortex-m33 -mthumb -mfpu=fpv5-sp-d16 -mfloat-abi=hard \
	-print-file-name=libc_nano.a)),-specs=nano.specs)
endif
endif

.PHONY: all test warnings dsp grad_m33 features_m33 clean

all: $(PROGRAMS)

warnings:
	@check() { cmd=$$1; shift; n=0; \
		for f in "$$@"; do $$cmd -c $$f -o /dev/null || n=$$((n+1)); done; return $$n; }; \
	check "$(CC) $(filter-out -flto,$(CFLAGS)) $(WARN_FLAGS)" $(HOST_SOURCES) > warnings_cc.log 2>&1 & cc=$$!; \
	files=$(words $(HOST_SOURCES)); compilers="$(CC)"; skipped=""; \
	if [ -n "$(CLANG)" ]; then \
		check "$(CLANG) $(CLANG_CFLAGS) $(WARN_FLAGS)" $(HOST_SOURCES) > warnings_clang.log 2>&1 & clang=$$!; \
		files=$$((files+$(words $(HOST_SOURCES)))); compilers="$$compilers, clang"; \
	else skipped="$$skipped clang"; fi; \
	if [ -n "$(HAVE_ARM_CC)" ]; then \
		check "$(ARM_CC) $(ARM_CFLAGS) $(WARN_FLAGS)" $(DEVICE_SOURCES) > warnings_arm.log 2>&1 & arm=$$!; \
		files=$$((files+$(words $(DEVICE_SOURCES)))); compilers="$$compilers, $(ARM_CC)"; \
	else skipped="$$skipped $(ARM_CC)"; fi; \
	failed=0; \
	wait $$cc || failed=$$((failed+$$?)); cat warnings_cc.log; \
	if [ -n "$(CLANG)" ]; then wait $$clang || failed=$$((failed+$$?)); cat warnings_clang.log; fi; \
	if [ -n "$(HAVE_ARM_CC)" ]; then wait $$arm || failed=$$((failed+$$?)); cat warnings_arm.log; fi; \
	echo "warnings: $$files compiles ($$compilers), $$failed failed"; \
	if [ -n "$$skipped" ]; then echo "warnings: skipped (not installed):$$skipped"; fi; \
	[ $$failed -eq 0 ]

# Runs every test, even after one fails, then fails if any did. The
# messages the library prints to stderr as it refuses bad input (the point
# of many tests) go to <program>.log instead of the screen.
test: $(PROGRAMS)
	@status=0; \
	$(MAKE) --no-print-directory warnings || status=1; \
	./test_models 2> test_models.log || status=1; \
	if [ -x test_models_clang ]; then ./test_models_clang 2> test_models_clang.log || status=1; \
	else echo "test_models_clang: skipped (clang not installed)"; fi; \
	./test_models_short 2> test_models_short.log || status=1; \
	./test_models_pixels 2> test_models_pixels.log || status=1; \
	rm -rf enum_files; mkdir -p enum_files/default enum_files/short; \
	if ./test_models --write enum_files/default 2>> test_models.log && \
	   ./test_models_short --write enum_files/short 2>> test_models_short.log; then \
		n=0; bad=0; \
		for f in enum_files/default/*; do n=$$((n+1)); \
			cmp -s "$$f" "enum_files/short/$${f##*/}" || { echo "model files: $${f##*/} differs between enum sizes"; bad=$$((bad+1)); }; done; \
		echo "model files: $$n compared across enum sizes, $$bad differ"; \
		[ $$bad -eq 0 ] || status=1; \
	else echo "model files: couldn't write them"; status=1; fi; \
	rm -rf enum_files; \
	./test_alloc 2> test_alloc.log || status=1; \
	./test_grad 2> test_grad.log || status=1; \
	if [ -x test_grad_clang ]; then ./test_grad_clang 2> test_grad_clang.log || status=1; \
	else echo "test_grad_clang: skipped (clang not installed)"; fi; \
	./test_grad_pixels 2> test_grad_pixels.log || status=1; \
	./test_data 2> test_data.log || status=1; \
	./test_mnist ./prepare_mnist 2> test_mnist.log || status=1; \
	./test_features 2> test_features.log || status=1; \
	if [ -n "$(HAVE_ARM_CC)" ] && [ -n "$(HAVE_QEMU)" ]; then $(MAKE) --no-print-directory dsp || status=1; \
	else echo "test_dsp: skipped ($(ARM_CC) or $(QEMU) not installed)"; fi; \
	if [ -n "$(HAVE_ARM_CC)" ] && [ -n "$(HAVE_QEMU)" ]; then $(MAKE) --no-print-directory grad_m33 || status=1; \
	else echo "test_grad_m33: skipped ($(ARM_CC) or $(QEMU) not installed)"; fi; \
	if [ -n "$(HAVE_ARM_CC)" ] && [ -n "$(HAVE_QEMU)" ]; then $(MAKE) --no-print-directory features_m33 || status=1; \
	else echo "test_features_m33: skipped ($(ARM_CC) or $(QEMU) not installed)"; fi; \
	if [ $$status -eq 0 ]; then echo "All tests passed."; else echo "Some tests FAILED."; fi; \
	exit $$status

nn.o: ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) -c $< -o $@

# fft.c and audio_features.c as they ship, like nn.o.
features_fft.o: ../../fft.c ../../fft.h
	$(CC) $(CFLAGS) -c $< -o $@
features_audio.o: ../../audio_features.c ../../audio_features.h ../../fft.h
	$(CC) $(CFLAGS) -c $< -o $@

test_features: test_features.c test.h features_fft.o features_audio.o
	$(CC) $(TEST_CFLAGS) test_features.c features_fft.o features_audio.o $(TEST_LDFLAGS) -o $@

# Runs each of test_dsp's builds in QEMU (its output in test_dsp_*.log,
# with the CRLF line endings QEMU's console gives it), checks that each
# has or lacks the DSP extension as its name says, and compares the DSP
# and +nodsp builds' lines at each optimization level: one check per
# model and timestep. A difference is printed (to stderr, since awk's
# output is the counts) with both builds' hashes.
dsp: $(DSP_ELFS)
	@checks=0; failed=0; \
	for opt in Os O2; do \
		for v in dsp nodsp; do \
			timeout 60 $(QEMU) -M mps2-an505 -nographic -semihosting -kernel test_dsp_$${opt}_$$v.elf \
				> test_dsp_$${opt}_$$v.log 2>&1 || { failed=$$((failed+1)); \
				echo "FAIL test_dsp: the -$$opt $$v build didn't finish in QEMU (see test_dsp_$${opt}_$$v.log)"; }; \
		done; \
		[ "$$(head -1 test_dsp_$${opt}_dsp.log | tr -d '\r')" = "dsp 1" ] && \
		[ "$$(head -1 test_dsp_$${opt}_nodsp.log | tr -d '\r')" = "dsp 0" ] || \
			{ echo "FAIL test_dsp: -$$opt: the builds don't have and lack the DSP extension as named"; \
			failed=$$((failed+1)); }; \
		r=$$(awk -v opt=-$$opt '{ sub(/\r$$/, "") } \
			NR == FNR { a[FNR] = $$0; h[FNR] = $$NF; n = FNR; next } \
			FNR > 1 { c++; if ($$0 != a[FNR]) { f++; \
				print "FAIL test_dsp: " opt " " $$1 " " $$2 " " $$3 " DSP " h[FNR] ", +nodsp " $$NF > "/dev/stderr" } } \
			END { if (FNR != n) { f++; \
				print "FAIL test_dsp: " opt ": the builds printed different numbers of lines" > "/dev/stderr" } \
				print c + 0, f + 0 }' \
			test_dsp_$${opt}_dsp.log test_dsp_$${opt}_nodsp.log); \
		checks=$$((checks+$${r% *})); failed=$$((failed+$${r#* })); \
	done; \
	echo "test_dsp: $$checks checks, $$failed failed"; \
	[ $$failed -eq 0 ]

# The stem is <optimization>_<dsp or nodsp>.
test_dsp_%.elf: test_dsp.c ../../nn.c ../../nn.h $(DEVICE)/startup.c $(DEVICE)/syscalls.c $(DEVICE)/board_qemu.c \
		$(DEVICE)/board.h $(DEVICE)/qemu_an505.ld $(DEVICE)/sections.ld
	$(ARM_CC) -mcpu=cortex-m33$(if $(filter nodsp,$(word 2,$(subst _, ,$*))),+nodsp) -mthumb -mfpu=fpv5-sp-d16 \
		-mfloat-abi=hard -$(word 1,$(subst _, ,$*)) -Wall -Wextra -ffunction-sections -fdata-sections -I../.. \
		-I$(DEVICE) test_dsp.c ../../nn.c $(DEVICE)/startup.c $(DEVICE)/syscalls.c $(DEVICE)/board_qemu.c \
		$(DSP_NANO) -specs=nosys.specs -Wl,--gc-sections -Wl,--no-warn-rwx-segments -L$(DEVICE) \
		-T $(DEVICE)/qemu_an505.ld -lm -o $@

# Runs test_grad_m33's builds in QEMU, each printing test_grad's summary
# line (as test_grad_m33 -Ofast / -Os); its FAIL lines, if any, are in
# test_grad_m33_<optimization>.log.
grad_m33: $(GRAD_M33_ELFS)
	@status=0; \
	for opt in Ofast Os; do \
		timeout 120 $(QEMU) -M mps2-an505 -nographic -semihosting -kernel test_grad_m33_$$opt.elf \
			> test_grad_m33_$$opt.log 2>&1 || status=1; \
		line=$$(grep '^test_grad_m33: ' test_grad_m33_$$opt.log | tr -d '\r'); \
		if [ -n "$$line" ]; then echo "$${line%%:*} -$$opt:$${line#*:}"; \
		else echo "FAIL test_grad_m33: the -$$opt build didn't finish in QEMU (see test_grad_m33_$$opt.log)"; status=1; fi; \
	done; \
	exit $$status

# nn.c as firmware gets it, at the stem's optimization; the test program
# at -O2, as on the desktop (see TEST_CFLAGS). Kept, like nn.o, rather
# than deleted as intermediates.
.SECONDARY: nn_m33_Ofast.o nn_m33_Os.o
nn_m33_%.o: ../../nn.c ../../nn.h
	$(ARM_CC) $(M33_CPU) -$* -Wall -Wextra -ffunction-sections -fdata-sections -I../.. -c $< -o $@

test_grad_m33.o: test_grad.c test.h ../../nn.h
	$(ARM_CC) $(M33_CPU) -O2 -g -Wall -Wextra -ffunction-sections -fdata-sections -I../.. -Dmain=test_main -c $< -o $@

test_grad_m33_%.elf: test_grad_m33.o target_main.c glibc_rand.c nn_m33_%.o $(DEVICE)/startup.c $(DEVICE)/syscalls.c \
		$(DEVICE)/board_qemu.c $(DEVICE)/board.h $(DEVICE)/qemu_an505.ld $(DEVICE)/sections.ld
	$(ARM_CC) $(M33_CPU) -O2 -Wall -Wextra -ffunction-sections -fdata-sections -I$(DEVICE) -DTEST_NAME='"test_grad_m33"' \
		test_grad_m33.o target_main.c glibc_rand.c nn_m33_$*.o $(DEVICE)/startup.c $(DEVICE)/syscalls.c \
		$(DEVICE)/board_qemu.c $(DSP_NANO) $(if $(DSP_NANO),-u _printf_float) -specs=nosys.specs -Wl,--gc-sections \
		-Wl,--no-warn-rwx-segments -L$(DEVICE) -T $(DEVICE)/qemu_an505.ld -lm -o $@

data_prep.o: ../../data_prep.c ../../data_prep.h
	$(CC) $(CFLAGS) -c $< -o $@

test_models: test_models.c test.h nn.o
	$(CC) $(TEST_CFLAGS) test_models.c nn.o $(TEST_LDFLAGS) -o $@

# test_alloc replaces calloc() with -Wl,--wrap=calloc, which only reaches
# calls in ordinary object code, so it gets its own nn.c built with the
# library's flags minus -flto.
nn_nolto.o: ../../nn.c ../../nn.h
	$(CC) $(filter-out -flto,$(CFLAGS)) -c $< -o $@

test_alloc: test_alloc.c test.h nn_nolto.o
	$(CC) $(filter-out -flto,$(TEST_CFLAGS)) test_alloc.c nn_nolto.o $(TEST_LDFLAGS) -Wl,--wrap=calloc -o $@

# Against nn.o as it ships (-Ofast), since that's the arithmetic whose
# gradients it checks.
test_grad: test_grad.c test.h nn.o
	$(CC) $(TEST_CFLAGS) test_grad.c nn.o $(TEST_LDFLAGS) -o $@

test_data: test_data.c test.h data_prep.o
	$(CC) $(TEST_CFLAGS) test_data.c data_prep.o $(TEST_LDFLAGS) -o $@

test_mnist: test_mnist.c test.h data_prep.o
	$(CC) $(TEST_CFLAGS) test_mnist.c data_prep.o $(TEST_LDFLAGS) -o $@

# examples/character_recognition's prepare_data, built the way its
# Makefile builds it.
prepare_mnist: ../../examples/character_recognition/prepare_data.c
	$(CC) $(CFLAGS) $< $(LDFLAGS) -o $@

nn_clang.o: ../../nn.c ../../nn.h
	$(CLANG) $(CLANG_CFLAGS) -c $< -o $@

test_models_clang: test_models.c test.h nn_clang.o
	$(CLANG) -Wall -Wextra -O2 -g -march=native -I../.. test_models.c nn_clang.o $(TEST_LDFLAGS) -o $@

test_grad_clang: test_grad.c test.h nn_clang.o
	$(CLANG) -Wall -Wextra -O2 -g -march=native -I../.. test_grad.c nn_clang.o $(TEST_LDFLAGS) -o $@

nn_short.o: ../../nn.c ../../nn.h
	$(CC) $(filter-out -flto,$(CFLAGS)) -fshort-enums -c $< -o $@

test_models_short: test_models.c test.h nn_short.o
	$(CC) $(filter-out -flto,$(TEST_CFLAGS)) $(SHORT_ENUM_FLAGS) test_models.c nn_short.o $(TEST_LDFLAGS) -o $@

nn_pixels.o: ../../nn.c ../../nn.h
	$(CC) $(filter-out -flto,$(CFLAGS)) $(PIXEL_FLAGS) -c $< -o $@

test_models_pixels: test_models.c test.h nn_pixels.o
	$(CC) $(filter-out -flto,$(TEST_CFLAGS)) test_models.c nn_pixels.o $(TEST_LDFLAGS) -o $@

test_grad_pixels: test_grad.c test.h nn_pixels.o
	$(CC) $(filter-out -flto,$(TEST_CFLAGS)) test_grad.c nn_pixels.o $(TEST_LDFLAGS) -o $@

clean:
	$(RM) $(PROGRAMS) test_models_clang test_grad_clang $(DSP_ELFS) $(GRAD_M33_ELFS) $(FEATURES_M33_ELFS)
	$(RM) nn.o nn_clang.o nn_nolto.o nn_short.o nn_pixels.o nn_m33_*.o test_grad_m33.o data_prep.o *.log
	$(RM) features_fft.o features_audio.o features_m33_*.o test_features_m33.o
	$(RM) -r enum_files

# Runs test_features_m33's builds in QEMU, like grad_m33.
features_m33: $(FEATURES_M33_ELFS)
	@status=0; \
	for opt in Ofast Os; do \
		timeout 120 $(QEMU) -M mps2-an505 -nographic -semihosting -kernel test_features_m33_$$opt.elf \
			> test_features_m33_$$opt.log 2>&1 || status=1; \
		line=$$(grep '^test_features_m33: ' test_features_m33_$$opt.log | tr -d '\r'); \
		if [ -n "$$line" ]; then echo "$${line%%:*} -$$opt:$${line#*:}"; \
		else echo "FAIL test_features_m33: the -$$opt build didn't finish in QEMU (see test_features_m33_$$opt.log)"; status=1; fi; \
	done; \
	exit $$status

.SECONDARY: features_m33_Ofast.o features_m33_Os.o
features_m33_%.o: ../../fft.c ../../audio_features.c ../../fft.h ../../audio_features.h
	$(ARM_CC) $(M33_CPU) -$* -Wall -Wextra -ffunction-sections -fdata-sections -I../.. -c ../../fft.c -o $(@:.o=_fft.o)
	$(ARM_CC) $(M33_CPU) -$* -Wall -Wextra -ffunction-sections -fdata-sections -I../.. -c ../../audio_features.c \
		-o $(@:.o=_audio.o)
	$(ARM_CC) $(M33_CPU) -r -nostdlib $(@:.o=_fft.o) $(@:.o=_audio.o) -o $@

test_features_m33.o: test_features.c test.h ../../fft.h ../../audio_features.h
	$(ARM_CC) $(M33_CPU) -O2 -g -Wall -Wextra -ffunction-sections -fdata-sections -I../.. -Dmain=test_main -c $< -o $@

test_features_m33_%.elf: test_features_m33.o target_main.c features_m33_%.o $(DEVICE)/startup.c $(DEVICE)/syscalls.c \
		$(DEVICE)/board_qemu.c $(DEVICE)/board.h $(DEVICE)/qemu_an505.ld $(DEVICE)/sections.ld
	$(ARM_CC) $(M33_CPU) -O2 -Wall -Wextra -ffunction-sections -fdata-sections -I$(DEVICE) \
		-DTEST_NAME='"test_features_m33"' test_features_m33.o target_main.c features_m33_$*.o $(DEVICE)/startup.c \
		$(DEVICE)/syscalls.c $(DEVICE)/board_qemu.c $(DSP_NANO) $(if $(DSP_NANO),-u _printf_float) -specs=nosys.specs \
		-Wl,--gc-sections -Wl,--no-warn-rwx-segments -L$(DEVICE) -T $(DEVICE)/qemu_an505.ld -lm -o $@
