# Fuzz targets for the model loaders -- see README.md. Needs clang, for
# libFuzzer. Doesn't use common.mk: these are sanitizer builds of nn.c, not
# the optimized library the rest of the repository links against.
CC=clang
CFLAGS=-g -O1 -I../.. -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined
# make_seeds is an ordinary program that only writes valid models.
SEED_CFLAGS=-g -O1 -I../..

# How long `make fuzz` runs each target, in seconds.
FUZZ_TIME ?= 600
# A fuzzed model can declare enormous layers. With these, ASan returns NULL
# for any allocation over 1 GB, as malloc would on a real device, so the
# loaders' out-of-memory handling runs instead of the process aborting or
# slowing to a crawl. -malloc_limit_mb is set above that cap so libFuzzer
# doesn't report those allocations itself before ASan can refuse them.
FUZZ_ENV = ASAN_OPTIONS=allocator_may_return_null=1:max_allocation_size_mb=1024
FUZZ_FLAGS = -max_total_time=$(FUZZ_TIME) -rss_limit_mb=4096 -malloc_limit_mb=8192 -timeout=10

TARGETS = fuzz_ascii fuzz_binary fuzz_inplace fuzz_ops fuzz_wav fuzz_csv
# Each target's corpus/, seeds/, and artifacts/ subdirectory is named after it.
FORMATS = ascii binary inplace ops wav csv

.PHONY: all seeds fuzz clean distclean

all: $(TARGETS) seeds

fuzz_ascii: fuzz_load.c ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) -DFUZZ_FORMAT_ASCII fuzz_load.c ../../nn.c -lm -o $@

fuzz_binary: fuzz_load.c ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) -DFUZZ_FORMAT_BINARY fuzz_load.c ../../nn.c -lm -o $@

fuzz_inplace: fuzz_load.c ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) -DFUZZ_FORMAT_INPLACE fuzz_load.c ../../nn.c -lm -o $@

fuzz_ops: fuzz_ops.c ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) fuzz_ops.c ../../nn.c -lm -o $@

fuzz_wav: fuzz_files.c ../../wav_reader.c ../../wav_reader.h
	$(CC) $(CFLAGS) -DFUZZ_FILE_WAV fuzz_files.c ../../wav_reader.c -lm -o $@

fuzz_csv: fuzz_files.c ../../data_prep.c ../../data_prep.h
	$(CC) $(CFLAGS) -DFUZZ_FILE_CSV fuzz_files.c ../../data_prep.c -lm -o $@

make_seeds: make_seeds.c ../../nn.c ../../nn.h
	$(CC) $(SEED_CFLAGS) make_seeds.c ../../nn.c -lm -o $@

# Seeds go in seeds/<format>/ and stay fixed; each target's corpus/<format>/
# grows as the fuzzer finds inputs that reach new code.
seeds: make_seeds
	for f in $(FORMATS); do mkdir -p seeds/$$f corpus/$$f; done
	./make_seeds $(addprefix seeds/,$(FORMATS))

# Runs each target for FUZZ_TIME seconds, one after another. Crashing inputs
# are saved as artifacts/<name>/crash-*, leak-*, oom-*, timeout-*, or slow-*.
# It stops at the first one; see README.md for reproducing it.
fuzz: all
	for f in $(FORMATS); do \
	  mkdir -p artifacts/$$f; \
	  $(FUZZ_ENV) ./fuzz_$$f $(FUZZ_FLAGS) -artifact_prefix=artifacts/$$f/ corpus/$$f seeds/$$f || exit 1; \
	done

clean:
	$(RM) $(TARGETS) make_seeds

# Also removes the seeds, the grown corpora, and any saved crashing inputs.
distclean: clean
	$(RM) -r seeds corpus artifacts
