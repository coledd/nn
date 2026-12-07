# Fuzz targets for the model loaders -- see README.md. Needs clang, for
# libFuzzer. Doesn't use common.mk: these are sanitizer builds of nn.c, not
# the optimized library the rest of the repository links against.
CC=clang
CFLAGS=-g -O1 -I../.. -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined
# The same targets built with MemorySanitizer instead (see README.md), which
# can't be combined with AddressSanitizer: it catches reads of memory that
# was allocated but never written, which ASan doesn't see.
MSAN_COMMON=-g -O1 -I../.. -fsanitize-memory-track-origins -fno-omit-frame-pointer
MSAN_CFLAGS=$(MSAN_COMMON) -fsanitize=fuzzer,memory
# nn.c's allocations go through fuzz_alloc.c in those builds, which caps
# what the library may hold at once (see that file for why MSan needs it).
# nn.c is compiled on its own, so the renaming doesn't reach the fuzz
# targets' own code or libFuzzer.
MSAN_ALLOC=-Dmalloc=fuzz_malloc -Dcalloc=fuzz_calloc -Drealloc=fuzz_realloc -Dfree=fuzz_free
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
# The same for the MemorySanitizer builds.
MSAN_ENV = MSAN_OPTIONS=allocator_may_return_null=1:max_allocation_size_mb=1024

TARGETS = fuzz_ascii fuzz_binary fuzz_inplace fuzz_ops fuzz_wav fuzz_csv
MSAN_TARGETS = $(addsuffix _msan,$(TARGETS))
# Each target's corpus/, seeds/, and artifacts/ subdirectory is named after it.
FORMATS = ascii binary inplace ops wav csv

.PHONY: all seeds fuzz msan replay-msan fuzz-msan clean distclean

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

msan: $(MSAN_TARGETS)

nn_msan.o: ../../nn.c ../../nn.h
	$(CC) $(MSAN_COMMON) -fsanitize=fuzzer-no-link,memory $(MSAN_ALLOC) -c ../../nn.c -o $@

fuzz_ascii_msan: fuzz_load.c fuzz_alloc.c nn_msan.o
	$(CC) $(MSAN_CFLAGS) -DFUZZ_FORMAT_ASCII fuzz_load.c fuzz_alloc.c nn_msan.o -lm -o $@

fuzz_binary_msan: fuzz_load.c fuzz_alloc.c nn_msan.o
	$(CC) $(MSAN_CFLAGS) -DFUZZ_FORMAT_BINARY fuzz_load.c fuzz_alloc.c nn_msan.o -lm -o $@

fuzz_inplace_msan: fuzz_load.c fuzz_alloc.c nn_msan.o
	$(CC) $(MSAN_CFLAGS) -DFUZZ_FORMAT_INPLACE fuzz_load.c fuzz_alloc.c nn_msan.o -lm -o $@

fuzz_ops_msan: fuzz_ops.c fuzz_alloc.c nn_msan.o
	$(CC) $(MSAN_CFLAGS) fuzz_ops.c fuzz_alloc.c nn_msan.o -lm -o $@

fuzz_wav_msan: fuzz_files.c ../../wav_reader.c ../../wav_reader.h
	$(CC) $(MSAN_CFLAGS) -DFUZZ_FILE_WAV fuzz_files.c ../../wav_reader.c -lm -o $@

fuzz_csv_msan: fuzz_files.c ../../data_prep.c ../../data_prep.h
	$(CC) $(MSAN_CFLAGS) -DFUZZ_FILE_CSV fuzz_files.c ../../data_prep.c -lm -o $@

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

# Runs every saved input -- seeds, corpus, and earlier findings -- once
# through the MemorySanitizer builds, stopping at the first finding. The
# corpus the ASan targets grew covers most of the code, so this is a quick
# way to check it for uninitialized reads.
replay-msan: msan seeds
	for f in $(FORMATS); do \
	  mkdir -p artifacts/$$f; \
	  $(MSAN_ENV) ./fuzz_$${f}_msan -runs=0 -rss_limit_mb=4096 -malloc_limit_mb=8192 -timeout=10 \
	    -artifact_prefix=artifacts/$$f/msan- corpus/$$f seeds/$$f artifacts/$$f || exit 1; \
	done

# Like `make fuzz`, with the MemorySanitizer builds. Findings are saved with
# an msan- prefix (artifacts/<name>/msan-crash-*).
fuzz-msan: msan seeds
	for f in $(FORMATS); do \
	  mkdir -p artifacts/$$f; \
	  $(MSAN_ENV) ./fuzz_$${f}_msan $(FUZZ_FLAGS) -artifact_prefix=artifacts/$$f/msan- corpus/$$f seeds/$$f || exit 1; \
	done

clean:
	$(RM) $(TARGETS) $(MSAN_TARGETS) nn_msan.o make_seeds

# Also removes the seeds, the grown corpora, and any saved crashing inputs.
distclean: clean
	$(RM) -r seeds corpus artifacts
