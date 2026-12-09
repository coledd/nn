# Regression tests: `make test` here or in the repository root. See README.md.

include ../../common.mk

# nn.c, data_prep.c, and prepare_data.c are built with the library's usual
# CFLAGS (from common.mk), so they're tested as they ship. The test
# programs themselves are built without -Ofast, so their own isnan() and
# float comparisons work; -flto because nn.o is an LTO object.
TEST_CFLAGS = -Wall -Wextra -O2 -g -march=native -flto -I../..
TEST_LDFLAGS = -lm -lmvec

PROGRAMS = test_models test_alloc test_data test_mnist prepare_mnist

# With clang installed, test_models runs a second time against an nn.o
# built by clang: under -Ofast, clang deletes NaN and infinity tests that
# gcc keeps, so the library's own checks have to be written to survive it.
# Its warning that -Ofast is deprecated is silenced, since there's nothing
# for a test run to do about it. -ftrivial-auto-var-init=pattern fills
# every uninitialized local with 0xAA bytes, so a value nn.c forgets to set
# shows up the same way every run, rather than as whatever the stack held.
# Built without -flto, so its objects never meet gcc's.
CLANG := $(shell command -v clang 2>/dev/null)
ifneq ($(CLANG),)
PROGRAMS += test_models_clang
CLANG_CFLAGS = $(filter-out -flto,$(CFLAGS)) -Wno-deprecated-ofast -ftrivial-auto-var-init=pattern
endif

.PHONY: all test clean

all: $(PROGRAMS)

# Runs every test, even after one fails, then fails if any did. The
# messages the library prints to stderr as it refuses bad input (the point
# of many tests) go to <program>.log instead of the screen.
test: $(PROGRAMS)
	@status=0; \
	./test_models 2> test_models.log || status=1; \
	if [ -x test_models_clang ]; then ./test_models_clang 2> test_models_clang.log || status=1; \
	else echo "test_models_clang: skipped (clang not installed)"; fi; \
	./test_alloc 2> test_alloc.log || status=1; \
	./test_data 2> test_data.log || status=1; \
	./test_mnist ./prepare_mnist 2> test_mnist.log || status=1; \
	if [ $$status -eq 0 ]; then echo "All tests passed."; else echo "Some tests FAILED."; fi; \
	exit $$status

nn.o: ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) -c $< -o $@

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

clean:
	$(RM) $(PROGRAMS) test_models_clang nn.o nn_clang.o nn_nolto.o data_prep.o *.log
