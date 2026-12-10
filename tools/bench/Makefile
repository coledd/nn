# Benchmarks: `make bench` here or in the repository root. See README.md.
#
# nn.c and bench.c are both built with the library's usual CFLAGS (from
# common.mk), as an application linking nn.c would be, so the timings are
# of the code as it ships -- inlined across files by -flto, like the
# examples.

include ../../common.mk

.PHONY: bench clean

bench: bench_nn
	./bench_nn

bench_nn: bench.c nn.o
	$(CC) $(CFLAGS) -I../.. bench.c nn.o $(LDFLAGS) -o $@

nn.o: ../../nn.c ../../nn.h
	$(CC) $(CFLAGS) -I../.. -c $< -o $@

clean:
	$(RM) bench_nn nn.o
	$(MAKE) -C device clean
