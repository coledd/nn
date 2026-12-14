include ../../common.mk

.PHONY: all clean

all: train test

# Recursing into the top-level Makefile (rather than duplicating nn.o's
# build rule here) keeps nn.c compiled in exactly one place regardless of
# how many examples/*/ directories get built.
../../libnn.a: FORCE
	$(MAKE) -C ../.. libnn.a

# FORCE runs the recursion every time, so the top-level Makefile, which
# knows what each of these is built from, can rebuild it when that has
# changed. Without it, make here only checked that the file existed, and
# kept linking the old library after nn.c changed.
FORCE:

gesture_data.o: gesture_data.c gesture_data.h
	$(CC) $(CFLAGS) -c $<

train: train.c gesture_data.o ../../libnn.a
	$(CC) $(CFLAGS) -I../.. train.c gesture_data.o ../../libnn.a $(LDFLAGS) -o $@

test: test.c gesture_data.o ../../libnn.a
	$(CC) $(CFLAGS) -I../.. test.c gesture_data.o ../../libnn.a $(LDFLAGS) -o $@

clean:
	$(RM) gesture_data.o train test model.*
