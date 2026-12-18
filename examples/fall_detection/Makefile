include ../../common.mk

.PHONY: all clean

all: train_rnn train_gru train_lstm test replay crossval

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

fall_data.o: fall_data.c fall_data.h
	$(CC) $(CFLAGS) -c $<

train_rnn: train_rnn.c fall_data.o ../../libnn.a
	$(CC) $(CFLAGS) -I../.. train_rnn.c fall_data.o ../../libnn.a $(LDFLAGS) -o $@

train_gru: train_gru.c fall_data.o ../../libnn.a
	$(CC) $(CFLAGS) -I../.. train_gru.c fall_data.o ../../libnn.a $(LDFLAGS) -o $@

train_lstm: train_lstm.c fall_data.o ../../libnn.a
	$(CC) $(CFLAGS) -I../.. train_lstm.c fall_data.o ../../libnn.a $(LDFLAGS) -o $@

test: test.c fall_data.o ../../libnn.a
	$(CC) $(CFLAGS) -I../.. test.c fall_data.o ../../libnn.a $(LDFLAGS) -o $@

crossval: crossval.c ../../libnn.a
	$(CC) $(CFLAGS) -I../.. crossval.c ../../libnn.a $(LDFLAGS) -o $@

replay: replay.c ../../libnn.a
	$(CC) $(CFLAGS) -I../.. replay.c ../../libnn.a $(LDFLAGS) -o $@

clean:
	$(RM) fall_data.o train_rnn train_gru train_lstm test replay crossval model.*
