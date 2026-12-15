#ifndef EXAMPLE_SEED_H
#define EXAMPLE_SEED_H

// Seeds rand() for the examples' training and test programs: from the
// NN_SEED environment variable if it is set, or else from the clock as
// before, and prints the seed either way. A run's weight initialization,
// shuffling, augmentation and dropout all come from rand(), and nn.c runs
// on one thread, so the same seed, data and build give the same model to
// the bit:
//
//   NN_SEED=12345 ./train_cnn model.txt
//
// That lets a run be repeated exactly, and two builds of the library be
// compared without a change of seed in between. A different compiler,
// flags or CPU can still round differently and drift apart from there.

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static inline unsigned example_seed(void)
{
  const char *s = getenv("NN_SEED");
  unsigned seed;
  if (s && *s) {
    char *end;
    errno = 0;
    const unsigned long v = strtoul(s, &end, 10);
    if (errno || *end || *s == '-' || v > 0xFFFFFFFFUL) {
      fprintf(stderr, "Error: NN_SEED must be a whole number from 0 to 4294967295, not \"%s\".\n", s);
      exit(1);
    }
    seed = (unsigned)v;
  } else {
    seed = (unsigned)time(NULL);
  }
  srand(seed);
  printf("Random seed: %u (NN_SEED=%u repeats it)\n", seed, seed);
  return seed;
}

#endif
