/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// examples/character_recognition/prepare_data, run on a few made-up MNIST
// images instead of the real 70,000: its CSVs must load with data_load()
// exactly as train_fc, train_cnn, and test load them (784 inputs, 10
// outputs), and hold each image's pixels scaled to 0-1 and its label one
// hot.
//
// Usage: test_mnist <path-to-prepare_data>
//
// prepare_data puts the first 54,000 training images in train.csv and the
// rest in validation.csv, so with only a few here, validation.csv is
// empty; the format is what's being tested.

#include <math.h>
#include <stdint.h>
#include "data_prep.h"
#include "test.h"

#define IMAGE_SIZE (28 * 28)
#define NUM_TRAIN 20
#define NUM_TEST 7

// Pixel p of image i in set s (0 train, 1 test): covers 0 and 255 and
// most values in between.
static uint8_t pixel(int s, int i, int p)
{
  return (uint8_t)((p * 7 + i * 31 + s * 101) % 256);
}

static int label(int s, int i)
{
  return (i * 3 + s) % 10;
}

static void put32(FILE *f, uint32_t v)
{
  const uint8_t b[4] = {(uint8_t)(v >> 24), (uint8_t)(v >> 16), (uint8_t)(v >> 8), (uint8_t)v};
  fwrite(b, 1, 4, f);
}

// Writes one IDX image file and its label file, as MNIST ships them.
static void write_idx(const char *images, const char *labels, int s, int count)
{
  FILE *f = fopen(images, "wb");
  FILE *g = fopen(labels, "wb");
  if (!f || !g) {
    perror("write_idx");
    exit(2);
  }
  put32(f, 2051);
  put32(f, (uint32_t)count);
  put32(f, 28);
  put32(f, 28);
  put32(g, 2049);
  put32(g, (uint32_t)count);
  for (int i = 0; i < count; i++) {
    for (int p = 0; p < IMAGE_SIZE; p++)
      fputc(pixel(s, i, p), f);
    fputc(label(s, i), g);
  }
  if (fclose(f) != 0 || fclose(g) != 0) {
    perror("write_idx");
    exit(2);
  }
}

// Loads one of prepare_data's CSVs and checks it holds images [0, count)
// of set s.
static void check_csv(const char *name, int s, int count)
{
  data_t *d = data_load((char *)test_path(name), IMAGE_SIZE, 10);
  CHECK(d != NULL, "%s: data_load() refused it", name);
  if (!d)
    return;
  CHECK(d->num_rows == count, "%s: %d rows, expected %d", name, d->num_rows, count);
  int pixels_ok = 1, labels_ok = 1;
  for (int i = 0; i < d->num_rows && i < count; i++) {
    for (int p = 0; p < IMAGE_SIZE; p++)
      pixels_ok &= fabsf(d->input[i][p] - pixel(s, i, p) / 255.0f) <= 5e-4f; // written with 4 significant digits
    for (int c = 0; c < 10; c++)
      labels_ok &= d->target[i][c] == (c == label(s, i) ? 1.0f : 0.0f);
  }
  CHECK(pixels_ok, "%s: pixels aren't the images' gray levels scaled to 0-1", name);
  CHECK(labels_ok, "%s: labels aren't one-hot", name);
  data_free(d);
}

int main(int argc, char *argv[])
{
  if (argc != 2) {
    printf("Usage: %s <path-to-prepare_data>\n", argv[0]);
    return 2;
  }
  char prog[1024];
  if (realpath(argv[1], prog) == NULL) {
    perror(argv[1]);
    return 2;
  }
  test_make_dir();
  write_idx(test_path("train-images-idx3-ubyte"), test_path("train-labels-idx1-ubyte"), 0, NUM_TRAIN);
  write_idx(test_path("t10k-images-idx3-ubyte"), test_path("t10k-labels-idx1-ubyte"), 1, NUM_TEST);

  // prepare_data writes its CSVs to the current directory.
  char cmd[2200];
  snprintf(cmd, sizeof(cmd), "cd '%s' && '%s' . > prepare_data.log 2>&1", test_dir, prog);
  CHECK(system(cmd) == 0, "prepare_data failed (see its output below)");
  check_csv("train.csv", 0, NUM_TRAIN);
  check_csv("validation.csv", 0, 0);
  check_csv("test.csv", 1, NUM_TEST);
  if (test_failures) {
    size_t n;
    unsigned char *log = test_read_file(test_path("prepare_data.log"), &n);
    if (log) {
      fwrite(log, 1, n, stdout);
      free(log);
    }
  }
  test_remove_dir();
  return test_finish(argv[0]);
}
