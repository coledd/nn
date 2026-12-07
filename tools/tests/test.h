/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// What every test program shares: a CHECK() that counts and reports
// failures without stopping, a scratch directory, and file helpers.
//
// The test programs are compiled without -Ofast (see the Makefile), so
// their own isnan() and float comparisons mean what they say. nn.c is
// compiled with the library's usual flags, so it's tested as it ships.

#ifndef NN_TEST_H
#define NN_TEST_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int test_checks, test_failures;

// Records one check. On failure, prints the file, line, and a message
// formatted like printf(), and carries on.
#define CHECK(cond, ...)                                     \
  do {                                                       \
    test_checks++;                                           \
    if (!(cond)) {                                           \
      test_failures++;                                       \
      printf("FAIL %s:%d: ", __FILE__, __LINE__);            \
      printf(__VA_ARGS__);                                   \
      printf("\n");                                          \
    }                                                        \
  } while (0)

// Prints the summary line, under the program's name (argv[0] without
// its directory), and returns the program's exit status.
static inline int test_finish(const char *argv0)
{
  const char *name = strrchr(argv0, '/') ? strrchr(argv0, '/') + 1 : argv0;
  printf("%s: %d checks, %d failed\n", name, test_checks, test_failures);
  return test_failures ? 1 : 0;
}

static char test_dir[512];

// Creates a fresh scratch directory under $TMPDIR (or /tmp) for this
// program's files. Exits if it can't.
static inline void test_make_dir(void)
{
  const char *tmp = getenv("TMPDIR");
  snprintf(test_dir, sizeof(test_dir), "%s/nn_test_XXXXXX", tmp && *tmp ? tmp : "/tmp");
  if (mkdtemp(test_dir) == NULL) {
    perror("mkdtemp");
    exit(2);
  }
}

// Returns test_dir/name in a static buffer (one of four, used in turn, so
// a few can be live at once).
static inline const char *test_path(const char *name)
{
  static char bufs[4][600];
  static int next;
  char *buf = bufs[next++ % 4];
  snprintf(buf, sizeof(bufs[0]), "%s/%s", test_dir, name);
  return buf;
}

// Removes test_dir and everything in it. Only ever called on the
// directory test_make_dir() just created.
static inline void test_remove_dir(void)
{
  char cmd[600];
  snprintf(cmd, sizeof(cmd), "rm -rf '%s'", test_dir);
  if (system(cmd) != 0)
    fprintf(stderr, "could not remove %s\n", test_dir);
}

// Reads a whole file into a malloc()ed buffer; NULL if it can't.
static inline unsigned char *test_read_file(const char *path, size_t *size)
{
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  unsigned char *buf = n >= 0 ? (unsigned char *)malloc(n ? (size_t)n : 1) : NULL;
  if (buf && fread(buf, 1, (size_t)n, f) != (size_t)n) {
    free(buf);
    buf = NULL;
  }
  fclose(f);
  *size = buf ? (size_t)n : 0;
  return buf;
}

// Writes `text` to a file, replacing it. Exits if it can't.
static inline void test_write_file(const char *path, const char *text)
{
  FILE *f = fopen(path, "wb");
  if (!f || fputs(text, f) == EOF || fclose(f) != 0) {
    perror(path);
    exit(2);
  }
}

// Whether two files hold the same bytes.
static inline int test_same_file(const char *a, const char *b)
{
  size_t na, nb;
  unsigned char *pa = test_read_file(a, &na), *pb = test_read_file(b, &nb);
  int same = pa && pb && na == nb && memcmp(pa, pb, na) == 0;
  free(pa);
  free(pb);
  return same;
}

#endif
