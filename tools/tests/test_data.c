/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// data_load(), the CSV loader the examples read their training data with:
// which lines it accepts, what it reads from them, and which it refuses.
// Then data_shuffle(): it must keep each row's inputs and targets
// together.

#include <math.h>
#include "data_prep.h"
#include "test.h"

// Loads `text` as a CSV with `inputs` inputs and `outputs` outputs per row.
static data_t *load(const char *text, int inputs, int outputs)
{
  const char *path = test_path("d.csv");
  test_write_file(path, text);
  return data_load((char *)path, inputs, outputs);
}

// Expects `text` to load as `rows` rows whose values, inputs then targets,
// are 1, 2, 3, ... in order.
static void expect_rows(const char *what, const char *text, int inputs, int outputs, int rows)
{
  data_t *d = load(text, inputs, outputs);
  CHECK(d != NULL, "%s: refused", what);
  if (!d)
    return;
  CHECK(d->num_rows == rows, "%s: %d rows, expected %d", what, d->num_rows, rows);
  float want = 1.0f;
  int ok = 1;
  for (int r = 0; r < d->num_rows && r < rows; r++) {
    for (int i = 0; i < inputs; i++, want += 1.0f)
      ok &= d->input[r][i] == want;
    for (int o = 0; o < outputs; o++, want += 1.0f)
      ok &= d->target[r][o] == want;
  }
  CHECK(ok, "%s: values read wrong", what);
  data_free(d);
}

static void expect_refused(const char *what, const char *text, int inputs, int outputs)
{
  data_t *d = load(text, inputs, outputs);
  CHECK(d == NULL, "%s: accepted", what);
  if (d)
    data_free(d);
}

int main(int argc, char *argv[])
{
  test_make_dir();

  // Accepted.
  expect_rows("plain", "1,2,3\n4,5,6\n", 2, 1, 2);
  expect_rows("no newline at the end", "1,2,3\n4,5,6", 2, 1, 2);
  expect_rows("CRLF line endings", "1,2,3\r\n4,5,6\r\n", 2, 1, 2);
  expect_rows("blank and whitespace-only lines", "\n1,2,3\n\n \t\n4,5,6\n\n", 2, 1, 2);
  expect_rows("spaces around fields", " 1 , 2,\t3 \n4 ,5 , 6\n", 2, 1, 2);
  expect_rows("other number forms", "1.0,2e0,+3\n0.4e1,5.,6\n", 2, 1, 2);
  expect_rows("no targets", "1,2\n3,4\n", 2, 0, 2);
  expect_rows("empty file", "", 2, 1, 0);
  {
    // More rows than data_load()'s first allocation, so it has to grow.
    size_t cap = 3000 * 16;
    char *big = malloc(cap), *p = big;
    for (int r = 0; r < 3000; r++)
      p += sprintf(p, "%d,%d\n", 2 * r + 1, 2 * r + 2);
    expect_rows("3000 rows", big, 1, 1, 3000);
    free(big);
  }
  {
    data_t *d = load("-1.5,0.25,-0\n", 2, 1);
    CHECK(d && d->num_rows == 1 && d->input[0][0] == -1.5f && d->input[0][1] == 0.25f && d->target[0][0] == 0.0f,
          "negative and fractional values read wrong");
    if (d)
      data_free(d);
  }

  // Refused: any line without exactly inputs + outputs numbers.
  expect_refused("trailing comma", "1,2,3,\n", 2, 1);
  expect_refused("too few fields", "1,2\n", 2, 1);
  expect_refused("too many fields", "1,2,3,4\n", 2, 1);
  expect_refused("empty field", "1,,3\n", 2, 1);
  expect_refused("leading comma", ",1,2,3\n", 2, 1);
  expect_refused("non-numeric field", "1,x,3\n", 2, 1);
  expect_refused("number followed by text", "1,2abc,3\n", 2, 1);
  expect_refused("semicolons", "1;2;3\n", 2, 1);
  expect_refused("bad line after good ones", "1,2,3\n4,5,6\n7,8\n", 2, 1);
  expect_refused("header line", "a,b,c\n1,2,3\n", 2, 1);
  expect_refused("no inputs asked for", "1,2\n", 0, 2);
  expect_refused("negative outputs asked for", "1,2\n", 2, -1);
  CHECK(data_load((char *)test_path("missing.csv"), 2, 1) == NULL, "missing file: accepted");

  // data_shuffle() moves rows, keeping each row's target with its inputs.
  {
    size_t cap = 500 * 32;
    char *text = malloc(cap), *p = text;
    for (int r = 0; r < 500; r++)
      p += sprintf(p, "%d,%d,%d\n", r, r + 1000, 3 * r);
    data_t *d = load(text, 2, 1);
    free(text);
    CHECK(d && d->num_rows == 500, "shuffle input: didn't load");
    if (d) {
      srand(1);
      data_shuffle(d);
      int paired = 1, moved = 0;
      long sum = 0;
      for (int r = 0; r < d->num_rows; r++) {
        paired &= d->input[r][1] == d->input[r][0] + 1000.0f && d->target[r][0] == 3.0f * d->input[r][0];
        moved += d->input[r][0] != (float)r;
        sum += (long)d->input[r][0];
      }
      CHECK(paired, "data_shuffle() separated a row's target from its inputs");
      CHECK(sum == 499L * 500 / 2, "data_shuffle() lost or duplicated rows");
      CHECK(moved > 400, "data_shuffle() moved only %d of 500 rows", moved);
      data_free(d);
    }
  }

  test_remove_dir();
  (void)argc;
  return test_finish(argv[0]);
}
