/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Runs on the desktop: turns trained example models, exported with
// `export --inplace`, and the first few rows of a test CSV into
// example_models.c, for bench_examples.c to time on the board. Each model
// gets the outputs the desktop predicts for each row, so the board can check
// it computes the same.
//
// Usage: make_example_models NAME MODEL.inplace TEST.csv ROWS FRAME_INPUTS FRAMES [NAME ...]
//
// A row is FRAMES calls of FRAME_INPUTS inputs each, from a reset state: 1
// frame for a feed-forward model, the sequence length for a recurrent one.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "example_models.h"
#include "nn.h"

static unsigned char *read_file(const char *path, size_t *size)
{
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  fseek(f, 0, SEEK_END);
  *size = (size_t)ftell(f);
  rewind(f);
  unsigned char *data = malloc(*size);
  if (data && fread(data, 1, *size, f) != *size) {
    free(data);
    data = NULL;
  }
  fclose(f);
  return data;
}

// The first `rows` rows of a CSV, `per_row` values from each.
static float *read_rows(const char *path, int rows, int per_row)
{
  FILE *f = fopen(path, "r");
  if (!f)
    return NULL;
  float *v = malloc((size_t)rows * (size_t)per_row * sizeof(float));
  static char line[1 << 20];
  for (int r = 0; v && r < rows; r++) {
    if (!fgets(line, sizeof(line), f)) {
      free(v);
      v = NULL;
      break;
    }
    char *p = line;
    for (int i = 0; i < per_row; i++) {
      char *next;
      v[(size_t)r * per_row + i] = strtof(p, &next);
      if (next == p) {
        fprintf(stderr, "make_example_models: %s row %d has fewer than %d values\n", path, r + 1, per_row);
        exit(1);
      }
      p = next + (*next == ',');
    }
  }
  fclose(f);
  return v;
}

// A float as a C constant: "-1" would be an int, so whole numbers get ".0".
static void print_float(const char *sep, float v)
{
  char buf[32];
  snprintf(buf, sizeof(buf), "%.9g", (double)v);
  printf("%s%s%sf", sep, buf, strpbrk(buf, ".eEn") ? "" : ".0");
}

int main(int argc, char *argv[])
{
  if (argc < 7 || (argc - 1) % 6) {
    fprintf(stderr, "Usage: %s NAME MODEL.inplace TEST.csv ROWS FRAME_INPUTS FRAMES [NAME ...]\n", argv[0]);
    return 1;
  }
  printf("// Written by make_example_models: the example models bench_examples times. Don't edit.\n\n");
  printf("#include \"example_models.h\"\n");
  char entries[8192] = "";
  for (int a = 1; a < argc; a += 6) {
    const char *name = argv[a], *model_path = argv[a + 1], *csv = argv[a + 2];
    const int rows = atoi(argv[a + 3]), frame_inputs = atoi(argv[a + 4]), frames = atoi(argv[a + 5]);
    size_t size;
    unsigned char *data = read_file(model_path, &size);
    nn_t *nn = data ? nn_load_model_inplace(data, size) : NULL;
    if (!nn) {
      fprintf(stderr, "make_example_models: couldn't load %s\n", model_path);
      return 1;
    }
    if ((int)nn->width[0] != frame_inputs) {
      fprintf(stderr, "make_example_models: %s takes %u inputs, not %d\n", model_path, nn->width[0], frame_inputs);
      return 1;
    }
    const int outputs = (int)nn->width[nn->depth - 1];
    float *in = read_rows(csv, rows, frame_inputs * frames);
    if (!in) {
      fprintf(stderr, "make_example_models: couldn't read %d rows of %s\n", rows, csv);
      return 1;
    }

    printf("\nstatic const uint8_t %s_model[] __attribute__((aligned(16))) = {", name);
    for (size_t i = 0; i < size; i++)
      printf("%s0x%02x", i % 16 ? ", " : (i ? ",\n  " : "\n  "), data[i]);
    printf("\n};\n");

    printf("\nstatic const float %s_inputs[] = {", name);
    const size_t n_in = (size_t)rows * frame_inputs * frames;
    for (size_t i = 0; i < n_in; i++)
      print_float(i % 8 ? ", " : (i ? ",\n  " : "\n  "), in[i]);
    printf("\n};\n");

    printf("\nstatic const float %s_expected[] = {", name);
    for (int r = 0; r < rows; r++) {
      nn_reset_state(nn);
      const float *out = NULL;
      for (int t = 0; t < frames; t++)
        out = nn_predict(nn, in + ((size_t)r * frames + t) * frame_inputs);
      for (int j = 0; j < outputs; j++)
        print_float(r || j ? ", " : "\n  ", out[j]);
    }
    printf("\n};\n");

    char entry[512];
    snprintf(entry, sizeof(entry), "  {\"%s\", %s_model, sizeof(%s_model), %s_inputs, %s_expected, %d, %d, %d, %d},\n",
             name, name, name, name, name, rows, frame_inputs, frames, outputs);
    strncat(entries, entry, sizeof(entries) - strlen(entries) - 1);
    nn_free(nn);
    free(data);
    free(in);
  }
  printf("\nconst example_model_t example_models[] = {\n%s};\n", entries);
  printf("const int example_model_count = (int)(sizeof(example_models) / sizeof(example_models[0]));\n");
  return 0;
}
