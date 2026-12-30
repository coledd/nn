/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Writes the fuzzers' starting corpus: small, valid models covering every
// layer type, in float and quantized form, each saved in all three file
// formats; the same binary models with fuzz_ops.c's setup byte in front;
// and small valid WAV and CSV files for fuzz_files.c. Starting from real
// files lets the fuzzer reach deep into each parser instead of spending its
// time rediscovering the file headers.
// Usage: make_seeds <ascii-dir> <binary-dir> <inplace-dir> <ops-dir> <wav-dir> <csv-dir>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nn.h"

static nn_t *fc_model(void)
{
  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  nn_add_layer(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  dropout_t dropout = {0.2f};
  nn_add_layer(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &dropout);
  nn_add_layer(nn, LAYER_TYPE_FC, 4, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

static nn_t *cnn_model(void)
{
  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 36, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {6, 6, 1, 2, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  pool_t pool = {6, 6, 2, 2, 2, 2, 2, POOLING_TYPE_MAX, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  cnn_t cnn2 = {3, 3, 2, 2, 2, 2, 1, 1, 0, 0, NN_INIT_HE, NN_INIT_HE, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &cnn2);
  pool_t pool2 = {2, 2, 2, 2, 2, 1, 1, POOLING_TYPE_AVG, 0, 0};
  nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool2);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static nn_t *recurrent_model(void)
{
  nn_t *nn = nn_init();
  nn_add_layer(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  nn_add_layer(nn, LAYER_TYPE_RNN, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  nn_add_layer(nn, LAYER_TYPE_LSTM, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  nn_add_layer(nn, LAYER_TYPE_GRU, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  nn_add_layer(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static int save_all(nn_t *nn, const char *name, char **dirs)
{
  char path[4096];
  int err = 0;
  snprintf(path, sizeof(path), "%s/%s.txt", dirs[0], name);
  err |= nn_save_model_ascii(nn, path);
  snprintf(path, sizeof(path), "%s/%s.bin", dirs[1], name);
  err |= nn_save_model_binary(nn, path);
  snprintf(path, sizeof(path), "%s/%s.inplace", dirs[2], name);
  err |= nn_save_model_inplace(nn, path);
  return err;
}

// Writes fuzz_ops.c seeds: binary model `name` from dirs[1], with each of
// a few setup bytes (optimizer, batch size, BPTT depth, pruning) in front.
static int save_ops_seeds(const char *name, char **dirs)
{
  static const uint8_t setups[] = {0x00, 0x55, 0xae, 0xff};
  char path[4096];
  snprintf(path, sizeof(path), "%s/%s.bin", dirs[1], name);
  FILE *in = fopen(path, "rb");
  if (!in)
    return 1;
  static uint8_t model[1 << 20];
  size_t len = fread(model, 1, sizeof(model), in);
  fclose(in);
  int err = len == 0 || len == sizeof(model);
  for (size_t i = 0; i < sizeof(setups); i++) {
    snprintf(path, sizeof(path), "%s/%s_%02x.ops", dirs[3], name, setups[i]);
    FILE *out = fopen(path, "wb");
    if (!out)
      return 1;
    err |= fwrite(&setups[i], 1, 1, out) != 1 || fwrite(model, 1, len, out) != len;
    err |= fclose(out) != 0;
  }
  return err;
}

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v) { put16(p, (uint16_t)v); put16(p + 2, (uint16_t)(v >> 16)); }

// Writes a 16-bit PCM mono WAV file of `num_samples` samples, with an
// extra chunk before "data" if `extra_chunk`, since real files often have
// one and the decoder has to skip it.
static int save_wav(const char *dir, const char *name, int num_samples, int extra_chunk)
{
  uint8_t buf[512];
  size_t n = 0;
  memcpy(buf, "RIFF", 4); memcpy(buf + 8, "WAVE", 4); n = 12;
  memcpy(buf + n, "fmt ", 4); put32(buf + n + 4, 16);
  put16(buf + n + 8, 1);          // PCM
  put16(buf + n + 10, 1);         // mono
  put32(buf + n + 12, 16000);     // sample rate
  put32(buf + n + 16, 32000);     // byte rate
  put16(buf + n + 20, 2);         // block align
  put16(buf + n + 22, 16);        // bits per sample
  n += 24;
  if (extra_chunk) {
    memcpy(buf + n, "LIST", 4); put32(buf + n + 4, 6); memcpy(buf + n + 8, "INFOab", 6);
    n += 14;
  }
  memcpy(buf + n, "data", 4); put32(buf + n + 4, (uint32_t)num_samples * 2);
  n += 8;
  for (int i = 0; i < num_samples; i++, n += 2)
    put16(buf + n, (uint16_t)(int16_t)((i % 8 - 4) * 4000));
  put32(buf + 4, (uint32_t)n - 8);
  char path[4096];
  snprintf(path, sizeof(path), "%s/%s.wav", dir, name);
  FILE *out = fopen(path, "wb");
  if (!out)
    return 1;
  int err = fwrite(buf, 1, n, out) != n;
  return err | (fclose(out) != 0);
}

// Writes a CSV seed for fuzz_files.c: the two layout bytes it reads first
// (inputs - 1, outputs), then the file.
static int save_csv(const char *dir, const char *name, uint8_t inputs_minus_1, uint8_t outputs, const char *text)
{
  char path[4096];
  snprintf(path, sizeof(path), "%s/%s.csv", dir, name);
  FILE *out = fopen(path, "wb");
  if (!out)
    return 1;
  int err = fputc(inputs_minus_1, out) == EOF || fputc(outputs, out) == EOF || fputs(text, out) == EOF;
  return err | (fclose(out) != 0);
}

int main(int argc, char *argv[])
{
  if (argc != 7) {
    fprintf(stderr, "Usage: %s <ascii-dir> <binary-dir> <inplace-dir> <ops-dir> <wav-dir> <csv-dir>\n", argv[0]);
    return 1;
  }
  char **dirs = argv + 1;
  nn_t *(*builders[])(void) = {fc_model, cnn_model, recurrent_model};
  const char *names[] = {"fc", "cnn", "recurrent"};
  int err = 0;
  for (int i = 0; i < 3; i++) {
    char name[64];
    nn_t *nn = builders[i]();
    if (!nn || nn->depth == 0) {
      fprintf(stderr, "Failed to build the %s model\n", names[i]);
      return 1;
    }
    snprintf(name, sizeof(name), "%s_float", names[i]);
    err |= save_all(nn, name, dirs);
    err |= save_ops_seeds(name, dirs);
    if (nn_quantize(nn) != NN_ERROR_NONE) {
      fprintf(stderr, "Failed to quantize the %s model\n", names[i]);
      nn_free(nn);
      return 1;
    }
    snprintf(name, sizeof(name), "%s_quantized", names[i]);
    err |= save_all(nn, name, dirs);
    err |= save_ops_seeds(name, dirs);
    nn_free(nn);
  }
  err |= save_wav(argv[5], "short", 16, 0);
  err |= save_wav(argv[5], "list_chunk", 64, 1);
  err |= save_csv(argv[6], "three_in_two_out", 2, 2, "0.1,0.2,0.3,1,0\n-1.5, 2e3 ,7,0,1\n\n4,5,6,1,1\r\n");
  err |= save_csv(argv[6], "one_in_no_out", 0, 0, "1\n2.5\n-3\n");
  if (err) {
    fprintf(stderr, "Failed to save a seed\n");
    return 1;
  }
  return 0;
}
