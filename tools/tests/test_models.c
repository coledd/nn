/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

// Saving and loading models: every format, every loader.
//
// 1. Round trips. A model with every layer type, float and quantized, is
//    saved in each format and loaded every way that format can be. The
//    binary and inplace formats must give back exactly the predictions the
//    model made before it was saved, and so must the ascii format, whose
//    values are written with enough digits to read back the same floats.
//    A file in the old ascii format, whose "%f" kept only 6 decimal
//    places, must still load, and predict close to the original. Config
//    fields the ascii format doesn't store must load as zeros.
// 2. NaN and infinity. Every saver must refuse a model whose weights,
//    biases, or scales hold one, leaving the file already at its path
//    alone, and every loader must refuse a file that holds one. The
//    largest, smallest, and signed-zero finite values must save and load.
//    nn_add_layer() must refuse a NaN dropout rate, and nn_quantize() must
//    turn a NaN weight into 0. A quantized FC layer must turn a NaN or
//    infinite input into NaN outputs, inputs all within 2e-30 of 0 into
//    its biases, and inputs spanning more than FLT_MAX into what they give
//    scaled down.
// 3. Read-only models. A model nn_load_model_inplace() aliases into its
//    buffer must refuse to train or quantize, and leave the buffer as it
//    was.
// 4. Training's result. nn_train_checked() must train exactly as
//    nn_train() does, report the same error, and return the reason for
//    each refusal, for which nn_train() must return NaN.
// 5. Optimizer arguments. nn_set_optimizer() must refuse an unknown
//    optimizer and the hyperparameters that would make training ruin the
//    weights, without changing the model, and accept the edges of what's
//    allowed.
// 6. Saving in a chosen format. nn_save_model_format() must write the
//    same file the matching saver does, choose by extension for
//    NN_MODEL_FORMAT_UNKNOWN, and refuse any other format without
//    creating a file.
// 7. Replacing a model file. nn_save_model_replace() must write the same
//    file as nn_save_model_format(), leave no temporary file, and, when it
//    fails -- a NaN weight, a bad format, a missing directory, a disk that
//    fills up partway (simulated with RLIMIT_FSIZE), a rename that can't
//    happen -- leave the file already at the path as it was. Every saver
//    must report a full disk (/dev/full, where there is one).
// 8. Removing neurons. nn_remove_neuron() must leave a model that predicts
//    exactly as the original does with that neuron's outgoing weights set
//    to 0 (in a quantized model, its incoming weights and bias too, so it
//    outputs 0; for an output neuron: the other outputs, unchanged), float
//    and quantized; refuse what it documents refusing without changing the
//    model; reset the optimizer state of the two layers it reshapes and
//    drop a partial mini-batch; and leave a model that saves, loads, and
//    trains. nn_prune_lightest_neuron() must remove the neuron with the
//    smallest nn_get_total_neuron_weight(), until none can be removed.
// 9. CNN and POOL configs in files. The binary and inplace formats store
//    them field by field, so the bytes in a cnn_t's or pool_t's gaps never
//    reach the file, and a build with one-byte enums (-fshort-enums, the
//    default for arm-none-eabi-gcc) writes the same files as one with
//    four-byte enums. Built that way, this program is test_models_short;
//    with --write DIR, it saves every test model there instead, and
//    `make test` compares the two builds' files.
// 10. Quantized inference. Each weight's scale must be its group's
//    largest magnitude over 127 -- a group is a neuron's weights, or all
//    of a CNN output channel's kernels -- and every weight within half a
//    step of the original; biases stay as they were. Each layer with
//    weights must compute, from the inputs it was given (and a recurrent
//    layer, from its previous state), what nn.h documents: those inputs
//    quantized to 8 bits (a recurrent layer's state apart), times its int8
//    weights, summed exactly, scaled, plus its bias, and for a recurrent
//    layer, its step -- checked against an independent implementation
//    here, for CNN layers with and without padding and stride.
// 11. Float convolution and pooling. A CNN layer's outputs must be the
//    convolution written out directly, and a MIN, MAX or AVG POOL layer's
//    each window's minimum, maximum or mean.
//    nn_dequantize() must give exactly the int8 values times their scales,
//    and the quantized model must still predict close to the float one.

#include <float.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include "nn.h"
#include "test.h"

#define STEPS 3     // timesteps run through each model (recurrent ones carry state)
#define MAX_OUT 8   // widest output layer below

static void add(nn_t *nn, layer_type_t type, int width, int activation, void *config)
{
  if (nn_add_layer(nn, type, width, activation, config) != NN_ERROR_NONE) {
    printf("could not build a test model\n");
    exit(2);
  }
}

// FC, DROPOUT, and a softmax OUTPUT.
static nn_t *fc_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  dropout_t dropout = {0.2f};
  add(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &dropout);
  add(nn, LAYER_TYPE_FC, 4, ACTIVATION_FUNCTION_TYPE_GELU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL);
  return nn;
}

// CNN (with padding, then without) and MAX, MIN and AVG POOL.
static nn_t *cnn_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 64, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {8, 8, 1, 2, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  pool_t pool = {8, 8, 2, 2, 2, 2, 2, POOLING_TYPE_MAX, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  pool_t pool_min = {4, 4, 2, 2, 2, 1, 1, POOLING_TYPE_MIN, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool_min);
  cnn_t cnn2 = {3, 3, 2, 2, 2, 2, 1, 1, 0, 0, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &cnn2);
  pool_t pool2 = {2, 2, 2, 2, 2, 1, 1, POOLING_TYPE_AVG, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool2);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

// A 1-D CNN, over a row of 24 samples of 2 channels: 1x5 kernels with
// stride 1 (padded to keep the width), then 1x3 with stride 2, and 1x2
// MAX and 1x3 AVG pools.
static nn_t *cnn_1d_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 24, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {1, 24, 2, 4, 1, 5, 1, 1, 0, 2, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  pool_t pool = {1, 24, 4, 1, 2, 1, 2, POOLING_TYPE_MAX, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  cnn_t cnn2 = {1, 12, 4, 3, 1, 3, 1, 2, 0, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &cnn2);
  pool_t pool2 = {1, 6, 3, 1, 3, 1, 3, POOLING_TYPE_AVG, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool2);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

// Rectangular 2-D kernels and pools: a 3x5 kernel padded 1 and 2 to keep
// a 6x10 plane, a 3x2 MIN pool, then a 2x1 kernel unpadded.
static nn_t *cnn_rect_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 6 * 10, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {6, 10, 1, 3, 3, 5, 1, 1, 1, 2, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &cnn);
  pool_t pool = {6, 10, 3, 3, 2, 3, 2, POOLING_TYPE_MIN, 0, 0};
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  cnn_t cnn2 = {2, 5, 3, 5, 2, 1, 1, 1, 0, 0, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_SILU, &cnn2);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

// RNN, LSTM, and GRU.
static nn_t *recurrent_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 3, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_RNN, 4, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_LSTM, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_GRU, 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static const struct {
  const char *name;
  nn_t *(*build)(void);
} models[] = {{"fc", fc_model},         {"cnn", cnn_model},           {"cnn 1-D", cnn_1d_model},
              {"cnn rect", cnn_rect_model}, {"recurrent", recurrent_model}};
#define NUM_MODELS (int)(sizeof(models) / sizeof(models[0]))

typedef struct {
  float v[STEPS][MAX_OUT];
} preds_t;

// The model's outputs for a fixed sequence of STEPS inputs, starting from
// a reset state.
static preds_t predict_all(nn_t *nn)
{
  preds_t p;
  memset(&p, 0, sizeof(p));
  const int in_w = (int)nn->width[0], out_w = (int)nn->width[nn->depth - 1];
  float *in = malloc(in_w * sizeof(float));
  nn_reset_state(nn);
  for (int s = 0; s < STEPS; s++) {
    for (int i = 0; i < in_w; i++)
      in[i] = sinf(1.3f * (float)i + 0.7f * (float)s);
    const float *out = nn_predict(nn, in);
    if (out)
      memcpy(p.v[s], out, out_w * sizeof(float));
  }
  free(in);
  return p;
}

static float max_diff(const preds_t *a, const preds_t *b)
{
  float d = 0.0f;
  for (int s = 0; s < STEPS; s++)
    for (int i = 0; i < MAX_OUT; i++) {
      float e = fabsf(a->v[s][i] - b->v[s][i]);
      if (!(e <= d)) // also catches NaN
        d = e;
    }
  return d;
}

static int all_finite(const preds_t *p)
{
  for (int s = 0; s < STEPS; s++)
    for (int i = 0; i < MAX_OUT; i++)
      if (!isfinite(p->v[s][i]))
        return 0;
  return 1;
}

// Checks that `m` loaded and predicts exactly `want`, then frees it.
static void expect_same(const char *model, const char *how, nn_t *m, const preds_t *want)
{
  CHECK(m != NULL, "%s: %s failed to load", model, how);
  if (!m)
    return;
  preds_t got = predict_all(m);
  CHECK(memcmp(&got, want, sizeof(got)) == 0, "%s: %s predicts differently (max diff %g)", model, how,
        (double)max_diff(&got, want));
  nn_free(m);
}

static nn_t *load_buffer(const char *path, nn_t *(*loader)(const uint8_t *, size_t), unsigned char **keep)
{
  size_t size;
  unsigned char *buf = test_read_file(path, &size);
  nn_t *m = buf ? loader(buf, size) : NULL;
  if (keep)
    *keep = buf; // an aliasing loader needs the buffer to outlive the model
  else
    free(buf);
  return m;
}

// Rewrites the ascii file at `path` the way the library wrote ascii before
// it used "%.9g": each float on a line of its own with "%f". (Integers --
// quantized weights, the "0" placeholders -- were written as they are now,
// and the dropout rate, on a layer line, with "%g", which still loads.)
// Loaded, it must predict close to `ref`: 6 decimal places move each value
// by at most 5e-7.
static void check_old_ascii(const char *name, const char *path, const preds_t *ref)
{
  size_t size;
  char *text = (char *)test_read_file(path, &size);
  CHECK(text != NULL, "%s: can't read back %s", name, path);
  if (!text)
    return;
  char *old = (char *)malloc(size * 2 + 64), *out = old;
  for (char *line = text; line < text + size;) {
    char *end = memchr(line, '\n', (size_t)(text + size - line));
    size_t len = end ? (size_t)(end - line) : (size_t)(text + size - line);
    if (memchr(line, ' ', len) == NULL && (memchr(line, '.', len) || memchr(line, 'e', len)))
      out += sprintf(out, "%f", strtod(line, NULL));
    else {
      memcpy(out, line, len);
      out += len;
    }
    *out++ = '\n';
    line += len + 1;
  }
  *out = '\0';
  const char *old_path = test_path("old.txt");
  test_write_file(old_path, old);
  free(old);
  free(text);
  nn_t *m = nn_load_model(old_path);
  CHECK(m != NULL, "%s: an old-format ascii file failed to load", name);
  if (!m)
    return;
  const preds_t got = predict_all(m);
  CHECK(max_diff(&got, ref) < 1e-3f, "%s: old-format ascii model predicts %g away from the original", name,
        (double)max_diff(&got, ref));
  nn_free(m);
}

// The ascii format doesn't hold every field of a CNN layer's config
// (weight_init, bias_init), so whatever the file doesn't supply -- those
// fields and the struct's padding -- must come back zero rather than as
// whatever was on the stack.
static void check_ascii_config(const char *name, const char *path)
{
  nn_t *m = nn_load_model_ascii(path);
  CHECK(m != NULL, "%s: ascii load failed", name);
  if (!m)
    return;
  for (int L = 1; L < (int)m->depth; L++) {
    if (m->layer_type[L] != LAYER_TYPE_CNN)
      continue;
    const cnn_t *got = (const cnn_t *)m->config[L];
    cnn_t want;
    memset(&want, 0, sizeof(want));
    want.in_h = got->in_h;
    want.in_w = got->in_w;
    want.in_channels = got->in_channels;
    want.out_channels = got->out_channels;
    want.kernel_h = got->kernel_h;
    want.kernel_w = got->kernel_w;
    want.stride_h = got->stride_h;
    want.stride_w = got->stride_w;
    want.padding_h = got->padding_h;
    want.padding_w = got->padding_w;
    want.out_h = got->out_h;
    want.out_w = got->out_w;
    CHECK(memcmp(got, &want, sizeof(want)) == 0,
          "%s: layer %d's CNN config holds bytes the ascii file didn't supply (weight_init %d, bias_init %d)", name,
          L, (int)got->weight_init, (int)got->bias_init);
  }
  nn_free(m);
}

static void check_round_trips(const char *name, nn_t *nn)
{
  const preds_t ref = predict_all(nn);
  CHECK(all_finite(&ref), "%s: original model predicts a non-finite value", name);
  // Copied, since test_path() reuses its few buffers.
  char bin[600], inp[600], txt[600], bin2[600], txt2[600], txt3[600];
  snprintf(bin, sizeof(bin), "%s", test_path("m.bin"));
  snprintf(inp, sizeof(inp), "%s", test_path("m.inplace"));
  snprintf(txt, sizeof(txt), "%s", test_path("m.txt"));
  snprintf(bin2, sizeof(bin2), "%s", test_path("m2.bin"));
  snprintf(txt2, sizeof(txt2), "%s", test_path("m2.txt"));
  snprintf(txt3, sizeof(txt3), "%s", test_path("m3.txt"));

  // Binary: exact.
  CHECK(nn_save_model_binary(nn, bin) == NN_ERROR_NONE, "%s: binary save failed", name);
  CHECK(nn_model_format(bin) == NN_MODEL_FORMAT_BINARY, "%s: binary file not recognized", name);
  expect_same(name, "nn_load_model_binary()", nn_load_model_binary(bin), &ref);
  expect_same(name, "nn_load_model() of binary", nn_load_model(bin), &ref);
  expect_same(name, "nn_load_model_memory()", load_buffer(bin, nn_load_model_memory, NULL), &ref);

  // Inplace: exact, aliased or copied.
  CHECK(nn_save_model_inplace(nn, inp) == NN_ERROR_NONE, "%s: inplace save failed", name);
  CHECK(nn_model_format(inp) == NN_MODEL_FORMAT_INPLACE, "%s: inplace file not recognized", name);
  unsigned char *buf = NULL;
  expect_same(name, "nn_load_model_inplace()", load_buffer(inp, nn_load_model_inplace, &buf), &ref);
  free(buf);
  expect_same(name, "nn_load_model_inplace_copy()", load_buffer(inp, nn_load_model_inplace_copy, NULL), &ref);
  expect_same(name, "nn_load_model() of inplace", nn_load_model(inp), &ref);

  // Ascii: exact too, and stable.
  CHECK(nn_save_model_ascii(nn, txt) == NN_ERROR_NONE, "%s: ascii save failed", name);
  CHECK(nn_model_format(txt) == NN_MODEL_FORMAT_ASCII, "%s: ascii file not recognized", name);
  nn_t *a = nn_load_model_ascii(txt);
  CHECK(a != NULL, "%s: ascii load failed", name);
  if (!a)
    return;
  const preds_t from_ascii = predict_all(a);
  CHECK(memcmp(&from_ascii, &ref, sizeof(ref)) == 0, "%s: ascii model predicts differently (max diff %g)", name,
        (double)max_diff(&from_ascii, &ref));
  expect_same(name, "nn_load_model() of ascii", nn_load_model(txt), &ref);
  CHECK(nn_save_model_binary(a, bin2) == NN_ERROR_NONE, "%s: binary save of the ascii model failed", name);
  // "%.9g" writes different text for any two different floats, so the
  // same file again means every value came back exactly, including those
  // predictions don't use (a dropout rate).
  CHECK(nn_save_model_ascii(a, txt2) == NN_ERROR_NONE, "%s: ascii re-save failed", name);
  CHECK(test_same_file(txt, txt2), "%s: ascii -> load -> ascii changed the file", name);
  nn_t *b = nn_load_model_binary(bin2);
  CHECK(b != NULL, "%s: binary load of the ascii model failed", name);
  if (b) {
    CHECK(nn_save_model_ascii(b, txt3) == NN_ERROR_NONE, "%s: ascii save from binary failed", name);
    CHECK(test_same_file(txt, txt3), "%s: ascii -> binary -> ascii changed the file", name);
    expect_same(name, "ascii -> binary", b, &from_ascii);
  }
  nn_free(a);
  check_old_ascii(name, txt, &ref);
  check_ascii_config(name, txt);
}

// The three files check_loads() and check_refused() save to. Copied out
// of test_path()'s rotating buffers, so other calls can't overwrite them.
static char txt_path[600], bin_path[600], inp_path[600];

static void set_paths(void)
{
  snprintf(txt_path, sizeof(txt_path), "%s", test_path("v.txt"));
  snprintf(bin_path, sizeof(bin_path), "%s", test_path("v.bin"));
  snprintf(inp_path, sizeof(inp_path), "%s", test_path("v.inplace"));
}

// Loads the files at txt_path, bin_path, and inp_path every way each can
// be loaded, and checks each load succeeds or fails as `want_ok` says.
static void load_all(const char *what, int want_ok)
{
  const char *verdict = want_ok ? "refused it" : "accepted it";
  nn_t *m = nn_load_model_ascii(txt_path);
  CHECK((m != NULL) == want_ok, "%s: nn_load_model_ascii() %s", what, verdict);
  nn_free(m);
  m = nn_load_model_binary(bin_path);
  CHECK((m != NULL) == want_ok, "%s: nn_load_model_binary() %s", what, verdict);
  nn_free(m);
  m = load_buffer(bin_path, nn_load_model_memory, NULL);
  CHECK((m != NULL) == want_ok, "%s: nn_load_model_memory() %s", what, verdict);
  nn_free(m);
  unsigned char *buf = NULL;
  m = load_buffer(inp_path, nn_load_model_inplace, &buf);
  CHECK((m != NULL) == want_ok, "%s: nn_load_model_inplace() %s", what, verdict);
  nn_free(m);
  free(buf);
  m = load_buffer(inp_path, nn_load_model_inplace_copy, NULL);
  CHECK((m != NULL) == want_ok, "%s: nn_load_model_inplace_copy() %s", what, verdict);
  nn_free(m);
}

// Saves `nn` in every format, which must succeed, then loads it every
// way, which must too.
static void check_loads(const char *what, nn_t *nn)
{
  set_paths();
  CHECK(nn_save_model_ascii(nn, txt_path) == NN_ERROR_NONE, "%s: ascii save failed", what);
  CHECK(nn_save_model_binary(nn, bin_path) == NN_ERROR_NONE, "%s: binary save failed", what);
  CHECK(nn_save_model_inplace(nn, inp_path) == NN_ERROR_NONE, "%s: inplace save failed", what);
  load_all(what, 1);
}

// Replaces the one place `from` appears in the file at `path` with `to`.
// False, changing nothing, unless it appears exactly once.
static bool replace_once(const char *path, const void *from, size_t from_len, const void *to, size_t to_len)
{
  size_t size;
  unsigned char *buf = test_read_file(path, &size);
  if (!buf)
    return false;
  size_t at = 0, found = 0;
  for (size_t i = 0; i + from_len <= size; i++) {
    if (memcmp(buf + i, from, from_len) == 0) {
      at = i;
      found++;
    }
  }
  bool ok = found == 1;
  if (ok) {
    FILE *f = fopen(path, "wb");
    ok = f && fwrite(buf, 1, at, f) == at && fwrite(to, 1, to_len, f) == to_len &&
         fwrite(buf + at + from_len, 1, size - at - from_len, f) == size - at - from_len;
    ok = f && fclose(f) == 0 && ok;
  }
  free(buf);
  return ok;
}

// A value no test model holds, so it can be found in a saved file and
// replaced there.
#define SENTINEL 1234.5678f

// For `nn` with the non-finite `bad` at *p: every saver must refuse it and
// leave the file already at its path as it was. Then, so the loaders'
// refusal is still tested, the model is saved with SENTINEL at *p, and
// SENTINEL replaced in each file with `bad`, written as the savers wrote
// it before they refused: in ascii, "%.9g"; otherwise, its bytes.
static void check_refused(const char *what, nn_t *nn, float *p, float bad)
{
  set_paths();
  const char *paths[3] = {txt_path, bin_path, inp_path};
  static const char before[] = "a model saved earlier\n";
  for (int f = 0; f < 3; f++)
    test_write_file(paths[f], before);
  *p = bad;
  CHECK(nn_save_model_ascii(nn, txt_path) == NN_ERROR_INVALID_ARGUMENT, "%s: nn_save_model_ascii() didn't refuse",
        what);
  CHECK(nn_save_model_binary(nn, bin_path) == NN_ERROR_INVALID_ARGUMENT, "%s: nn_save_model_binary() didn't refuse",
        what);
  CHECK(nn_save_model_inplace(nn, inp_path) == NN_ERROR_INVALID_ARGUMENT,
        "%s: nn_save_model_inplace() didn't refuse", what);
  for (int f = 0; f < 3; f++) {
    size_t size;
    unsigned char *buf = test_read_file(paths[f], &size);
    CHECK(buf && size == strlen(before) && memcmp(buf, before, size) == 0, "%s: a refused save changed %s", what,
          paths[f]);
    free(buf);
  }

  *p = SENTINEL;
  CHECK(nn_save_model_ascii(nn, txt_path) == NN_ERROR_NONE && nn_save_model_binary(nn, bin_path) == NN_ERROR_NONE &&
            nn_save_model_inplace(nn, inp_path) == NN_ERROR_NONE,
        "%s: saving with %g in its place failed", what, (double)SENTINEL);
  char good_text[32], bad_text[32];
  snprintf(good_text, sizeof(good_text), "%.9g", (double)SENTINEL);
  snprintf(bad_text, sizeof(bad_text), "%.9g", (double)bad);
  const float good = SENTINEL;
  bool patched = replace_once(txt_path, good_text, strlen(good_text), bad_text, strlen(bad_text)) &&
                 replace_once(bin_path, &good, sizeof(good), &bad, sizeof(bad)) &&
                 replace_once(inp_path, &good, sizeof(good), &bad, sizeof(bad));
  CHECK(patched, "%s: couldn't find %g exactly once in each saved file", what, (double)SENTINEL);
  if (patched)
    load_all(what, 0);
}

// Layer types 7 and 8 are unused (they were placeholders for attention and
// transformer layers): nn_add_layer() and every loader must refuse them.
// The files are fc_model() saved, with its dropout layer, which has no
// weights, relabeled as each in its header (type, width, activation).
static void check_unused_layer_types(void)
{
  srand(1);
  nn_t *nn = fc_model();
  const int L = 2;
  CHECK(nn->layer_type[L] == LAYER_TYPE_DROPOUT, "fc_model()'s layer %d isn't dropout", L);
  const uint32_t width = nn->width[L], act = (uint32_t)nn->activation[L];
  for (int type = 7; type <= 8; type++) {
    char what[48];
    snprintf(what, sizeof(what), "layer type %d", type);
    nn_t *probe = nn_init();
    add(probe, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    CHECK(nn_add_layer(probe, (layer_type_t)type, 4, ACTIVATION_FUNCTION_TYPE_RELU, NULL) ==
              NN_ERROR_UNSUPPORTED_LAYER,
          "%s: nn_add_layer() accepted it", what);
    nn_free(probe);

    set_paths();
    CHECK(nn_save_model_ascii(nn, txt_path) == NN_ERROR_NONE && nn_save_model_binary(nn, bin_path) == NN_ERROR_NONE &&
              nn_save_model_inplace(nn, inp_path) == NN_ERROR_NONE,
          "%s: saving fc_model() failed", what);
    char from_text[48], to_text[48];
    snprintf(from_text, sizeof(from_text), "\n%d %u %u ", (int)LAYER_TYPE_DROPOUT, (unsigned)width, (unsigned)act);
    snprintf(to_text, sizeof(to_text), "\n%d %u %u ", type, (unsigned)width, (unsigned)act);
    unsigned char from_bin[6] = {LAYER_TYPE_DROPOUT}, to_bin[6] = {(unsigned char)type};
    memcpy(from_bin + 1, &width, 4);
    memcpy(to_bin + 1, &width, 4);
    from_bin[5] = to_bin[5] = (unsigned char)act;
    const uint32_t from_inp[3] = {LAYER_TYPE_DROPOUT, width, act}, to_inp[3] = {(uint32_t)type, width, act};
    bool patched = replace_once(txt_path, from_text, strlen(from_text), to_text, strlen(to_text)) &&
                   replace_once(bin_path, from_bin, sizeof(from_bin), to_bin, sizeof(to_bin)) &&
                   replace_once(inp_path, from_inp, sizeof(from_inp), to_inp, sizeof(to_inp));
    CHECK(patched, "%s: couldn't find the dropout layer's header exactly once in each saved file", what);
    if (patched)
      load_all(what, 0);
  }
  nn_free(nn);
}

// Activation NONE silences any layer but INPUT, LSTM and GRU (see
// check_activations()), and every loader must refuse a file that gives it
// one, as nn_add_layer() does. The files are fc_model() saved, with its
// dropout layer's activation relabeled as NONE in its header.
static void check_none_activation_in_files(void)
{
  const char *what = "dropout layer with activation NONE";
  srand(1);
  nn_t *nn = fc_model();
  const int L = 2;
  CHECK(nn->layer_type[L] == LAYER_TYPE_DROPOUT, "fc_model()'s layer %d isn't dropout", L);
  const uint32_t width = nn->width[L], act = (uint32_t)nn->activation[L], none = ACTIVATION_FUNCTION_TYPE_NONE;
  CHECK(act != none, "%s: fc_model()'s dropout layer already has it", what);
  set_paths();
  CHECK(nn_save_model_ascii(nn, txt_path) == NN_ERROR_NONE && nn_save_model_binary(nn, bin_path) == NN_ERROR_NONE &&
            nn_save_model_inplace(nn, inp_path) == NN_ERROR_NONE,
        "%s: saving fc_model() failed", what);
  char from_text[48], to_text[48];
  snprintf(from_text, sizeof(from_text), "\n%d %u %u ", (int)LAYER_TYPE_DROPOUT, (unsigned)width, (unsigned)act);
  snprintf(to_text, sizeof(to_text), "\n%d %u %u ", (int)LAYER_TYPE_DROPOUT, (unsigned)width, (unsigned)none);
  unsigned char from_bin[6] = {LAYER_TYPE_DROPOUT}, to_bin[6] = {LAYER_TYPE_DROPOUT};
  memcpy(from_bin + 1, &width, 4);
  memcpy(to_bin + 1, &width, 4);
  from_bin[5] = (unsigned char)act;
  to_bin[5] = (unsigned char)none;
  const uint32_t from_inp[3] = {LAYER_TYPE_DROPOUT, width, act}, to_inp[3] = {LAYER_TYPE_DROPOUT, width, none};
  bool patched = replace_once(txt_path, from_text, strlen(from_text), to_text, strlen(to_text)) &&
                 replace_once(bin_path, from_bin, sizeof(from_bin), to_bin, sizeof(to_bin)) &&
                 replace_once(inp_path, from_inp, sizeof(from_inp), to_inp, sizeof(to_inp));
  CHECK(patched, "%s: couldn't find the dropout layer's header exactly once in each saved file", what);
  if (patched)
    load_all(what, 0);
  nn_free(nn);
}

static int has_params(nn_t *nn, int layer)
{
  return layer > 0 && nn->layer_type[layer] != LAYER_TYPE_POOL && nn->layer_type[layer] != LAYER_TYPE_DROPOUT;
}

static void check_non_finite(void)
{
  // Built at run time, so the compiler can't fold them.
  volatile float zero = 0.0f, one = 1.0f;
  const float values[] = {zero / zero, -(zero / zero), one / zero, -one / zero,
                          3.4e38f,     -3.4e38f,       1e-45f,     -0.0f};
  const char *value_names[] = {"nan", "-nan", "inf", "-inf", "3.4e38", "-3.4e38", "1e-45", "-0"};
  const int num_values = (int)(sizeof(values) / sizeof(values[0]));
  for (int mi = 0; mi < NUM_MODELS; mi++) {
    for (int quant = 0; quant <= 1; quant++) {
      nn_t *probe = models[mi].build();
      const int depth = (int)probe->depth;
      nn_free(probe);
      for (int layer = 1; layer < depth; layer++) {
        for (int which = 0; which < 2; which++) { // weight (or its scale), then bias
          for (int v = 0; v < num_values; v++) {
            srand(1);
            nn_t *nn = models[mi].build();
            if (!has_params(nn, layer)) {
              nn_free(nn);
              break;
            }
            if (quant && nn_quantize(nn) != NN_ERROR_NONE) {
              CHECK(0, "%s: nn_quantize() failed", models[mi].name);
              nn_free(nn);
              break;
            }
            float *p;
            if (quant)
              p = which == 0 ? &nn->weight_scale[layer][0] : &nn->bias[layer][0];
            else
              p = which == 0 ? &nn->weight[layer][0] : &nn->bias[layer][0];
            char what[160];
            snprintf(what, sizeof(what), "%s%s layer %d %s = %s", quant ? "quantized " : "", models[mi].name, layer,
                     which == 0 ? (quant ? "weight_scale[0]" : "weight[0]") : "bias[0]",
                     value_names[v]);
            if (isfinite(values[v])) {
              *p = values[v];
              check_loads(what, nn);
            } else {
              check_refused(what, nn, p, values[v]);
            }
            nn_free(nn);
          }
        }
      }
    }
  }

  // DROPOUT rate: [0, 1) only.
  const float rates[] = {zero / zero, -(zero / zero), one / zero, -one / zero, 1.0f, -0.1f, 0.0f, 0.5f, 0.999f};
  const int rate_ok[] = {0, 0, 0, 0, 0, 0, 1, 1, 1};
  for (int r = 0; r < (int)(sizeof(rates) / sizeof(rates[0])); r++) {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    dropout_t d = {rates[r]};
    nn_error_t e = nn_add_layer(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &d);
    CHECK((e == NN_ERROR_NONE) == rate_ok[r], "dropout rate %g: nn_add_layer() %s", (double)rates[r],
          rate_ok[r] ? "refused it" : "accepted it");
    nn_free(nn);
  }

  // nn_quantize() of a NaN weight gives 0.
  nn_t *nn = fc_model();
  nn->weight[1][7] = zero / zero;
  CHECK(nn_quantize(nn) == NN_ERROR_NONE, "nn_quantize() of a model with a NaN weight failed");
  if (nn->quantized)
    CHECK(nn->weight_quantized[1][7] == 0, "NaN weight quantized to %d, not 0", nn->weight_quantized[1][7]);
  nn_free(nn);

  // A quantized FC layer's NaN or infinite input makes its outputs NaN, as
  // in a float model. (Layer 1's preacts: its ReLU would turn NaN to 0.)
  const float bad_inputs[] = {zero / zero, one / zero, -one / zero};
  for (int b = 0; b < 3; b++) {
    nn = fc_model();
    if (!nn || nn_quantize(nn) != NN_ERROR_NONE) {
      CHECK(0, "quantizing the model for input %g failed", (double)bad_inputs[b]);
      nn_free(nn);
      continue;
    }
    float in[4] = {0.5f, bad_inputs[b], -0.25f, 1.0f};
    nn_predict(nn, in);
    for (int j = 0; j < (int)nn->width[1]; j++)
      CHECK(isnan(nn->preact[1][j]), "input %g: quantized layer 1's preact %d is %g, not NaN", (double)bad_inputs[b],
            j, (double)nn->preact[1][j]);
    nn_free(nn);
  }

  // Inputs all within 2e-30 of 0 -- subnormal, or just tiny, where 255
  // steps of their range overflow -- count as 0: layer 1 gives its biases.
  const float tiny_inputs[][4] = {{1e-45f, 0.0f, 0.0f, 0.0f}, {1e-38f, -1e-38f, 0.0f, 5e-39f}, {1e-31f, 0.0f, -1e-31f, 0.0f}};
  for (int t = 0; t < 3; t++) {
    nn = fc_model();
    if (!nn || nn_quantize(nn) != NN_ERROR_NONE) {
      CHECK(0, "quantizing the model for tiny inputs %d failed", t);
      nn_free(nn);
      continue;
    }
    float in[4];
    memcpy(in, tiny_inputs[t], sizeof(in));
    nn_predict(nn, in);
    for (int j = 0; j < (int)nn->width[1]; j++)
      CHECK(nn->preact[1][j] == nn->bias[1][j], "tiny inputs %d (%g): layer 1's preact %d is %g, not its bias %g", t,
            (double)in[0], j, (double)nn->preact[1][j], (double)nn->bias[1][j]);
    nn_free(nn);
  }

  // Inputs spanning more than FLT_MAX, whose range hi - lo overflows.
  // Quantizing is exact under scaling by a power of two, so they must give
  // what the same inputs divided by 2^64 give, times 2^64.
  nn = fc_model();
  if (nn && nn_quantize(nn) == NN_ERROR_NONE) {
    const float big = 2e38f, scale = 18446744073709551616.0f; // 2^64
    float in_big[4] = {big, -big, big / 3, 0.0f};
    float in_small[4];
    for (int k = 0; k < 4; k++)
      in_small[k] = in_big[k] / scale;
    float small[5];
    nn_predict(nn, in_small);
    memcpy(small, nn->preact[1], sizeof(small));
    nn_predict(nn, in_big);
    for (int j = 0; j < 5; j++) {
      const double bias = nn->bias[1][j];
      const double want = (small[j] - bias) * (double)scale + bias;
      const double err = fabs(nn->preact[1][j] - want) / (1.0 + fabs(want));
      CHECK(fabs(want) >= FLT_MAX || err <= 1e-5, "inputs spanning %g: layer 1's preact %d is %g, not %g", 2.0 * big, j,
            (double)nn->preact[1][j], want);
    }
  } else
    CHECK(0, "quantizing the model for inputs spanning more than FLT_MAX failed");
  nn_free(nn);
}

// nn_train(), called through a pointer the compiler can't see through.
// With clang and -flto (CC=clang make test), a direct call lets the compiler
// see that nn_train() was built with -ffinite-math-only, conclude its
// result is never NaN, and delete the isnan() test of it -- the limitation
// nn.h warns callers about. This checks the value nn_train() returns.
static float train_opaque(nn_t *nn, float *inputs, float *targets, float rate)
{
  float (*volatile train)(nn_t *, float *, float *, float) = nn_train;
  return train(nn, inputs, targets, rate);
}

static void check_read_only(void)
{
  srand(1);
  nn_t *nn = fc_model();
  const char *inp = test_path("ro.inplace");
  CHECK(nn_save_model_inplace(nn, inp) == NN_ERROR_NONE, "read-only: inplace save failed");
  nn_free(nn);
  size_t size;
  unsigned char *buf = test_read_file(inp, &size);
  unsigned char *orig = buf ? malloc(size) : NULL;
  if (!buf || !orig) {
    CHECK(0, "read-only: could not read %s", inp);
    free(buf);
    free(orig);
    return;
  }
  memcpy(orig, buf, size);
  nn_t *m = nn_load_model_inplace(buf, size);
  CHECK(m != NULL, "read-only: nn_load_model_inplace() failed");
  if (m) {
    float in[4] = {0.1f, -0.2f, 0.3f, 0.4f}, target[3] = {1.0f, 0.0f, 0.0f};
    float loss = 12345.0f;
    CHECK(nn_train_checked(m, in, target, 0.1f, &loss) == NN_ERROR_READ_ONLY_MODEL && loss == 12345.0f,
          "read-only: nn_train_checked() of an aliased model didn't refuse");
    CHECK(isnan(train_opaque(m, in, target, 0.1f)), "read-only: nn_train() of an aliased model didn't return NaN");
    CHECK(nn_quantize(m) == NN_ERROR_READ_ONLY_MODEL, "read-only: nn_quantize() of an aliased model didn't refuse");
    CHECK(nn_predict(m, in) != NULL, "read-only: nn_predict() of an aliased model failed");
    nn_free(m);
  }
  CHECK(memcmp(buf, orig, size) == 0, "read-only: the inplace buffer changed");
  free(buf);
  free(orig);
}

static void check_training(void)
{
  float in[4] = {0.1f, -0.2f, 0.3f, 0.4f}, target[3] = {0.0f, 1.0f, 0.0f};

  // The same model, trained the same steps by each function (the same seed,
  // for dropout), must end up the same and report the same errors.
  srand(1);
  nn_t *a = fc_model();
  srand(1);
  nn_t *b = fc_model();
  srand(1);
  nn_t *c = fc_model();
  bool same = a && b && c;
  for (int step = 0; step < 20 && same; step++) {
    float loss = -1.0f;
    srand(100 + step);
    nn_error_t e = nn_train_checked(a, in, target, 0.05f, &loss);
    srand(100 + step);
    float err = nn_train(b, in, target, 0.05f);
    srand(100 + step);
    nn_error_t e_null = nn_train_checked(c, in, target, 0.05f, NULL);
    same = e == NN_ERROR_NONE && e_null == NN_ERROR_NONE && memcmp(&loss, &err, sizeof(err)) == 0 && isfinite(loss);
    CHECK(same, "training: step %d: nn_train_checked() returned %d (NULL loss: %d), error %g; nn_train() %g", step,
          (int)e, (int)e_null, (double)loss, (double)err);
  }
  if (same) {
    const preds_t pa = predict_all(a), pb = predict_all(b), pc = predict_all(c);
    CHECK(memcmp(&pa, &pb, sizeof(pa)) == 0 && memcmp(&pa, &pc, sizeof(pa)) == 0,
          "training: nn_train_checked() and nn_train() trained differently");
  }
  nn_free(a);
  nn_free(b);
  nn_free(c);

  // A quantized model is dequantized, then trained.
  srand(1);
  nn_t *q = fc_model();
  if (q && nn_quantize(q) == NN_ERROR_NONE) {
    float loss = -1.0f;
    CHECK(nn_train_checked(q, in, target, 0.05f, &loss) == NN_ERROR_NONE && !q->quantized && isfinite(loss),
          "training: nn_train_checked() of a quantized model failed");
  } else {
    CHECK(0, "training: couldn't build a quantized model");
  }
  nn_free(q);

  // An LSTM or GRU output layer is refused, and nothing changes.
  const layer_type_t outputs[2] = {LAYER_TYPE_LSTM, LAYER_TYPE_GRU};
  for (int t = 0; t < 2; t++) {
    srand(1);
    nn_t *r = nn_init();
    add(r, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(r, outputs[t], 3, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
    const preds_t before = predict_all(r);
    float loss = 12345.0f;
    CHECK(nn_train_checked(r, in, target, 0.05f, &loss) == NN_ERROR_UNSUPPORTED_LAYER && loss == 12345.0f,
          "training: nn_train_checked() didn't refuse %s output layer", t ? "a GRU" : "an LSTM");
    CHECK(isnan(train_opaque(r, in, target, 0.05f)), "training: nn_train() of %s output layer didn't return NaN",
          t ? "a GRU" : "an LSTM");
    const preds_t after = predict_all(r);
    CHECK(memcmp(&before, &after, sizeof(before)) == 0, "training: a refused %s model changed",
          t ? "GRU" : "LSTM");
    nn_free(r);
  }
}

// Trains steps steps, seeding rand() (for dropout) the same way every time,
// and returns whether every step succeeded with a finite error.
static bool train_steps(nn_t *nn, int first, int steps)
{
  float in[4] = {0.1f, -0.2f, 0.3f, 0.4f}, target[3] = {0.0f, 1.0f, 0.0f};
  bool ok = true;
  for (int step = first; step < first + steps; step++) {
    float loss = -1.0f;
    srand(100 + step);
    ok = ok && nn_train_checked(nn, in, target, 0.05f, &loss) == NN_ERROR_NONE && isfinite(loss);
  }
  return ok;
}

static void check_save_format(void)
{
  // Every path copied out of test_path()'s rotating buffers.
  char want[4][600], got[600];
  snprintf(want[NN_MODEL_FORMAT_ASCII], sizeof(want[0]), "%s", test_path("f_ascii"));
  snprintf(want[NN_MODEL_FORMAT_BINARY], sizeof(want[0]), "%s", test_path("f_binary"));
  snprintf(want[NN_MODEL_FORMAT_INPLACE], sizeof(want[0]), "%s", test_path("f_inplace"));
  srand(1);
  nn_t *nn = fc_model();
  CHECK(nn_save_model_ascii(nn, want[NN_MODEL_FORMAT_ASCII]) == NN_ERROR_NONE &&
            nn_save_model_binary(nn, want[NN_MODEL_FORMAT_BINARY]) == NN_ERROR_NONE &&
            nn_save_model_inplace(nn, want[NN_MODEL_FORMAT_INPLACE]) == NN_ERROR_NONE,
        "save format: saving the reference files failed");
  static const struct {
    nn_model_format_t format;
    const char *name;    // file to save to
    nn_model_format_t as; // the format it must be written in
  } cases[] = {
    {NN_MODEL_FORMAT_ASCII, "f.model", NN_MODEL_FORMAT_ASCII},
    {NN_MODEL_FORMAT_ASCII, "f.bin", NN_MODEL_FORMAT_ASCII}, // the format given wins over the extension
    {NN_MODEL_FORMAT_BINARY, "f.model", NN_MODEL_FORMAT_BINARY},
    {NN_MODEL_FORMAT_INPLACE, "f.model", NN_MODEL_FORMAT_INPLACE},
    {NN_MODEL_FORMAT_UNKNOWN, "f.txt", NN_MODEL_FORMAT_ASCII},
    {NN_MODEL_FORMAT_UNKNOWN, "f.BIN", NN_MODEL_FORMAT_BINARY},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    snprintf(got, sizeof(got), "%s", test_path(cases[i].name));
    nn_error_t e = nn_save_model_format(nn, got, cases[i].format);
    CHECK(e == NN_ERROR_NONE && test_same_file(got, want[cases[i].as]),
          "save format: format %d to %s returned %d or wrote the wrong file", (int)cases[i].format, cases[i].name,
          (int)e);
    remove(got);
  }
  const int bad[] = {-1, 4, 100};
  for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
    snprintf(got, sizeof(got), "%s", test_path("f_bad.txt"));
    nn_error_t e = nn_save_model_format(nn, got, (nn_model_format_t)bad[i]);
    FILE *f = fopen(got, "rb");
    CHECK(e == NN_ERROR_INVALID_ARGUMENT && f == NULL, "save format: format %d returned %d%s", bad[i], (int)e,
          f ? " and created a file" : "");
    if (f)
      fclose(f);
    remove(got);
  }
  nn_free(nn);
}

// Whether a file or directory exists at `path`.
static bool exists(const char *path)
{
  struct stat st;
  return stat(path, &st) == 0;
}

// Whether the file at `path` holds exactly `text`.
static bool holds(const char *path, const char *text)
{
  size_t size;
  unsigned char *buf = test_read_file(path, &size);
  bool same = buf && size == strlen(text) && memcmp(buf, text, size) == 0;
  free(buf);
  return same;
}

static void check_save_replace(void)
{
  static const char before[] = "a model saved earlier\n";
  char path[600], temp[620], want[600];
  srand(1);
  nn_t *nn = fc_model();

  // Success, over an existing file, in every format.
  static const struct {
    nn_model_format_t format;
    const char *name;
  } cases[] = {
    {NN_MODEL_FORMAT_ASCII, "r.model"},   {NN_MODEL_FORMAT_BINARY, "r.model"}, {NN_MODEL_FORMAT_INPLACE, "r.model"},
    {NN_MODEL_FORMAT_UNKNOWN, "r.txt"},   {NN_MODEL_FORMAT_UNKNOWN, "r.bin"}, // .bin, though the temporary file isn't
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    snprintf(path, sizeof(path), "%s", test_path(cases[i].name));
    snprintf(temp, sizeof(temp), "%s.tmp", path);
    snprintf(want, sizeof(want), "%s", test_path("r_want"));
    test_write_file(path, before);
    nn_error_t e = nn_save_model_replace(nn, path, cases[i].format);
    CHECK(e == NN_ERROR_NONE, "replace: format %d to %s returned %d", (int)cases[i].format, cases[i].name, (int)e);
    CHECK(nn_save_model_format(nn, want, cases[i].format == NN_MODEL_FORMAT_UNKNOWN
                                             ? (strstr(cases[i].name, ".bin") ? NN_MODEL_FORMAT_BINARY
                                                                                : NN_MODEL_FORMAT_ASCII)
                                             : cases[i].format) == NN_ERROR_NONE &&
              test_same_file(path, want),
          "replace: format %d to %s wrote the wrong file", (int)cases[i].format, cases[i].name);
    CHECK(!exists(temp), "replace: format %d to %s left %s behind", (int)cases[i].format, cases[i].name, temp);
    remove(path);
    remove(want);
  }

  // Failures, each leaving the file already at `path` as it was.
  snprintf(path, sizeof(path), "%s", test_path("r_keep.txt"));
  snprintf(temp, sizeof(temp), "%s.tmp", path);
  test_write_file(path, before);
  CHECK(nn_save_model_replace(nn, path, (nn_model_format_t)7) == NN_ERROR_INVALID_ARGUMENT,
        "replace: format 7 wasn't refused");
  CHECK(holds(path, before) && !exists(temp), "replace: refusing format 7 changed the file or left %s", temp);

  const float saved = nn->weight[1][0];
  volatile float zero = 0.0f;
  nn->weight[1][0] = zero / zero;
  CHECK(nn_save_model_replace(nn, path, NN_MODEL_FORMAT_ASCII) == NN_ERROR_INVALID_ARGUMENT,
        "replace: a NaN weight wasn't refused");
  CHECK(holds(path, before) && !exists(temp), "replace: refusing a NaN weight changed the file or left %s", temp);
  nn->weight[1][0] = saved;

  char missing[620];
  snprintf(missing, sizeof(missing), "%s/no/such/dir/m.txt", test_path(""));
  CHECK(nn_save_model_replace(nn, missing, NN_MODEL_FORMAT_ASCII) == NN_ERROR_FILE_WRITE,
        "replace: saving into a missing directory didn't fail with NN_ERROR_FILE_WRITE");

  // A disk that fills up partway: no write may take a file past 64 bytes,
  // far less than the model. (SIGXFSZ would end the program; ignored, the
  // write fails with EFBIG instead.)
  struct rlimit old_limit;
  void (*old_handler)(int) = signal(SIGXFSZ, SIG_IGN);
  if (getrlimit(RLIMIT_FSIZE, &old_limit) == 0) {
    struct rlimit small = old_limit;
    small.rlim_cur = 64;
    if (setrlimit(RLIMIT_FSIZE, &small) == 0) {
      for (int f = NN_MODEL_FORMAT_ASCII; f <= NN_MODEL_FORMAT_INPLACE; f++) {
        nn_error_t e = nn_save_model_replace(nn, path, (nn_model_format_t)f);
        CHECK(e == NN_ERROR_FILE_WRITE, "replace: format %d on a full disk returned %d", f, (int)e);
        CHECK(holds(path, before) && !exists(temp), "replace: format %d on a full disk changed the file or left %s",
              f, temp);
      }
      // What it guards against: saving directly destroys the old file.
      nn_error_t e = nn_save_model_format(nn, path, NN_MODEL_FORMAT_ASCII);
      CHECK(e == NN_ERROR_FILE_WRITE && !holds(path, before),
            "replace: a direct save on a full disk returned %d and kept the old file", (int)e);
      setrlimit(RLIMIT_FSIZE, &old_limit);
    } else {
      CHECK(0, "replace: couldn't lower RLIMIT_FSIZE");
    }
  }
  signal(SIGXFSZ, old_handler);
  remove(path);

  // A rename that can't happen: `path` is a non-empty directory.
  snprintf(path, sizeof(path), "%s", test_path("r_dir"));
  snprintf(temp, sizeof(temp), "%s.tmp", path);
  char inside[640];
  snprintf(inside, sizeof(inside), "%s/f", path);
  if (mkdir(path, 0700) == 0) {
    test_write_file(inside, before);
    CHECK(nn_save_model_replace(nn, path, NN_MODEL_FORMAT_ASCII) == NN_ERROR_FILE_WRITE,
          "replace: renaming over a directory didn't fail with NN_ERROR_FILE_WRITE");
    CHECK(holds(inside, before) && !exists(temp), "replace: a failed rename changed the directory or left %s", temp);
    remove(inside);
    rmdir(path);
  } else {
    CHECK(0, "replace: couldn't make %s", path);
  }

  // Every saver reports a full disk.
  if (exists("/dev/full")) {
    CHECK(nn_save_model_ascii(nn, "/dev/full") == NN_ERROR_FILE_WRITE &&
              nn_save_model_binary(nn, "/dev/full") == NN_ERROR_FILE_WRITE &&
              nn_save_model_inplace(nn, "/dev/full") == NN_ERROR_FILE_WRITE,
          "a save to /dev/full didn't fail with NN_ERROR_FILE_WRITE");
  }
  nn_free(nn);
}

// Only FC layers, so a neuron can be removed from every layer.
static nn_t *prune_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 6, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  add(nn, LAYER_TYPE_FC, 5, ACTIVATION_FUNCTION_TYPE_TANH, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 3, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

// The model's binary file, as a malloc()ed buffer: everything it holds.
static unsigned char *snapshot(nn_t *nn, size_t *size)
{
  char path[600];
  snprintf(path, sizeof(path), "%s", test_path("snapshot.bin"));
  *size = 0;
  if (nn_save_model_binary(nn, path) != NN_ERROR_NONE)
    return NULL;
  unsigned char *buf = test_read_file(path, size);
  remove(path);
  return buf;
}

// Whether nn's binary file is still `before`.
static bool unchanged(nn_t *nn, const unsigned char *before, size_t before_size)
{
  size_t size;
  unsigned char *now = snapshot(nn, &size);
  bool same = now && before && size == before_size && memcmp(now, before, size) == 0;
  free(now);
  return same;
}

// A copy of nn, through its binary file.
static nn_t *clone_model(nn_t *nn)
{
  char path[600];
  snprintf(path, sizeof(path), "%s", test_path("clone.bin"));
  nn_t *copy = nn_save_model_binary(nn, path) == NN_ERROR_NONE ? nn_load_model_binary(path) : NULL;
  remove(path);
  return copy;
}

// Sets every weight from neuron k of `layer` into the next layer to 0.
static void cut_outputs(nn_t *nn, int layer, int k)
{
  const int w = (int)nn->width[layer];
  for (int r = 0; r < (int)nn->width[layer + 1]; r++) {
    if (nn->quantized)
      nn->weight_quantized[layer + 1][r * w + k] = 0;
    else
      nn->weight[layer + 1][r * w + k] = 0.0f;
  }
}

// Whether every one of n floats is 0.
static bool all_zero(const float *v, size_t n)
{
  for (size_t i = 0; i < n; i++)
    if (v[i] != 0.0f)
      return false;
  return v != NULL || n == 0;
}

static void check_remove_neuron(void)
{
  // The exact effect of each removal, from every layer, float and quantized.
  for (int quant = 0; quant <= 1; quant++) {
    srand(1);
    nn_t *probe = prune_model();
    const int depth = (int)probe->depth;
    nn_free(probe);
    for (int layer = 1; layer < depth; layer++) {
      srand(1);
      probe = prune_model();
      const int width = (int)probe->width[layer];
      nn_free(probe);
      for (int k = 0; k < width; k++) {
        srand(1);
        nn_t *a = prune_model();
        srand(1);
        nn_t *b = prune_model();
        if (quant && (nn_quantize(a) != NN_ERROR_NONE || nn_quantize(b) != NN_ERROR_NONE)) {
          CHECK(0, "remove: couldn't quantize");
          nn_free(a);
          nn_free(b);
          continue;
        }
        const char *kind = quant ? "quantized" : "float";
        nn_error_t e = nn_remove_neuron(a, layer, k);
        CHECK(e == NN_ERROR_NONE && (int)a->width[layer] == width - 1, "remove: %s layer %d neuron %d returned %d",
              kind, layer, k, (int)e);
        if (e == NN_ERROR_NONE) {
          const preds_t pa = predict_all(a);
          float diff = 0.0f;
          if (layer + 1 < depth) {
            cut_outputs(b, layer, k);
            if (quant) {
              // The next layer quantizes its inputs over their range,
              // which neuron k's value would still widen. So its incoming
              // weights and bias go too, making it act(0), which is 0 for
              // prune_model()'s ReLU and tanh: always inside the range,
              // and exactly 0 once quantized. Reloaded, since the edited
              // weights' row sums (nn.h's weight_sum) are computed on load.
              const int n = (int)b->width[layer - 1];
              memset(b->weight_quantized[layer] + (size_t)k * n, 0, (size_t)n);
              b->bias[layer][k] = 0.0f;
              nn_t *reloaded = clone_model(b);
              nn_free(b);
              b = reloaded;
            }
            const preds_t pb = b ? predict_all(b) : pa;
            CHECK(b != NULL, "remove: couldn't reload the quantized reference model");
            diff = max_diff(&pa, &pb);
          } else {
            const preds_t pb = predict_all(b);
            for (int st = 0; st < STEPS; st++)
              for (int j = 0; j < width - 1; j++)
                diff = fmaxf(diff, fabsf(pa.v[st][j] - pb.v[st][j < k ? j : j + 1]));
          }
          CHECK(diff < 1e-5f, "remove: %s layer %d neuron %d predicts differently (by %g) from the model without it",
                kind, layer, k, (double)diff);
          check_loads("remove: a model with a neuron removed", a);
        }
        nn_free(a);
        nn_free(b);
      }
    }
  }

  // Refusals, each leaving the model as it was.
  srand(1);
  nn_t *nn = prune_model();
  size_t before_size;
  unsigned char *before = snapshot(nn, &before_size);
  const struct {
    int layer, neuron;
  } bad_args[] = {{0, 0}, {-1, 0}, {4, 0}, {1, -1}, {1, 6}, {3, 3}};
  for (size_t i = 0; i < sizeof(bad_args) / sizeof(bad_args[0]); i++) {
    nn_error_t e = nn_remove_neuron(nn, bad_args[i].layer, bad_args[i].neuron);
    CHECK(e == NN_ERROR_INVALID_ARGUMENT && unchanged(nn, before, before_size),
          "remove: layer %d neuron %d returned %d, or changed the model", bad_args[i].layer, bad_args[i].neuron, (int)e);
  }
  CHECK(nn_remove_neuron(NULL, 1, 0) == NN_ERROR_INVALID_ARGUMENT, "remove: a NULL model wasn't refused");
  free(before);
  nn_free(nn);

  // A layer down to its last neuron.
  nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  add(nn, LAYER_TYPE_FC, 1, ACTIVATION_FUNCTION_TYPE_RELU, NULL);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  before = snapshot(nn, &before_size);
  CHECK(nn_remove_neuron(nn, 1, 0) == NN_ERROR_INVALID_ARGUMENT && unchanged(nn, before, before_size),
        "remove: a layer's last neuron wasn't refused, or the model changed");
  free(before);
  nn_free(nn);

  // Every layer type that can't lose a neuron, or pass the removal on:
  // CNN, POOL, DROPOUT, RNN, LSTM, and GRU, as the layer or the next one.
  int blocked_seen = 0;
  for (int mi = 0; mi < NUM_MODELS; mi++) {
    srand(1);
    nn = models[mi].build();
    for (int layer = 1; layer < (int)nn->depth; layer++) {
      bool blocked = false;
      for (int l = layer; l <= layer + 1 && l < (int)nn->depth; l++) {
        const int t = nn->layer_type[l];
        blocked = blocked || t == LAYER_TYPE_CNN || t == LAYER_TYPE_POOL || t == LAYER_TYPE_DROPOUT ||
                  t == LAYER_TYPE_RNN || t == LAYER_TYPE_LSTM || t == LAYER_TYPE_GRU;
      }
      if (!blocked)
        continue;
      blocked_seen++;
      before = snapshot(nn, &before_size);
      nn_error_t e = nn_remove_neuron(nn, layer, 0);
      CHECK(e == NN_ERROR_UNSUPPORTED_LAYER && unchanged(nn, before, before_size),
            "remove: %s layer %d (type %d) returned %d, or changed the model", models[mi].name, layer,
            (int)nn->layer_type[layer], (int)e);
      CHECK(nn_get_total_neuron_weight(nn, layer, 0) == 0.0f || layer + 1 < (int)nn->depth,
            "remove: %s layer %d has a total weight", models[mi].name, layer);
      free(before);
    }
    nn_free(nn);
  }
  CHECK(blocked_seen >= 8, "remove: only %d blocked layers tried", blocked_seen);

  // A read-only model.
  srand(1);
  nn = prune_model();
  const char *inp = test_path("remove.inplace");
  size_t size;
  unsigned char *buf = nn_save_model_inplace(nn, inp) == NN_ERROR_NONE ? test_read_file(inp, &size) : NULL;
  nn_free(nn);
  unsigned char *orig = buf ? malloc(size) : NULL;
  nn_t *ro = orig ? (memcpy(orig, buf, size), nn_load_model_inplace(buf, size)) : NULL;
  CHECK(ro != NULL, "remove: couldn't load an inplace model");
  if (ro) {
    CHECK(nn_remove_neuron(ro, 1, 0) == NN_ERROR_READ_ONLY_MODEL, "remove: a read-only model wasn't refused");
    CHECK(!nn_prune_lightest_neuron(ro), "prune: a read-only model was pruned");
    CHECK(memcmp(buf, orig, size) == 0, "remove: a read-only model's buffer changed");
    nn_free(ro);
  }
  free(buf);
  free(orig);

  // Optimizer state and a partial mini-batch.
  const nn_optimizer_t opts[2] = {NN_OPTIMIZER_MOMENTUM, NN_OPTIMIZER_ADAM};
  for (int o = 0; o < 2; o++) {
    const char *oname = o ? "Adam" : "Momentum";
    srand(1);
    nn = prune_model();
    bool ok = nn_set_optimizer(nn, opts[o], 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE &&
              nn_set_batch_size(nn, 4) == NN_ERROR_NONE && train_steps(nn, 0, 6);
    CHECK(ok && nn->batch_count == 2, "remove, %s: couldn't train to a partial batch", oname);
    CHECK(nn_remove_neuron(nn, 2, 1) == NN_ERROR_NONE, "remove, %s: removal failed", oname);
    CHECK(nn->batch_count == 0 && nn->weight_grad_sum == NULL, "remove, %s: the partial batch wasn't dropped", oname);
    const size_t w2 = (size_t)nn->width[2] * nn->width[1], w3 = (size_t)nn->width[3] * nn->width[2];
    bool zero = all_zero(nn->weight_moment1[2], w2) && all_zero(nn->bias_moment1[2], nn->width[2]) &&
                all_zero(nn->weight_moment1[3], w3) && all_zero(nn->bias_moment1[3], nn->width[3]);
    if (o)
      zero = zero && all_zero(nn->weight_moment2[2], w2) && all_zero(nn->bias_moment2[2], nn->width[2]) &&
             all_zero(nn->weight_moment2[3], w3) && all_zero(nn->bias_moment2[3], nn->width[3]);
    CHECK(zero, "remove, %s: the reshaped layers' optimizer state wasn't reset", oname);
    CHECK(train_steps(nn, 6, 10) && nn_train_flush(nn, 0.05f) == NN_ERROR_NONE,
          "remove, %s: training after a removal failed", oname);
    const preds_t p = predict_all(nn);
    CHECK(all_finite(&p), "remove, %s: predictions after training aren't finite", oname);
    nn_free(nn);
  }

  // nn_prune_lightest_neuron(), float and quantized, until nothing's left
  // to remove: hidden layers only, never below one neuron.
  for (int quant = 0; quant <= 1; quant++) {
    const char *kind = quant ? "quantized" : "float";
    srand(1);
    nn = prune_model();
    if (quant && nn_quantize(nn) != NN_ERROR_NONE) {
      CHECK(0, "prune: couldn't quantize");
      nn_free(nn);
      continue;
    }
    int pruned = 0;
    for (;;) {
      int want_layer = -1, want_neuron = -1;
      float lightest = FLT_MAX;
      for (int layer = 1; layer < (int)nn->depth - 1; layer++) {
        if (nn->width[layer] <= 1)
          continue;
        for (int k = 0; k < (int)nn->width[layer]; k++) {
          // The total by hand: |incoming| + |outgoing| weights.
          const int in = (int)nn->width[layer - 1], w = (int)nn->width[layer];
          float total = 0.0f;
          for (int i = 0; i < in; i++)
            total += quant ? fabsf((float)nn->weight_quantized[layer][k * in + i] * nn->weight_scale[layer][k])
                           : fabsf(nn->weight[layer][k * in + i]);
          for (int r = 0; r < (int)nn->width[layer + 1]; r++)
            total += quant ? fabsf((float)nn->weight_quantized[layer + 1][r * w + k] * nn->weight_scale[layer + 1][r])
                           : fabsf(nn->weight[layer + 1][r * w + k]);
          const float got = nn_get_total_neuron_weight(nn, layer, k);
          CHECK(fabsf(got - total) <= 1e-5f * fmaxf(1.0f, total),
                "prune, %s: nn_get_total_neuron_weight(layer %d, neuron %d) = %g, not %g", kind, layer, k,
                (double)got, (double)total);
          if (got < lightest) {
            lightest = got;
            want_layer = layer;
            want_neuron = k;
          }
        }
      }
      nn_t *expect = clone_model(nn);
      const bool did = nn_prune_lightest_neuron(nn);
      if (want_layer < 0) {
        CHECK(!did, "prune, %s: pruned with nothing left to remove", kind);
        nn_free(expect);
        break;
      }
      CHECK(did && expect && nn_remove_neuron(expect, want_layer, want_neuron) == NN_ERROR_NONE,
            "prune, %s: pruning %d failed", kind, pruned + 1);
      size_t esize;
      unsigned char *ebuf = expect ? snapshot(expect, &esize) : NULL;
      CHECK(did && unchanged(nn, ebuf, esize), "prune, %s: pruning %d didn't remove layer %d neuron %d", kind,
            pruned + 1, want_layer, want_neuron);
      free(ebuf);
      nn_free(expect);
      if (!did)
        break;
      pruned++;
    }
    CHECK(pruned == 9 && nn->width[1] == 1 && nn->width[2] == 1 && nn->width[3] == 3,
          "prune, %s: pruned %d neurons, leaving widths %u, %u, %u", kind, pruned, (unsigned)nn->width[1],
          (unsigned)nn->width[2], (unsigned)nn->width[3]);
    nn_free(nn);
  }
}

// A model with a CNN and a POOL layer, from configs whose every byte,
// padding included, starts as `fill`.
static nn_t *config_model(unsigned char fill)
{
  srand(1);
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 36, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn;
  memset(&cnn, fill, sizeof(cnn));
  cnn.in_h = 6, cnn.in_w = 6, cnn.in_channels = 1, cnn.out_channels = 2, cnn.kernel_h = 3, cnn.kernel_w = 5;
  cnn.stride_h = 1, cnn.stride_w = 2, cnn.padding_h = 1, cnn.padding_w = 2;
  cnn.weight_init = NN_INIT_HE, cnn.bias_init = NN_INIT_ZEROS;
  cnn.out_h = 0, cnn.out_w = 0;
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  pool_t pool;
  memset(&pool, fill, sizeof(pool));
  pool.in_h = 6, pool.in_w = 3, pool.channels = 2, pool.pool_h = 2, pool.pool_w = 3, pool.stride_h = 2, pool.stride_w = 1;
  pool.pooling_type = POOLING_TYPE_AVG, pool.out_h = 0, pool.out_w = 0;
  add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static void check_config_bytes(void)
{
#ifdef TEST_SHORT_ENUMS
  // Otherwise this build tests nothing test_models doesn't.
  CHECK(sizeof(nn_init_t) == 1 && sizeof(cnn_t) == 18 && sizeof(pool_t) == 14,
        "short enums: enums are %zu bytes, cnn_t %zu, pool_t %zu", sizeof(nn_init_t), sizeof(cnn_t), sizeof(pool_t));
#endif
  char path[2][2][600];
  for (int f = 0; f < 2; f++) {
    nn_t *nn = config_model(f ? 0xff : 0x00);
    snprintf(path[f][0], sizeof(path[f][0]), "%s", test_path(f ? "cfg_ff.bin" : "cfg_00.bin"));
    snprintf(path[f][1], sizeof(path[f][1]), "%s", test_path(f ? "cfg_ff.inplace" : "cfg_00.inplace"));
    CHECK(nn_save_model_binary(nn, path[f][0]) == NN_ERROR_NONE && nn_save_model_inplace(nn, path[f][1]) == NN_ERROR_NONE,
          "config bytes: saving failed");
    nn_free(nn);
  }
  CHECK(test_same_file(path[0][0], path[1][0]), "config bytes: a cnn_t's or pool_t's padding reached a binary file");
  CHECK(test_same_file(path[0][1], path[1][1]), "config bytes: a cnn_t's or pool_t's padding reached an inplace file");
  // Every field comes back.
  nn_t *loaded[2] = {nn_load_model_binary(path[0][0]), NULL};
  size_t size;
  unsigned char *buf = test_read_file(path[0][1], &size);
  loaded[1] = buf ? nn_load_model_inplace_copy(buf, size) : NULL;
  free(buf);
  for (int i = 0; i < 2; i++) {
    nn_t *m = loaded[i];
    CHECK(m != NULL, "config bytes: %s load failed", i ? "inplace" : "binary");
    if (!m)
      continue;
    const cnn_t *c = m->config[1];
    const pool_t *p = m->config[2];
    CHECK(c->in_h == 6 && c->in_w == 6 && c->in_channels == 1 && c->out_channels == 2 && c->kernel_h == 3 &&
              c->kernel_w == 5 && c->stride_h == 1 && c->stride_w == 2 && c->padding_h == 1 && c->padding_w == 2 &&
              c->weight_init == NN_INIT_HE && c->bias_init == NN_INIT_ZEROS && c->out_h == 6 && c->out_w == 3,
          "config bytes: %s load changed the cnn_t", i ? "inplace" : "binary");
    CHECK(p->in_h == 6 && p->in_w == 3 && p->channels == 2 && p->pool_h == 2 && p->pool_w == 3 && p->stride_h == 2 &&
              p->stride_w == 1 && p->pooling_type == POOLING_TYPE_AVG && p->out_h == 3 && p->out_w == 1,
          "config bytes: %s load changed the pool_t", i ? "inplace" : "binary");
    nn_free(m);
  }
}

// --write DIR: every test model, float and quantized, in binary and
// inplace format, for `make test` to compare across builds.
static int write_models(const char *dir)
{
  int failed = 0;
  for (int mi = 0; mi < NUM_MODELS + 1; mi++) {
    for (int quant = 0; quant <= 1; quant++) {
      srand(1);
      nn_t *nn = mi < NUM_MODELS ? models[mi].build() : config_model(0);
      const char *name = mi < NUM_MODELS ? models[mi].name : "config";
      if (quant && nn_quantize(nn) != NN_ERROR_NONE)
        failed = 1;
      char bin[600], inp[600];
      snprintf(bin, sizeof(bin), "%s/%s%s.bin", dir, name, quant ? "_q" : "");
      snprintf(inp, sizeof(inp), "%s/%s%s.inplace", dir, name, quant ? "_q" : "");
      if (nn_save_model_binary(nn, bin) != NN_ERROR_NONE || nn_save_model_inplace(nn, inp) != NN_ERROR_NONE)
        failed = 1;
      nn_free(nn);
    }
  }
  if (failed)
    fprintf(stderr, "could not write the models to %s\n", dir);
  return failed;
}

static void check_optimizer_args(void)
{
  // Arguments nn_set_optimizer() must refuse: each would make training
  // turn the weights NaN (or, for momentum, grow without bound), or isn't
  // an optimizer at all.
  static const struct {
    const char *what;
    int optimizer;
    float momentum, beta2, epsilon;
  } bad[] = {
    {"MOMENTUM momentum 1", NN_OPTIMIZER_MOMENTUM, 1.0f, 0.0f, 0.0f},
    {"MOMENTUM momentum 1.5", NN_OPTIMIZER_MOMENTUM, 1.5f, 0.0f, 0.0f},
    {"MOMENTUM momentum -0.1", NN_OPTIMIZER_MOMENTUM, -0.1f, 0.0f, 0.0f},
    {"MOMENTUM momentum NaN", NN_OPTIMIZER_MOMENTUM, NAN, 0.0f, 0.0f},
    {"MOMENTUM momentum infinity", NN_OPTIMIZER_MOMENTUM, INFINITY, 0.0f, 0.0f},
    {"ADAM beta1 1", NN_OPTIMIZER_ADAM, 1.0f, 0.999f, 1e-8f},
    {"ADAM beta1 -0.1", NN_OPTIMIZER_ADAM, -0.1f, 0.999f, 1e-8f},
    {"ADAM beta1 NaN", NN_OPTIMIZER_ADAM, NAN, 0.999f, 1e-8f},
    {"ADAM beta2 1", NN_OPTIMIZER_ADAM, 0.9f, 1.0f, 1e-8f},
    {"ADAM beta2 -1", NN_OPTIMIZER_ADAM, 0.9f, -1.0f, 1e-8f},
    {"ADAM beta2 NaN", NN_OPTIMIZER_ADAM, 0.9f, NAN, 1e-8f},
    {"ADAM beta2 -infinity", NN_OPTIMIZER_ADAM, 0.9f, -INFINITY, 1e-8f},
    {"ADAM epsilon 0", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 0.0f},
    {"ADAM epsilon -1e-8", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, -1e-8f},
    {"ADAM epsilon NaN", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, NAN},
    {"ADAM epsilon infinity", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, INFINITY},
    {"ADAM epsilon just under 1e-30", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 9.999999e-31f},
    {"ADAM epsilon FLT_MIN", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, FLT_MIN},
    {"optimizer 3", 3, 0.9f, 0.999f, 1e-8f},
    {"optimizer -1", -1, 0.9f, 0.999f, 1e-8f},
  };
  // a gets every refused call, b none: both must then train the same.
  srand(1);
  nn_t *a = fc_model();
  srand(1);
  nn_t *b = fc_model();
  CHECK(nn_set_optimizer(a, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE &&
            nn_set_optimizer(b, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f) == NN_ERROR_NONE,
        "optimizer: nn_set_optimizer() refused Adam 0.9/0.999/1e-8");
  CHECK(train_steps(a, 0, 3) && train_steps(b, 0, 3), "optimizer: Adam training failed");
  const uint32_t step = a->adam_step;
  float *moment1 = a->weight_moment1[1], *moment2 = a->weight_moment2[1];
  for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
    nn_error_t e = nn_set_optimizer(a, (nn_optimizer_t)bad[i].optimizer, bad[i].momentum, bad[i].beta2, bad[i].epsilon);
    CHECK(e == NN_ERROR_INVALID_ARGUMENT, "optimizer: %s returned %d, not NN_ERROR_INVALID_ARGUMENT", bad[i].what,
          (int)e);
    CHECK(a->optimizer == NN_OPTIMIZER_ADAM && a->optimizer_momentum == 0.9f && a->optimizer_beta2 == 0.999f &&
              a->optimizer_epsilon == 1e-8f && a->adam_step == step && a->weight_moment1[1] == moment1 &&
              a->weight_moment2[1] == moment2,
          "optimizer: refusing %s changed the model's optimizer", bad[i].what);
  }
  CHECK(train_steps(a, 3, 5) && train_steps(b, 3, 5), "optimizer: Adam training failed after refused calls");
  const preds_t pa = predict_all(a), pb = predict_all(b);
  CHECK(memcmp(&pa, &pb, sizeof(pa)) == 0, "optimizer: refused calls changed how the model trains");
  nn_free(a);
  nn_free(b);

  // The edges of what's allowed, which must be accepted and train. SGD
  // ignores the other three arguments, whatever they are.
  static const struct {
    const char *what;
    nn_optimizer_t optimizer;
    float momentum, beta2, epsilon;
  } good[] = {
    {"SGD with NaN arguments", NN_OPTIMIZER_SGD, NAN, NAN, NAN},
    {"SGD with out-of-range arguments", NN_OPTIMIZER_SGD, 5.0f, -1.0f, 0.0f},
    {"MOMENTUM momentum 0", NN_OPTIMIZER_MOMENTUM, 0.0f, 0.0f, 0.0f},
    {"MOMENTUM momentum just under 1", NN_OPTIMIZER_MOMENTUM, 0.99999994f, NAN, NAN},
    {"ADAM betas 0", NN_OPTIMIZER_ADAM, 0.0f, 0.0f, 1e-8f},
    {"ADAM betas just under 1", NN_OPTIMIZER_ADAM, 0.99999994f, 0.99999994f, 1e-8f},
    {"ADAM smallest epsilon", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-30f},
    {"ADAM largest epsilon", NN_OPTIMIZER_ADAM, 0.9f, 0.999f, FLT_MAX},
  };
  for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
    srand(1);
    nn_t *nn = fc_model();
    nn_error_t e = nn_set_optimizer(nn, good[i].optimizer, good[i].momentum, good[i].beta2, good[i].epsilon);
    CHECK(e == NN_ERROR_NONE && nn->optimizer == good[i].optimizer, "optimizer: %s returned %d", good[i].what, (int)e);
    CHECK(e != NN_ERROR_NONE || train_steps(nn, 0, 5), "optimizer: training with %s failed", good[i].what);
    nn_free(nn);
  }
}

// Layer L's weight rows, their length, and its bias count, as nn.c's
// nn_layer_shape() has them: a row per neuron (FC), per output and input
// channel (CNN), or per gate and unit (RNN, LSTM, GRU), each with its own
// scale; one scale for all of a layer's biases.
static bool param_shape(const nn_t *nn, int L, int *rows, int *row_len, int *bias_count)
{
  const int w = (int)nn->width[L], prev = (int)nn->width[L - 1];
  switch (nn->layer_type[L]) {
    case LAYER_TYPE_POOL:
    case LAYER_TYPE_DROPOUT:
      return false;
    case LAYER_TYPE_CNN: {
      const cnn_t *c = nn->config[L];
      *rows = c->out_channels * c->in_channels;
      *row_len = c->kernel_h * c->kernel_w;
      *bias_count = c->out_channels;
      return true;
    }
    case LAYER_TYPE_RNN:
    case LAYER_TYPE_LSTM:
    case LAYER_TYPE_GRU: {
      const int gates = nn->layer_type[L] == LAYER_TYPE_LSTM ? 4 : nn->layer_type[L] == LAYER_TYPE_GRU ? 3 : 1;
      *rows = gates * w;
      *row_len = prev + w;
      *bias_count = gates * w;
      return true;
    }
    default:
      *rows = w;
      *row_len = prev;
      *bias_count = w;
      return true;
  }
}

// How nn_quantize() groups layer L's weights under one scale each, as nn.h
// documents it: a neuron's (or gate row's) weights, or all of a CNN output
// channel's kernels. False for a layer without weights.
static bool scale_shape(const nn_t *nn, int L, int *groups, int *group_len)
{
  int rows, row_len, bias_count;
  if (!param_shape(nn, L, &rows, &row_len, &bias_count))
    return false;
  if (nn->layer_type[L] == LAYER_TYPE_CNN) {
    const cnn_t *c = nn->config[L];
    *groups = c->out_channels;
    *group_len = c->in_channels * row_len;
  } else {
    *groups = rows;
    *group_len = row_len;
  }
  return true;
}

// Whether `scale` is what nn_quantize() documents for values whose largest
// magnitude is `max_abs`, and every value is within half a step of its
// quantized value -- reporting the first that isn't.
static bool check_scale(const char *what, const float *orig, const int8_t *q, int n, float scale)
{
  float max_abs = 0.0f;
  int max_q = 0;
  for (int i = 0; i < n; i++) {
    max_abs = fmaxf(max_abs, fabsf(orig[i]));
    max_q = abs(q[i]) > max_q ? abs(q[i]) : max_q;
  }
  const float expected = max_abs > 0.0f ? max_abs / 127.0f : 1e-8f;
  if (!(fabsf(scale - expected) <= 1e-6f * expected)) {
    CHECK(0, "%s: scale %g, should be %g", what, (double)scale, (double)expected);
    return false;
  }
  if (max_abs > 0.0f && max_q != 127) {
    CHECK(0, "%s: the largest value quantized to %d, not 127", what, max_q);
    return false;
  }
  for (int i = 0; i < n; i++) {
    if (!(fabsf(orig[i] - (float)q[i] * scale) <= 0.5f * scale * (1.0f + 1e-5f))) {
      CHECK(0, "%s: value %d, %g, quantized to %d * %g", what, i, (double)orig[i], q[i], (double)scale);
      return false;
    }
  }
  return true;
}

// A quantized layer's n inputs x as nn.h documents them -- written apart
// from nn.c's -- each as its 8-bit value less the zero point, into d.
// Returns the scale, 0 for inputs all within 2e-30 of 0 (which nn.c treats
// as 0, so d is all 0 too).
static float reference_inputs(const float *x, int n, long *d)
{
  float lo = 0.0f, hi = 0.0f;
  for (int k = 0; k < n; k++) {
    lo = x[k] < lo ? x[k] : lo;
    hi = x[k] > hi ? x[k] : hi;
  }
  if (!(hi - lo >= 2e-30f)) {
    for (int k = 0; k < n; k++)
      d[k] = 0;
    return 0.0f;
  }
  const float inv = 255.0f / (hi - lo);
  const long zero = lrintf(-lo * inv);
  for (int k = 0; k < n; k++) {
    long q = lrintf(x[k] * inv) + zero;
    q = q < 0 ? 0 : q > 255 ? 255 : q;
    d[k] = q - zero;
  }
  return (hi - lo) / 255.0f;
}

// What an FC or OUTPUT layer of a quantized model should compute for one
// neuron, from its n inputs x, its int8 weights w, and its scale: summed
// in 64-bit, to check nn.c's by.
static double int8_reference(const float *x, int n, const int8_t *w, float w_scale, float bias)
{
  long *d = malloc((size_t)n * sizeof(long));
  const float in_scale = reference_inputs(x, n, d);
  int64_t acc = 0;
  for (int k = 0; k < n; k++)
    acc += (int64_t)d[k] * w[k];
  free(d);
  return (double)acc * in_scale * w_scale + bias;
}

// The same for a CNN layer L of a quantized model, from its actual inputs:
// the largest difference, relative to 1 + |value|, of any of its preacts
// from what nn.h says. The convolution is written out directly, with
// padding taps skipped (they stand for 0), rather than nn.c's way.
static float cnn_int8_error(const nn_t *nn, int L)
{
  const cnn_t *c = nn->config[L];
  const int n = (int)nn->width[L - 1], kh = c->kernel_h, kw = c->kernel_w;
  long *d = malloc((size_t)n * sizeof(long));
  const float in_scale = reference_inputs(nn->neuron[L - 1], n, d);
  float worst = 0.0f;
  for (int oc = 0; oc < c->out_channels; oc++)
    for (int oy = 0; oy < c->out_h; oy++)
      for (int ox = 0; ox < c->out_w; ox++) {
        int64_t acc = 0;
        for (int ic = 0; ic < c->in_channels; ic++)
          for (int ky = 0; ky < kh; ky++)
            for (int kx = 0; kx < kw; kx++) {
              const int iy = oy * c->stride_h - c->padding_h + ky, ix = ox * c->stride_w - c->padding_w + kx;
              if (iy < 0 || iy >= c->in_h || ix < 0 || ix >= c->in_w)
                continue;
              const int8_t w = nn->weight_quantized[L][((oc * c->in_channels + ic) * kh + ky) * kw + kx];
              acc += (int64_t)d[(ic * c->in_h + iy) * c->in_w + ix] * w;
            }
        const double want = (double)acc * in_scale * nn->weight_scale[L][oc] + nn->bias[L][oc];
        const double got = nn->preact[L][(oc * c->out_h + oy) * c->out_w + ox];
        const float err = (float)(fabs(got - want) / (1.0 + fabs(want)));
        worst = err > worst || err != err ? err : worst;
      }
  free(d);
  return worst;
}

// The same for a recurrent layer L of a quantized model, from its actual
// inputs and the previous state its cache kept: its inputs and its state
// quantized apart, each row's two halves summed in 64-bit, scaled, plus
// its bias, then the layer's own step, in double. Compares an RNN's
// preacts, an LSTM's new state and cell, and a GRU's new state.
static float recurrent_int8_error(const nn_t *nn, int L)
{
  const int nx = (int)nn->width[L - 1], nh = (int)nn->width[L], row_len = nx + nh;
  const uint8_t type = nn->layer_type[L];
  const int gates = type == LAYER_TYPE_LSTM ? 4 : type == LAYER_TYPE_GRU ? 3 : 1;
  const float *h_prev = type == LAYER_TYPE_RNN    ? nn->rnn_hidden_prev[L]
                        : type == LAYER_TYPE_LSTM ? nn->lstm_cache[L] + nh
                                                  : nn->gru_cache[L];
  long *dx = malloc((size_t)nx * sizeof(long)), *dh = malloc((size_t)nh * sizeof(long));
  const float sx = reference_inputs(nn->neuron[L - 1], nx, dx), sh = reference_inputs(h_prev, nh, dh);
  // Each row's x part and h part, scaled by the row's scale.
  double *xp = malloc((size_t)gates * nh * sizeof(double)), *hp = malloc((size_t)gates * nh * sizeof(double));
  for (int r = 0; r < gates * nh; r++) {
    const int8_t *w = nn->weight_quantized[L] + (size_t)r * row_len;
    int64_t ax = 0, ah = 0;
    for (int k = 0; k < nx; k++)
      ax += (int64_t)dx[k] * w[k];
    for (int k = 0; k < nh; k++)
      ah += (int64_t)dh[k] * w[nx + k];
    xp[r] = (double)ax * sx * nn->weight_scale[L][r];
    hp[r] = (double)ah * sh * nn->weight_scale[L][r];
  }
  float worst = 0.0f;
  for (int j = 0; j < nh; j++) {
    const float *b = nn->bias[L];
    double want, got = nn->neuron[L][j];
    if (type == LAYER_TYPE_RNN) {
      want = xp[j] + hp[j] + b[j];
      got = nn->preact[L][j];
    } else if (type == LAYER_TYPE_LSTM) {
      const double gi = 1.0 / (1.0 + exp(-(xp[j] + hp[j] + b[j])));
      const double gf = 1.0 / (1.0 + exp(-(xp[nh + j] + hp[nh + j] + b[nh + j])));
      const double gg = tanh(xp[2 * nh + j] + hp[2 * nh + j] + b[2 * nh + j]);
      const double go = 1.0 / (1.0 + exp(-(xp[3 * nh + j] + hp[3 * nh + j] + b[3 * nh + j])));
      const double c = gf * nn->lstm_cache[L][j] + gi * gg;
      const float cell_err = (float)(fabs(nn->lstm_cell[L][j] - c) / (1.0 + fabs(c)));
      worst = cell_err > worst || cell_err != cell_err ? cell_err : worst;
      want = go * tanh(c);
    } else {
      const double gr = 1.0 / (1.0 + exp(-(xp[j] + hp[j] + b[j])));
      const double gz = 1.0 / (1.0 + exp(-(xp[nh + j] + hp[nh + j] + b[nh + j])));
      const double gn = tanh(xp[2 * nh + j] + b[2 * nh + j] + gr * hp[2 * nh + j]);
      want = (1.0 - gz) * h_prev[j] + gz * gn;
    }
    const float err = (float)(fabs(got - want) / (1.0 + fabs(want)));
    worst = err > worst || err != err ? err : worst;
  }
  free(dx);
  free(dh);
  free(xp);
  free(hp);
  return worst;
}

// Each activation function (but softmax, which isn't per value) against
// its formula in double: an FC layer with zero weights, so each neuron's
// preact is its bias, set to values from -12 to 12. nn.c applies them a
// layer at a time, through a table of cases; this catches a case that
// names the wrong function, which test_grad can miss, since a function
// and its own derivative still agree. Then the monotonic ones, over a
// sweep: none may ever decrease.
static double reference_activation(int act, double a)
{
  switch (act) {
    case ACTIVATION_FUNCTION_TYPE_NONE: return 0.0;
    case ACTIVATION_FUNCTION_TYPE_LINEAR: return a;
    case ACTIVATION_FUNCTION_TYPE_RELU: return a >= 0 ? a : 0.0;
    case ACTIVATION_FUNCTION_TYPE_LEAKY_RELU: return a > 0 ? a : 0.01 * a;
    case ACTIVATION_FUNCTION_TYPE_ELU: return a >= 0 ? a : exp(a) - 1.0;
    case ACTIVATION_FUNCTION_TYPE_THRESHOLD: return a > 0 ? 1.0 : 0.0;
    case ACTIVATION_FUNCTION_TYPE_SIGMOID: return 1.0 / (1.0 + exp(-a));
    case ACTIVATION_FUNCTION_TYPE_SIGMOID_FAST: {
      // The sigmoid at each integer from -11 to 11 (0 and 1 at the ends),
      // joined by straight lines, and flat beyond.
      const double x = a < -11.0 ? -11.0 : a > 11.0 ? 11.0 : a;
      const double lo = floor(x) < 10.0 ? floor(x) : 10.0, f = x - lo;
      const double s0 = lo <= -11.0 ? 0.0 : 1.0 / (1.0 + exp(-lo));
      const double s1 = lo + 1.0 >= 11.0 ? 1.0 : 1.0 / (1.0 + exp(-(lo + 1.0)));
      return s0 + (s1 - s0) * f;
    }
    case ACTIVATION_FUNCTION_TYPE_TANH: return tanh(a);
    case ACTIVATION_FUNCTION_TYPE_TANH_FAST: return a / (1.0 + fabs(a));
    case ACTIVATION_FUNCTION_TYPE_GELU: return 0.5 * a * (1.0 + erf(a / sqrt(2.0)));
    case ACTIVATION_FUNCTION_TYPE_SILU: return a / (1.0 + exp(-a));
    default: return NAN;
  }
}

static void check_activations(void)
{
  // Around 0, and both ends of sigmoid_fast's table (+-11).
  static const float values[] = {-12.0f, -11.01f, -11.0f, -10.99f, -5.5f, -2.0f, -0.7f, -0.01f, 0.0f, 0.01f,
                                 0.3f,   1.0f,    2.5f,   7.0f,    10.99f, 11.0f, 11.01f, 12.0f};
  const int n = (int)(sizeof(values) / sizeof(values[0]));
  // NONE outputs 0, derivative and all, so nn_add_layer() takes it only
  // where the activation is ignored: INPUT, LSTM and GRU.
  static const struct {
    layer_type_t type;
    bool takes_none;
  } none_ok[] = {{LAYER_TYPE_FC, false},  {LAYER_TYPE_RNN, false},    {LAYER_TYPE_DROPOUT, false},
                 {LAYER_TYPE_OUTPUT, false}, {LAYER_TYPE_LSTM, true}, {LAYER_TYPE_GRU, true}};
  for (size_t k = 0; k < sizeof(none_ok) / sizeof(none_ok[0]); k++) {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 4, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    dropout_t dc = {0.0f};
    const nn_error_t err = nn_add_layer(nn, none_ok[k].type, 4, ACTIVATION_FUNCTION_TYPE_NONE,
                                        none_ok[k].type == LAYER_TYPE_DROPOUT ? &dc : NULL);
    CHECK((err == NN_ERROR_NONE) == none_ok[k].takes_none, "layer type %d with activation NONE: %s",
          (int)none_ok[k].type, err == NN_ERROR_NONE ? "accepted" : "rejected");
    nn_free(nn);
  }
  {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 16, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    cnn_t c = {4, 4, 1, 2, 3, 3, 1, 1, 1, 1, NN_INIT_HE, NN_INIT_ZEROS, 0, 0};
    CHECK(nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_NONE, &c) != NN_ERROR_NONE,
          "CNN with activation NONE: accepted");
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c);
    pool_t p = {4, 4, 2, 2, 2, 2, 2, POOLING_TYPE_MAX, 0, 0};
    CHECK(nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_NONE, &p) != NN_ERROR_NONE,
          "POOL with activation NONE: accepted");
    nn_free(nn);
  }
  for (int act = ACTIVATION_FUNCTION_TYPE_LINEAR; act < ACTIVATION_FUNCTION_TYPE_SOFTMAX; act++) {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 2, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, LAYER_TYPE_FC, n, (activation_function_type_t)act, NULL);
    add(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    memset(nn->weight[1], 0, (size_t)n * 2 * sizeof(float));
    memcpy(nn->bias[1], values, sizeof(values));
    float in[2] = {0.5f, -0.5f};
    nn_predict(nn, in);
    float worst = 0.0f;
    int at = 0;
    for (int j = 0; j < n; j++) {
      const double want = reference_activation(act, values[j]);
      const float err = (float)(fabs(nn->neuron[1][j] - want) / (1.0 + fabs(want)));
      if (err > worst || err != err) {
        worst = err;
        at = j;
      }
    }
    // 2e-6: float rounding, sigmoid_fast's table (6 decimals), and GELU's
    // normal CDF, an approximation good to about 1e-6 (see nn_normal_cdf()).
    CHECK(worst <= 2e-6f, "activation %d: at %g, %g away from its formula", act, (double)values[at], (double)worst);
    nn_free(nn);
  }
  // Far from 0, the exp()-based ones saturate, and aren't NaN: within
  // 2.5e-7 (gcc's vectorized -Ofast divide is a reciprocal estimate and a
  // Newton step, a unit in the last place or so off), where an infinite
  // exp() in that divide gave NaN for sigmoid, tanh, and SiLU, and GELU's
  // normal CDF approximation left a 1.6e-16 tail: GELU(-1e30) was -1.6e14.
  static const float far[] = {-1e30f, -100.0f, 100.0f, 1e30f};
  static const struct {
    int act;
    float want[4];
  } saturating[] = {{ACTIVATION_FUNCTION_TYPE_SIGMOID, {0.0f, 0.0f, 1.0f, 1.0f}},
                    {ACTIVATION_FUNCTION_TYPE_TANH, {-1.0f, -1.0f, 1.0f, 1.0f}},
                    {ACTIVATION_FUNCTION_TYPE_ELU, {-1.0f, -1.0f, 100.0f, 1e30f}},
                    {ACTIVATION_FUNCTION_TYPE_SILU, {0.0f, 0.0f, 100.0f, 1e30f}},
                    {ACTIVATION_FUNCTION_TYPE_GELU, {0.0f, 0.0f, 100.0f, 1e30f}}};
  for (int a = 0; a < (int)(sizeof(saturating) / sizeof(saturating[0])); a++) {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 1, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, LAYER_TYPE_FC, 4, (activation_function_type_t)saturating[a].act, NULL);
    add(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    memset(nn->weight[1], 0, 4 * sizeof(float));
    memcpy(nn->bias[1], far, sizeof(far));
    float in[1] = {0.0f};
    nn_predict(nn, in);
    for (int j = 0; j < 4; j++)
      CHECK(fabsf(nn->neuron[1][j] - saturating[a].want[j]) <= 2.5e-7f * fmaxf(1.0f, fabsf(saturating[a].want[j])),
            "activation %d at %g: %.9g, not %g", saturating[a].act,
            (double)far[j], (double)nn->neuron[1][j], (double)saturating[a].want[j]);
    nn_free(nn);
  }
  // A NaN preact gives a NaN output through each exp()-based activation,
  // as with expf(), so a diverged model's loss is NaN: the bounds that keep
  // exp() finite there (see activation_function_sigmoid_layer()) mustn't
  // turn it into a number.
  static const int nan_through[] = {ACTIVATION_FUNCTION_TYPE_SIGMOID, ACTIVATION_FUNCTION_TYPE_TANH,
                                    ACTIVATION_FUNCTION_TYPE_SILU, ACTIVATION_FUNCTION_TYPE_ELU,
                                    ACTIVATION_FUNCTION_TYPE_GELU};
  for (int a = 0; a < (int)(sizeof(nan_through) / sizeof(nan_through[0])); a++) {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 1, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, LAYER_TYPE_FC, 8, (activation_function_type_t)nan_through[a], NULL);
    add(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    memset(nn->weight[1], 0, 8 * sizeof(float));
    for (int j = 0; j < 8; j++)
      nn->bias[1][j] = j == 5 ? NAN : -100.0f + 30.0f * (float)j;
    float in[1] = {0.0f};
    nn_predict(nn, in);
    CHECK(isnan(nn->neuron[1][5]), "activation %d: NaN preact gave %g", nan_through[a], (double)nn->neuron[1][5]);
    nn_free(nn);
  }
  // The monotonic ones never decrease, from -13 to 13 in steps of 0.01.
  static const int monotonic[] = {ACTIVATION_FUNCTION_TYPE_LINEAR,    ACTIVATION_FUNCTION_TYPE_RELU,
                                  ACTIVATION_FUNCTION_TYPE_LEAKY_RELU, ACTIVATION_FUNCTION_TYPE_ELU,
                                  ACTIVATION_FUNCTION_TYPE_THRESHOLD, ACTIVATION_FUNCTION_TYPE_SIGMOID,
                                  ACTIVATION_FUNCTION_TYPE_SIGMOID_FAST, ACTIVATION_FUNCTION_TYPE_TANH,
                                  ACTIVATION_FUNCTION_TYPE_TANH_FAST};
  enum { SWEEP = 2601 };
  for (int m = 0; m < (int)(sizeof(monotonic) / sizeof(monotonic[0])); m++) {
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, 1, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    add(nn, LAYER_TYPE_FC, SWEEP, (activation_function_type_t)monotonic[m], NULL);
    add(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    memset(nn->weight[1], 0, SWEEP * sizeof(float));
    for (int j = 0; j < SWEEP; j++)
      nn->bias[1][j] = -13.0f + 0.01f * (float)j;
    float in[1] = {0.0f};
    nn_predict(nn, in);
    int drop = -1;
    for (int j = 1; j < SWEEP && drop < 0; j++)
      if (nn->neuron[1][j] < nn->neuron[1][j - 1])
        drop = j;
    CHECK(drop < 0, "activation %d: falls from %g at %g to %g at %g", monotonic[m],
          drop < 0 ? 0.0 : (double)nn->neuron[1][drop - 1], drop < 0 ? 0.0 : (double)nn->bias[1][drop - 1],
          drop < 0 ? 0.0 : (double)nn->neuron[1][drop], drop < 0 ? 0.0 : (double)nn->bias[1][drop]);
    nn_free(nn);
  }
}

// Float CNN layers of several shapes against a convolution written out
// directly, in double, with padding taps skipped: output channel counts
// on both sides of 4 (nn.c's row loops take output channels 4 at a time,
// then the rest 1 at a time; see NN_CONV_ROWS), strides 1-3, padding up
// to the kernel's size - 1, and rectangular kernels, strides and padding:
// 1-D ones over a single row (kernels 1x3, 1x5 and 1x7, which nn.c
// handles three ways), and 2-D ones taller than wide and wider than tall.
static void check_cnn_float(void)
{
  static const struct { int h, w, ic, oc, kh, kw, sh, sw, ph, pw; } shapes[] = {
      {7, 7, 2, 5, 3, 3, 2, 2, 1, 1},  {6, 5, 1, 4, 5, 5, 1, 1, 2, 2},  {8, 8, 3, 9, 3, 3, 1, 1, 1, 1},
      {5, 9, 2, 1, 2, 2, 3, 3, 0, 0},  {9, 6, 3, 8, 5, 5, 2, 2, 4, 4},  {4, 4, 1, 3, 1, 1, 1, 1, 0, 0},
      {1, 40, 2, 5, 1, 3, 1, 1, 0, 1}, {1, 40, 3, 4, 1, 5, 1, 1, 0, 2}, {1, 40, 1, 9, 1, 7, 1, 1, 0, 3},
      {1, 40, 2, 5, 1, 7, 1, 2, 0, 3}, {1, 33, 4, 1, 1, 4, 1, 3, 0, 0}, {7, 9, 2, 5, 3, 5, 1, 1, 1, 2},
      {9, 7, 2, 6, 5, 3, 1, 1, 2, 0},  {8, 9, 1, 4, 2, 3, 2, 1, 1, 0},  {6, 9, 3, 5, 3, 1, 1, 2, 1, 0}};
  const int num_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
  for (int si = 0; si < num_shapes; si++) {
    const int h = shapes[si].h, w = shapes[si].w, ic = shapes[si].ic, kh = shapes[si].kh, kw = shapes[si].kw;
    srand(1);
    nn_t *nn = nn_init();
    add(nn, LAYER_TYPE_INPUT, ic * h * w, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
    cnn_t c = {(uint16_t)h, (uint16_t)w, (uint8_t)ic, (uint8_t)shapes[si].oc, (uint8_t)kh, (uint8_t)kw,
               (uint8_t)shapes[si].sh, (uint8_t)shapes[si].sw, (uint8_t)shapes[si].ph, (uint8_t)shapes[si].pw,
               NN_INIT_HE, NN_INIT_HE, 0, 0};
    add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_TANH, &c);
    add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
    const cnn_t *cc = nn->config[1];
    for (int o = 0; o < cc->out_channels; o++)
      nn->bias[1][o] = 0.3f * sinf((float)o);
    float in[3 * 9 * 9]; // the largest shape: 192 floats
    for (int i = 0; i < ic * h * w; i++)
      in[i] = sinf(1.7f * (float)i);
    nn_predict(nn, in);
    float worst = 0.0f;
    for (int oc = 0; oc < cc->out_channels; oc++)
      for (int oy = 0; oy < cc->out_h; oy++)
        for (int ox = 0; ox < cc->out_w; ox++) {
          double want = nn->bias[1][oc];
          for (int c_in = 0; c_in < ic; c_in++)
            for (int ky = 0; ky < kh; ky++)
              for (int kx = 0; kx < kw; kx++) {
                const int y = oy * cc->stride_h - cc->padding_h + ky, x = ox * cc->stride_w - cc->padding_w + kx;
                if (y >= 0 && y < h && x >= 0 && x < w)
                  want += (double)in[(c_in * h + y) * w + x] * nn->weight[1][((oc * ic + c_in) * kh + ky) * kw + kx];
              }
          const double got = nn->preact[1][(oc * cc->out_h + oy) * cc->out_w + ox];
          const float err = (float)(fabs(got - want) / (1.0 + fabs(want)));
          worst = err > worst || err != err ? err : worst;
        }
    CHECK(worst <= 1e-5f,
          "float cnn %dx%dx%d -> %d channels, kernel %dx%d, stride %dx%d, padding %dx%d: %g away from the convolution", h,
          w, ic, shapes[si].oc, kh, kw, shapes[si].sh, shapes[si].sw, shapes[si].ph, shapes[si].pw, (double)worst);
    nn_free(nn);
  }
}

// Float POOL layers against pooling written out directly: MIN, MAX and
// AVG, each 2x2 with stride 2 (nn.c's own loop for that) and 1, 3x3 with
// stride 2, and rectangular: 1x2 with stride 1x2, 2x3 with stride 1x2,
// and 3x1 with stride 2x1, over two channels.
static void check_pool_float(void)
{
  // Window height and width, then stride down and along.
  static const int shapes[][4] = {{2, 2, 2, 2}, {2, 2, 1, 1}, {3, 3, 2, 2}, {1, 2, 1, 2}, {2, 3, 1, 2}, {3, 1, 2, 1}};
  const int num_shapes = (int)(sizeof(shapes) / sizeof(shapes[0]));
  static const pooling_type_t types[3] = {POOLING_TYPE_MIN, POOLING_TYPE_MAX, POOLING_TYPE_AVG};
  static const char *names[3] = {"MIN", "MAX", "AVG"};
  enum { H = 7, W = 7, C = 2 };
  float in[C * H * W];
  for (int i = 0; i < C * H * W; i++)
    in[i] = sinf(1.7f * (float)i);
  for (int si = 0; si < num_shapes; si++)
    for (int ti = 0; ti < 3; ti++) {
      const int kh = shapes[si][0], kw = shapes[si][1], sh = shapes[si][2], sw = shapes[si][3];
      nn_t *nn = nn_init();
      add(nn, LAYER_TYPE_INPUT, C * H * W, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
      pool_t p = {H, W, C, (uint8_t)kh, (uint8_t)kw, (uint8_t)sh, (uint8_t)sw, types[ti], 0, 0};
      add(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &p);
      add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
      nn_predict(nn, in);
      const pool_t *pc = nn->config[1];
      int wrong = 0;
      for (int c = 0; c < C; c++)
        for (int oy = 0; oy < pc->out_h; oy++)
          for (int ox = 0; ox < pc->out_w; ox++) {
            double want = types[ti] == POOLING_TYPE_MIN ? INFINITY : types[ti] == POOLING_TYPE_MAX ? -INFINITY : 0.0;
            for (int ky = 0; ky < kh; ky++)
              for (int kx = 0; kx < kw; kx++) {
                const double v = in[(c * H + oy * sh + ky) * W + ox * sw + kx];
                if (types[ti] == POOLING_TYPE_MIN)
                  want = fmin(want, v);
                else if (types[ti] == POOLING_TYPE_MAX)
                  want = fmax(want, v);
                else
                  want += v / (kh * kw);
              }
            const double got = nn->neuron[1][(c * pc->out_h + oy) * pc->out_w + ox];
            if (!(fabs(got - want) <= 1e-6))
              wrong++;
          }
      CHECK(pc->out_h == (H - kh) / sh + 1 && pc->out_w == (W - kw) / sw + 1 && wrong == 0,
            "%s pool %dx%d, stride %dx%d: %d outputs aren't their window's", names[ti], kh, kw, sh, sw, wrong);
      nn_free(nn);
    }
}

// A CNN layer with stride 2 and padding over two input channels, whose
// windows are clipped differently at each edge, for check_quantized().
static nn_t *cnn_stride_model(void)
{
  nn_t *nn = nn_init();
  add(nn, LAYER_TYPE_INPUT, 2 * 7 * 7, ACTIVATION_FUNCTION_TYPE_NONE, NULL);
  cnn_t cnn = {7, 7, 2, 3, 3, 3, 2, 2, 1, 1, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_RELU, &cnn);
  cnn_t cnn2 = {4, 4, 3, 2, 3, 3, 2, 2, 2, 2, NN_INIT_HE, NN_INIT_HE, 0, 0};
  add(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &cnn2);
  add(nn, LAYER_TYPE_OUTPUT, 2, ACTIVATION_FUNCTION_TYPE_SIGMOID, NULL);
  return nn;
}

static void check_quantized(void)
{
  for (int mi = 0; mi <= NUM_MODELS; mi++) {
    const char *name = mi < NUM_MODELS ? models[mi].name : "cnn stride 2";
    srand(1);
    nn_t *nn = mi < NUM_MODELS ? models[mi].build() : cnn_stride_model();
    // Biases that aren't 0, and in the first layer with weights, a scale
    // group of zeros, which nn_quantize() gives a scale of 1e-8 rather
    // than 0.
    bool zeroed = false;
    for (int L = 1; L < (int)nn->depth; L++) {
      int rows, row_len, bias_count, groups, group_len;
      if (!param_shape(nn, L, &rows, &row_len, &bias_count) || !scale_shape(nn, L, &groups, &group_len))
        continue;
      for (int i = 0; i < bias_count; i++)
        nn->bias[L][i] = 0.4f * sinf(0.9f * (float)(i + 3 * L));
      if (!zeroed)
        memset(nn->weight[L], 0, (size_t)group_len * sizeof(float));
      zeroed = true;
    }
    nn_t *orig = clone_model(nn), *ref = clone_model(nn);
    if (!orig || !ref || nn_quantize(nn) != NN_ERROR_NONE || !nn->quantized) {
      CHECK(0, "quantized %s: couldn't copy or quantize the model", name);
      nn_free(orig);
      nn_free(ref);
      nn_free(nn);
      continue;
    }
    // The quantization, and the float copy it stands for. Biases stay.
    bool rule = true;
    for (int L = 1; L < (int)nn->depth && rule; L++) {
      int rows, row_len, bias_count, groups, group_len;
      if (!param_shape(nn, L, &rows, &row_len, &bias_count) || !scale_shape(nn, L, &groups, &group_len))
        continue;
      char what[96];
      for (int g = 0; g < groups && rule; g++) {
        snprintf(what, sizeof(what), "quantized %s: layer %d scale group %d", name, L, g);
        const size_t at = (size_t)g * group_len;
        rule = check_scale(what, orig->weight[L] + at, nn->weight_quantized[L] + at, group_len,
                           nn->weight_scale[L][g]);
        for (int c = 0; c < group_len; c++)
          ref->weight[L][at + c] = (float)nn->weight_quantized[L][at + c] * nn->weight_scale[L][g];
      }
      if (memcmp(nn->bias[L], orig->bias[L], (size_t)bias_count * sizeof(float)) != 0) {
        CHECK(0, "quantized %s: layer %d's biases changed", name, L);
        rule = false;
      }
    }
    CHECK(rule, "quantized %s: nn_quantize() didn't follow its rule", name);
    // Layer by layer, a step at a time: each layer with weights, from its
    // inputs (and state).
    float int8_err = 0.0f;
    float *in = malloc(nn->width[0] * sizeof(float));
    nn_reset_state(nn);
    for (int step = 0; step < STEPS; step++) {
      for (int i = 0; i < (int)nn->width[0]; i++)
        in[i] = sinf(1.3f * (float)i + 0.7f * (float)step);
      nn_predict(nn, in);
      for (int L = 1; L < (int)nn->depth; L++) {
        const int w = (int)nn->width[L], n = (int)nn->width[L - 1];
        if (nn->layer_type[L] == LAYER_TYPE_FC || nn->layer_type[L] == LAYER_TYPE_OUTPUT) {
          for (int j = 0; j < w; j++) {
            const double want = int8_reference(nn->neuron[L - 1], n, nn->weight_quantized[L] + (size_t)j * n,
                                               nn->weight_scale[L][j], nn->bias[L][j]);
            const float err = (float)(fabs(nn->preact[L][j] - want) / (1.0 + fabs(want)));
            int8_err = err > int8_err || err != err ? err : int8_err;
          }
        } else if (nn->layer_type[L] == LAYER_TYPE_CNN || nn->layer_type[L] == LAYER_TYPE_RNN ||
                   nn->layer_type[L] == LAYER_TYPE_LSTM || nn->layer_type[L] == LAYER_TYPE_GRU) {
          const float err =
              nn->layer_type[L] == LAYER_TYPE_CNN ? cnn_int8_error(nn, L) : recurrent_int8_error(nn, L);
          int8_err = err > int8_err || err != err ? err : int8_err;
        }
      }
    }
    free(in);
    CHECK(int8_err <= 1e-5f, "quantized %s: an 8-bit layer is %g away from what nn.h says it computes", name,
          (double)int8_err);
    // nn_dequantize() gives exactly the float copy.
    nn_t *deq = clone_model(nn);
    bool same = deq && nn_dequantize(deq) == NN_ERROR_NONE && !deq->quantized;
    for (int L = 1; same && L < (int)nn->depth; L++) {
      int rows, row_len, bias_count;
      if (param_shape(nn, L, &rows, &row_len, &bias_count))
        same = memcmp(deq->weight[L], ref->weight[L], (size_t)rows * row_len * sizeof(float)) == 0 &&
               memcmp(deq->bias[L], ref->bias[L], (size_t)bias_count * sizeof(float)) == 0;
    }
    CHECK(same, "quantized %s: nn_dequantize() didn't give back the int8 values times their scales", name);
    nn_free(deq);
    // And close to the original.
    const preds_t pq = predict_all(nn), po = predict_all(orig);
    const float drift = max_diff(&pq, &po);
    CHECK(drift <= 0.01f, "quantized %s: predicts %g away from the float model", name, (double)drift);
    nn_free(orig);
    nn_free(ref);
    nn_free(nn);
  }
}

int main(int argc, char *argv[])
{
  if (argc == 3 && strcmp(argv[1], "--write") == 0)
    return write_models(argv[2]);
  test_make_dir();
  for (int mi = 0; mi < NUM_MODELS; mi++) {
    for (int quant = 0; quant <= 1; quant++) {
      srand(1);
      nn_t *nn = models[mi].build();
      if (quant && nn_quantize(nn) != NN_ERROR_NONE) {
        CHECK(0, "%s: nn_quantize() failed", models[mi].name);
        nn_free(nn);
        continue;
      }
      char name[64];
      snprintf(name, sizeof(name), "%s%s", quant ? "quantized " : "", models[mi].name);
      check_round_trips(name, nn);
      nn_free(nn);
    }
  }
  check_non_finite();
  check_unused_layer_types();
  check_none_activation_in_files();
  check_read_only();
  check_training();
  check_optimizer_args();
  check_save_format();
  check_save_replace();
  check_remove_neuron();
  check_config_bytes();
  check_quantized();
  check_cnn_float();
  check_pool_float();
  check_activations();
  test_remove_dir();
  (void)argc;
  return test_finish(argv[0]);
}
