/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ecg_monitor.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

const char ecg_class_name[ECG_CLASSES] = { 'N', 'S', 'V', 'F' };

// The baseline median filters' combined delay: median1's half-length
// plus median2's.
#define BASELINE_DELAY ((ECG_MEDIAN1 - 1) / 2 + (ECG_MEDIAN2 - 1) / 2)
#define INTEGRAL_LEN 27       // 150 ms moving integral
#define LEARNING_SAMPLES 360  // 2 s to set the first thresholds
#define REFRACTORY 36         // 200 ms: no second QRS this soon
#define T_WAVE_WINDOW 65      // 360 ms: a peak this soon may be a T wave
#define QRS_SEARCH 40         // how far before an integral peak its QRS can be
#define R_SEARCH 10           // how far from the band-passed peak the R peak can be
#define RR_MEAN_BEATS 256     // the long-run mean's time constant, in beats
#define TEMPLATE_BEATS 32     // the usual beat's time constant, in beats
#define TEMPLATE_START 4      // beats that join it unconditionally
#define TEMPLATE_MATCH 0.3f   // the RMS difference (relative to its size) below which a beat joins it
#define TEMPLATE_RESET 32     // unlike beats in a row that restart it
#define AUGMENT_GAIN_LO 0.85f
#define AUGMENT_GAIN_HI 1.15f

#define RING(i) ((int)((i) & (ECG_RING - 1)))

nn_t *ecg_classifier_new(void)
{
  nn_t *nn = nn_init();
  if (nn == NULL)
    return NULL;
  bool ok = nn_add_layer(nn, LAYER_TYPE_INPUT, ECG_INPUTS, ACTIVATION_FUNCTION_TYPE_NONE, NULL) == NN_ERROR_NONE;
  // Three 1-D convolutions, each halved by a max pool.
  const int kernel[3] = { 7, 5, 5 }, channels[3] = { 8, 16, 16 }, padding[3] = { 0, 2, 2 };
  int width = ECG_BEAT_LEN, in_channels = ECG_CHANNELS;
  for (int i = 0; i < 3 && ok; i++) {
    cnn_t cnn = {
      .in_h = 1,
      .in_w = (uint16_t)width,
      .in_channels = (uint8_t)in_channels,
      .out_channels = (uint8_t)channels[i],
      .kernel_h = 1,
      .kernel_w = (uint8_t)kernel[i],
      .stride_h = 1,
      .stride_w = 1,
      .padding_h = 0,
      .padding_w = (uint8_t)padding[i],
      .weight_init = NN_INIT_HE,
      .bias_init = NN_INIT_ZEROS,
    };
    ok = nn_add_layer(nn, LAYER_TYPE_CNN, 0, ACTIVATION_FUNCTION_TYPE_GELU, &cnn) == NN_ERROR_NONE;
    width = width + 2 * padding[i] - kernel[i] + 1;
    pool_t pool = {
      .in_h = 1,
      .in_w = (uint16_t)width,
      .channels = (uint8_t)channels[i],
      .pool_h = 1,
      .pool_w = 2,
      .stride_h = 1,
      .stride_w = 2,
      .pooling_type = POOLING_TYPE_MAX,
    };
    ok = ok && nn_add_layer(nn, LAYER_TYPE_POOL, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &pool) == NN_ERROR_NONE;
    width = (width - 2) / 2 + 1;
    in_channels = channels[i];
  }
  ok = ok && nn_add_layer(nn, LAYER_TYPE_FC, 32, ACTIVATION_FUNCTION_TYPE_GELU, NULL) == NN_ERROR_NONE;
  dropout_t dropout = { .rate = 0.2f };
  ok = ok && nn_add_layer(nn, LAYER_TYPE_DROPOUT, 0, ACTIVATION_FUNCTION_TYPE_LINEAR, &dropout) == NN_ERROR_NONE;
  ok = ok && nn_add_layer(nn, LAYER_TYPE_OUTPUT, ECG_CLASSES, ACTIVATION_FUNCTION_TYPE_SOFTMAX, NULL) == NN_ERROR_NONE;
  if (!ok) {
    nn_free(nn);
    return NULL;
  }
  return nn;
}

void ecg_rhythm_features(float rr_pre, float rr_post, float rr_local, float rr_mean, float feature[ECG_RHYTHM_FEATURES])
{
  const float mean = rr_mean > 0.2f ? rr_mean : 0.2f;
  feature[0] = rr_pre / mean - 1.0f;
  feature[1] = rr_post / mean - 1.0f;
  feature[2] = rr_local / mean - 1.0f;
  feature[3] = (rr_mean - 0.8f) * 2.0f;
}

void ecg_beat_input(const float *window, const float feature[ECG_RHYTHM_FEATURES], float input[ECG_INPUTS])
{
  memcpy(input, window, ECG_WAVE_LEN * sizeof(float));
  for (int f = 0; f < ECG_RHYTHM_FEATURES; f++)
    for (int i = 0; i < ECG_BEAT_LEN; i++)
      input[(ECG_WAVES + f) * ECG_BEAT_LEN + i] = feature[f];
}

static float uniform(float lo, float hi)
{
  return lo + (hi - lo) * ((float)rand() / (float)RAND_MAX);
}

static float gaussian(void)
{
  const float u = ((float)rand() + 1.0f) / ((float)RAND_MAX + 2.0f), v = (float)rand() / (float)RAND_MAX;
  return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static int16_t fixed(float x)
{
  const float v = x * ECG_EXAMPLE_SCALE;
  return (int16_t)(v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : (int)lrintf(v));
}

void ecg_example(const float window[ECG_WAVE_LEN], const float feature[ECG_RHYTHM_FEATURES], ecg_class_t label, ecg_example_t *e)
{
  for (int i = 0; i < ECG_WAVE_LEN; i++)
    e->window[i] = fixed(window[i]);
  for (int f = 0; f < ECG_RHYTHM_FEATURES; f++)
    e->feature[f] = fixed(feature[f]);
  e->label = (int8_t)label;
}

void ecg_augment(const ecg_example_t *e, float input[ECG_INPUTS])
{
  const float unit = 1.0f / ECG_EXAMPLE_SCALE;
  float window[ECG_WAVE_LEN], feature[ECG_RHYTHM_FEATURES];
  const float gain = uniform(AUGMENT_GAIN_LO, AUGMENT_GAIN_HI), offset = uniform(-0.1f, 0.1f), tilt = uniform(-0.1f, 0.1f);
  for (int i = 0; i < ECG_BEAT_LEN; i++) {
    const float drift = offset + tilt * (float)(i - ECG_BEFORE) / ECG_BEAT_LEN;
    window[i] = gain * unit * e->window[i] + drift + 0.02f * gaussian();
    window[ECG_BEAT_LEN + i] = gain * unit * e->window[ECG_BEAT_LEN + i] + drift + 0.02f * gaussian();
  }
  for (int f = 0; f < 3; f++)
    feature[f] = (unit * e->feature[f] + 1.0f) * uniform(0.95f, 1.05f) - 1.0f;
  feature[3] = unit * e->feature[3] + uniform(-0.1f, 0.1f);
  ecg_beat_input(window, feature, input);
}

nn_error_t ecg_monitor_fine_tune(nn_t *nn, const ecg_example_t *beats, int n, const ecg_example_t *kept, int k, int epochs,
                                 float rate)
{
  float input[ECG_INPUTS];
  nn_error_t err = nn_set_optimizer(nn, NN_OPTIMIZER_ADAM, 0.9f, 0.999f, 1e-8f);
  if (err == NN_ERROR_NONE)
    err = nn_set_batch_size(nn, ECG_FINE_TUNE_BATCH);
  for (int e = 0; e < epochs && err == NN_ERROR_NONE; e++) {
    for (int i = 0; i < n + k && err == NN_ERROR_NONE; i++) {
      const int j = rand() % (n + k);
      const ecg_example_t *x = j < n ? &beats[j] : &kept[j - n];
      float target[ECG_CLASSES] = { 0 };
      target[x->label] = 1.0f;
      ecg_augment(x, input);
      err = nn_train_checked(nn, input, target, rate, NULL);
    }
  }
  if (err == NN_ERROR_NONE)
    err = nn_train_flush(nn, rate);
  const nn_error_t back = nn_set_batch_size(nn, 1);
  nn_set_optimizer(nn, NN_OPTIMIZER_SGD, 0.0f, 0.0f, 0.0f);
  return err != NN_ERROR_NONE ? err : back;
}

// A running median: each new value replaces the oldest in a sorted copy.
static void median_init(ecg_median_t *m, int len)
{
  memset(m, 0, sizeof(*m));
  m->len = len;
}

static float median_push(ecg_median_t *m, float x)
{
  int i;
  if (m->count == m->len) {
    // Remove the oldest value from the sorted copy.
    const float old = m->window[m->next];
    int lo = 0, hi = m->count - 1;
    while (lo < hi) {
      const int mid = (lo + hi) / 2;
      if (m->sorted[mid] < old)
        lo = mid + 1;
      else
        hi = mid;
    }
    memmove(&m->sorted[lo], &m->sorted[lo + 1], (size_t)(m->count - 1 - lo) * sizeof(float));
    m->count--;
  }
  m->window[m->next] = x;
  m->next = (m->next + 1) % m->len;
  for (i = m->count; i > 0 && m->sorted[i - 1] > x; i--)
    m->sorted[i] = m->sorted[i - 1];
  m->sorted[i] = x;
  m->count++;
  return m->sorted[m->count / 2];
}

// A second-order Butterworth section (bilinear transform).
static void biquad_init(ecg_biquad_t *f, float cutoff, bool highpass)
{
  const float w = 2.0f * 3.14159265f * cutoff / ECG_RATE, c = cosf(w), alpha = sinf(w) / (2.0f * 0.70710678f);
  const float a0 = 1.0f + alpha;
  memset(f, 0, sizeof(*f));
  if (highpass) {
    f->b0 = (1.0f + c) / 2.0f / a0;
    f->b1 = -(1.0f + c) / a0;
  } else {
    f->b0 = (1.0f - c) / 2.0f / a0;
    f->b1 = (1.0f - c) / a0;
  }
  f->b2 = f->b0;
  f->a1 = -2.0f * c / a0;
  f->a2 = (1.0f - alpha) / a0;
}

static float biquad_step(ecg_biquad_t *f, float x)
{
  const float y = f->b0 * x + f->z1;
  f->z1 = f->b1 * x - f->a1 * y + f->z2;
  f->z2 = f->b2 * x - f->a2 * y;
  return y;
}

void ecg_monitor_init(ecg_monitor_t *m, nn_t *model)
{
  memset(m, 0, sizeof(*m));
  m->nn = model;
  median_init(&m->median1, ECG_MEDIAN1);
  median_init(&m->median2, ECG_MEDIAN2);
  biquad_init(&m->highpass, 5.0f, true);
  biquad_init(&m->lowpass, 15.0f, false);
  m->last_qrs = -1;
  m->last_r = -1;
  m->learning = LEARNING_SAMPLES;
}

// A QRS found at integral peak p: notes it for the search back and the
// T-wave test, and queues it to be located once the clean signal catches up.
static void qrs_found(ecg_monitor_t *m, int64_t p, int64_t q, float slope)
{
  if (m->last_qrs >= 0) {
    const float rr = (float)(p - m->last_qrs);
    m->det_rr = m->det_rr > 0.0f ? 0.875f * m->det_rr + 0.125f * rr : rr;
  }
  m->last_qrs = p;
  m->peak_slope = slope;
  m->sb_peak = 0.0f;
  if (m->queued == ECG_QUEUE) { // can't happen at a heart's rates; drop the oldest
    memmove(&m->queue[0], &m->queue[1], (ECG_QUEUE - 1) * sizeof(m->queue[0]));
    m->queued--;
  }
  ecg_pending_t *b = &m->queue[m->queued++];
  b->q = q;
  b->located = false;
}

// The band-passed peak before integral peak p, and the steepest slope there.
static int64_t qrs_locate(const ecg_monitor_t *m, int64_t p, float *slope)
{
  int64_t q = p;
  float best = -1.0f, steepest = 0.0f;
  for (int64_t k = p - QRS_SEARCH; k <= p; k++) {
    if (k < 1)
      continue;
    const float a = fabsf(m->band[RING(k)]), s = fabsf(m->band[RING(k)] - m->band[RING(k - 1)]);
    if (a > best) {
      best = a;
      q = k;
    }
    if (s > steepest)
      steepest = s;
  }
  *slope = steepest;
  return q;
}

static void detect(ecg_monitor_t *m, float band)
{
  const int64_t n = m->n;
  m->band[RING(n)] = band;
  float d = 0.0f;
  if (n >= 4)
    d = (2.0f * band + m->band[RING(n - 1)] - m->band[RING(n - 3)] - 2.0f * m->band[RING(n - 4)]) * 0.125f;
  m->integral_window[n % INTEGRAL_LEN] = d * d;
  float sum = 0.0f;
  for (int i = 0; i < INTEGRAL_LEN; i++)
    sum += m->integral_window[i];
  const float mwi = sum / INTEGRAL_LEN;

  if (m->learning > 0) {
    m->learning--;
    if (mwi > m->learn_max)
      m->learn_max = mwi;
    m->learn_sum += mwi;
    m->learn_count++;
    if (m->learning == 0) {
      m->signal_level = m->learn_max / 3.0f;
      m->noise_level = 0.5f * m->learn_sum / (float)m->learn_count;
      m->threshold = m->noise_level + 0.25f * (m->signal_level - m->noise_level);
    }
  } else if (m->mwi_prev > m->mwi_prev2 && m->mwi_prev >= mwi) {
    // A peak in the integral at n - 1.
    const int64_t p = n - 1;
    const float h = m->mwi_prev;
    const int64_t since = m->last_qrs >= 0 ? p - m->last_qrs : INT32_MAX;
    if (since >= REFRACTORY) {
      bool qrs = false;
      float slope;
      const int64_t q = qrs_locate(m, p, &slope);
      if (h > m->threshold) {
        // Soon after a beat, a peak with less than half its slope is its T wave.
        qrs = !(since < T_WAVE_WINDOW && slope < 0.5f * m->peak_slope);
      }
      if (qrs) {
        m->signal_level = 0.125f * h + 0.875f * m->signal_level;
        qrs_found(m, p, q, slope);
      } else {
        m->noise_level = 0.125f * h + 0.875f * m->noise_level;
        if (h > m->sb_peak) {
          m->sb_peak = h;
          m->sb_index = p;
        }
      }
      m->threshold = m->noise_level + 0.25f * (m->signal_level - m->noise_level);
    }
  }
  // Search back: too long without a beat, take the largest peak passed over
  // if it reached half the threshold.
  if (m->last_qrs >= 0 && m->det_rr > 0.0f && (float)(n - m->last_qrs) > 1.66f * m->det_rr && m->sb_peak > 0.5f * m->threshold) {
    float slope;
    const int64_t q = qrs_locate(m, m->sb_index, &slope);
    m->signal_level = 0.25f * m->sb_peak + 0.75f * m->signal_level;
    qrs_found(m, m->sb_index, q, slope);
    m->threshold = m->noise_level + 0.25f * (m->signal_level - m->noise_level);
  }
  m->mwi_prev2 = m->mwi_prev;
  m->mwi_prev = mwi;
}

// Locates queued beats whose window the clean signal now covers, up to
// clean sample `latest`: the R peak is the largest deflection near the
// band-passed peak.
static void locate(ecg_monitor_t *m, int64_t latest)
{
  for (int i = 0; i < m->queued; i++) {
    ecg_pending_t *b = &m->queue[i];
    if (b->located)
      continue;
    if (latest < b->q + R_SEARCH + ECG_AFTER - 1)
      return;
    int64_t r = b->q;
    float best = -1.0f;
    for (int64_t k = b->q - R_SEARCH; k <= b->q + R_SEARCH; k++) {
      const float a = fabsf(m->clean[RING(k)]);
      if (a > best) {
        best = a;
        r = k;
      }
    }
    if (m->last_r >= 0 && r <= m->last_r) { // the same beat found twice
      memmove(&m->queue[i], &m->queue[i + 1], (size_t)(m->queued - 1 - i) * sizeof(m->queue[0]));
      m->queued--;
      i--;
      continue;
    }
    b->r = r;
    // The beat and its difference from the usual beat (before this one
    // joins it), both scaled by the usual beat's size.
    float window[ECG_BEAT_LEN];
    for (int k = 0; k < ECG_BEAT_LEN; k++)
      window[k] = m->clean[RING(r - ECG_BEFORE + k)];
    if (m->template_beats == 0)
      memcpy(m->template, window, sizeof(window));
    float size = 0.0f;
    for (int k = 0; k < ECG_BEAT_LEN; k++)
      if (fabsf(m->template[k]) > size)
        size = fabsf(m->template[k]);
    const float scale = 1.0f / (size > 0.1f ? size : 0.1f);
    for (int k = 0; k < ECG_BEAT_LEN; k++) {
      b->wave[k] = window[k] * scale;
      b->wave[ECG_BEAT_LEN + k] = (window[k] - m->template[k]) * scale;
    }
    // Only a beat like the usual one joins it, so frequent ectopic beats
    // don't become the usual beat; after TEMPLATE_RESET unlike beats in a
    // row, though, the usual beat has changed (or started from an ectopic
    // beat), and starts again from this one.
    float diff = 0.0f;
    for (int k = 0; k < ECG_BEAT_LEN; k++)
      diff += b->wave[ECG_BEAT_LEN + k] * b->wave[ECG_BEAT_LEN + k];
    if (m->template_beats < TEMPLATE_START || sqrtf(diff / ECG_BEAT_LEN) < TEMPLATE_MATCH) {
      m->template_beats++;
      m->template_misses = 0;
      const float t = m->template_beats < TEMPLATE_BEATS ? 1.0f / (float)m->template_beats : 1.0f / TEMPLATE_BEATS;
      for (int k = 0; k < ECG_BEAT_LEN; k++)
        m->template[k] += t * (window[k] - m->template[k]);
    } else if (++m->template_misses >= TEMPLATE_RESET) {
      memcpy(m->template, window, sizeof(window));
      m->template_beats = 1;
      m->template_misses = 0;
    }
    b->rr_pre = 0.0f;
    if (m->last_r >= 0) {
      const float rr = (float)(r - m->last_r) / ECG_RATE;
      b->rr_pre = rr;
      m->rr_recent[m->rr_count++ % ECG_LOCAL_RR] = rr;
      m->rr_beats++;
      const float k = m->rr_beats < RR_MEAN_BEATS ? 1.0f / (float)m->rr_beats : 1.0f / RR_MEAN_BEATS;
      m->rr_mean += k * (rr - m->rr_mean);
    }
    const int nl = m->rr_count < ECG_LOCAL_RR ? m->rr_count : ECG_LOCAL_RR;
    float local = 0.0f;
    for (int k = 0; k < nl; k++)
      local += m->rr_recent[k];
    b->rr_local = nl ? local / (float)nl : 0.0f;
    b->rr_mean = m->rr_mean;
    b->located = true;
    m->last_r = r;
  }
}

bool ecg_monitor_step(ecg_monitor_t *m, float millivolts, ecg_beat_t *beat)
{
  // Decimate by 2 through a [1 2 1]/4 low-pass: sample n at 180 Hz is
  // centred on input sample 2n.
  if (m->phase == 0) {
    m->phase = 1;
    m->last_input = millivolts;
    return false;
  }
  m->phase = 0;
  const float x = 0.25f * m->prev_odd + 0.5f * m->last_input + 0.25f * millivolts;
  m->prev_odd = millivolts;
  const int64_t n = m->n;
  m->raw[RING(n)] = x;

  // Baseline: the 600 ms median of the 200 ms median, BASELINE_DELAY behind.
  const float baseline = median_push(&m->median2, median_push(&m->median1, x));
  if (n >= BASELINE_DELAY)
    m->clean[RING(n - BASELINE_DELAY)] = m->raw[RING(n - BASELINE_DELAY)] - baseline;

  detect(m, biquad_step(&m->lowpass, biquad_step(&m->highpass, x)));
  if (n >= BASELINE_DELAY)
    locate(m, n - BASELINE_DELAY);
  m->n++;

  // A located beat whose next beat is located too can be classified.
  bool out = false;
  while (m->queued >= 2 && m->queue[0].located && m->queue[1].located && !out) {
    const ecg_pending_t *b = &m->queue[0], *next = &m->queue[1];
    if (b->rr_pre > 0.0f) {
      const float rr_post = (float)(next->r - b->r) / ECG_RATE;
      beat->r = 2 * b->r;
      memcpy(beat->window, b->wave, sizeof(beat->window));
      ecg_rhythm_features(b->rr_pre, rr_post, b->rr_local, b->rr_mean, beat->feature);
      ecg_beat_input(beat->window, beat->feature, beat->input);
      beat->label = ECG_N;
      memset(beat->probability, 0, sizeof(beat->probability));
      if (m->nn) {
        const float *p = nn_predict(m->nn, beat->input);
        for (int c = 0; c < ECG_CLASSES; c++) {
          beat->probability[c] = p[c];
          if (p[c] > p[beat->label])
            beat->label = (ecg_class_t)c;
        }
      }
      out = true;
    }
    memmove(&m->queue[0], &m->queue[1], (size_t)(m->queued - 1) * sizeof(m->queue[0]));
    m->queued--;
  }
  return out;
}
