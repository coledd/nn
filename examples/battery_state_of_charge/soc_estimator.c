/*
 * Neural Network library
 * Copyright (c) 2019-2026 Cole Design and Development, LLC
 * https://coledd.com
 * SPDX-License-Identifier: Apache-2.0
 */

#include "soc_estimator.h"

nn_t *soc_estimator_new(void)
{
  nn_t *nn = nn_init();
  if (nn == NULL)
    return NULL;
  if (nn_add_layer(nn, LAYER_TYPE_INPUT, SOC_INPUTS, ACTIVATION_FUNCTION_TYPE_NONE, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_GRU, SOC_GRU_WIDTH, ACTIVATION_FUNCTION_TYPE_NONE, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_FC, SOC_FC_WIDTH, ACTIVATION_FUNCTION_TYPE_GELU, NULL) != NN_ERROR_NONE ||
      nn_add_layer(nn, LAYER_TYPE_OUTPUT, 1, ACTIVATION_FUNCTION_TYPE_LINEAR, NULL) != NN_ERROR_NONE) {
    nn_free(nn);
    return NULL;
  }
  return nn;
}

void soc_estimator_inputs(float voltage, float current, float temperature, float input[SOC_INPUTS])
{
  input[0] = (voltage - SOC_VOLTAGE_OFFSET) / SOC_VOLTAGE_SCALE;
  input[1] = current / SOC_CURRENT_SCALE;
  input[2] = (temperature - SOC_TEMPERATURE_OFFSET) / SOC_TEMPERATURE_SCALE;
}

void soc_estimator_init(soc_estimator_t *e, nn_t *model)
{
  e->nn = model;
  nn_reset_state(model);
}

void soc_estimator_reset(soc_estimator_t *e)
{
  nn_reset_state(e->nn);
}

float soc_estimator_step(soc_estimator_t *e, float voltage, float current, float temperature)
{
  float input[SOC_INPUTS];
  soc_estimator_inputs(voltage, current, temperature, input);
  float soc = nn_predict(e->nn, input)[0];
  if (soc < 0.0f)
    soc = 0.0f;
  if (soc > 1.0f)
    soc = 1.0f;
  return soc;
}
