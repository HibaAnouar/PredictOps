# SHAP explanations

Model: Random Forest, tuned. Data: validation set. Output space: risk score.
Base value (average model output): 0.034. Decision threshold: 0.03.

base value + sum of the SHAP values = model output (checked for every row).

**SHAP values describe the model's contributions, not causal effects.** Correlated features
(torque, rotational power, strain proxy) share credit, so read them as a group.

## Global importance

| Feature | Mean absolute SHAP |
|---|---|
| rotational_speed | 0.016 |
| temperature_difference | 0.016 |
| strain_proxy | 0.014 |
| tool_wear | 0.010 |
| rotational_power | 0.009 |
| torque | 0.009 |
| air_temperature | 0.006 |
| process_temperature | 0.002 |
| product_type_L | 0.002 |
| product_type_M | 0.001 |
| product_type_H | 0.000 |


## Local explanations

### TP example: risk score 0.858 (dataset row 4253)

| Feature | Value | SHAP |
|---|---|---|
| temperature_difference | 8.4 | +0.368 |
| rotational_speed | 1,329.0 | +0.333 |
| air_temperature | 302.6 | +0.072 |
| torque | 48.6 | +0.041 |
| process_temperature | 311.0 | +0.013 |


### FP example: risk score 0.066 (dataset row 9489)

| Feature | Value | SHAP |
|---|---|---|
| tool_wear | 207.0 | +0.064 |
| torque | 41.9 | -0.014 |
| temperature_difference | 10.8 | -0.009 |
| rotational_speed | 1,407.0 | +0.007 |
| strain_proxy | 8,673.3 | -0.006 |


### FN example: risk score 0.016 (dataset row 2671)

| Feature | Value | SHAP |
|---|---|---|
| tool_wear | 221.0 | +0.058 |
| torque | 41.9 | -0.017 |
| strain_proxy | 9,259.9 | -0.012 |
| rotational_power | 6,138.5 | -0.011 |
| air_temperature | 299.7 | -0.010 |

