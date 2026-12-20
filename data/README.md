# Data

**Source:** AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository,
[doi.org/10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C), licence CC BY 4.0.

The data is **synthetic**: 10,000 rows, 339 failures. `python -m src.data_loader` downloads it to
`raw/ai4i2020.csv`, checks its SHA-256 fingerprint, schema and counts, and saves the split indices
in `processed/split_indices.json`. Neither file is committed to Git.

## Input schema (model and API)

| Field | Raw column | Type | Accepted by the API |
|---|---|---|---|
| `product_type` | Type | text | `L`, `M` or `H` |
| `air_temperature` | Air temperature [K] | number | 250 to 350 |
| `process_temperature` | Process temperature [K] | number | 250 to 400 |
| `rotational_speed` | Rotational speed [rpm] | number | 0 to 5000 |
| `torque` | Torque [Nm] | number | 0 to 200 |
| `tool_wear` | Tool wear [min] | number | 0 to 500 |

Target: `machine_failure` (0 = normal, 1 = failure).
Never used as inputs: `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.

`sample_observation.json` and `sample_input.json` are ready-made requests for `/predict` and
`/predict-batch`.
