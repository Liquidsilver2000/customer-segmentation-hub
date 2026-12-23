# Data Dictionary

All records are fictional and generated locally. Monetary values are illustrative USD and have no real financial meaning.

## Generated customer table

Returned by `data.generate_data.generate_customers(seed, n_customers)`.

| Field | Type | Units / allowed values | Description |
|---|---|---|---|
| `customer_id` | string | `CUST-00001` … | Unique row identifier. Not a predictor. |
| `simulator_group` | string | `new_low`, `loyal_high`, `digital_browser`, `at_risk`, `steady`, `zero_activity` | Hidden generator profile. Evaluation only; excluded from all model features. |
| `recency_days` | integer | Days, 1–720 | Days since the fictional customer’s most recent activity. Higher means less recent. |
| `frequency_12m` | integer | Count, 0–80 | Fictional purchase/activity frequency over 12 months. |
| `spend_12m_usd` | float | Illustrative USD, ≥ 0 | Skewed lognormal annual spend, rounded to two decimals. |
| `digital_sessions_30d` | integer | Count, 0–120 | Digital sessions in the last 30 days. |
| `digital_engagement_rate` | float | Proportion, 0–1 | Digital engagement intensity; not a probability of purchase or churn. |
| `return_rate` | float | Proportion, 0–0.65 | Fictional return rate generated from a beta distribution. |
| `zero_activity` | Boolean | `True` / `False` | Marks the generator’s 8% zero-activity override. Not used as a predictor. |

### Generation assumptions and noise

Latent groups are sampled independently with probabilities 0.24, 0.19, 0.24, 0.15, and 0.18 in the order shown above. Normal, Poisson, lognormal, uniform, and beta draws introduce profile-specific noise and overlap. Spend has 0.60 log-scale noise. Zero activity overrides the generated profile after the initial draws.

No missing values are generated. Negative normal draws for activity measures are clipped to documented bounds. Engagement is clipped to [0, 1], and returns are generated within [0, 0.65]. Recency is rounded to whole days, sessions to whole sessions, and spend to two decimal places. Customer rows are independent; there is no temporal or entity history beyond the feature definitions.

## Preparation fields

`prepare_features()` returns `FeaturePreparation(model_frame, scaler, scaled)`.

| Field | Type / units | Derivation | Model use |
|---|---|---|---|
| `recency_log` | float, log(1 + days) | `log1p(recency_days)` | Standardized, then used for distance calculations. |
| `frequency_log` | float, log(1 + count) | `log1p(frequency_12m)` | Standardized, then used for distance calculations. |
| `spend_log` | float, log(1 + illustrative USD) | `log1p(spend_12m_usd)` | Standardized, then used for distance calculations. |
| `digital_sessions_log` | float, log(1 + count) | `log1p(digital_sessions_30d)` | Standardized, then used for distance calculations. |
| `digital_engagement_rate` | float, proportion | Unchanged raw rate | Standardized, then used for distance calculations. |
| `return_rate` | float, proportion | Unchanged raw rate | Standardized, then used for distance calculations. |

`model_frame` is the six-column log-transformed frame. `scaler` is the fitted scikit-learn `StandardScaler`. `scaled` is an `n_customers × 6` NumPy array whose columns have sample mean 0 and population standard deviation 1. `simulator_group`, `customer_id`, and `zero_activity` are absent from the model frame.

## Segmentation result fields

`fit_segmentation()` returns a `SegmentationRun`.

| Field | Type | Description |
|---|---|---|
| `kmeans` | fitted `KMeans` | Model fitted on the six scaled features with `n_init=12`. |
| `labels` | integer array | Arbitrary segment ID per customer, from 0 through K−1. IDs are not ordered. |
| `pca` | fitted `PCA` | Two-component display transformation only. |
| `projection` | float array, `n × 2` | PC1/PC2 coordinates for the scatter plot only. |
| `silhouette` | float | Mean silhouette on the six scaled features. |
| `stability` | DataFrame | Per-seed silhouette and ARI to the active reference fit. |
| `profile` | DataFrame | Segment counts, population shares, and minimum centroid distance. |
| `representatives` | DataFrame | Three nearest-centroid customer records per segment. |
| `scored_customers` | DataFrame | Generated customers plus cluster, distance, and representative fields. |

### Added customer-level fields

| Field | Type / units | Description |
|---|---|---|
| `cluster` | integer, 0…K−1 | Assigned K-means segment. Arbitrary label, not a rank. |
| `distance_to_centroid` | float, standardized Euclidean distance | Distance from the customer’s six scaled features to the assigned centroid. Lower is closer; not a probability. |
| `is_representative` | Boolean | `True` for the three closest records in each segment. |

### Stability table fields

| Field | Type / units | Description |
|---|---|---|
| `seed` | integer | K-means initialization seed. Default sequence: 42, 7, 91, 2026. |
| `ari_to_reference` | float, normally 0–1 | Adjusted Rand agreement with the active fit. The reference row is 1; negative values are theoretically possible for other data. |
| `silhouette` | float | Mean silhouette for that seed’s fit on the same scaled features. |

### Profile table fields

| Field | Type / units | Description |
|---|---|---|
| `cluster` | integer | Segment ID. |
| `customers` | integer count | Number of assigned customers. Counts sum to total population. |
| `population_share` | float, 0–1 | Segment count divided by total population. |
| `smallest_distance` | float | Minimum assigned-centroid distance within the segment. |

The heatmap’s `standardized_profile()` table contains mean z-scores for each of the six model features by segment. Positive values are above the full-sample mean; negative values are below it. It does not contain PCA axes.

## Scenario comparison fields

| Field | Type / units | Description |
|---|---|---|
| `method` | string | K-means scenario or recency–spend quadrant baseline. |
| `k` | integer | Number of observed partitions; the baseline normally has four. |
| `silhouette` | float | Mean compactness/separation score on identical scaled features. |
| `stability_mean_ari` | float | Mean ARI to the active reference across fitting seeds; N/A for deterministic baseline. |
| `stability_min_ari` | float | Minimum ARI across those seeds; N/A for baseline. |
| `smallest_share` | float, 0–1 | Smallest partition’s population share. |
| `largest_share` | float, 0–1 | Largest partition’s population share. |
| `cluster_sizes` | string | Comma-separated counts sorted by arbitrary partition ID. |
| `hidden_group_ari` | float | Evaluation-only ARI against `simulator_group`. |

## Baseline labels

| Label | Recency condition | Spend condition |
|---:|---|---|
| 0 | Log recency ≤ median | Log spend ≤ median |
| 1 | Log recency ≤ median | Log spend > median |
| 2 | Log recency > median | Log spend ≤ median |
| 3 | Log recency > median | Log spend > median |

Baseline labels are deterministic and independent of K-means segment numbering. Its silhouette is calculated on the same six scaled features.

## Application settings and exports

| Setting | Allowed values / default | Meaning |
|---|---|---|
| `seed` | Integer 1–999,999; default 42 | Seed for fixed sample generation and active K-means reference. Pending until explicit generation for data changes. |
| `n_customers` | App: 2,000, 3,000, or 5,000; default 3,000 | Fixed sample size. Generator itself supports 200–100,000. |
| `k` | Integer 2–8; default 3 | Number of K-means segments. Changes do not regenerate customers. |
| `workflow` | Five named steps; default Inputs | Current visible analysis step. |
| `selected_segment` | Integer within current K; default 0 | Shared selection for charts, representatives, and filtered export. |
| `selected_customer` | Representative customer ID | Customer shown in the detail view. |
| `result_filter` | All, selected segment, zero activity, representatives | Controls CSV rows. |

### CSV export

`customer_segmentation_results.csv` contains `customer_id`, `cluster`, `distance_to_centroid`, `is_representative`, all six raw features, `zero_activity`, and `simulator_group`. The hidden group is included only for transparent evaluation of this fictional simulation. CSV uses UTF-8, one header row, and eight digits after the decimal point for floating-point values. An empty filter result retains its header.

### JSON export

`customer_segmentation_settings.json` contains:

- `project`: project name
- `data_kind`: fictional-data disclosure
- `settings`: active seed, population size, K, selected segment and customer, filter, model feature list, and stability seeds
- `transforms`: log1p and standardization description
- `pca`: explicit display-only declaration
- `simulator_groups`: explicit evaluation-only declaration

The JSON is formatted with sorted keys and UTF-8 encoding. It contains no credentials, personal paths, timestamps, or claims of deployment.
