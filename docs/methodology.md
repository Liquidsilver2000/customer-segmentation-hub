# Methodology

## Decision and scope

The demonstration asks whether three or five behavior-based customer segments provide a useful exploratory description of one fixed fictional population. It is an unsupervised descriptive analysis, not a predictive model, targeting system, or measure of marketing response. There is no train/test target split because no outcome is predicted; every reported metric describes the same displayed sample. Hidden simulator groups are reserved for evaluation and never enter feature preparation or fitting.

## Data generation

`data/generate_data.py` uses `numpy.random.default_rng(seed)`. The default is seed 42 and 3,000 independent fictional customer records. Five latent simulator profiles—`new_low`, `loyal_high`, `digital_browser`, `at_risk`, and `steady`—are sampled with probabilities 0.24, 0.19, 0.24, 0.15, and 0.18.

The profiles parameterize recency, purchase frequency, annual spend, digital sessions, engagement, and returns:

- Recency and sessions use clipped normal noise.
- Frequency uses a Poisson distribution.
- Spend uses a lognormal distribution with profile-specific location and 0.60 log-scale noise.
- Engagement uses clipped normal noise; return rate uses a beta distribution.
- Activity values are clipped to documented nonnegative or bounded ranges.

After profile generation, each customer independently has an 8% chance of becoming a `zero_activity` edge case. Recency is replaced with a uniform value from 365 through 720 days; frequency, spend, sessions, engagement, and returns are set to zero. The evaluation-only simulator label then becomes `zero_activity`.

The generator introduces no missing values. It explicitly rejects invalid seeds, dataset sizes, missing model inputs, and negative activity values. Identifiers carry no behavioral information and are not model inputs.

## Feature preparation

Six raw features are used:

1. Recency in days
2. Purchase frequency over 12 months
3. Spend over 12 months in fictional USD
4. Digital sessions over 30 days
5. Digital engagement rate
6. Return rate

`log1p(x) = log(1 + x)` is applied to recency, frequency, spend, and sessions. This preserves zeroes and reduces right skew without requiring a shift parameter. Engagement and return rates remain on their original bounded scales.

All six resulting columns are standardized with `StandardScaler`:

\[
z_{ij} = \frac{x_{ij}-\mu_j}{s_j}
\]

where \(\mu_j\) is the sample mean and \(s_j\) is the population-standard-deviation convention used by scikit-learn (`ddof=0`). K-means, silhouette, centroid distances, the baseline, and standardized segment means all use this six-dimensional scaled matrix.

## K-means segmentation

For a selected \(K\), scikit-learn K-means minimizes within-cluster sum of squared standardized Euclidean distances:

\[
\sum_{i=1}^{n}\lVert z_i-\mu_{c_i}\rVert_2^2
\]

The implementation uses `n_init=12` and the active seed. K is bounded from 2 through 8 in the app. Before fitting, the implementation counts distinct rows and raises a useful error if fewer than K distinct profiles exist.

Every customer receives a segment ID and distance to the assigned centroid. IDs are arbitrary labels, not an ordered risk or value scale. Segment totals must sum to the full population. The three records with the smallest centroid distance in each segment are representatives; they are examples for inspection, not “typical people” in a statistical or causal sense.

## Metrics

### Silhouette

For customer \(i\), \(a_i\) is mean distance to other members of its segment and \(b_i\) is the smallest mean distance to another segment:

\[
s_i = \frac{b_i-a_i}{\max(a_i,b_i)}
\]

The reported silhouette is the mean \(s_i\) over all customers, computed on the six scaled features. Higher values indicate stronger compactness and separation under this geometry. It does not measure business value or correctness against real customer types.

### Seed stability: adjusted Rand index

The active fit is compared with fits from seeds 42, 7, 91, and 2026, deduplicated if necessary. Adjusted Rand index (ARI) compares co-membership while correcting for chance and tolerating arbitrary cluster-label permutations. The table reports mean and minimum ARI against the active reference fit. ARI of 1 means identical partitions even if numeric segment IDs differ.

This measures initialization stability only. It does not establish temporal, sample, or operational stability.

### Hidden-group ARI

Adjusted Rand agreement between K-means labels and `simulator_group` is reported only as a diagnostic against the generator’s hidden structure. The hidden labels are excluded from `model_frame`, scaling, K-means, PCA, and representatives. Agreement need not be 1: the generator contains noise, overlapping profiles, and a zero-activity override.

### Segment size and share

Cluster sizes are counts after sorting arbitrary segment IDs. Smallest and largest shares divide the corresponding counts by total population. These checks help reveal tiny fragments or dominant groups but do not rank segment value.

### PCA explained variance

Two-component PCA is fitted separately for display. Axis labels report each component’s explained-variance ratio. PCA coordinates are not used for clustering, silhouette, stability, baseline scoring, centroid distances, or heatmap profiles.

## Simple baseline under identical conditions

The baseline assigns four recency–spend quadrants using median splits on log recency and log spend:

- `0`: recency at/below median, spend at/below median
- `1`: recency at/below median, spend above median
- `2`: recency above median, spend at/below median
- `3`: both above median

Its silhouette uses the same six-column scaled matrix as K-means. It is deterministic, so seed-stability ARI is not applicable. Hidden-group ARI is computed on the same population for comparison. This baseline tests whether iterative clustering adds compactness and separation beyond a transparent two-variable rule.

## Coordinated profile and projection views

The PCA scatter displays all customers, using both colors and marker symbols for segments. Representatives of the selected segment are outlined diamonds. The profile heatmap displays mean standardized values for the six model features by segment, not raw log values and not PCA coordinates. A shared segment selection updates the scatter highlight, heatmap row outline, representative table, and customer detail.

Table alternatives expose segment sizes and standardized means without relying on color or chart interaction.

## Measured default scenarios

Settings: seed 42, 3,000 customers, `n_init=12`, stability seeds 42/7/91/2026.

| Method | K | Silhouette | Mean ARI | Min ARI | Smallest share | Largest share | Sizes | Hidden-group ARI |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| K-means | 3 | 0.365857 | 0.995339 | 0.992545 | 8.83% | 46.27% | 1,347 / 1,388 / 265 | 0.397754 |
| K-means | 5 | 0.395003 | 0.998800 | 0.997047 | 8.83% | 27.57% | 509 / 827 / 265 / 699 / 700 | 0.810820 |
| Recency–spend quadrants | 4 | 0.191162 | N/A | N/A | 17.03% | 32.97% | 522 / 989 / 978 / 511 | 0.441334 |

For K=3, PCA PC1 and PC2 explain 58.86% and 17.74% of standardized variance, respectively, or 76.60% combined. The third K=3 segment contains all 265 zero-activity customers. Its scaled mean profile has high recency (1.935) and low frequency (-1.426), spend (-2.510), sessions (-1.959), engagement (-1.495), and returns (-1.195).

K=5 improves the measured geometric and hidden-generator agreement in this fixed run and splits the two large active K=3 groups into smaller profiles. This is not evidence of business impact, causal response, or superiority on unseen populations. The baseline’s lower silhouette shows weaker separation under the same distance geometry.

## A visible weak case

Zero-activity customers share five exact zero values before transformation and a broad range of recency values. Standardized K-means groups all 265 into one compact segment at both K=3 and K=5. This is useful for detecting a data pattern, but it is also a weakness: the algorithm cannot distinguish never-signed-up, lapsed, opted-out, duplicate, or technically inactive customers because those causes are not in the features. The segment must not be labeled “churners” or targeted as if intent were known.

## Reproducibility and app boundaries

- Raw customer data changes only after explicit **Generate fixed sample**.
- Dataset generation and clustering are cached separately. Customer data, K, and active seed identify the clustering result; selected segment and workflow changes reuse it.
- Reset restores seed 42, 3,000 customers, K=3, default selections, and metrics.
- CSV exports include filtered customer-level results. JSON exports include active settings, selected IDs, filters, model features, and stability seeds.
- Tests independently recompute baseline labels and silhouette, standardized means, metrics, representatives, and segment totals.

## Limitations and appropriate use

- Fictional data cannot establish real customer behavior, marketing lift, revenue, or deployment readiness.
- Standardized Euclidean distance treats each transformed feature as equally weighted; that is a modeling choice, not a business truth.
- K-means favors compact, roughly spherical partitions and can be affected by skew, outliers, feature weighting, and correlated measures.
- The fixed-sample comparison has no temporal or external validation. Seed stability is narrow.
- Hidden groups come from the simulator and should not be interpreted as real-world labels.
- Representatives are nearest-centroid examples, not statistically validated personas.
- Use the outputs to practice exploratory analysis and critique segmentation choices, not to make decisions about actual people.
