# Customer Segmentation Hub

**How many behavior-based customer segments should a fictional analytics team inspect—and are those groups distinct and stable?**

This standalone Streamlit project explores that decision with 3,000 fictional customers. The guided experiment compares **three versus five K-means clusters** on the same fixed sample, log transforms, and standardized features. It links a PCA projection to standardized segment profiles and the customers closest to each centroid.

> Synthetic demonstration for Sital Nayee’s **Constellations of Intelligence** portfolio. Fictional customers and educational analysis only; no customer-truth, marketing-impact, or deployment claims.

![Customer Segmentation Hub dashboard](assets/screenshots/dashboard.png)


![Analytical workflow](assets/screenshots/02_analytical_workflow.png)

*Analytical workflow: representative analytical results from the application.*
## Start with the guided experiment

1. Launch the app; it opens directly to the populated three-cluster dashboard.
2. Select **Open guided experiment** or the **5 · Compare** workflow step.
3. Compare K=3, K=5, and the recency–spend quadrant baseline.
4. Change the selected segment in **3 · Analysis** to coordinate the PCA highlight, standardized heatmap, representatives, and customer detail.
5. Export filtered customer rows as CSV and the complete reproducible settings as JSON.
6. Use **One-click default scenario** to restore seed 42, 3,000 customers, and K=3. **Reset everything** also restores the initial workflow and selections.

The underlying customers remain fixed when K, the workflow, or the selected segment changes. Only **Generate fixed sample** applies a new seed or dataset scale.

## Reproducible default findings

Settings: **seed 42 · 3,000 customers · K-means with 12 initializations · stability seeds 42, 7, 91, and 2026**. Values below come from the included deterministic generator and are checked by the test suite.

| Method | Silhouette | Mean stability ARI | Minimum stability ARI | Smallest share | Cluster sizes | Hidden-group ARI |
|---|---:|---:|---:|---:|---|---:|
| K-means, K=3 | 0.365857 | 0.995339 | 0.992545 | 8.83% | 1,347 / 1,388 / 265 | 0.397754 |
| K-means, K=5 | 0.395003 | 0.998800 | 0.997047 | 8.83% | 509 / 827 / 265 / 699 / 700 | 0.810820 |
| Recency–spend quadrants | 0.191162 | N/A | N/A | 17.03% | 522 / 989 / 978 / 511 | 0.441334 |

**Reading:** K=5 has higher silhouette and seed agreement in this run, while retaining the same 265-customer zero-activity segment. That does not make K=5 automatically more useful or prove that the clusters represent real customer types. The median-split baseline is simpler but has substantially weaker compactness and separation on the same scaled features.

For K=3, PC1 and PC2 display **76.60%** of standardized variance. Clustering, silhouette, stability, centroid distances, and segment profiles never use those two PCA axes.

Additional genuine captures: [guided experiment](assets/screenshots/experiment.png) and [mobile dashboard](assets/screenshots/mobile.png).

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>fixed fictional customers] --> B[Preparation<br/>log1p + standardization]
    B --> C[Analysis<br/>PCA + profiles + representatives]
    C --> D[Evaluation<br/>silhouette + ARI + baseline]
    D --> E[Compare<br/>K=3 vs K=5 + exports]
    E -. selected segment .-> C
    E -. explicit regeneration only .-> A
```

Each workflow step reveals actual records or calculations. The preparation view includes raw previews, quality checks, spend distributions, and transformed model features. The evaluation view includes a deliberately visible weak case: zero-activity customers form a compact group, but that pattern does not explain why anyone is inactive or imply churn intent.

## Setup

Tested with **Python 3.11**, CPU only. Runtime requires no network access, external keys, remote tiles, or sibling portfolio projects. Dependency versions are pinned in `requirements.txt`; test and notebook tools are pinned in `requirements-dev.txt`.

### Windows PowerShell

From the folder containing `customer-segmentation-hub`:

```powershell
cd customer-segmentation-hub
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Stop the server with `Ctrl+C`.

### Linux or macOS Bash

```bash
cd customer-segmentation-hub
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m streamlit run app.py
```

To regenerate an optional local CSV instead of keeping data in memory:

```bash
.venv/bin/python data/generate_data.py --seed 42 --customers 3000
```

On PowerShell, use `.venv\Scripts\python.exe data/generate_data.py --seed 42 --customers 3000`.

## Verification

Run from the project root after installing development requirements.

### PowerShell

```powershell
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
```

### Bash

```bash
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

Current verified suite: **48 tests passed**. Tests cover deterministic generation, schemas, bounds, transforms, zero activity, independent baseline calculations, segment totals, PCA boundaries, stability with permuted labels, too-few-distinct-profile errors, filters, CSV/JSON exports, app smoke behavior, guided controls, reset, and the case-study dialog.

### Notebook

`notebooks/exploratory_analysis.ipynb` imports the same local functions as the app. Its first code cell locates the project root whether the kernel starts in the project root or `notebooks/`; no absolute path is embedded. Open it in a Jupyter-compatible IDE, select the virtual environment’s Python 3.11 kernel, and **Run All** from a fresh kernel. The notebook includes generation, exploration, an independent baseline calculation, evaluation, interpretation, and limitations.

## Directory guide

```text
customer-segmentation-hub/
├── app.py                         Streamlit workflow and cached runs
├── .streamlit/config.toml         Local server and navy theme
├── data/generate_data.py          Deterministic fictional generator
├── src/
│   ├── preprocessing.py           Validation, log1p, standardization
│   ├── model.py                   K-means, ARI stability, PCA, baseline
│   ├── evaluation.py              Scenario metrics and comparison table
│   ├── visualization.py           Plotly charts and accessible styling
│   └── workflow.py                Reset, filters, CSV and JSON exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                         Unit and Streamlit AppTest checks
├── assets/screenshots/            Genuine desktop, experiment, mobile captures
├── docs/methodology.md            Methods, metric definitions, findings
├── docs/data_dictionary.md        Raw, transformed, result, export fields
├── requirements.txt               Pinned runtime dependencies
├── requirements-dev.txt           Pinned test and notebook dependencies
└── pyproject.toml                 Python, pytest, and Ruff configuration
```

## Documents

- [Methodology and metric definitions](docs/methodology.md)
- [Data dictionary](docs/data_dictionary.md)

## Limitations

- All records are fictional. Hidden simulator groups are evaluation labels, never predictors, and are not ground truth about real people.
- K-means assumes standardized Euclidean distance is meaningful and favors compact, roughly spherical groups. It does not infer intent, lifecycle, causality, or campaign response.
- Log transforms reduce skew but do not remove it. Zero activity can create an artificially compact segment.
- PCA distorts distances for two-dimensional display. The heatmap uses means of the six standardized model features, not PCA coordinates.
- Stability across random initializations is not stability across time, samples, features, or business conditions.
- Silhouette and hidden-group ARI describe different properties; neither establishes actionability or marketing value.

![Guided experiment comparison](assets/screenshots/experiment.png)
