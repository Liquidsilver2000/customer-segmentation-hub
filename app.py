"""Streamlit dashboard for the fictional Customer Segmentation Hub."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from data.generate_data import generate_customers
from src.evaluation import k_metrics, scenario_table
from src.model import fit_segmentation, hidden_group_alignment, standardized_profile
from src.preprocessing import FEATURE_COLUMNS, RAW_FEATURE_COLUMNS, prepare_features
from src.visualization import (
    pca_figure,
    profile_heatmap_figure,
    spend_distribution_figure,
    stability_figure,
)
from src.workflow import (
    DEFAULT_SETTINGS,
    filter_results,
    reset_settings,
    results_to_csv,
    settings_changes,
    settings_to_json,
)

WORKFLOW_STEPS = ["1 · Inputs", "2 · Preparation", "3 · Analysis", "4 · Evaluation", "5 · Compare"]
st.set_page_config(
    page_title="Customer Segmentation Hub", page_icon="◆", layout="wide", initial_sidebar_state="auto"
)
st.markdown(
    """<style>
[data-testid="stMainBlockContainer"] { padding-top: 3.75rem !important; }
.simulation-label {
    display: inline-flex;
    align-items: center;
    width: fit-content;
    max-width: 100%;
    color: #42DCE8;
    background: rgba(66, 220, 232, .08);
    border: 1px solid rgba(66, 220, 232, .35);
    border-radius: 999px;
    padding: 7px 16px;
    font-size: 11px;
    line-height: 1.4;
    font-weight: 700;
    letter-spacing: 1.25px;
    text-transform: uppercase;
    white-space: normal;
    overflow-wrap: anywhere;
    margin: 0 0 20px;
}
h1 {
    color: #F8FAFC !important;
    font-size: clamp(24px, 4vw, 44px) !important;
    font-weight: 800 !important;
    line-height: 1.18 !important;
    margin: 0 0 8px !important;
    max-width: 980px;
}
</style>""",
    unsafe_allow_html=True,
)
st.markdown(
    """
<style>
:root {
    --navy: #080C16; --panel: rgba(16, 24, 39, 0.84); --cyan: #42DCE8;
    --orange: #FFAD66; --heading: #F4F8FB; --muted: #A9BACA;
    --border: rgba(66, 220, 232, 0.22);
}
.stApp { background: var(--navy); color: var(--heading); }
[data-testid="stMainBlockContainer"] { max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }
[data-testid="stSidebar"] { background: #0C1320; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 1rem; }
html, body, [class*="css"] {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 16px; line-height: 1.6;
}
h1, h2, h3 { color: var(--heading); letter-spacing: -0.025em; line-height: 1.15; }
h1 { font-size: clamp(2.25rem, 4vw, 4.4rem); max-width: 980px; margin-bottom: 0.7rem; }
h2 { font-size: clamp(1.55rem, 2.3vw, 2.15rem); margin-top: 1.4rem; }
h3 { font-size: 1.15rem; }
p, li { color: #C5D1DD; }
.simulation-label {
    display: inline-block; color: var(--cyan); border: 1px solid var(--border); border-radius: 999px;
    padding: 0.25rem 0.72rem; font-size: 0.77rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 1.25rem;
}
.lede { font-size: 1.16rem; max-width: 790px; color: #C5D1DD; }
.action-note { color: var(--cyan); font-weight: 650; margin: 0.5rem 0 1.4rem; }
.run-stamp {
    color: var(--muted); font-size: 0.84rem; font-variant-numeric: tabular-nums;
    border-top: 1px solid var(--border); padding-top: 0.9rem; margin-top: 1.5rem;
}
[data-testid="stMetric"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.1rem; min-height: 142px;
}
[data-testid="stMetricLabel"] { color: #B7C6D4; font-size: 0.88rem; }
[data-testid="stMetricValue"] { color: var(--heading); font-size: 2rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricDelta"] { font-size: 0.78rem; }
[data-testid="stDataFrame"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
}
[data-testid="stPlotlyChart"] { padding: 0.3rem; overflow: hidden; }
[data-testid="stExpander"] { padding: 0 0.7rem; }
[data-testid="stRadio"] > div { gap: 0.45rem; }
[data-testid="stRadio"] label {
    background: rgba(16, 24, 39, 0.72); border: 1px solid transparent;
    padding: 0.55rem 0.8rem; border-radius: 8px;
}
[data-testid="stRadio"] label:has(input:checked) {
    border-color: var(--cyan); background: rgba(66, 220, 232, 0.09);
}
.stButton button, .stDownloadButton button {
    min-height: 44px; border-radius: 8px; border: 1px solid var(--border);
    background: #132333; color: var(--heading); font-weight: 650;
    transition: background-color 160ms ease-out, border-color 160ms ease-out;
}
.stButton button:hover, .stDownloadButton button:hover {
    background: #193142; border-color: var(--cyan); color: var(--heading);
}
.stButton button[kind="primary"] { background: var(--cyan); color: #071217; }
.stButton button[kind="primary"] p,
.stButton button[kind="primary"] span { color: #071217; }
.stButton button[kind="primary"]:hover,
.stButton button[kind="primary"]:hover p,
.stButton button[kind="primary"]:hover span { background: #7BE8F0; color: #071217; }
button:focus-visible, a:focus-visible, input:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid var(--cyan) !important; outline-offset: 3px !important;
}
[role="dialog"] { max-height: 86vh; overflow-y: auto; }
.decision-callout {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 1rem 1.2rem; margin: 0.5rem 0 1rem;
}
.decision-callout strong { color: var(--heading); }
hr { border-color: var(--border) !important; }
@media (max-width: 700px) {
    [data-testid="stMainBlockContainer"] { padding: 4.5rem 0.85rem 3rem; }
    [data-testid="stHorizontalBlock"] { flex-direction: column; }
    [data-testid="stColumn"] { width: 100% !important; flex: 1 1 100% !important; min-width: 0 !important; }
    [data-testid="stRadio"] > div { flex-direction: row; flex-wrap: wrap; gap: 0.35rem; }
    [data-testid="stRadio"] label { padding: 0.45rem 0.6rem; }
    h1 { font-size: 2rem; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important; transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Generating customer features and applying log transforms…")
def load_dataset(seed: int, n_customers: int):
    customers = generate_customers(seed=seed, n_customers=n_customers)
    preparation = prepare_features(customers)
    return customers, preparation


@st.cache_data(show_spinner="Clustering standardized profiles and testing seed stability…")
def evaluate_run(customers, _preparation, k: int, seed: int):
    return fit_segmentation(customers, _preparation, k=k, seed=seed)


def open_compare() -> None:
    st.session_state.workflow = "5 · Compare"


def open_analysis() -> None:
    st.session_state.workflow = "3 · Analysis"


def open_case() -> None:
    st.session_state.show_case = True


def close_case() -> None:
    st.session_state.show_case = False


def generate_sample() -> None:
    st.session_state.active_seed = int(st.session_state.seed_input)
    st.session_state.active_customers = int(st.session_state.customers_input)
    st.session_state.selected_customer = None


def restore_default_scenario() -> None:
    defaults = reset_settings()
    st.session_state.active_seed = defaults["seed"]
    st.session_state.active_customers = defaults["n_customers"]
    st.session_state.seed_input = defaults["seed"]
    st.session_state.customers_input = defaults["n_customers"]
    st.session_state.k_input = defaults["k"]
    st.session_state.workflow = "5 · Compare"
    st.session_state.result_filter = defaults["result_filter"]
    st.session_state.selected_segment = defaults["selected_segment"]
    st.session_state.selected_customer = None


def reset_all() -> None:
    restore_default_scenario()
    st.session_state.workflow = DEFAULT_SETTINGS["workflow"]
    st.session_state.show_case = False


def select_segment() -> None:
    st.session_state.selected_segment = int(st.session_state.segment_select)
    st.session_state.selected_customer = None


def select_customer() -> None:
    st.session_state.selected_customer = st.session_state.customer_select


for key, value in (
    ("active_seed", DEFAULT_SETTINGS["seed"]),
    ("active_customers", DEFAULT_SETTINGS["n_customers"]),
    ("workflow", DEFAULT_SETTINGS["workflow"]),
    ("show_case", False),
    ("selected_segment", DEFAULT_SETTINGS["selected_segment"]),
    ("selected_customer", None),
):
    st.session_state.setdefault(key, value)

with st.sidebar:
    st.markdown("### Experiment controls")
    st.caption("Customer features change only when you explicitly generate a sample.")
    st.number_input("Random seed", min_value=1, max_value=999_999, value=42, key="seed_input")
    st.selectbox(
        "Dataset scale",
        options=[2_000, 3_000, 5_000],
        index=1,
        format_func=lambda value: f"{value:,} customers",
        key="customers_input",
    )
    st.button("Generate fixed sample", on_click=generate_sample, width="stretch")
    st.divider()
    st.slider("Cluster count (K)", min_value=2, max_value=8, value=3, step=1, key="k_input")
    st.button(
        "One-click default scenario",
        on_click=restore_default_scenario,
        width="stretch",
        help="Restore seed 42, 3,000 customers, and three clusters.",
    )
    st.button("Reset everything", on_click=reset_all, width="stretch")
    st.divider()
    st.caption(
        "Fictional customers only. Segments are exploratory patterns, not customer truths, "
        "marketing outcomes, or deployed personalization."
    )

customers, preparation = load_dataset(
    int(st.session_state.active_seed), int(st.session_state.active_customers)
)
k = int(st.session_state.k_input)
run = evaluate_run(customers, preparation, k, int(st.session_state.active_seed))
alternative_k = 5 if k == 3 else 3
alternative = evaluate_run(customers, preparation, alternative_k, int(st.session_state.active_seed))
current_metrics = k_metrics(run, k)
alternative_metrics = k_metrics(alternative, alternative_k)
profile = standardized_profile(run, preparation)
if st.session_state.selected_segment >= k:
    st.session_state.selected_segment = 0
selected_segment = int(st.session_state.selected_segment)
representatives = run.representatives.loc[run.representatives["cluster"] == selected_segment]
if st.session_state.selected_customer not in set(representatives["customer_id"]):
    st.session_state.selected_customer = str(representatives.iloc[0]["customer_id"])
selected_customer = run.scored_customers.loc[
    run.scored_customers["customer_id"] == st.session_state.selected_customer
].iloc[0]


@st.dialog("Customer Segmentation Hub · Case study", width="large", on_dismiss=close_case)
def show_case_study() -> None:
    st.markdown("## Executive summary")
    st.write(
        f"This educational simulation asks how many behavior-based customer segments a fictional "
        f"analytics team should explore. With K={k}, silhouette is {run.silhouette:.3f}, mean "
        f"adjusted Rand agreement across fitting seeds is {current_metrics['stability_mean_ari']:.3f}, "
        f"and the smallest segment contains {current_metrics['smallest_share']:.2%} of customers."
    )
    st.markdown("## Problem")
    st.write(
        "A lower cluster count may be easier to interpret, while more clusters can reveal smaller "
        "profiles or unstable fragments. The experiment compares three and five clusters using "
        "standardized model features, not the two-dimensional PCA display."
    )
    st.markdown("## Data")
    st.write(
        f"The fixed run uses seed {st.session_state.active_seed} and {len(customers):,} fictional "
        f"customers. Recency, frequency, annual spend, digital sessions, engagement, and returns "
        f"include skewed distributions and {int(customers['zero_activity'].sum()):,} zero-activity "
        f"cases. Simulator groups are hidden from model inputs."
    )
    st.markdown("## Method")
    st.write(
        "Recency, frequency, spend, and session counts receive log1p transforms before "
        "standardization. K-means fits with 12 initializations. PCA creates a two-dimensional "
        "display only. Stability uses adjusted Rand agreement across fitting seeds, which is "
        "invariant to permuted cluster labels. A recency–spend median-split baseline uses the "
        "same scaled features."
    )
    st.markdown("## Measured results")
    comparison = pd.DataFrame([current_metrics, alternative_metrics])
    display = comparison[
        ["method", "silhouette", "stability_mean_ari", "smallest_share", "cluster_sizes"]
    ].copy()
    for column in ("silhouette", "stability_mean_ari"):
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    display["smallest_share"] = display["smallest_share"].map(lambda value: f"{value:.2%}")
    display.columns = ["Method", "Silhouette", "Mean stability ARI", "Smallest share", "Cluster sizes"]
    st.dataframe(display, hide_index=True, width="stretch")
    st.markdown("## Limitations")
    st.write(
        "K-means favors compact, roughly spherical groups in standardized space. It does not "
        "prove customer intent, lifecycle stage, or marketing response. PCA can distort distances "
        "for presentation. Zero-activity cases may form a compact group simply because their "
        "log-transformed values match."
    )
    st.markdown("## Guided experiment")
    st.write(
        f"Compare K=3 and K=5 on the same customers. Selected segment {selected_segment} currently "
        f"has {int((run.labels == selected_segment).sum()):,} customers. Inspect its standardized "
        f"profile and closest representatives rather than interpreting PCA position alone."
    )
    if st.button("Close case study", type="primary"):
        close_case()
        st.rerun()


if st.session_state.show_case:
    show_case_study()

st.markdown(
    '<div class="simulation-label">SYNTHETIC DEMONSTRATION · EDUCATIONAL SIMULATION</div>',
    unsafe_allow_html=True,
)
st.title("Customer Segmentation Hub")
header_left, header_right = st.columns([3.2, 1.1], vertical_alignment="center")
with header_left:
    st.markdown(
        '<p class="lede">Explore a segmentation decision: how many customer groups should a '
        "fictional analytics team inspect, and are those groups distinct and stable?</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="action-note">First action → compare three and five clusters.</p>', unsafe_allow_html=True
    )
with header_right:
    st.button("View Case Study", on_click=open_case, width="stretch")
    st.button("Open guided experiment", on_click=open_compare, type="primary", width="stretch")

st.radio("Workflow", WORKFLOW_STEPS, horizontal=True, key="workflow", label_visibility="collapsed")
st.markdown(
    f'<div class="run-stamp">Fixed customers · seed {st.session_state.active_seed} · '
    f"{len(customers):,} records · K={k} · segment {selected_segment}</div>",
    unsafe_allow_html=True,
)
workflow = st.session_state.workflow

if workflow == "1 · Inputs":
    st.subheader("Segments at a glance")
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Silhouette · separation",
        f"{run.silhouette:.3f}",
        delta=f"{run.silhouette - alternative.silhouette:+.3f} vs K={alternative_k}",
        delta_color="off",
    )
    kpi2.metric(
        "Seed stability · mean ARI",
        f"{current_metrics['stability_mean_ari']:.3f}",
        delta=(
            f"{current_metrics['stability_mean_ari'] - alternative_metrics['stability_mean_ari']:+.3f} "
            f"vs K={alternative_k}"
        ),
        delta_color="off",
    )
    kpi3.metric(
        "Smallest segment · share",
        f"{current_metrics['smallest_share']:.2%}",
        delta=(
            f"{(current_metrics['smallest_share'] - alternative_metrics['smallest_share']) * 100:+.2f} "
            f"pp vs K={alternative_k}"
        ),
        delta_color="off",
    )
    kpi4.metric(
        "Hidden-group ARI · evaluation only",
        f"{current_metrics['hidden_group_ari']:.3f}",
        delta=(
            f"{current_metrics['hidden_group_ari'] - alternative_metrics['hidden_group_ari']:+.3f} "
            f"vs K={alternative_k}"
        ),
        delta_color="off",
    )

    st.subheader("PCA projection of standardized customers")
    st.plotly_chart(pca_figure(run, selected_segment))
    st.markdown(
        f"**How to read this:** PC1 and PC2 preserve {run.pca.explained_variance_ratio_.sum():.1%} "
        f"of standardized variance. Nearby points are similar in this compressed view, but distance "
        f"is distorted. Clusters, silhouette, stability, and profile means are computed on the "
        f"original scaled features—not on these two axes."
    )
    with st.expander("Table alternative · segment sizes"):
        st.dataframe(run.profile, hide_index=True, width="stretch")
    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("The fixed experiment")
        st.write(
            "Only **Generate fixed sample** regenerates customers. Changing K or the selected "
            "segment reuses the same raw features and log transforms. ARI remains valid when "
            "cluster IDs are permuted."
        )
    with right:
        st.subheader("Selected representative")
        st.write(
            f"**{selected_customer['customer_id']}** · segment {selected_segment} · "
            f"centroid distance {selected_customer['distance_to_centroid']:.3f} · "
            f"annual spend USD {selected_customer['spend_12m_usd']:,.2f}."
        )
        st.button("Inspect profile and representatives", on_click=open_analysis)

elif workflow == "2 · Preparation":
    st.subheader("Inputs → log transforms and scaling")
    st.write(
        "Each preview row is a fictional customer. Log1p reduces right skew while preserving "
        "zero activity. Standardization gives every transformed feature comparable scale for "
        "K-means distance calculations."
    )
    st.dataframe(customers.head(15), hide_index=True, width="stretch")
    quality_left, quality_right = st.columns([1, 1.4])
    with quality_left:
        st.markdown("### Data and transformation checks")
        checks = pd.DataFrame(
            [
                {"Check": "Customers", "Value": len(customers)},
                {"Check": "Zero-activity customers", "Value": int(customers["zero_activity"].sum())},
                {"Check": "Raw features", "Value": len(RAW_FEATURE_COLUMNS)},
                {"Check": "Model features", "Value": len(FEATURE_COLUMNS)},
                {
                    "Check": "Missing raw values",
                    "Value": int(customers[RAW_FEATURE_COLUMNS].isna().sum().sum()),
                },
                {
                    "Check": "Duplicate customer IDs",
                    "Value": int(customers["customer_id"].duplicated().sum()),
                },
                {
                    "Check": "Median annual spend (USD)",
                    "Value": f"{customers['spend_12m_usd'].median():,.2f}",
                },
                {"Check": "Maximum annual spend (USD)", "Value": f"{customers['spend_12m_usd'].max():,.2f}"},
            ]
        )
        checks["Value"] = checks["Value"].astype(str)
        st.dataframe(checks, hide_index=True, width="stretch")
        st.caption(
            "Hidden `simulator_group` values are evaluation labels only and never enter the "
            "model frame. Zero-activity customers remain in the dataset."
        )
    with quality_right:
        st.plotly_chart(spend_distribution_figure(customers))
    st.markdown("### Actual model features after log1p")
    st.dataframe(preparation.model_frame.head(12), hide_index=True, width="stretch")
    st.info(
        "Modeling assumption: standardized Euclidean distance is a useful measure of behavioral "
        "similarity. K-means favors compact, roughly spherical groups and does not infer intent, "
        "causality, lifecycle stage, or campaign response."
    )

elif workflow == "3 · Analysis":
    st.subheader("Analysis → projection, profile, and representatives")
    st.write(
        "Select a segment and a representative. The projection highlights that segment's closest "
        "records, while the heatmap and detail panel use the same selection. Standardized profiles "
        "are computed on model features, not PCA coordinates."
    )
    st.selectbox(
        "Selected segment",
        options=list(range(k)),
        index=selected_segment,
        format_func=lambda value: f"Segment {value} · {int((run.labels == value).sum()):,} customers",
        key="segment_select",
        on_change=select_segment,
    )
    selected_segment = int(st.session_state.selected_segment)
    representatives = run.representatives.loc[run.representatives["cluster"] == selected_segment]
    if st.session_state.selected_customer not in set(representatives["customer_id"]):
        st.session_state.selected_customer = str(representatives.iloc[0]["customer_id"])
    selected_customer = run.scored_customers.loc[
        run.scored_customers["customer_id"] == st.session_state.selected_customer
    ].iloc[0]
    st.plotly_chart(pca_figure(run, selected_segment))
    st.plotly_chart(profile_heatmap_figure(profile, selected_segment))
    with st.expander("Table alternative · standardized segment means"):
        table = profile.reset_index()
        st.dataframe(table, hide_index=True, width="stretch")

    list_left, detail_right = st.columns([1.35, 0.85])
    with list_left:
        st.markdown("### Representative records")
        display = representatives[
            ["customer_id", "cluster", "distance_to_centroid", *RAW_FEATURE_COLUMNS]
        ].copy()
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption("Closest three records to the selected centroid in standardized feature space.")
    with detail_right:
        st.markdown("### Customer detail")
        st.selectbox(
            "Inspected representative",
            options=representatives["customer_id"].tolist(),
            index=representatives["customer_id"].tolist().index(st.session_state.selected_customer),
            key="customer_select",
            on_change=select_customer,
        )
        selected_customer = run.scored_customers.loc[
            run.scored_customers["customer_id"] == st.session_state.selected_customer
        ].iloc[0]
        st.markdown(
            f"<div class='decision-callout'><strong>{selected_customer['customer_id']}</strong><br>"
            f"Segment · <strong>{selected_segment}</strong><br>"
            f"Centroid distance · <strong>{selected_customer['distance_to_centroid']:.4f}</strong><br>"
            f"Recency · <strong>{int(selected_customer['recency_days'])} days</strong><br>"
            f"Annual spend · <strong>USD {selected_customer['spend_12m_usd']:,.2f}</strong></div>",
            unsafe_allow_html=True,
        )
        details = pd.DataFrame(
            {
                "Feature": [
                    "Frequency",
                    "Digital sessions",
                    "Engagement rate",
                    "Return rate",
                    "Zero activity",
                ],
                "Value": [
                    int(selected_customer["frequency_12m"]),
                    int(selected_customer["digital_sessions_30d"]),
                    f"{selected_customer['digital_engagement_rate']:.1%}",
                    f"{selected_customer['return_rate']:.1%}",
                    bool(selected_customer["zero_activity"]),
                ],
            }
        )
        details["Value"] = details["Value"].astype(str)
        st.dataframe(details, hide_index=True, width="stretch")

elif workflow == "4 · Evaluation":
    st.subheader("Evaluation → scenarios, stability, and limitations")
    st.write(
        "K-means and the recency–spend baseline use the same scaled features. Stability compares "
        "labels across fitting seeds with ARI, which tolerates permuted segment IDs. Hidden-group "
        "ARI is evaluation-only and is not expected to be 1."
    )
    scenarios = scenario_table(customers, preparation, [3, 5, k], int(st.session_state.active_seed))
    display = scenarios.copy()
    for column in ("silhouette", "stability_mean_ari", "stability_min_ari", "hidden_group_ari"):
        display[column] = display[column].map(
            lambda value: "N/A" if not np.isfinite(value) else f"{value:.3f}"
        )
    for column in ("smallest_share", "largest_share"):
        display[column] = display[column].map(lambda value: f"{value:.2%}")
    display.columns = [
        "Method",
        "K",
        "Silhouette",
        "Mean stability ARI",
        "Minimum stability ARI",
        "Smallest share",
        "Largest share",
        "Cluster sizes",
        "Hidden-group ARI",
    ]
    st.dataframe(display, hide_index=True, width="stretch")
    st.plotly_chart(stability_figure(run.stability, k))

    st.subheader("A case where the method performs poorly")
    zero = run.scored_customers.loc[run.scored_customers["zero_activity"]]
    zero_counts = zero.groupby("cluster").size().rename("zero_activity_customers").reset_index()
    hidden_ari = hidden_group_alignment(run)
    st.write(
        f"Hidden-group ARI is **{hidden_ari:.3f}**, so the segments should not be treated as exact "
        f"simulator groups or customer truths. The dataset also contains **{len(zero):,} zero-activity "
        f"customers**. Shared zero values can make them look artificially compact, but this does "
        f"not establish churn intent or a single real-world reason for inactivity."
    )
    st.dataframe(zero_counts, hide_index=True, width="stretch")
    st.caption(
        "Too few distinct profiles would produce an explicit message asking for a smaller K "
        "or more varied data."
    )

elif workflow == "5 · Compare":
    st.subheader("Guided experiment → three versus five clusters")
    st.write(
        "Both scenarios reuse the same customers, log transforms, and standardized features. "
        "Only K changes. PCA remains a display aid; silhouette and stability use model features "
        "or labels as appropriate."
    )
    st.button(
        "Run the one-click default scenario",
        on_click=restore_default_scenario,
        type="primary",
        help="Seed 42 · 3,000 customers · three clusters",
    )
    scenarios = scenario_table(customers, preparation, [3, 5, k], int(st.session_state.active_seed))
    display = scenarios.copy()
    for column in ("silhouette", "stability_mean_ari", "stability_min_ari", "hidden_group_ari"):
        display[column] = display[column].map(
            lambda value: "N/A" if not np.isfinite(value) else f"{value:.3f}"
        )
    for column in ("smallest_share", "largest_share"):
        display[column] = display[column].map(lambda value: f"{value:.2%}")
    display.columns = [
        "Method",
        "K",
        "Silhouette",
        "Mean stability ARI",
        "Minimum stability ARI",
        "Smallest share",
        "Largest share",
        "Cluster sizes",
        "Hidden-group ARI",
    ]
    st.dataframe(display, hide_index=True, width="stretch")

    at_03 = scenarios.loc[scenarios["k"] == 3].iloc[0]
    at_05 = scenarios.loc[scenarios["k"] == 5].iloc[0]
    st.markdown(
        f"**Plain-language reading:** moving from three to five clusters changes silhouette "
        f"from **{at_03['silhouette']:.3f}** to **{at_05['silhouette']:.3f}**, and mean stability "
        f"from **{at_03['stability_mean_ari']:.3f}** to **{at_05['stability_mean_ari']:.3f}**. "
        f"Five clusters reveal smaller groups, but smaller is not automatically better or more "
        f"actionable. Use representative records to judge whether the profiles make sense."
    )
    current_settings = {
        "seed": int(st.session_state.active_seed),
        "n_customers": int(st.session_state.active_customers),
        "k": k,
    }
    changes = settings_changes(current_settings)
    if changes:
        st.info(
            "Settings changed from the default scenario:\n" + "\n".join(f"- {change}" for change in changes)
        )
    else:
        st.success(
            "No settings changed: this is the default three-cluster scenario with seed 42 "
            "and 3,000 customers."
        )

    st.markdown("### Selected segment across cluster counts")
    segment_rows = []
    for scenario_k in sorted({3, 5, k}):
        scenario_run = (
            run
            if scenario_k == k
            else evaluate_run(customers, preparation, scenario_k, int(st.session_state.active_seed))
        )
        segment_index = min(selected_segment, scenario_k - 1)
        segment_rows.append(
            {
                "K": scenario_k,
                "Segment inspected": segment_index,
                "Customers": int((scenario_run.labels == segment_index).sum()),
                "Share": f"{(scenario_run.labels == segment_index).mean():.2%}",
            }
        )
    st.dataframe(pd.DataFrame(segment_rows), hide_index=True, width="stretch")

    st.subheader("Export the current clustering")
    st.selectbox(
        "Filter customer records",
        ["All customers", "Selected segment", "Zero-activity customers", "Representative customers"],
        key="result_filter",
    )
    export_frame = run.scored_customers.copy()
    export_frame.attrs["selected_segment"] = selected_segment
    filtered = filter_results(export_frame, st.session_state.result_filter)
    if filtered.empty:
        st.info(
            "No records match this filter. Choose another filter for a populated CSV; "
            "an empty export keeps its header."
        )
    st.write(
        f"**{len(filtered):,} customers** ready to export. Cluster IDs and distances reflect the current K."
    )
    export_settings = {
        **current_settings,
        "selected_segment": selected_segment,
        "selected_customer": st.session_state.selected_customer,
        "result_filter": st.session_state.result_filter,
        "feature_columns": FEATURE_COLUMNS,
        "stability_seeds": run.stability["seed"].tolist(),
    }
    csv_col, json_col = st.columns(2)
    csv_col.download_button(
        "Download filtered customers · CSV",
        data=results_to_csv(filtered),
        file_name="customer_segmentation_results.csv",
        mime="text/csv",
        width="stretch",
    )
    json_col.download_button(
        "Download reproducible settings · JSON",
        data=settings_to_json(export_settings),
        file_name="customer_segmentation_settings.json",
        mime="application/json",
        width="stretch",
    )
    with st.expander("Preview exported rows"):
        st.dataframe(filtered.head(25), hide_index=True, width="stretch")

st.markdown("---")
st.caption(
    "Sital Nayee · Constellations of Intelligence · Customer Segmentation Hub. "
    "Fictional customers and educational simulation only; no customer-truth, marketing, or deployment claims."
)
