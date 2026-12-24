"""Streamlit smoke and guided-workflow interaction tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_app() -> AppTest:
    return AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=120).run()


def control(app: AppTest, kind: str, key: str):
    return next(item for item in getattr(app, kind) if item.key == key)


def button(app: AppTest, label: str):
    return next(item for item in app.button if item.label == label)


def all_text(app: AppTest) -> str:
    values = []
    for kind in ("markdown", "text", "caption", "info", "success", "subheader", "title"):
        values.extend(str(item.value) for item in getattr(app, kind))
    return "\n".join(values)


def test_default_dashboard_is_populated_without_exceptions():
    app = make_app()
    assert not app.exception
    assert app.title[0].value == "Customer Segmentation Hub"
    assert [metric.value for metric in app.metric] == ["0.366", "0.995", "8.83%", "0.398"]
    rendered_text = all_text(app).casefold()
    assert "synthetic demonstration" in rendered_text
    assert "educational simulation" in rendered_text
    assert "Fixed customers · seed 42 · 3,000 records · K=3" in all_text(app)


def test_guided_buttons_open_compare_and_analysis():
    app = make_app()
    button(app, "Open guided experiment").click().run()
    assert app.session_state.workflow == "5 · Compare"
    assert "Guided experiment → three versus five clusters" in all_text(app)
    button(app, "Reset everything").click().run()
    button(app, "Inspect profile and representatives").click().run()
    assert app.session_state.workflow == "3 · Analysis"
    assert "Analysis → projection, profile, and representatives" in all_text(app)


def test_preparation_reveals_records_transforms_and_quality_checks():
    app = make_app()
    control(app, "radio", "workflow").set_value("2 · Preparation").run()
    assert not app.exception
    text = all_text(app)
    assert "Inputs → log transforms and scaling" in text
    assert "Data and transformation checks" in text
    assert "Actual model features after log1p" in text
    assert app.dataframe[0].value.shape[0] == 15


def test_shared_segment_and_representative_selection():
    app = make_app()
    control(app, "radio", "workflow").set_value("3 · Analysis").run()
    control(app, "selectbox", "segment_select").set_value(2).run()
    assert app.session_state.selected_segment == 2
    representatives = control(app, "selectbox", "customer_select").options
    chosen = representatives[-1]
    control(app, "selectbox", "customer_select").set_value(chosen).run()
    assert app.session_state.selected_customer == chosen
    assert chosen in all_text(app)
    assert "Segment 2 · 265 customers" in control(app, "selectbox", "segment_select").options


def test_evaluation_contains_scenarios_baseline_and_poor_case():
    app = make_app()
    control(app, "radio", "workflow").set_value("4 · Evaluation").run()
    assert not app.exception
    scenarios = app.dataframe[0].value
    assert scenarios["Method"].tolist() == [
        "K-means · 3 clusters",
        "K-means · 5 clusters",
        "Recency–spend quadrants",
    ]
    text = all_text(app)
    assert "A case where the method performs poorly" in text
    assert "265 zero-activity customers" in text
    assert "Hidden-group ARI is **0.398**" in text


def test_compare_and_export_filter_use_current_results():
    app = make_app()
    control(app, "radio", "workflow").set_value("5 · Compare").run()
    control(app, "selectbox", "result_filter").set_value("Representative customers").run()
    assert not app.exception
    assert "0.366" in app.dataframe[0].value["Silhouette"].tolist()
    assert "0.395" in app.dataframe[0].value["Silhouette"].tolist()
    assert "**9 customers** ready to export" in all_text(app)
    assert "No settings changed" in all_text(app)


def test_data_seed_changes_only_after_explicit_generation():
    app = make_app()
    control(app, "number_input", "seed_input").set_value(43).run()
    assert app.session_state.active_seed == 42
    control(app, "selectbox", "customers_input").set_value(2_000).run()
    assert app.session_state.active_customers == 3_000
    button(app, "Generate fixed sample").click().run()
    assert app.session_state.active_seed == 43
    assert app.session_state.active_customers == 2_000
    assert "Fixed customers · seed 43 · 2,000 records" in all_text(app)


def test_one_click_default_and_full_reset_restore_all_controls():
    app = make_app()
    control(app, "slider", "k_input").set_value(5).run()
    control(app, "number_input", "seed_input").set_value(7).run()
    button(app, "Generate fixed sample").click().run()
    button(app, "One-click default scenario").click().run()
    assert app.session_state.active_seed == 42
    assert app.session_state.active_customers == 3_000
    assert app.session_state.k_input == 3
    assert app.session_state.workflow == "5 · Compare"
    assert app.session_state.result_filter == "All customers"
    button(app, "Reset everything").click().run()
    assert app.session_state.workflow == "1 · Inputs"
    assert app.session_state.selected_segment == 0
    assert app.session_state.show_case is False
    assert app.metric[0].value == "0.366"


def test_case_study_dialog_opens_and_explicit_close_updates_state():
    app = make_app()
    button(app, "View Case Study").click().run()
    assert app.session_state.show_case is True
    assert "Executive summary" in all_text(app)
    assert "Measured results" in all_text(app)
    assert "Guided experiment" in all_text(app)
    button(app, "Close case study").click().run()
    assert app.session_state.show_case is False
    assert not app.exception
