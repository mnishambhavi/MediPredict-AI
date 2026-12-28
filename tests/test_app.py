"""End-to-end app tests (PRD TC-01 to TC-03, TC-06 to TC-08)."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import predict as predict_module
from src.config import DISEASES

APP = str(Path(__file__).resolve().parent.parent / "app.py")
PAGES = ["Home", "Disease prediction", "Model performance", "Data analytics", "Reports"]
ALL = pytest.mark.parametrize("key", list(DISEASES))


def open_page(page: str, key: str = "diabetes") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.selectbox(key="disease").set_value(key)
    return at.sidebar.radio(key="page").set_value(page).run()


def submit(at: AppTest) -> AppTest:
    return next(b for b in at.button if b.label == "Estimate risk").click().run()


def gauges(at: AppTest) -> int:
    """Number of risk results shown on the page."""
    return sum('class="gauge"' in block.proto.body for block in at.get("html"))


@ALL
def test_home_button_opens_prediction_form_with_every_field(key):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at = at.button(key=f"try_{key}").click().run()
    assert not at.exception
    assert DISEASES[key].name in at.title[0].value
    fields = {w.key for w in [*at.number_input, *at.selectbox]}
    assert {f"{key}_{name}" for name in DISEASES[key].feature_names} <= fields


@ALL
@pytest.mark.parametrize("page", PAGES)
def test_every_page_loads(page, key):
    """TC-01 and TC-06"""
    at = open_page(page, key)
    assert not at.exception and not at.error
    assert at.title


@ALL
def test_valid_input_gives_prediction_and_history(key):
    """TC-02 and TC-07"""
    at = submit(open_page("Disease prediction", key))
    assert not at.exception
    assert gauges(at) == 1
    at = at.sidebar.radio(key="page").set_value("Reports").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 1
    assert len(at.get("download_button")) == 3


@ALL
@pytest.mark.parametrize("value, message", [(None, "required"), (500, "between")])
def test_invalid_input_shows_message(key, value, message):
    """TC-03"""
    at = open_page("Disease prediction", key)
    at.number_input(key=f"{key}_age").set_value(value)
    at = submit(at)
    assert not at.exception and gauges(at) == 0
    assert "Age" in at.error[0].value and message in at.error[0].value


@ALL
def test_missing_model_shows_actionable_error(key, tmp_path, monkeypatch):
    """TC-08"""
    st.cache_resource.clear()
    monkeypatch.setattr(predict_module, "MODELS_DIR", tmp_path)
    at = open_page("Disease prediction", key)
    assert not at.exception
    assert "python -m src.train_model" in at.error[0].value
