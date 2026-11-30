"""Tests for data/generate.py's CLI (no model involved)."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"
    ),
)

import generate as generate_mod


@pytest.fixture(autouse=True)
def _restore_argv(monkeypatch):
    # main() reads sys.argv; each test sets its own, restore after
    monkeypatch.setattr(sys, "argv", ["data/generate.py"])


def test_main_out_bare_filename_writes_to_cwd(tmp_path, monkeypatch):
    # --out with no directory part used to crash in os.makedirs("")
    # with FileNotFoundError instead of writing the file.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["data/generate.py", "--n", "10", "--out", "churn.csv"]
    )
    generate_mod.main()
    out = tmp_path / "churn.csv"
    assert out.exists()
    assert len(pd.read_csv(out)) == 10


def test_main_out_nested_dir_still_created(tmp_path, monkeypatch):
    # the guard must not regress the working case: a nested --out path
    # still gets its directories created
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["data/generate.py", "--n", "10", "--out", "fresh/dir/out.csv"]
    )
    generate_mod.main()
    out = tmp_path / "fresh" / "dir" / "out.csv"
    assert out.exists()
    assert len(pd.read_csv(out)) == 10
