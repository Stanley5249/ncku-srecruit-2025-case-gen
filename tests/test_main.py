"""Tests for saving Parquet files."""

from pathlib import Path

import polars as pl
from polars import DataFrame

from srecruit_case_gen.__main__ import save_dataframe_to_parquet


def test_save_parquet(tmp_path: Path, mnist_df: DataFrame) -> None:
    path = tmp_path / "test.parquet"
    save_dataframe_to_parquet(mnist_df, path)

    assert path.exists()
    assert path.stat().st_size > 0

    # Verify the saved data can be loaded back
    df = pl.read_parquet(path)
    assert df.equals(mnist_df)
