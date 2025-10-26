"""Tests for MNIST dataset generation and loading."""

from pathlib import Path

import polars as pl
import pytest
from polars import DataFrame

from srecruit_case_gen.main import generate_mnist_dataframe, save_dataframe_to_parquet


@pytest.fixture(scope="module")
def mnist_df() -> DataFrame:
    return generate_mnist_dataframe(42, 1)


def test_generate_mnist_dataframe(mnist_df: DataFrame) -> None:
    df = mnist_df

    assert df.shape == (1, 2)
    assert df.schema.names() == ["image", "label"]
    assert df.schema["image"] == pl.Array(pl.UInt8, (28, 28))
    assert df.schema["label"] == pl.Int64


def test_save_parquet(tmp_path: Path, mnist_df: DataFrame) -> None:
    path = tmp_path / "test.parquet"
    save_dataframe_to_parquet(mnist_df, path)

    assert path.exists()
    assert path.stat().st_size > 0

    # Verify the saved data can be loaded back
    df = pl.read_parquet(path)
    assert df.equals(mnist_df)
