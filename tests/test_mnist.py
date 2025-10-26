"""Tests for MNIST dataset generation."""

import polars as pl
from polars import DataFrame


def test_generate_mnist_dataframe(mnist_df: DataFrame) -> None:
    df = mnist_df

    assert df.shape == (1, 2)
    assert df.schema.names() == ["image", "label"]
    assert df.schema["image"] == pl.Array(pl.UInt8, (28, 28))
    assert df.schema["label"] == pl.Int64
