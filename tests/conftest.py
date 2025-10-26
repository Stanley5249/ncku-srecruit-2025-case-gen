"""Shared fixtures for all tests."""

import pytest
from polars import DataFrame

from srecruit_case_gen.mnist import generate_mnist_dataframe


@pytest.fixture(scope="package")
def mnist_df() -> DataFrame:
    return generate_mnist_dataframe(42, 1)
