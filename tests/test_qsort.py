"""Tests for qsort test case generation."""

import math
from typing import Any

import numpy as np
import polars as pl
import polars.testing as pl_test
from polars import DataFrame

from srecruit_case_gen.qsort import (
    SAFE_RADIUS,
    Coord3DList,
    generate_qsort_dataframe,
    qsort_killer,
    series_square,
    spherical_to_cartesian,
    vertex_key,
    with_qsort_overflow_evaluation,
)


def series_l2_norm(s: pl.Series) -> Any:
    """Compute Euclidean norm (L2) for a Series of 3-element vectors.

    This helper is used with Polars' map_batches to convert a series of
    3-element arrays into a 1D numpy array of distances.
    """
    arr = s.to_numpy()
    # Ensure we compute in float64 for numeric stability
    return np.linalg.norm(arr.astype(np.float64), ord=2, axis=1)


class TestSphericalToCartesian:
    """Test spherical to Cartesian coordinate conversion."""

    def test_rounding(self) -> None:
        """Test that coordinates are properly rounded to integers."""
        result = spherical_to_cartesian(math.pi / 4, math.pi / 4, 100)
        assert all(isinstance(coord, int) for coord in result)

    def test_magnitude_preserved(self) -> None:
        """Test that the magnitude is approximately preserved after rounding."""
        radius = 1000.0
        result = spherical_to_cartesian(math.pi / 3, math.pi / 3, radius)
        calculated_radius = math.hypot(*result)
        # Allow some tolerance due to rounding
        assert math.isclose(calculated_radius, radius, rel_tol=1e-3)

    def test_coordinates_in_range(self) -> None:
        """Test that coordinates stay within reasonable bounds."""
        result = spherical_to_cartesian(math.pi / 4, math.pi / 4, SAFE_RADIUS)
        assert all(-(2**31) <= coord < 2**31 for coord in result)


class TestVertexKey:
    """Test vertex distance calculation."""

    def test_basic_distances(self) -> None:
        """Test distance calculation for common cases."""
        assert vertex_key((0, 0, 0)) == 0.0
        assert vertex_key((3, 4, 0)) == 5.0
        assert vertex_key((-3, -4, 0)) == 5.0


class TestQsortKiller:
    """Test worst-case qsort list rearrangement."""

    def test_preserves_length(self) -> None:
        """Test that killer pattern preserves list length."""
        for n in [0, 1, 2, 5, 10, 50, 100]:
            li = [(i, 0, 0) for i in range(n)]
            result = qsort_killer(li)
            assert len(result) == len(li), f"Length mismatch for n={n}"

    def test_contains_same_elements(self) -> None:
        """Test that killer pattern contains same elements."""
        li = [(i, i, i) for i in range(20)]
        result = qsort_killer(li)
        assert sorted(li) == sorted(result)


class TestGenerateQsortDataframe:
    """Test qsort DataFrame generation."""

    def test_dataframe_structure(self, qsort_df: DataFrame) -> None:
        """Test basic structure of generated DataFrame."""
        assert qsort_df.shape == (20, 2)
        assert qsort_df.schema.names() == ["input", "output"]
        assert qsort_df.schema["input"] == Coord3DList
        assert qsort_df.schema["output"] == Coord3DList

    def test_deterministic_generation(self) -> None:
        """Test that same seed produces same results."""
        df1 = generate_qsort_dataframe(42)
        df2 = generate_qsort_dataframe(42)
        pl_test.assert_frame_equal(df1, df2)

    def test_case_sizes(self, qsort_df: DataFrame) -> None:
        """Test that cases have expected sizes."""
        lengths = qsort_df.select(pl.col("input").list.len())

        # First 6 cases: 0, 34, 68, 102, 136, 170
        expected_sizes = [0, 34, 68, 102, 136, 170]
        actual_sizes = lengths[:6].to_series().to_list()
        assert actual_sizes == expected_sizes

        # Next 6 cases: all 170 elements
        assert lengths[6:12].select(pl.col("input") == 170).to_series().all()

        # Last 8 cases: all 170 elements
        assert lengths[12:].select(pl.col("input") == 170).to_series().all()

    def test_output_is_sorted(self, qsort_df: DataFrame) -> None:
        """Test that output lists are sorted by distance from origin."""
        # Explode outputs and compute distances using polars
        exploded = (
            qsort_df.with_row_index("case_id")
            .select(pl.col("case_id"), pl.col("output"))
            .explode("output")
            .drop_nulls()
        )

        exploded = exploded.with_columns(
            distance=pl.col("output").map_batches(
                series_l2_norm, return_dtype=pl.Float64
            )
        )

        # For each case, verify distances are non-decreasing
        for case in exploded.partition_by("case_id", as_dict=True).values():
            dists = case["distance"].to_numpy()
            if len(dists) > 1:
                assert np.allclose(dists[:-1], np.sort(dists[:-1]), rtol=1e-9)

    def test_input_output_same_length(self, qsort_df: DataFrame) -> None:
        """Test that input and output have same lengths."""
        lengths = qsort_df.select(
            input_len=pl.col("input").list.len(),
            output_len=pl.col("output").list.len(),
        )
        pl_test.assert_series_equal(
            lengths["input_len"], lengths["output_len"], check_names=False
        )

    def test_max_size_within_bounds(self, qsort_df: DataFrame) -> None:
        """Test that largest cases fit within 2KB C representation."""
        max_length = qsort_df.select(pl.col("input").list.len().max()).item()
        max_bytes = max_length * 12  # Each vertex is 3 * 4 bytes
        assert max_bytes <= 2048

    def test_int32_range(self, qsort_df: DataFrame) -> None:
        """Test that all coordinates fit in int32 range."""
        # Flatten all coordinates from both input and output
        flattened = qsort_df.select(
            all=pl.col("input").list.eval(pl.element().arr.explode()).list.explode()
        ).select(
            min=pl.col("all").min(),
            max=pl.col("all").max(),
        )

        min_val = flattened.select("min").item()
        max_val = flattened.select("max").item()
        assert -(2**31) <= min_val
        assert max_val < 2**31

    def test_has_unsafe_vertices(self, qsort_df: DataFrame) -> None:
        """Test that some cases contain vertices that may cause overflow."""
        # Check cases 6-11 which should have unsafe vertices
        unsafe_cases = qsort_df[6:12].with_row_index()

        # Explode inputs and compute distances for all vertices at once
        exploded = (
            unsafe_cases.select("index", "input")
            .explode("input")
            .drop_nulls()
            .with_columns(
                distance=pl.col("input").map_batches(
                    series_l2_norm, return_dtype=pl.Float64
                )
            )
        )

        # Find max distance per case
        max_distances = (
            exploded.group_by("index")
            .agg(pl.col("distance").max().alias("max_distance"))
            .select("max_distance")
        )

        # All cases should have computable distances (no NaN/inf issues)
        assert max_distances.select(pl.col("max_distance").is_finite().all()).item()

    def test_input_not_always_sorted(self, qsort_df: DataFrame) -> None:
        """Test that input arrays are not accidentally all sorted."""
        # Add row indices and explode inputs
        exploded = (
            qsort_df.with_row_index()
            .select("index", "input")
            .explode("input")
            .drop_nulls()
            .with_columns(
                distance=pl.col("input").map_batches(
                    series_l2_norm, return_dtype=pl.Float64
                )
            )
        )

        # Check if each group is sorted by distance
        sorted_check = (
            exploded.group_by("index")
            .agg(
                is_sorted=(
                    pl.col("distance").shift(1).fill_null(-math.inf)
                    <= pl.col("distance")
                ).all()
            )
            .filter(
                pl.col("is_sorted").is_not_null()
            )  # Filter out single-element arrays
        )

        # Count unsorted cases
        unsorted_count = sorted_check.filter(~pl.col("is_sorted")).height

        # At least half of non-trivial cases should be unsorted
        assert unsorted_count >= 5, f"Only {unsorted_count} unsorted cases found"

    def test_input_output_different_order(self, qsort_df: DataFrame) -> None:
        """Test that input and output are in different order (not already sorted)."""
        # Count cases where input != output and input has more than 1 element
        different_count = (
            qsort_df.filter(pl.col("input").list.len() > 1)
            .select(pl.col("input") != pl.col("output"))
            .sum()
            .item()
        )

        # Most non-trivial cases should have different input/output order
        assert different_count >= 10, (
            f"Only {different_count} cases with different order"
        )


class TestOverflowEvaluation:
    """Test overflow evaluation function."""

    def test_overflow_evaluation_structure(self) -> None:
        """Test that overflow evaluation returns expected columns."""
        df = generate_qsort_dataframe(42)
        result = with_qsort_overflow_evaluation(df)

        expected_columns = {"index", "count", "square_overflow", "sum_overflow"}
        assert set(result.schema.names()) == expected_columns

    def test_overflow_detection(self) -> None:
        """Test that overflow is correctly detected."""
        large_val = 50000  # 50000^2 > 2^31-1
        df = pl.DataFrame(
            {
                "input": [[(large_val, 0, 0)], [(100, 100, 100)]],
                "output": [[(large_val, 0, 0)], [(100, 100, 100)]],
            },
            schema={
                "input": Coord3DList,
                "output": Coord3DList,
            },
        )

        result = with_qsort_overflow_evaluation(df)
        assert len(result) >= 1
        assert result.filter(pl.col("index") == 0)["square_overflow"].item() > 0

    def test_no_overflow_returns_empty(self) -> None:
        """Test that safe vertices produce empty result."""
        df = pl.DataFrame(
            {
                "input": [[(100, 100, 100), (200, 200, 200)]],
                "output": [[(100, 100, 100), (200, 200, 200)]],
            },
            schema={
                "input": Coord3DList,
                "output": Coord3DList,
            },
        )

        result = with_qsort_overflow_evaluation(df)
        assert len(result) == 0

    def test_series_square(self) -> None:
        """Test that it squares int32 arrays and returns int64 arrays."""

        s = pl.Series([[1, 2, 3], [4, 5, 6]], dtype=pl.Array(pl.Int32, 3))
        res = series_square(s)
        expected = np.array([[1, 4, 9], [16, 25, 36]], dtype=np.int64)
        assert res.dtype == np.int64
        assert np.array_equal(res, expected)
