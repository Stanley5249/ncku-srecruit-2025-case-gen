"""Tests for qsort test case generation."""

import math

import numpy as np
import polars as pl
import polars.testing as pl_test
from polars import DataFrame

from srecruit_case_gen.qsort import (
    SAFE_RADIUS,
    Coord3DList,
    generate_qsort_dataframe,
    ilinspace,
    qsort_killer,
    series_square,
    spherical_to_cartesian,
    vertex_key,
    with_qsort_overflow_evaluation,
)


def expr_vertex_key(col: pl.Expr) -> pl.Expr:
    """Polars expression to compute vertex key"""
    col = col.cast(pl.Array(pl.Int64, 3))
    return col.arr.get(0) ** 2 + col.arr.get(1) ** 2 + col.arr.get(2) ** 2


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
    """Test vertex relative scale calculation."""

    def test_scale_values(self) -> None:
        """Test scale calculation for common cases."""
        assert vertex_key((0, 0, 0)) == 0
        assert vertex_key((3, 4, 0)) == 25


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
            distance=pl.col("output").pipe(expr_vertex_key)
        )

        # For each case, verify distances are non-decreasing
        for case in exploded.partition_by("case_id", as_dict=True).values():
            dists = case["distance"].to_numpy()
            if len(dists) > 1:
                assert np.all(dists[:-1] <= dists[1:])

    def test_input_output_same_length(self, qsort_df: DataFrame) -> None:
        """Test that input and output have same lengths."""
        lengths = qsort_df.select(
            input_len=pl.col("input").list.len(),
            output_len=pl.col("output").list.len(),
        )
        pl_test.assert_series_equal(
            lengths["input_len"], lengths["output_len"], check_names=False
        )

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

    def test_input_and_output_not_identical(self, qsort_df: DataFrame) -> None:
        """Ensure at least one non-trivial case has input != output.

        This guards against accidentally saving the same column twice (e.g.
        writing both input and output from the same source). We only consider
        cases with more than one element as "non-trivial".
        """

        # Use Polars expressions to compare row-wise and avoid ambiguous
        # truth-value operations on Series objects.
        df = qsort_df.select(diff=(pl.col("input") != pl.col("output"))).filter("diff")

        assert df.height >= 1, "No non-trivial case where input != output"

    def test_unique_vertex_keys_per_case(self, qsort_df: DataFrame) -> None:
        """Ensure each test case has unique vertex keys (distances).

        This validates the deduplication logic in generate_qsort_dataframe
        (lines 197-199) that removes duplicate keys to ensure unique sorting
        order. Each vertex in a case should have a distinct distance from origin.
        """

        # For each case, explode vertices and compute their keys (distance squared)
        exploded = (
            qsort_df.with_row_index("case_id")
            .select(pl.col("case_id"), pl.col("input"))
            .explode("input")
            .drop_nulls()
        )

        exploded = exploded.with_columns(
            vertex_key=pl.col("input").pipe(expr_vertex_key)
        )

        # For each case, count total vertices and unique vertex keys
        uniqueness_check = exploded.group_by("case_id").agg(
            total=pl.col("vertex_key").count(),
            unique=pl.col("vertex_key").n_unique(),
        )

        # All cases should have total == unique (no duplicate keys)
        duplicates = uniqueness_check.filter(pl.col("total") != pl.col("unique"))

        assert duplicates.height == 0, (
            f"Found {duplicates.height} cases with duplicate vertex keys: {duplicates}"
        )


class TestIlinspace:
    """Unit tests for the integer linspace helper."""

    def test_single_element(self) -> None:
        assert ilinspace(5, 10, 1) == [5]

    def test_basic_three_points(self) -> None:
        # start=0 end=10 with 3 points -> [0,5,10]
        assert ilinspace(0, 10, 3) == [0, 5, 10]

    def test_preserve_endpoints_and_length(self) -> None:
        res = ilinspace(2, 8, 4)
        assert res[0] == 2 and res[-1] == 8 and len(res) == 4

    def test_rounding_behavior(self) -> None:
        # step=2.5 -> middle rounds to 2 using Python's round-to-even
        assert ilinspace(0, 5, 3) == [0, 2, 5]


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
