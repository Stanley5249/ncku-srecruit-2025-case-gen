"""Tests for SHA-0 hashing utilities."""

import polars as pl
import pytest
from sha0 import sha0

from srecruit_case_gen.sha import expr_sha0, series_sha0


class TestSha0Module:
    """Tests for the underlying sha0 library to document its behavior."""

    @pytest.mark.parametrize(
        "data,expected_digest",
        [
            (b"hello world!", b"ad45e82c2f5bddf87ecefd97a131711fdf4b12a7"),
            (b"srecruit-2025", b"468f756fe357cef8a400055d985687ca5c52abc1"),
        ],
    )
    def test_sha0_known_vectors(self, data: bytes, expected_digest: bytes) -> None:
        """Test sha0 with known test vectors."""
        digest = sha0(data).hexdigest()
        assert digest == expected_digest

    @pytest.mark.xfail(raises=AttributeError, strict=True)
    def test_sha0_empty_bytes_fails(self) -> None:
        """Test that sha0 library fails with AttributeError on empty bytes.

        This documents the known issue with the sha0 library that cannot
        digest empty bytes (b""). This is why series_sha0 has special handling.
        """
        sha0(b"").digest()


class TestSeriesSha0:
    """Tests for series_sha0 function."""

    def test_empty_series(self) -> None:
        """Test series_sha0 with empty series."""
        s = pl.Series("empty", [], dtype=pl.Int32)
        digest = series_sha0(s)

        # Should return 20 zero bytes for empty input
        # (workaround for sha0 library limitation)
        assert len(digest) == 20
        assert digest == b"\x00" * 20

    def test_nonempty_series(self) -> None:
        """Test series_sha0 with non-empty series."""
        s = pl.Series("data", [1, 2, 3], dtype=pl.Int32)
        digest = series_sha0(s)

        # Should return 20-byte digest
        assert len(digest) == 20
        assert digest != b"\x00" * 20  # Should not be all zeros

    def test_deterministic(self) -> None:
        """Test that series_sha0 produces deterministic results."""
        s = pl.Series("data", [1, 2, 3], dtype=pl.Int32)
        digest1 = series_sha0(s)
        digest2 = series_sha0(s)

        assert digest1 == digest2


class TestExprSha0:
    """Tests for expr_sha0 expression function."""

    def test_basic_functionality(self) -> None:
        """Test expr_sha0 function with various inputs."""
        df = pl.DataFrame(
            {
                "data": [[(i, i, i) for i in range(j)] for j in range(10)],
            },
            schema={"data": pl.List(pl.Array(pl.Int32, 3))},
        )

        df = df.with_columns(
            digest=pl.col("data").pipe(expr_sha0),
        ).with_columns(
            hexdigest=pl.col("digest").bin.encode("hex"),
        )

        # Check schema
        assert df.schema["digest"] == pl.Binary
        assert df.schema["hexdigest"] == pl.String

        # Check all digests are 20 bytes
        assert df.select((pl.col("digest").bin.size() == 20).all()).item()

        # Check that empty inputs have zero hashes
        assert df.select(pl.col("digest").first() == b"\x00" * 20).item()

        # Check that non-empty inputs have non-zero hashes
        assert df.select((pl.col("digest").tail(9) != b"\x00" * 20).all()).item()

    def test_deterministic(self) -> None:
        """Test that expr_sha0 produces deterministic results."""
        df = pl.DataFrame(
            {
                "data": [[(1, 2, 3), (4, 5, 6)]],
            },
            schema={"data": pl.List(pl.Array(pl.Int32, 3))},
        )

        digest1 = df.select(pl.col("data").pipe(expr_sha0)).item()
        digest2 = df.select(pl.col("data").pipe(expr_sha0)).item()

        assert digest1 == digest2
