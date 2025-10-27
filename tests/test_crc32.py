"""Tests for CRC32 checksum utilities."""

import zlib

import polars as pl
import pytest

from srecruit_case_gen.crc32 import expr_crc32, series_crc32


class TestCrc32Module:
    """Tests for CRC32 checksum computation."""

    @pytest.mark.parametrize(
        "data,expected_crc32",
        [
            (b"hello world!", 0x3B4C26D),
            (b"srecruit-2025", 0x93CB50B1),
            (b"", 0x00000000),  # CRC32 of empty bytes
        ],
    )
    def test_crc32_known_vectors(self, data: bytes, expected_crc32: int) -> None:
        """Test CRC32 with known test vectors."""
        checksum = zlib.crc32(data)
        assert checksum == expected_crc32


class TestSeriesCrc32:
    """Tests for series_crc32 function."""

    def test_empty_series(self) -> None:
        """Test series_crc32 with empty series."""
        s = pl.Series("empty", [], dtype=pl.Int32)
        checksum = series_crc32(s)

        # CRC32 of empty bytes is 0
        assert isinstance(checksum, int)
        assert checksum == 0x00000000
        assert 0 <= checksum <= 0xFFFFFFFF  # Valid UInt32 range

    def test_nonempty_series(self) -> None:
        """Test series_crc32 with non-empty series."""
        s = pl.Series("data", [1, 2, 3], dtype=pl.Int32)
        checksum = series_crc32(s)

        # Should return UInt32 checksum
        assert isinstance(checksum, int)
        assert 0 <= checksum <= 0xFFFFFFFF

    def test_deterministic(self) -> None:
        """Test that series_crc32 produces deterministic results."""
        s = pl.Series("data", [1, 2, 3], dtype=pl.Int32)
        checksum1 = series_crc32(s)
        checksum2 = series_crc32(s)

        assert checksum1 == checksum2


class TestExprCrc32:
    """Tests for expr_crc32 expression function."""

    def test_basic_functionality(self) -> None:
        """Test expr_crc32 function with various inputs."""
        df = pl.DataFrame(
            {
                "data": [[(i, i, i) for i in range(j)] for j in range(5)],
            },
            schema={"data": pl.List(pl.Array(pl.Int32, 3))},
        )

        df = df.with_columns(
            checksum=pl.col("data").pipe(expr_crc32),
        )

        # Check checksums are UInt32
        assert df.schema["checksum"] == pl.UInt32

        # Check that empty input produces zero checksum
        assert df.select(pl.col("checksum").first()).item() == 0

    def test_deterministic(self) -> None:
        """Test that expr_crc32 produces deterministic results."""
        df = pl.DataFrame(
            {
                "data": [[(1, 2, 3), (4, 5, 6)]],
            },
            schema={"data": pl.List(pl.Array(pl.Int32, 3))},
        )

        checksum1 = df.select(pl.col("data").pipe(expr_crc32)).item()
        checksum2 = df.select(pl.col("data").pipe(expr_crc32)).item()

        assert checksum1 == checksum2
