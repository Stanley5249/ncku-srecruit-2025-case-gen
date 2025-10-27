"""CRC32 checksum utilities for Polars expressions and series."""

import zlib

import polars as pl


def series_crc32(s: pl.Series) -> int:
    """Compute CRC32 checksum of a Polars Series.

    Converts the series to a numpy array, then to bytes, and computes the CRC32 checksum.
    CRC32 always returns a valid result, even for empty input.

    Args:
        s (pl.Series): Input series to checksum.

    Returns:
        int: CRC32 checksum as unsigned 32-bit integer.
    """

    arr = s.to_numpy()
    checksum = zlib.crc32(arr.tobytes())
    return checksum


def expr_crc32(expr: pl.Expr) -> pl.Expr:
    """Create a Polars expression that computes CRC32 checksum.

    Args:
        expr (pl.Expr): Input expression to checksum.

    Returns:
        pl.Expr: Expression that returns CRC32 checksum as UInt32.
    """
    return expr.map_elements(
        series_crc32,
        pl.UInt32,
        returns_scalar=True,
    )
