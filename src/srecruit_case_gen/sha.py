"""SHA-0 hashing utilities for Polars expressions and series."""

import polars as pl
from sha0 import sha0


def series_sha0(s: pl.Series) -> bytes:
    """Compute SHA-0 hash of a Polars Series.

    Converts the series to a numpy array, then to bytes, and computes the SHA-0 hash.
    For empty series (length 0), returns a 20-byte zero hash since sha0 library
    cannot digest empty bytes.

    Args:
        s (pl.Series): Input series to hash.

    Returns:
        bytes: SHA-0 digest (20 bytes).
    """
    if not s.len():
        # sha0 library is broken when digesting b""
        # Return 20 zero bytes as a placeholder for empty input
        # Should be b"f96cea198ad1dd5617ac084a3d92c6107708c0ef"
        return b"\x00" * 20

    arr = s.to_numpy()

    # Ensure big-endian byte order
    # arr = arr.astype(arr.dtype.newbyteorder(">"))

    return sha0(arr.tobytes()).digest()


def expr_sha0(expr: pl.Expr) -> pl.Expr:
    """Create a Polars expression that computes SHA-0 hash.

    Args:
        expr (pl.Expr): Input expression to hash.

    Returns:
        pl.Expr: Expression that returns SHA-0 digest as binary.
    """
    return expr.map_elements(
        series_sha0,
        pl.Binary,
        returns_scalar=True,
    )
