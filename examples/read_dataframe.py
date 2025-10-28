"""Example script to safely read and validate parquet files with schema enforcement.

This script demonstrates how to read P1, P2, and P3 parquet files with proper
schema validation and type hints using TypedDict for column data types.
"""

import argparse
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
import polars as pl


# Type definitions for column data
class P1Columns(TypedDict):
    """Column types for P1 (MNIST dataset)."""

    image: list[NDArray[np.uint8]]  # Array shape: (28, 28)
    label: list[int]


class P2Columns(TypedDict):
    """Column types for P2 (MNIST dataset)."""

    image: list[NDArray[np.uint8]]  # Array shape: (28, 28)
    label: list[int]


class P3Columns(TypedDict):
    """Column types for P3 (qsort test cases)."""

    input: list[list[tuple[int, int, int]]]  # List of 3D vertices
    output: list[list[tuple[int, int, int]]]  # List of sorted 3D vertices
    digest: list[bytes]  # SHA-0 digest (20 bytes)
    checksum: list[int]  # CRC32 checksum (UInt32)


# Schema definitions to enforce correct data types
P1_SCHEMA = {
    "image": pl.Array(pl.UInt8, (28, 28)),
    "label": pl.Int64,
}

P2_SCHEMA = {
    "image": pl.Array(pl.UInt8, (28, 28)),
    "label": pl.Int64,
}

P3_SCHEMA = {
    "input": pl.List(pl.Array(pl.Int32, 3)),
    "output": pl.List(pl.Array(pl.Int32, 3)),
    "digest": pl.Binary,
    "checksum": pl.UInt32,
}


def read_p1(path: Path) -> tuple[pl.DataFrame, P1Columns]:
    """Read and validate P1 parquet file (MNIST dataset).

    Args:
        path: Path to the p1.parquet file.

    Returns:
        A tuple of (DataFrame, columns_dict) where columns_dict contains
        the data as Python native types with proper type hints.

    Raises:
        ValueError: If schema doesn't match expected P1 schema.
    """
    # Read with schema validation
    df = pl.read_parquet(path, schema=P1_SCHEMA)

    # Convert to Python dict with proper types
    columns: P1Columns = {
        "image": [arr for arr in df["image"].to_list()],
        "label": df["label"].to_list(),
    }

    return df, columns


def read_p2(path: Path) -> tuple[pl.DataFrame, P2Columns]:
    """Read and validate P2 parquet file (MNIST dataset).

    Args:
        path: Path to the p2.parquet file.

    Returns:
        A tuple of (DataFrame, columns_dict) where columns_dict contains
        the data as Python native types with proper type hints.

    Raises:
        ValueError: If schema doesn't match expected P2 schema.
    """
    # Read with schema validation
    df = pl.read_parquet(path, schema=P2_SCHEMA)

    # Convert to Python dict with proper types
    columns: P2Columns = {
        "image": [arr for arr in df["image"].to_list()],
        "label": df["label"].to_list(),
    }

    return df, columns


def read_p3(path: Path) -> tuple[pl.DataFrame, P3Columns]:
    """Read and validate P3 parquet file (qsort test cases).

    Args:
        path: Path to the p3.parquet file.

    Returns:
        A tuple of (DataFrame, columns_dict) where columns_dict contains
        the data as Python native types with proper type hints.

    Raises:
        ValueError: If schema doesn't match expected P3 schema.
    """
    # Read with schema validation
    df = pl.read_parquet(path, schema=P3_SCHEMA)

    # Convert to Python dict with proper types
    columns: P3Columns = {
        "input": [
            [tuple(coord) for coord in vertices] for vertices in df["input"].to_list()
        ],
        "output": [
            [tuple(coord) for coord in vertices] for vertices in df["output"].to_list()
        ],
        "digest": df["digest"].to_list(),
        "checksum": df["checksum"].to_list(),
    }

    return df, columns


def print_dataframe_info(name: str, df: pl.DataFrame) -> None:
    """Print a brief preview of a DataFrame.

    Args:
        name: Name identifier for the dataset.
        df: The DataFrame to inspect.
    """
    print(f"{name}: shape={df.shape}, schema={list(df.schema.keys())}")
    print(df.head(3))


def main() -> None:
    """Main function to demonstrate reading and validating parquet files."""
    parser = argparse.ArgumentParser(
        description="Read and validate P1, P2, P3 parquet files with schema enforcement."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("public"),
        help="Directory containing parquet files (default: public)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show data preview for each dataset",
    )

    args = parser.parse_args()
    data_dir: Path = args.data_dir

    # Read P1
    p1_path = data_dir / "p1.parquet"
    p1_df, p1_cols = read_p1(p1_path)
    print(f"✓ {p1_path}: {len(p1_cols['label'])} samples")
    if args.preview:
        print_dataframe_info("P1", p1_df)

    # Read P2
    p2_path = data_dir / "p2.parquet"
    p2_df, p2_cols = read_p2(p2_path)
    print(f"✓ {p2_path}: {len(p2_cols['label'])} samples")
    if args.preview:
        print_dataframe_info("P2", p2_df)

    # Read P3
    p3_path = data_dir / "p3.parquet"
    p3_df, p3_cols = read_p3(p3_path)
    print(f"✓ {p3_path}: {len(p3_cols['input'])} test cases")
    if args.preview:
        print_dataframe_info("P3", p3_df)


if __name__ == "__main__":
    main()
