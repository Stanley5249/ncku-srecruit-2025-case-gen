from pathlib import Path

import polars as pl
from polars import DataFrame

from srecruit_case_gen.crc32 import expr_crc32
from srecruit_case_gen.mnist import generate_mnist_dataframe
from srecruit_case_gen.qsort import (
    generate_qsort_dataframe,
    with_qsort_overflow_evaluation,
)
from srecruit_case_gen.sha import expr_sha0


def save_dataframe_to_parquet(df: DataFrame, path: Path) -> None:
    """Save a Polars DataFrame to a Parquet file.

    Args:
        df (DataFrame): DataFrame to save.
        path (Path): Path to the output Parquet file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Compression levels >= 20 require more memory
    df.write_parquet(path, compression="zstd", compression_level=19)

    # Report statistics
    size = path.stat().st_size
    print(f"✓ Saved to: {path}, File size: {size / 1024:,.2f} KiB")


def main() -> None:
    # P1: 50 MNIST samples with seed 42
    p1_df = generate_mnist_dataframe(seed=42, sample_size=50)
    print(p1_df)
    p1_path = Path("public/p1.parquet")
    save_dataframe_to_parquet(p1_df, p1_path)

    # P2: 50 MNIST samples with seed 2025
    p2_df = generate_mnist_dataframe(seed=2025, sample_size=50)
    print(p2_df)
    p2_path = Path("public/p2.parquet")
    save_dataframe_to_parquet(p2_df, p2_path)

    # P3: 20 qsort test cases with seed 42
    p3_df = generate_qsort_dataframe(seed=42)

    # Analyze overflow risks
    p3_analysis = with_qsort_overflow_evaluation(p3_df)
    print(p3_analysis)

    # Add digest column
    p3_df = p3_df.with_columns(
        digest=pl.col("input").pipe(expr_sha0),
        checksum=pl.col("input").pipe(expr_crc32),
    )
    print(p3_df)

    p3_path = Path("public/p3.parquet")
    save_dataframe_to_parquet(p3_df, p3_path)


if __name__ == "__main__":
    main()
