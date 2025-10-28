from argparse import ArgumentParser
from pathlib import Path
from random import Random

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


def get_parser() -> ArgumentParser:
    """Create and return the argument parser for the CLI.

    Returns:
        ArgumentParser: Configured argument parser.
    """
    parser = ArgumentParser(
        description="Generate test case datasets for NCKU Special Recruitment 2025"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None for non-deterministic)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/public"),
        help="Output directory for parquet files (default: data/public)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="public",
        choices=["public"],
        help="Generation mode (default: public)",
    )
    return parser


def rand_seed(rng: Random) -> int:
    return rng.randint(0, 2**31 - 1)


def main() -> None:
    parser = get_parser()
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)

    # Initialize RNG
    rng = Random(args.seed)

    # P1: 50 MNIST samples
    p1_seed = rand_seed(rng)
    p1_df = generate_mnist_dataframe(p1_seed, sample_size=50)
    print(p1_df)
    p1_path = output_dir / "p1.parquet"
    save_dataframe_to_parquet(p1_df, p1_path)

    # P2: 50 MNIST samples
    p2_seed = rand_seed(rng)
    p2_df = generate_mnist_dataframe(p2_seed, sample_size=50)
    print(p2_df)
    p2_path = output_dir / "p2.parquet"
    save_dataframe_to_parquet(p2_df, p2_path)

    # P3: 20 qsort test cases
    p3_seed = rand_seed(rng)
    p3_df = generate_qsort_dataframe(p3_seed)

    # Analyze overflow risks
    p3_analysis = with_qsort_overflow_evaluation(p3_df)
    print(p3_analysis)

    # Add digest column
    p3_df = p3_df.with_columns(
        digest=pl.col("input").pipe(expr_sha0),
        checksum=pl.col("input").pipe(expr_crc32),
    )
    print(p3_df)

    p3_path = output_dir / "p3.parquet"
    save_dataframe_to_parquet(p3_df, p3_path)


if __name__ == "__main__":
    main()
