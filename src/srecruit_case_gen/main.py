from pathlib import Path

from datasets import Dataset, load_dataset
from polars import DataFrame

_mnist_df: DataFrame | None = None


def generate_mnist_dataframe(seed: int | None, sample_size: int) -> DataFrame:
    """Generate a Polars DataFrame from the MNIST dataset.

    Args:
        seed (int | None): Random seed for shuffling the dataset.
        sample_size (int): Number of samples to take from the dataset.

    Returns:
        DataFrame: DataFrame containing sampled MNIST images and labels.
    """

    global _mnist_df

    if _mnist_df is None:
        dataset = load_dataset("mnist", split="test")
        assert isinstance(dataset, Dataset)

        # Convert PIL images to numpy arrays
        dataset.set_format("numpy")

        _mnist_df = DataFrame(dataset[:])

    # Shuffle and select samples
    df = _mnist_df.sample(sample_size, shuffle=True, seed=seed)

    return df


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


if __name__ == "__main__":
    main()
