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
