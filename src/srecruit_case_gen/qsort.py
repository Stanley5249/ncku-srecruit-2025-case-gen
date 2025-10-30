"""Generate test cases for qsort with 3D vertices."""

import random
from math import cos, log2, pi, sin, sqrt
from typing import Any

import numpy as np
import polars as pl
from polars import DataFrame

type Coord3DType = tuple[int, int, int]
type Coord3DListType = list[Coord3DType]

SAFE_RADIUS = sqrt(2**31 - 1)  # ~46340.95

Coord3DList = pl.List(pl.Array(pl.Int32, 3))


def spherical_to_cartesian(theta: float, phi: float, radius: float) -> Coord3DType:
    """Converts spherical coordinates to Cartesian coordinates.

    Converts spherical coordinates (radius, theta, phi) to Cartesian coordinates (x, y, z),
    scaled by the given radius and rounded to integers.

    Args:
        theta: The azimuthal angle in radians, measured from the positive x-axis
               in the xy-plane. Range: [0, 2π].
        phi: The polar angle in radians, measured from the positive z-axis.
             Range: [0, π].
        radius: The radial distance from the origin. The coordinates will be
                multiplied by this radius and rounded to integers.

    Returns:
        A Coord3D tuple representing the rounded Cartesian coordinates (x, y, z) as integers.

    Note:
        Ensure that the angles theta and phi are provided in radians.
    """
    rho = sin(phi) * radius
    x = round(rho * cos(theta))
    y = round(rho * sin(theta))
    z = round(cos(phi) * radius)
    return x, y, z


def rand_vertex_from_radius(rng: random.Random, radius: float) -> Coord3DType:
    """Generate a random 3D vertex with uniformly chosen angles and given radius.

    Uniformly samples angles theta and phi on a sphere, then converts to Cartesian
    coordinates scaled by the given radius.

    Args:
        rng: Random number generator instance.
        radius: The radial distance from the origin as a float.

    Returns:
        A Coord3D tuple representing the rounded Cartesian coordinates (x, y, z)
        with the specified radius.

    Note:
        Uses uniform distribution for theta in [0, 2π] and phi in [0, π].
        The returned coordinates are rounded to the nearest integers.
    """
    theta = rng.uniform(0, 2 * pi)  # Uniform in [0, 2π]
    phi = rng.uniform(0, pi)  # Uniform in [0, π]
    return spherical_to_cartesian(theta, phi, radius)


def rand_vertex_safe(rng: random.Random) -> Coord3DType:
    return rand_vertex_from_radius(rng, rng.uniform(0, SAFE_RADIUS))


def rand_vertex_unsafe(rng: random.Random) -> Coord3DType:
    """Generate a random 3D vertex that has 50% chance to cause overflow."""
    # log-uniformly sample the exponent
    radius = 2 ** rng.uniform(0, log2(2**31 - 1))
    return rand_vertex_from_radius(rng, radius)


def vertex_key(vertex: Coord3DType) -> int:
    """Relative scale for sorting vertices by distance from origin.

    Not always equivalent to Euclidean distance, but sufficient for ordering.
    """
    x, y, z = vertex
    return x * x + y * y + z * z


def qsort_killer(li: Coord3DListType) -> Coord3DListType:
    """Rearrange list to trigger worst-case behavior in qsort.

    This function reorders elements to create adversarial input for quicksort
    by interleaving reversed odd-indexed elements with even-indexed elements.
    """
    if not li:
        return []

    last_odd = -2 if len(li) % 2 else -1
    # Reversed odd indices
    worst = li[last_odd::-2]
    # Even indices
    worst += li[0::2]
    return worst


def rand_swap(rng: random.Random, li: Coord3DListType, num_swaps: int) -> None:
    """Randomly swap elements in the array to introduce disorder."""
    ub = len(li) - 1
    for _ in range(num_swaps):
        i = rng.randint(0, ub)
        j = rng.randint(0, ub)
        li[i], li[j] = li[j], li[i]


def generate_qsort_dataframe(seed: int | None) -> DataFrame:
    """Generate test cases for qsort with 3D vertices.

    Each case is a list of 3D vertices (x, y, z) where each coordinate is int32.
    The size of each case is bounded by 2KB in C representation.

    In C, each vertex is 3 * sizeof(int32_t) = 12 bytes.
    So max vertices per case = 2048 / 12 ≈ 170 vertices.

    Generates 20 test cases:
    - 6 cases without overflow (0, 34, 68, 102, 136, 170 elements)
    - 6 cases with possible overflow (28, 56, 84, 112, 140, 168 unsafe vertices in 170 total)
    - 4 cases nearly reversed order (170 elements)
    - 4 cases to trigger qsort worst-case (170 elements)

    Args:
        seed (int | None): Random seed for reproducibility.

    Returns:
        DataFrame: DataFrame with 'input' and 'sorted' columns containing test cases.
    """

    rng = random.Random(seed)

    qsort_cases: list[Coord3DListType] = []

    # 6 cases without overflow
    # 0, 34, 68, 102, 136, 170 elements
    # Random ordered
    for n in [0, 34, 68, 102, 136, 170]:
        li = [rand_vertex_safe(rng) for _ in range(n)]
        qsort_cases.append(li)

    # 6 cases with possible overflow
    # 170 elements with 28, 56, 84, 112, 140, 168 elements that may overflow
    # Random order
    for n in [28, 56, 84, 112, 140, 168]:
        li = [rand_vertex_safe(rng) for _ in range(170 - n)]
        li += [rand_vertex_unsafe(rng) for _ in range(n)]
        rng.shuffle(li)
        qsort_cases.append(li)

    # 4 cases of nearly reversed order
    # 170 elements
    for _ in range(4):
        li = [rand_vertex_safe(rng) for _ in range(170)]
        li.sort(key=vertex_key, reverse=True)
        rand_swap(rng, li, 1)
        qsort_cases.append(li)

    # 4 cases to trigger qsort worst-case
    # 170 elements
    for _ in range(4):
        li = [rand_vertex_safe(rng) for _ in range(170)]
        li.sort(key=vertex_key)
        li = qsort_killer(li)
        rand_swap(rng, li, 1)
        qsort_cases.append(li)

    qsort_input = pl.Series("input", qsort_cases, Coord3DList)

    for li in qsort_cases:
        li.sort(key=vertex_key)

    qsort_output = pl.Series("output", qsort_cases, Coord3DList)

    return DataFrame([qsort_input, qsort_output])


def series_square(series: pl.Series) -> Any:
    arr = series.to_numpy().astype(np.int64)
    np.square(arr, out=arr)
    return arr


def with_qsort_overflow_evaluation(df: DataFrame) -> DataFrame:
    """Analyze overflow risks in qsort test cases.

    For each test case, count:
    1. How many vertices have any coordinate where x*x overflows int32
    2. How many vertices have sum of squares (x*x + y*y + z*z) overflow int32

    Args:
        df: DataFrame with 'input' column containing lists of 3D vertices as Array(Int32, 3)

    Returns:
        DataFrame with added columns 'index', 'count', 'square_overflow', and 'sum_overflow'
    """

    return (
        df.lazy()
        .with_columns(
            pl.row_index(),
            count=pl.col("input").list.len(),
        )
        .explode("input")
        .drop_nulls("input")
        .with_columns(
            # Cast to Int64 and compute squares in one step
            square=pl.col("input").map_batches(
                series_square,
                pl.Array(pl.Int64, 3),
                is_elementwise=True,
            )
        )
        .with_columns(
            # Check overflow conditions
            square_overflow=pl.col("square").arr.max() > pl.Int32.max(),
            sum_overflow=pl.col("square").arr.sum() > pl.Int32.max(),
        )
        .group_by("index")
        .agg(
            pl.col("count").first(),
            pl.col("square_overflow").sum(),
            pl.col("sum_overflow").sum(),
        )
        .filter((pl.col("square_overflow") > 0) | (pl.col("sum_overflow") > 0))
        .collect()
    )


if __name__ == "__main__":
    df = generate_qsort_dataframe(seed=42)
    df = with_qsort_overflow_evaluation(df)
    print(df)
