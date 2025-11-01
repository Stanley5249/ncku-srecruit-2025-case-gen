"""Generate test cases for qsort with 3D vertices."""

import random
from math import cos, log2, pi, sin, sqrt
from typing import Any

import numpy as np
import polars as pl
from polars import DataFrame

type Coord3DType = tuple[int, int, int]
type Coord3DListType = list[Coord3DType]

# Limit vertices per case to a safe value. Historically this was derived from
# a 2KB / 12 bytes-per-vertex estimate (~170), but experiments showed issues
# near that edge so we choose a conservative fixed limit.
MAX_VERTEX_COUNT = 150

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

    if ub < 1:
        return

    for _ in range(num_swaps):
        i = rng.randint(0, ub)
        j = rng.randint(0, ub)
        li[i], li[j] = li[j], li[i]


def ilinspace(start: int, end: int, num: int) -> list[int]:
    """Integer linspace from start to end with num elements.

    Args:
        start: The first integer value.
        end: The last integer value.
        num: Number of points to generate. If `num` == 1, returns `[start]`.

    Returns:
        A list of `num` integers linearly spaced between `start` and `end`.
    """
    if num == 1:
        return [start]
    step = (end - start) / (num - 1)
    return [round(start + step * i) for i in range(num)]


def generate_qsort_dataframe(seed: int | None) -> DataFrame:
    """Generate test cases for qsort with 3D vertices.

    The generator produces multiple test cases, each a list of 3D vertices
    (tuples of three int32 coordinates). The per-case vertex count is
    capped by `MAX_VERTEX_COUNT` (a conservative fixed limit). Generated
    cases include a mix of small and full-size lists, some with coordinates
    that may overflow 32-bit arithmetic and some arranged to exercise
    worst-case quicksort behavior.

    Tests and callers should treat the specific random contents as
    non-deterministic unless a seed is provided. The function guarantees
    structural invariants such as the presence of "input" and "output"
    columns and that the "output" lists are the per-case sorted versions
    of the corresponding "input" lists.

    Args:
        seed: Optional random seed to make generation deterministic.

    Returns:
        A Polars `DataFrame` with two columns:
            - "input": list of 3-int32 tuples (unsorted test case)
            - "output": list of 3-int32 tuples sorted by Euclidean distance
    """

    rng = random.Random(seed)

    qsort_cases: list[Coord3DListType] = []

    # 6 cases without overflow
    # Random ordered
    for n in ilinspace(0, MAX_VERTEX_COUNT, 6):
        li = [rand_vertex_safe(rng) for _ in range(n)]
        qsort_cases.append(li)

    # 6 cases with possible overflow
    # Random order
    for n in ilinspace(0, MAX_VERTEX_COUNT, 7)[1:]:
        li = [rand_vertex_safe(rng) for _ in range(MAX_VERTEX_COUNT - n)]
        li += [rand_vertex_unsafe(rng) for _ in range(n)]
        rng.shuffle(li)
        qsort_cases.append(li)

    # 4 cases of nearly reversed order
    # 170 elements
    for _ in range(4):
        li = [rand_vertex_safe(rng) for _ in range(MAX_VERTEX_COUNT)]
        li.sort(key=vertex_key, reverse=True)
        rand_swap(rng, li, 1)
        qsort_cases.append(li)

    # 4 cases to trigger qsort worst-case
    # 170 elements
    for _ in range(4):
        li = [rand_vertex_safe(rng) for _ in range(MAX_VERTEX_COUNT)]
        li.sort(key=vertex_key)
        li = qsort_killer(li)
        rand_swap(rng, li, 1)
        qsort_cases.append(li)

    # remove duplicate keys to ensure unique sorting order
    for i, li in enumerate(qsort_cases):
        qsort_cases[i] = list({vertex_key(vertex): vertex for vertex in li}.values())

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
