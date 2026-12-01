import random

import pytest

from benchmarks.workload import (
    generate_workload,
    workload_stats
)


@pytest.fixture
def sequences():

    rng = random.Random(42)

    return [
        "".join(rng.choices("ACGT", k=500))
        for _ in range(256)
    ]


@pytest.mark.parametrize(
    "redundancy",
    [0.0, 0.25, 0.5, 0.75, 0.9]
)
def test_workload_redundancy(
    sequences,
    redundancy
):

    workload = generate_workload(
        sequences,
        num_requests=100,
        redundancy=redundancy
    )

    stats = workload_stats(workload)

    assert len(workload) == 100

    assert stats["canonical_redundancy"] == (
        pytest.approx(redundancy)
    )


def test_exact_duplicates(sequences):

    workload = generate_workload(
        sequences,
        num_requests=100,
        redundancy=0.5,
        duplicate_type="exact"
    )

    stats = workload_stats(workload)

    assert stats["exact_unique"] == 50

    assert stats["canonical_unique"] == 50


def test_reproducibility(sequences):

    first = generate_workload(
        sequences,
        num_requests=100,
        seed=42
    )

    second = generate_workload(
        sequences,
        num_requests=100,
        seed=42
    )

    assert first == second


def test_insufficient_sequences():

    with pytest.raises(ValueError):

        generate_workload(
            ["A" * 500],
            num_requests=100,
            redundancy=0
        )


def test_reverse_complement_workload(sequences):

    workload = generate_workload(
        sequences,
        num_requests=100,
        redundancy=0.5,
        duplicate_type="reverse_complement"
    )

    stats = workload_stats(workload)

    assert stats["canonical_unique"] == 50

    assert stats["exact_unique"] > 50