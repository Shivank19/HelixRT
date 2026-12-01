import random

from src.sequence import canonicalize_sequence, reverse_complement

def generate_workload(sequences, num_requests=1024, redundancy=0.5, duplicate_type="mixed", seed=42):
    if num_requests <= 0:
        raise ValueError("Request count must be positive.")
    if not 0 <= redundancy < 1:
        raise ValueError("Redundancy must be between 0 and 1.")
    if duplicate_type not in {"exact", "reverse_complement", "mixed"}:
        raise ValueError("Unknown duplicate type.")

    rng = random.Random(seed)

    # Construct a pool of distinct equivalence classes.
    unique_pool = list(dict.fromkeys(canonicalize_sequence(seq) for seq in sequences))

    num_unique = max(1, round(num_requests * (1 - redundancy)))

    if num_unique > len(unique_pool):
        raise ValueError("Insufficient unique sentences.")

    unique_sequences = rng.sample(unique_pool, num_unique)

    # Include each unique sequence at least once
    workload = unique_sequences.copy()

    num_duplicates = num_requests - num_unique

    for _ in range(num_duplicates):
        sequence = rng.choice(unique_sequences)

        if duplicate_type == "reverse_complement":
            sequence = reverse_complement(sequence)
        elif duplicate_type == "mixed":
            if rng.random() < 0.5:
                sequence = reverse_complement(sequence)
        workload.append(sequence)

    rng.shuffle(workload)
    return workload

def workload_stats(workload):
    total = len(workload)
    if total == 0:
        raise ValueError("Workload is empty.")
    exact_unique = len(set(workload))

    canonical_unique = len({canonicalize_sequence(seq) for seq in workload})

    return {
        "total_requests": total,
        "exact_unique": exact_unique,
        "canonical_unique": canonical_unique,
        "exact_redundancy":
            1 - exact_unique / total,
        "canonical_redundancy":
            1 - canonical_unique / total
    }