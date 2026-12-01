import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.inference import InferenceEngine

from benchmarks.workload import generate_workload, workload_stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"

RESULTS_DIR = PROJECT_ROOT / "results" / "benchmarks"


CONFIGURATIONS = [
    ("standard_uncached", "standard", "none", False),
    ("augmented_tta", "augmented", "none", True),
    ("augmented_tta_optimized", "augmented",
     "canonical_dedup", True),
    ("invariant_uncached", "invariant", "none", False),
    ("invariant_exact", "invariant", "exact", False),
    ("invariant_canonical", "invariant", "canonical", False),
    ("invariant_dedup", "invariant", "dedup_only", False),
    ("invariant_optimized", "invariant",
     "canonical_dedup", False)
]

def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()

def run_workload(engine, workload, request_batch_size):
    predictions = []
    batch_latencies = []

    synchronize(engine.device.type)

    start_time = time.perf_counter()

    for start in range(0, len(workload), request_batch_size):
        batch = workload[start:start + request_batch_size]
        synchronize(engine.device.type)
        batch_start = time.perf_counter()
        outputs = engine.predict(batch)
        synchronize(engine.device.type)
        batch_elapsed = time.perf_counter() - batch_start
        batch_latencies.append(batch_elapsed * 1000)
        predictions.extend(outputs)

    synchronize(engine.device.type)
    elapsed = time.perf_counter() - start_time
    return predictions, elapsed, batch_latencies

def benchmark(engine, workload, request_batch_size, cache_state="cold", repeats=3):

    # Warm up model execution outside modeled runs 
    engine.clear_cache()

    engine.predict(workload[:request_batch_size])

    synchronize(engine.device.type)

    engine.clear_cache()
    
    rows = []
    


    for repeat in range(repeats):
        engine.clear_cache()
        if cache_state == "warm":
            # Populate the cache using one prior workload pass
            run_workload(engine, workload, request_batch_size)

        # Retain cache entries but reset counters
        engine.reset_stats()

        predictions, elapsed, latencies = run_workload(engine, workload, request_batch_size)

        stats = engine.stats()

        assert len(predictions) == len(workload)
        assert np.isfinite(predictions).all()
        assert stats["total_requests"] == len(workload)
        assert stats["total_requests"] == (stats["cache_hits"] + stats["batch_duplicates"] + stats["model_evaluations"])

        rows.append({
            "repeat": repeat + 1,
            "elapsed_seconds": elapsed,
            "throughput": len(workload) / elapsed,
            "p50_batch_latency_ms": np.percentile(latencies, 50),
            "p95_batch_latency_ms": np.percentile(latencies, 95),
            "cache_hits": stats["cache_hits"],
            "cache_misses": stats["cache_misses"],
            "batch_duplicates": stats["batch_duplicates"],
            "model_evaluations": stats["model_evaluations"],
            "encoder_evaluations": stats["encoder_evaluations"],
            "forward_calls": stats["forward_calls"],
            "evaluation_reduction": stats["evaluation_reduction"],
            "cache_size": stats["cache"].get("size", 0),
            "cache_hit_rate": stats["cache"].get("hit_rate", 0),
            "cache_evictions": stats["cache"].get("evictions", 0)
        })

    return rows

def main(args):
    if (args.device == "cuda" and not torch.cuda.is_available()):
        raise RuntimeError("CUDA unavailable.")

    torch.set_num_threads(args.cpu_threads)

    test_df = pd.read_csv(DATA_DIR / "test.csv")

    sequences = test_df["seq"].tolist()

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    hardware = (
        torch.cuda.get_device_name(0)
        if args.device == "cuda"
        else platform.processor()
    )

    print("Device:", args.device)
    print("Hardware:", hardware)

    engines = {}

    for name, model, mode, tta in CONFIGURATIONS:
        engines[name] = InferenceEngine.from_checkpoint(
            model_name=model,
            seed=42,
            epochs=100,
            device=args.device,
            mode=mode,
            cache_capacity=args.cache_capacity,
            batch_size=args.model_batch_size,
            tta=tta
        )
    results = []

    for redundancy in args.redundancy:
        workload = generate_workload(
            sequences = sequences,
            num_requests = args.num_requests,
            redundancy = redundancy,
            duplicate_type = args.duplicate_type,
            seed=42
        )

        workload_info = workload_stats(workload)

        for batch_size in args.request_batch_sizes:
            # Validate each optimized implementation against its corresponding uncached model.
            references = {}

            for name, model, mode, tta in CONFIGURATIONS:
                engine = engines[name]
                engine.clear_cache()

                actual, _, _ = run_workload(engine, workload, batch_size)

                reference_key = (model, tta)

                if mode == "none":
                    references[reference_key] = actual
                else:
                    np.testing.assert_allclose(actual, references[reference_key], rtol=0, atol=1e-6)
                engine.clear_cache()

            for name, model, mode, tta in CONFIGURATIONS:
                engine = engines[name]

                for cache_state in args.cache_states:
                    measurements = benchmark(
                        engine=engine,
                        workload=workload,
                        request_batch_size=batch_size,
                        cache_state = cache_state,
                        repeats = args.repeats
                    )

                    for row in measurements:
                        results.append({
                            "configuration": name,
                            "model": model,
                            "mode": mode,
                            "tta": tta,
                            "device": args.device,
                            "hardware": hardware,
                            "torch_version": torch.__version__,
                            "cpu_threads": args.cpu_threads,
                            "model_seed": 42,
                            "workload_seed": 42,
                            "cache_state": cache_state,
                            "cache_capacity": args.cache_capacity,
                            "request_batch_size": batch_size,
                            "model_batch_size": args.model_batch_size,
                            "target_redundancy": redundancy,
                            "duplicate_type": args.duplicate_type,
                            **workload_info,
                            **row
                        })

                    mean_throughput = np.mean([row["throughput"] for row in measurements])

                    print(
                        f"{name:26s} | "
                        f"Redundancy: {redundancy:.0%} | "
                        f"Batch: {batch_size:3d} | "
                        f"{cache_state:4s} | "
                        f"{mean_throughput:.2f} seq/s"
                    )

    #Persist progress after every configuration
                output_path = RESULTS_DIR / (f"inference_benchmarks_{args.device}_{args.run_name}.csv")

                pd.DataFrame(results).to_csv(output_path, index=False)

    expected_rows = (len(args.redundancy) * len(args.request_batch_sizes) * len(CONFIGURATIONS) * len(args.cache_states) * args.repeats)

    results_df = pd.DataFrame(results)

    assert len(results_df) == expected_rows, (f"Expected {expected_rows} benchmark rows, but generated {len(results_df)}.")

    group_columns = [
        "configuration",
        "target_redundancy",
        "request_batch_size",
        "cache_state"
    ]

    repeat_counts = results_df.groupby(group_columns)["repeat"].nunique()

    assert (repeat_counts == args.repeats).all(), ("Missing benchmark repetitions.")

    assert set(
        results_df["request_batch_size"].unique()
    ) == set(args.request_batch_sizes), (
        "Missing request batch sizes."
    )

    assert not results_df.duplicated(
        subset=group_columns + ["repeat"]
    ).any(), (
        "Duplicate benchmark records."
    )

    print("\nBenchmark integrity checks passed.")
    print("Expected rows:", expected_rows)
    print("Actual rows:", len(results_df))

    print("\nBenchmark completed.")
    print("Result rows:", len(results))
    print("Saved to:", output_path)

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--num-requests",
        type=int,
        default=1024
    )

    parser.add_argument(
        "--redundancy",
        type=float,
        nargs="+",
        default=[0.0, 0.5, 0.9]
    )

    parser.add_argument(
        "--request-batch-sizes",
        type=int,
        nargs="+",
        default=[16, 128]
    )

    parser.add_argument(
        "--model-batch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--cache-capacity",
        type=int,
        default=1024
    )

    parser.add_argument(
        "--duplicate-type",
        choices=[
            "exact",
            "reverse_complement",
            "mixed"
        ],
        default="mixed"
    )

    parser.add_argument(
        "--cache-states",
        choices=["cold", "warm"],
        nargs="+",
        default=["cold"]
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3
    )

    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4
    )

    parser.add_argument(
        "--run-name",
        default="pilot"
    )

    args = parser.parse_args()

    for value in [
        args.num_requests,
        args.model_batch_size,
        args.cache_capacity,
        args.repeats,
        args.cpu_threads,
        *args.request_batch_sizes
    ]:
        if value <= 0:
            parser.error("Numeric sizes must be positive.")

    return args


if __name__ == "__main__":

    main(parse_args())