"""Benchmark permutation cost and batch memory policy.

Run with ``uv run python docs/code/bench/permutation_bench.py``.
Uses only ``numpy`` and ``samesame`` plus the standard library.
Times stay under ten seconds on a laptop.
Rerun locally for machine-specific numbers.
"""

import time

import numpy as np

import samesame as ss


def _time(fn) -> float:
    start = time.perf_counter()
    fn()
    return time.perf_counter() - start


def main() -> None:
    rng = np.random.default_rng(12345)
    source = rng.normal(0.0, 1.0, 500)
    target = rng.normal(0.5, 1.0, 500)
    y_true = np.array([0, 0, 0, 1, 1, 1] * 100)
    cand = np.concatenate([rng.normal(0.2, 1.0, 300), rng.normal(0.8, 1.0, 300)])
    ref = np.concatenate([rng.normal(0.3, 1.0, 300), rng.normal(0.7, 1.0, 300)])

    rows: list[tuple[str, int, int, str, float]] = []

    for name, make in [
        ("MannWhitneyU", lambda: ss.MannWhitneyU(source, target)),
        ("Dsos", lambda: ss.Dsos(source, target)),
    ]:
        plain = make().set_permutation(
            seed=np.random.default_rng(12345), n_permutations=999
        )()
        batched = make().set_permutation(
            seed=np.random.default_rng(12345), n_permutations=999, batch=100
        )()
        assert plain.pvalue == batched.pvalue
        assert plain.statistic == batched.statistic
        for batch in [None, 100]:
            holder = make().set_permutation(
                seed=np.random.default_rng(12345),
                n_permutations=999,
                batch=batch,
            )
            secs = _time(holder)
            label = "None" if batch is None else str(batch)
            rows.append((name, 1000, 999, label, secs))

    holder = ss.DeLong(y_true, cand[:600], ref[:600])
    secs = _time(lambda: holder(alternative="two-sided"))
    rows.append(("DeLong asymptotic", 600, 0, "-", secs))

    perm = ss.DeLong(
        y_true, cand[:600], ref[:600], inference="permutation"
    ).set_permutation(seed=np.random.default_rng(12345), n_permutations=999)
    secs = _time(lambda: perm(alternative="two-sided"))
    rows.append(("DeLong permutation", 600, 999, "None", secs))

    perm_b = ss.DeLong(
        y_true, cand[:600], ref[:600], inference="permutation"
    ).set_permutation(seed=np.random.default_rng(12345), n_permutations=999, batch=100)
    secs = _time(lambda: perm_b(alternative="two-sided"))
    rows.append(("DeLong permutation", 600, 999, "100", secs))

    print("| Case | n | B | batch | sec |")
    print("|---|---|---:|:---:|---:|")
    for name, n, b, batch, secs in rows:
        print(f"| {name} | {n} | {b} | {batch} | {secs:.2f} |")


if __name__ == "__main__":
    main()
