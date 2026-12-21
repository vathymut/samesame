"""Run two tests with different nulls on the same scores.

Run with ``uv run python docs/code/nulls_and_p_values.py``.
"""

# --8<-- [start:setup]
import numpy as np

import samesame as ss

candidate = np.array([0.10, 0.20, 0.30, 0.40, 0.50])
reference = np.array([0.50, 0.60, 0.70, 0.80, 0.90])
# --8<-- [end:setup]

# --8<-- [start:tests]
difference = ss.rank_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"rank_shift: p={difference.pvalue:.4f}, AUROC={difference.statistic:.4f}")

harm = ss.adverse_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"adverse_shift: p={harm.pvalue:.4f}, statistic={harm.statistic:.4f}")
# --8<-- [end:tests]
