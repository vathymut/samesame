"""Compare two score groups with rank_shift and adverse_shift.

Run with ``uv run python docs/code/compare_score_groups.py``.
"""

# --8<-- [start:setup]
import numpy as np

import samesame as ss

relief = np.fromstring(
    "9 14 13 8 10 5 11 9 12 10 9 11 8 11 "
    "4 8 11 16 12 10 9 10 13 12 11 13 9 4 "
    "7 14 8 4 10 11 7 7 13 8 8 13 10 9 "
    "12 9 11 10 12 7 8 5 10 7 13 12 13 11 "
    "7 12 10 11 10 8 6 9 11 8 5 11 10 8",
    sep=" ",
)
reference = relief[:28]
candidate = relief[28:]
# --8<-- [end:setup]

# --8<-- [start:rank]
rank = ss.rank_shift(
    candidate,
    reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"rank_shift: p-value={rank.pvalue:.2f}, AUROC={rank.statistic:.4f}")
# --8<-- [end:rank]

# --8<-- [start:harm]
harm = ss.adverse_shift(
    -candidate,
    -reference,
    seed=np.random.default_rng(12345),
    n_permutations=9999,
)
print(f"adverse_shift: p-value={harm.pvalue:.2f}, statistic={harm.statistic:.4f}")
# --8<-- [end:harm]
