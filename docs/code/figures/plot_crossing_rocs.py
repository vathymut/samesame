"""Plot crossing ROC curves with equal AUROC values as SVG.

Run with ``uv run python docs/code/figures/plot_crossing_rocs.py``.
Uses only the standard library and ``numpy``.
Points are schematic, so output is deterministic.
"""

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "assets" / "crossing-rocs.svg"

W_LEFT, W_RIGHT = 56.0, 624.0
H_TOP, H_BOTTOM = 16.0, 316.0


def _to_svg(fpr: float, tpr: float) -> str:
    x = W_LEFT + fpr * (W_RIGHT - W_LEFT)
    y = H_BOTTOM - tpr * (H_BOTTOM - H_TOP)
    return f"{x:.1f},{y:.1f}"


def _auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    return float(np.sum((tpr[:-1] + tpr[1:]) * np.diff(fpr) / 2.0))


def main() -> None:
    cand_fpr = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    cand_tpr = np.array([0.0, 0.75, 0.875, 0.875, 1.0])
    ref_fpr = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    ref_tpr = np.array([0.0, 0.625, 0.875, 1.0, 1.0])
    auc_c = _auc(cand_fpr, cand_tpr)
    auc_r = _auc(ref_fpr, ref_tpr)
    cand_pts = " ".join(_to_svg(f, t) for f, t in zip(cand_fpr, cand_tpr, strict=False))
    ref_pts = " ".join(_to_svg(f, t) for f, t in zip(ref_fpr, ref_tpr, strict=False))
    cross_x, cross_y = _to_svg(0.5, 0.875).split(",")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" role="img">
<title>Crossing ROC curves with equal AUROC values</title>
<line x1="56" y1="16" x2="56" y2="316" stroke="currentColor" stroke-width="1.5"/>
<line x1="56" y1="316" x2="624" y2="316" stroke="currentColor" stroke-width="1.5"/>
<line x1="50" y1="16.0" x2="56" y2="16.0" stroke="currentColor" stroke-width="1.5"/>
<text x="46" y="21.0" text-anchor="end" font-size="13" fill="currentColor">1</text>
<line x1="50" y1="166.0" x2="56" y2="166.0" stroke="currentColor" stroke-width="1.5"/>
<text x="46" y="171.0" text-anchor="end" font-size="13" fill="currentColor">0.5</text>
<line x1="50" y1="316.0" x2="56" y2="316.0" stroke="currentColor" stroke-width="1.5"/>
<text x="46" y="321.0" text-anchor="end" font-size="13" fill="currentColor">0</text>
<line x1="56.0" y1="316" x2="56.0" y2="322" stroke="currentColor" stroke-width="1.5"/>
<text x="56.0" y="338" text-anchor="middle" font-size="13" fill="currentColor">0</text>
<line x1="340.0" y1="316" x2="340.0" y2="322" stroke="currentColor" stroke-width="1.5"/>
<text x="340.0" y="338" text-anchor="middle" font-size="13" fill="currentColor">0.5</text>
<line x1="624.0" y1="316" x2="624.0" y2="322" stroke="currentColor" stroke-width="1.5"/>
<text x="624.0" y="338" text-anchor="middle" font-size="13" fill="currentColor">1</text>
<text x="340.0" y="354" text-anchor="middle" font-size="13" fill="currentColor">FPR</text>
<text x="10" y="26" font-size="13" fill="currentColor">TPR</text>
<polyline points="{ref_pts}" fill="none" stroke="#9ca3af" stroke-width="2" stroke-dasharray="7 5"/>
<polyline points="{cand_pts}" fill="none" stroke="#3b82f6" stroke-width="2.5"/>
<line x1="440" y1="40" x2="468" y2="40" stroke="#3b82f6" stroke-width="2.5"/>
<text x="474" y="45" font-size="13" fill="currentColor">candidate {auc_c:.2f}</text>
<line x1="440" y1="62" x2="468" y2="62" stroke="#9ca3af" stroke-width="2" stroke-dasharray="7 5"/>
<text x="474" y="67" font-size="13" fill="currentColor">reference {auc_r:.2f}</text>
<text x="{cross_x}" y="{float(cross_y) - 12:.1f}" font-size="13" fill="currentColor" text-anchor="middle">curves cross here</text>
</svg>
"""
    OUT.write_text(svg)
    print(f"wrote {OUT} auc_c={auc_c:.3f} auc_r={auc_r:.3f}")


if __name__ == "__main__":
    main()
