"""Plot source versus tail-shifted target densities as SVG.

Run with ``uv run python docs/code/figures/plot_shift_vs_harm.py``.
Uses only the standard library and ``numpy``.
Curves are analytic normal densities, so output is deterministic.
"""

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "assets" / "hist-shift-vs-harm.svg"

X_MIN, X_MAX = -4.0, 4.0
Y_MAX = 0.5
W_LEFT, W_RIGHT = 56.0, 624.0
H_TOP, H_BOTTOM = 16.0, 316.0


def _pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    z = (x - mu) / sigma
    return np.exp(-0.5 * z * z) / (sigma * np.sqrt(2.0 * np.pi))


def _x_to_svg(x: float) -> float:
    return W_LEFT + (x - X_MIN) / (X_MAX - X_MIN) * (W_RIGHT - W_LEFT)


def _y_to_svg(y: float) -> float:
    return H_BOTTOM - y / Y_MAX * (H_BOTTOM - H_TOP)


def main() -> None:
    xs = np.linspace(X_MIN, X_MAX, 160)
    source = _pdf(xs, 0.0, 1.0)
    target = 0.9 * _pdf(xs, 0.3, 1.0) + 0.1 * _pdf(xs, 2.5, 0.6)
    src_pts = " ".join(
        f"{_x_to_svg(x):.1f},{_y_to_svg(y):.1f}"
        for x, y in zip(xs, source, strict=False)
    )
    tgt_pts = " ".join(
        f"{_x_to_svg(x):.1f},{_y_to_svg(y):.1f}"
        for x, y in zip(xs, target, strict=False)
    )
    tail_x = _x_to_svg(2.5)
    tail_y = _y_to_svg(
        float(
            0.9 * _pdf(np.array([2.5]), 0.3, 1.0)[0]
            + 0.1 * _pdf(np.array([2.5]), 2.5, 0.6)[0]
        )
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360" role="img">
<title>Source versus tail-shifted target score densities</title>
<line x1="56" y1="16" x2="56" y2="316" stroke="currentColor" stroke-width="1.5"/>
<line x1="56" y1="316" x2="624" y2="316" stroke="currentColor" stroke-width="1.5"/>
<line x1="50" y1="16.0" x2="56" y2="16.0" stroke="currentColor" stroke-width="1.5"/>
<text x="46" y="21.0" text-anchor="end" font-size="13" fill="currentColor">0.5</text>
<line x1="50" y1="166.0" x2="56" y2="166.0" stroke="currentColor" stroke-width="1.5"/>
<text x="46" y="171.0" text-anchor="end" font-size="13" fill="currentColor">0.25</text>
<line x1="50" y1="316.0" x2="56" y2="316.0" stroke="currentColor" stroke-width="1.5"/>
<text x="46" y="321.0" text-anchor="end" font-size="13" fill="currentColor">0</text>
<line x1="56.0" y1="316" x2="56.0" y2="322" stroke="currentColor" stroke-width="1.5"/>
<text x="56.0" y="338" text-anchor="middle" font-size="13" fill="currentColor">-4</text>
<line x1="340.0" y1="316" x2="340.0" y2="322" stroke="currentColor" stroke-width="1.5"/>
<text x="340.0" y="338" text-anchor="middle" font-size="13" fill="currentColor">0</text>
<line x1="624.0" y1="316" x2="624.0" y2="322" stroke="currentColor" stroke-width="1.5"/>
<text x="624.0" y="338" text-anchor="middle" font-size="13" fill="currentColor">4</text>
<text x="340.0" y="354" text-anchor="middle" font-size="13" fill="currentColor">score</text>
<text x="10" y="26" font-size="13" fill="currentColor">density</text>
<polyline points="{src_pts}" fill="none" stroke="#9ca3af" stroke-width="2" stroke-dasharray="7 5"/>
<polyline points="{tgt_pts}" fill="none" stroke="#3b82f6" stroke-width="2.5"/>
<line x1="440" y1="40" x2="468" y2="40" stroke="#3b82f6" stroke-width="2.5"/>
<text x="474" y="45" font-size="13" fill="currentColor">target with tail mass</text>
<line x1="440" y1="62" x2="468" y2="62" stroke="#9ca3af" stroke-width="2" stroke-dasharray="7 5"/>
<text x="474" y="67" font-size="13" fill="currentColor">source</text>
<text x="{tail_x:.1f}" y="{tail_y - 12:.1f}" font-size="13" fill="currentColor" text-anchor="middle">extra tail mass drives T</text>
</svg>
"""
    OUT.write_text(svg)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
