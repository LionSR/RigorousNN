"""Plot pooled and individual-story errors at matched value-vector budgets."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("group", "mass", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    group = json.loads(args.group.read_text())
    mass = json.loads(args.mass.read_text())
    series = [
        (group, "raw_joint", "Raw, omitted weights set to zero"),
        (group, "pca_shared_union", "Two fitted sums + raw"),
        (group, "half_shared_group", "Two fixed half sums + raw"),
        (mass, "raw_sparse_softmax", "Raw, sparse softmax"),
        (mass, "raw_mass_rescale", "Raw, rescale to exact prefix mass"),
        (mass, "raw_uniform_residual", "Raw, distribute missing mass"),
    ]
    if [s["key"] for s in group["stories"]] != [s["key"] for s in mass["stories"]]:
        raise ValueError("inconsistent story panels")
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, axes = plt.subplots(
            1, 2, sharey=True, figsize=(10.8, 4.3), layout="constrained"
        )
        fig.suptitle(
            "First-layer reconstruction on 4,096-token Qwen3 prefixes",
            x=0.02,
            ha="left",
            weight="bold",
            fontsize=15,
        )
        for axis, label, key, color in zip(
            axes,
            ("Head outputs", "After the output projection"),
            ("head", "output"),
            ("#40639C", "#077D70"),
            strict=True,
        ):
            axis.set_title(label, loc="left")
            for y, (source, method, _) in enumerate(series):
                stories = source["stories"]
                relative = []
                for story in stories:
                    totals = story["methods"][method]
                    denominator = f"squared_{key}_target"
                    target = (
                        totals[denominator]
                        if denominator in totals
                        else story[denominator]
                    )
                    relative.append(
                        100 * np.sqrt(totals[f"squared_{key}_error"] / target)
                    )
                for pos, value in enumerate(relative):
                    axis.plot(
                        value,
                        y + (pos - 3.5) * 0.026,
                        ".",
                        color="#9ba9ac",
                        markersize=5,
                    )
                pooled = 100 * source["methods"][method][key + "_relative_rmse"]
                axis.plot(pooled, y, "D", color=color, markersize=6)
                axis.text(
                    max(relative + [pooled]) + 2,
                    y,
                    f"{pooled:.1f}",
                    va="center",
                    fontsize=9,
                )
            axis.set(
                xlim=(0, 100), xlabel="Relative RMSE (%)", xticks=[0, 25, 50, 75, 100]
            )
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#e0e5e6")
            for edge in ("top", "right", "left"):
                axis.spines[edge].set_visible(False)
            axis.spines["bottom"].set_color("#b3bec1")
            axis.tick_params(axis="y", length=0)
        axes[0].set_yticks(range(len(series)), labels=[s[2] for s in series])
        axes[0].invert_yaxis()
        handles = [
            Line2D(
                [],
                [],
                color="#9ba9ac",
                marker=".",
                linestyle="",
                label="Individual story",
            ),
            Line2D(
                [],
                [],
                color="#344f58",
                marker="D",
                linestyle="",
                label="Pooled across 8 stories",
            ),
        ]
        axes[1].legend(
            handles=handles,
            frameon=False,
            loc="lower right",
            bbox_to_anchor=(1.06, -0.36),
            ncol=2,
            fontsize=8,
        )
        fig.savefig(args.output, dpi=170, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
