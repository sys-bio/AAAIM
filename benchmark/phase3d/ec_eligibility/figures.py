"""Render editable SVG and PNG from the frozen experiment's CSV results."""
import argparse
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent


def main(plot_libs):
    if plot_libs:
        sys.path.append(str(plot_libs))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.fonttype": "none", "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    dst = HERE / "figures"
    dst.mkdir(exist_ok=True)

    def save(fig, name):
        for suffix in ("png", "svg"):
            path = dst / f"{name}.{suffix}"
            fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
            if suffix == "svg":
                lines = path.read_text(encoding="utf-8").splitlines()
                path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
        plt.close(fig)

    inventory = pd.read_csv(HERE / "ec_claim_inventory.csv").fillna("")
    scope = inventory.loc[inventory.policy_scope & inventory.P1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    palette = ["#215b73", "#629a9b", "#c88152"]
    for ax, field, title in zip(axes, ("qualifier", "source"), ("Qualifier", "Extraction source")):
        count = (scope.assign(**{field: scope[field].replace("", "No qualifier applies")})
                 .groupby([field, "split"]).size().unstack(fill_value=0))
        count.plot.barh(ax=ax, logx=True, color=palette, width=.75)
        ax.set(title=title, ylabel="", xlabel="Eligible P1 claims (log scale)")
        ax.legend(title="")
    save(fig, "qualifier_source_coverage")

    metrics = pd.read_csv(HERE / "metrics.csv")
    cohort = metrics.query("population == 'validation' and cohort == 'all' and aggregation == 'reaction_micro'")
    values = cohort.pivot(index="policy", columns="method", values="recall_at_10")
    fig, ax = plt.subplots(figsize=(7.4, 4))
    values[["bm25", "dense", "rrf"]].mul(100).plot.bar(ax=ax, rot=0, color=palette)
    ax.set(ylim=(0, 100), ylabel="Recall@10 (%)", xlabel="Eligibility policy", title="Reference retrieval across eligibility policies")
    for bars in ax.containers:
        ax.bar_label(bars, labels=[f"{b.get_height():.1f}" for b in bars], fontsize=8, padding=2)
    ax.legend(["BM25", "Dense", "RRF"], loc="lower right")
    save(fig, "recall_at_10")

    pairs = pd.read_csv(HERE / "paired_comparisons.csv")
    f = pairs.query("population == 'validation' and cohort == 'all' and method == 'rrf'")
    f = pd.concat([f.query("base == 'P0' and policy == 'P1'"), f.query("base == 'P1'")]).copy()
    f["label"] = f.policy.where(f.base == "P1", "P0")
    first = f.base == "P0"
    f.loc[first, ["top10_recovered", "top10_lost"]] = f.loc[first, ["top10_lost", "top10_recovered"]].to_numpy()
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    ax.bar(f.label, f.top10_recovered, color=palette[0], label="Recovered")
    ax.bar(f.label, -f.top10_lost, color=palette[2], label="Lost")
    for bars in ax.containers:
        ax.bar_label(bars, labels=[str(abs(int(b.get_height()))) for b in bars], padding=3)
    ax.axhline(0, color="#43505a", linewidth=.8)
    ax.set(ylabel="Validation reactions", xlabel="Eligibility policy", title="Fused Top-10 changes relative to P1")
    ax.legend()
    save(fig, "recoveries_and_losses")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plot-libs", type=Path)
    main(cli.parse_args().plot_libs)
