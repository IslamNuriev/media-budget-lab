"""Plan a quarter and audit the decision against the synthetic ground truth."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from allocation import evaluate, fit, simplex
from scenario import BUDGET, CHANNELS, INCUMBENT, NOISE, RESPONSE, WEEKS, simulate


def experiment(seed):
    spend, y, truth = simulate(seed)
    posterior = fit(RESPONSE.design(spend), y, NOISE)
    shares = simplex(len(CHANNELS), 20)
    contrasts, (mean, sd, q10) = evaluate(
        RESPONSE,
        posterior,
        spend,
        shares,
        INCUMBENT,
        BUDGET,
        WEEKS,
    )
    # Limit total spend moved to 10% of the budget (one half of the L1 distance).
    turnover = np.abs(shares - INCUMBENT).sum(axis=1) / 2
    limited = np.flatnonzero(turnover <= 0.10 + 1e-12)
    choices = {
        "Current": int(np.flatnonzero(np.isclose(shares, INCUMBENT).all(1))[0]),
        "Equal": int(np.flatnonzero(np.isclose(shares, 0.2).all(1))[0]),
        "Mean": int(np.argmax(mean)),
        "P10": int(np.argmax(q10)),
        "P10 limited": int(limited[np.argmax(q10[limited])]),
    }
    # The simulator's hidden coefficients enter only after the two decisions.
    actual = contrasts @ truth
    choices["Oracle"] = int(np.argmax(actual))
    rows = {}
    for name, i in choices.items():
        rows[name] = {
            "shares": dict(zip(CHANNELS, shares[i].tolist())),
            "budget_moved": float(turnover[i]),
            "estimated_gain": float(mean[i]),
            "posterior_sd": float(sd[i]),
            "gain_p10": float(q10[i]),
            "simulation_gain": float(actual[i]),
            "regret": float(actual.max() - actual[i]),
        }
    report = {
        "synthetic": True,
        "seed": seed,
        "candidates": len(shares),
        "horizon_weeks": WEEKS,
        "weekly_budget": BUDGET,
        "plans": rows,
    }
    return report, (mean, sd)


def benchmark(first_seed, count):
    if count < 1:
        raise ValueError("The benchmark needs at least one history")
    rows = [experiment(seed)[0]["plans"] for seed in range(first_seed, first_seed + count)]
    result = {}
    for name in rows[0]:
        regrets = np.array([row[name]["regret"] for row in rows])
        result[name] = {
            "mean_regret": float(regrets.mean()),
            "p90_regret": float(np.quantile(regrets, 0.9)),
            "worse_than_current": sum(row[name]["simulation_gain"] < -1e-8 for row in rows),
        }
    return {"first_seed": first_seed, "histories": count, "results": result}


def plot(report, cloud, output):
    mean, sd = cloud
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    fig.suptitle(
        "Budget allocation   /   13 weeks · synthetic response",
        fontsize=15,
        fontweight="bold",
        color="#163452",
    )
    b.scatter(sd, mean, s=9, color="#97aabe", alpha=0.25, linewidths=0)
    colors = {"Current": "#596778", "Mean": "#174d87", "P10": "#d06b22", "P10 limited": "#008675"}
    y = np.arange(len(CHANNELS))
    for k, (name, c) in enumerate(colors.items()):
        row = report["plans"][name]
        a.barh(
            y + (k - 1.5) * 0.19,
            100 * np.array(list(row["shares"].values())),
            height=0.175,
            label=name,
            color=c,
        )
        b.scatter(
            row["posterior_sd"],
            row["estimated_gain"],
            s=90,
            edgecolors="white",
            color=c,
            zorder=5,
            label=name,
        )
    a.set_yticks(y, CHANNELS)
    a.invert_yaxis()
    a.set(title="Where does the budget move?", xlabel="Share of weekly spend (%)")
    a.legend(frameon=False, loc="lower right")
    b.set(
        title="Risk and expected gain · all plans",
        xlabel="Posterior SD of gain",
        ylabel="Expected gain over current plan (units)",
    )
    b.axhline(0, color="#68788e", ls="--", lw=1.0)
    b.legend(frameon=True, edgecolor="none", loc="lower left")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def run(seed, output, histories):
    report, cloud = experiment(seed)
    report["benchmark"] = benchmark(seed + 1, histories)
    output.mkdir(exist_ok=True, parents=True)
    (output / "plans.json").write_text(json.dumps(report, indent=2) + "\n")
    plot(report, cloud, output / "allocation.png")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--histories", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.output, args.histories), indent=2))
