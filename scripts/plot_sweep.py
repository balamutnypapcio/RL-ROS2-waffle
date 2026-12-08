"""Summary plot and table of a reward sweep with several seeds per variant.

Reads tests/benchmark/<dir>/<prefix>_<variant>[_s<seed>]/summary.json (no _s<seed> = seed 0),
draws one panel per map type (goal rate of every seed, mean +- 2 standard errors, control band)
and one panel with the outcomes in rooms, and prints a table against the control.

    .venv/bin/python scripts/plot_sweep.py tests/benchmark/_csw --prefix csw
    .venv/bin/python scripts/plot_sweep.py tests/benchmark/_old_reward --prefix rw --out report/figures/x.png

Output: <dir>/sweep_<prefix>.png and <dir>/sweep_<prefix>.csv (unless --out is given).
"""

import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODES = ["random", "rooms", "maze"]
TEXT, TEXT2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#ececec"
MEAN, SEED = "#257de0", "#9c9c9c"
OUTCOME_COLORS = {"goal": "#257de0", "collision": "#f47230", "timeout": "#00b894"}


def load(bench_dir: Path, prefix: str) -> dict:
    """{variant: {seed: results}} from all summary.json files of the sweep."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(.+?)(?:_s(\d+))?$")
    data: dict = {}
    for f in sorted(bench_dir.glob(f"{prefix}_*/summary.json")):
        m = pattern.match(f.parent.name)
        if not m:
            continue
        variant, seed = m.group(1), int(m.group(2) or 0)
        data.setdefault(variant, {})[seed] = json.loads(f.read_text())["results"]
    return data


def rate(results: dict, mode: str, outcome: str = "goal") -> float:
    return 100 * results[mode][f"{outcome}_rate"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dir", type=Path, help="folder with the sweep's benchmark results")
    p.add_argument("--prefix", required=True, help="run name prefix, e.g. csw or rw")
    p.add_argument("--control", default="control", help="name of the reference variant")
    p.add_argument("--out", type=Path, help="output .png (default: <dir>/sweep_<prefix>.png)")
    args = p.parse_args()

    data = load(args.dir, args.prefix)
    if args.control not in data:
        raise SystemExit(f"no {args.prefix}_{args.control}* results in {args.dir}")
    score = lambda r: (rate(r, "random") + rate(r, "rooms")) / 2  # noqa: E731
    ctrl = np.array([score(r) for r in data[args.control].values()])

    # table: mean random+rooms goal rate, difference to the control, t = difference / its standard error
    rows = []
    for variant, seeds in data.items():
        x = np.array([score(r) for r in seeds.values()])
        se = np.sqrt(x.var(ddof=1) / len(x) + ctrl.var(ddof=1) / len(ctrl)) if len(x) > 1 else np.nan
        diff = x.mean() - ctrl.mean()
        median_seed = list(seeds)[int(np.argmin(abs(x - np.median(x))))]
        rows.append(dict(
            variant=variant, n=len(x),
            **{m: np.mean([rate(r, m) for r in seeds.values()]) for m in MODES},
            random_rooms=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else np.nan,
            diff=0.0 if variant == args.control else diff,
            t=np.nan if variant == args.control else diff / se,
            rooms_collision=np.mean([rate(r, "rooms", "collision") for r in seeds.values()]),
            rooms_timeout=np.mean([rate(r, "rooms", "timeout") for r in seeds.values()]),
            median_seed=median_seed,
        ))
    rows.sort(key=lambda r: (r["variant"] != args.control, -r["random_rooms"]))  # control first

    print(f"{'variant':<12} {'n':>2} | {'random':>6} {'rooms':>6} {'maze':>6} | {'R+R':>5} {'sd':>4} "
          f"{'diff':>5} {'t':>5} | rooms coll/t-o | median seed")
    for r in rows:
        print(f"{r['variant']:<12} {r['n']:>2} | {r['random']:6.1f} {r['rooms']:6.1f} {r['maze']:6.1f} | "
              f"{r['random_rooms']:5.1f} {r['sd']:4.1f} {r['diff']:+5.1f} {r['t']:+5.1f} | "
              f"{r['rooms_collision']:5.1f} {r['rooms_timeout']:5.1f}  | s{r['median_seed']}")

    out = args.out or args.dir / f"sweep_{args.prefix}.png"
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rows)

    # figure: 3 panels goal rate per map type + 1 panel outcomes in rooms
    variants = [r["variant"] for r in rows]
    y = np.arange(len(variants))[::-1]  # first row on top
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.42 * len(variants) + 1.6), dpi=150, sharey=True,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    rng = np.random.default_rng(0)
    for ax, mode in zip(axes, MODES):
        c = np.array([rate(r, mode) for r in data[args.control].values()])
        cse = c.std(ddof=1) / np.sqrt(len(c))
        ax.axvspan(c.mean() - 2 * cse, c.mean() + 2 * cse, color=BAND, lw=0, zorder=0)
        ax.axvline(c.mean(), color=TEXT2, lw=1, ls="--", zorder=1)
        for yi, v in zip(y, variants):
            x = np.array([rate(r, mode) for r in data[v].values()])
            ax.scatter(x, yi + rng.uniform(-0.18, 0.18, len(x)), s=12, color=SEED, lw=0, zorder=2)
            se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
            ax.plot([x.mean() - 2 * se, x.mean() + 2 * se], [yi, yi], color=MEAN, lw=2,
                    solid_capstyle="round", zorder=3)
            ax.scatter([x.mean()], [yi], s=46, color=MEAN, edgecolor="white", lw=1.5, zorder=4)
        ax.set_title(f"{mode}: goal rate (%)", fontsize=10, color=TEXT, loc="left")
        ax.set_xlim(0, 100)

    ax = axes[3]
    left = np.zeros(len(variants))
    for outcome, color in OUTCOME_COLORS.items():
        w = np.array([np.mean([rate(r, "rooms", outcome) for r in data[v].values()]) for v in variants])
        ax.barh(y, w, left=left, color=color, height=0.62, edgecolor="white", lw=1, label=outcome)
        left += w
    ax.set_title("rooms: outcome (%), mean of seeds", fontsize=10, color=TEXT, loc="left")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.045), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=TEXT)

    n_seeds = sorted({len(s) for s in data.values()})
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{v}  (n={r['n']})" for v, r in zip(variants, rows)], fontsize=9, color=TEXT)
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(colors=TEXT2, labelsize=8.5, length=0)
    fig.suptitle(f"Sweep {args.prefix}: grey = one seed, blue = mean ± 2 SE, dashed line and band = control "
                 f"mean ± 2 SE ({'/'.join(map(str, n_seeds))} seeds per variant)",
                 fontsize=9.5, color=TEXT2, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out)
    print(f"-> {out}, {out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
