"""Quagmire (uwsp) scaling — per-stage cost and efficiency.

Reads every run under ``<campaign>/quagmire_out/*/`` written by quagmire-scaling.py
(``run_info.json`` + ``timing.csv``) and draws, for each mesh type found:

  left    wall time per PETSc stage against ranks (log-log)
  middle  efficiency per stage, against the smallest rank count:
            weak scaling    E = T(N0) / T(N)
            strong scaling  E = T(N0) N0 / (T(N) N)
  right   the flow-routing cascade: iterations and time per iteration (steady_routing)

Stage wall time is the MAX over ranks of the stage summary in timing.csv (the slowest rank
sets the pace). Replicate runs (same ranks, different -uw_idx) are averaged; the error bars
span their min and max.

The cascade is the one part of Quagmire that is not work-per-node: it iterates once per hop
of the longest flow path, so under weak scaling (resolution growing with ranks) its iteration
count grows ~ resolution. Time per iteration is the quantity that should stay flat.

Usage:
  python fig_quagmire.py <campaign_dir> [--out quagmire_scaling.png] [--scaling weak|strong]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = ["mesh_setup", "quagmire_setup", "first_routing", "steady_routing",
          "upstream_integral", "pit_fill", "landscape_steps"]
COLOUR = {s: f"C{i}" for i, s in enumerate(STAGES)}


def read_stage_times(path):
    """Stage wall time, max over ranks, from a uw.timing / PETSc CSV."""
    times = {}
    with open(path) as fh:
        for raw in fh:
            f = raw.split(",")
            if len(f) < 5 or f[1] != "summary":
                continue
            try:
                t = float(f[4])
            except ValueError:
                continue
            times[f[0]] = max(times.get(f[0], 0.0), t)
    return times


def load(campaign):
    """{mesh: {nprocs: [run, ...]}} with run = {"info": ..., "times": ...}."""
    runs = defaultdict(lambda: defaultdict(list))
    pattern = os.path.join(campaign, "**", "quagmire_out", "*", "run_info.json")
    for info_path in glob.glob(pattern, recursive=True):
        run_dir = os.path.dirname(info_path)
        timing = os.path.join(run_dir, "timing.csv")
        if not os.path.exists(timing):
            continue
        with open(info_path) as fh:
            info = json.load(fh)
        runs[info["mesh"]][info["nprocs"]].append({"info": info, "times": read_stage_times(timing)})
    return runs


def summarise(by_n, stage):
    """Mean, min, max of a stage time per rank count."""
    ns = sorted(by_n)
    vals = [[r["times"].get(stage, np.nan) for r in by_n[n]] for n in ns]
    return (np.array(ns), np.array([np.nanmean(v) for v in vals]),
            np.array([np.nanmin(v) for v in vals]), np.array([np.nanmax(v) for v in vals]))


def efficiency(ns, t, scaling):
    if scaling == "strong":
        return t[0] * ns[0] / (t * ns)
    return t[0] / t


def rank_axis(ax, ns):
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("MPI ranks")
    ax.grid(alpha=0.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign", help="directory holding quagmire_out/ (e.g. $OUTPUT_BASE/$NAME)")
    ap.add_argument("--out", default="quagmire_scaling.png")
    ap.add_argument("--scaling", choices=["weak", "strong"], default=None,
                    help="default: read from run_info.json")
    args = ap.parse_args()

    runs = load(args.campaign)
    if not runs:
        raise SystemExit(f"no quagmire-scaling runs found under {args.campaign}")

    meshes = sorted(runs)
    fig, axes = plt.subplots(len(meshes), 3, figsize=(18, 5.2 * len(meshes)), squeeze=False)

    for row, mesh in enumerate(meshes):
        by_n = runs[mesh]
        any_run = next(iter(by_n.values()))[0]["info"]
        scaling = args.scaling or ("strong" if any_run["scaling"].lower().startswith("strong") else "weak")
        ns_all = sorted(by_n)

        ax_t, ax_e, ax_c = axes[row]
        print(f"\n{mesh} ({scaling} scaling)")
        print(f"{'stage':<20}" + "".join(f"{n:>10}" for n in ns_all) + f"{'eff':>8}")
        for stage in STAGES:
            ns, t, lo, hi = summarise(by_n, stage)
            if np.all(np.isnan(t)):
                continue
            ax_t.errorbar(ns, t, yerr=[t - lo, hi - t], marker="o", capsize=3,
                          color=COLOUR[stage], label=stage)
            eff = efficiency(ns, t, scaling)
            ax_e.plot(ns, eff, marker="o", color=COLOUR[stage], label=stage)
            print(f"{stage:<20}" + "".join(f"{x:>10.3g}" for x in t) + f"{eff[-1]:>8.2f}")

        ax_t.set_yscale("log")
        ax_t.set_ylabel("wall time (s), max over ranks")
        ax_t.set_title(f"{mesh}: cost by stage ({scaling})")
        rank_axis(ax_t, ns_all)
        ax_t.legend(fontsize=8)

        ax_e.axhline(1.0, color="k", lw=0.8, ls="--")
        ax_e.set_ylim(0, 1.15)
        ax_e.set_ylabel("weak efficiency  T(N0)/T(N)" if scaling == "weak"
                        else "strong efficiency  T(N0)N0 / T(N)N")
        ax_e.set_title(f"{mesh}: efficiency by stage")
        rank_axis(ax_e, ns_all)
        ax_e.legend(fontsize=8)

        # cascade iterations and time per iteration in steady_routing
        its = np.array([np.mean([r["info"]["cascade_iterations"] for r in by_n[n]]) for n in ns_all])
        nodes = np.array([by_n[n][0]["info"]["n_nodes"] for n in ns_all])
        _, t_route, _, _ = summarise(by_n, "steady_routing")
        ax_c.plot(ns_all, its, marker="o", color="C0", label="cascade iterations")
        ax_c.set_ylabel("cascade iterations", color="C0")
        rank_axis(ax_c, ns_all)
        ax_c2 = ax_c.twinx()
        ax_c2.plot(ns_all, t_route / its * 1e3, marker="s", color="C3", label="steady_routing / iteration")
        ax_c2.set_ylabel("steady_routing time per cascade iteration (ms)", color="C3")
        ax_c.set_title(f"{mesh}: flow-routing cascade "
                       f"({nodes[0]}–{nodes[-1]} nodes)")

    fig.suptitle("uwsp Quagmire scaling — Ex10 planet on a spherical surface", fontsize=14)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"\nfigure written to {args.out}")


if __name__ == "__main__":
    main()
