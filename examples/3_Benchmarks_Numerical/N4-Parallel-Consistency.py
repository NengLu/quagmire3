# %% [markdown]
# # N4. The same answer on 1, 2 and 4 ranks
#
# A landscape model has to give the same landscape however the mesh is split between
# processes. The flow network is the risky part: ties between equal heights, receivers
# across partition boundaries and the iterative flow solves must not depend on the partition.
#
# `n4_parallel_case.py` runs 100 steps of uplift, precipitation-dependent stream power with
# deposition ($G = 0.5$, two receivers) and hillslope creep on a 1 × 0.5 jittered mesh
# (≈ 1500 nodes), and writes the gathered fields. This notebook starts it on 1, 2 and 4 ranks
# with `mpirun` and compares the results with the serial run, node by node (the gathered
# fields are sorted by coordinates).
#
# **What should agree, and how well.** Heights to about the linear-solver tolerances; discharge
# and sediment flux to the same relative level. A partition-dependent receiver would show up as
# an $O(1)$ difference in discharge somewhere.
#
# **Two hillslope solver tolerances.** The routing, the flow solves and the fluvial step agree
# between partitions to round-off (checked step by step). The hillslope solve is iterative: at
# underworld3's default relative tolerance, `1e-4`, its answer depends on the partition at the
# $10^{-6}$ level after one step. The landscape then amplifies it: the weights of two receivers
# change with the heights, a receiver switches where two neighbours are nearly level, and after
# 100 steps whole tributaries differ. At `1e-10` the runs agree to $10^{-11}$. We run both.

# %%
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# this driver does not import underworld3: it only starts MPI jobs and compares their output


def print_table(header, rows):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(header)]
    print("  ".join(str(h).rjust(k) for h, k in zip(header, w)))
    print("-" * (sum(w) + 2 * len(w) - 2))
    for r in rows:
        print("  ".join(str(v).rjust(k) for v, k in zip(r, w)))


def check(name, value, limit):
    ok = bool(value <= limit)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {value:.2e} (limit {limit:.0e})")
    return ok


def fig_dir():
    os.makedirs("figures", exist_ok=True)
    return "figures"

RANKS = (1, 2, 4)
STEPS = 100
mpirun = shutil.which("mpirun") or shutil.which("mpiexec")
os.makedirs("output_N4", exist_ok=True)

TOLERANCES = (1.0e-4, 1.0e-10)
runs, rows, worst = {}, [], {}
for tol in TOLERANCES:
    for n in RANKS:
        out = os.path.join("output_N4", f"tol{tol:.0e}_np{n}.npz")
        t0 = time.time()
        subprocess.run([mpirun, "-np", str(n), sys.executable, "n4_parallel_case.py", out, str(STEPS), str(tol)],
                       check=True, stdout=subprocess.DEVNULL)
        runs[tol, n] = dict(np.load(out))
        runs[tol, n]["wall"] = time.time() - t0
    ref = runs[tol, 1]
    relief = ref["h"].max() - ref["h"].min()
    worst[tol] = 0.0
    rows.append((f"{tol:.0e}", 1, "-", "-", "-", "-", f"{ref['wall']:.0f}"))
    for n in RANKS[1:]:
        r = runs[tol, n]
        assert np.allclose(r["c"], ref["c"]), "the gathered nodes differ"
        dh = np.max(np.abs(r["h"] - ref["h"])) / relief
        dQ = np.max(np.abs(r["Q"] - ref["Q"]) / ref["Q"])
        dQs = np.max(np.abs(r["Qs"] - ref["Qs"])) / np.max(ref["Qs"])
        dout = abs(float(r["q_out"]) / float(ref["q_out"]) - 1.0)
        worst[tol] = max(worst[tol], dh, dQ, dQs)
        rows.append((f"{tol:.0e}", n, f"{dh:.1e}", f"{dQ:.1e}", f"{dQs:.1e}", f"{dout:.1e}", f"{r['wall']:.0f}"))
print_table(("hillslope tol", "ranks", "max |dh| / relief", "max |dQ| / Q", "max |dQs| / max Qs",
             "Qs_out", "wall [s]"), rows)

ok = check("largest difference from the serial run, hillslope tolerance 1e-10", worst[1.0e-10], 1.0e-8)
print(f"  [info] the same at the tolerance 1e-4: {worst[1.0e-4]:.1e}")

# %% [markdown]
# ## Figure
#
# The serial landscape (tolerance 1e-10) and the height difference of the 4-rank run at both
# tolerances.

# %%
ref = runs[1.0e-10, 1]
c = ref["c"]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
im = axes[0].tripcolor(c[:, 0], c[:, 1], ref["h"], shading="gouraud", cmap="terrain")
axes[0].set_title(f"h after {STEPS} steps, 1 rank")
fig.colorbar(im, ax=axes[0], fraction=0.03)
for ax, tol in zip(axes[1:], TOLERANCES):
    r0 = runs[tol, 1]
    d = (runs[tol, 4]["h"] - r0["h"]) / (r0["h"].max() - r0["h"].min())
    lim = np.abs(d).max() + 1e-30
    im = ax.tripcolor(c[:, 0], c[:, 1], d, shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_title(f"(4 ranks - 1 rank) / relief, hillslope tol {tol:.0e}")
    fig.colorbar(im, ax=ax, fraction=0.03, format="%.0e")
for ax in axes:
    ax.set_aspect("equal")
fig.tight_layout()
fig.savefig(os.path.join(fig_dir(), "N4_parallel.png"), dpi=130, bbox_inches="tight")

print("N4:", "PASS" if ok else "FAIL")
