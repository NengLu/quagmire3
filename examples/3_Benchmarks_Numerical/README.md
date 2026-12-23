# 3. Numerical benchmarks: quagmire3 against itself

These benchmarks have no closed-form answer for the whole field, but each has something that must hold:
a law at every node at steady state, a convergence rate, a conserved quantity, independence of the number of
ranks, or a restart that changes nothing. Each prints `[PASS]` / `[FAIL]` lines and writes its figures to
`figures/`. The `.py` files (jupytext percent format) and the executed `.ipynb` files have the same cells.

```bash
cd examples/3_Benchmarks_Numerical
python N1-SteadyState-StreamPower.py     # ~1.5 min
python N2-Convergence-Hillslope.py       # ~15 min
python N3-Conservation.py                # ~3 min
python N4-Parallel-Consistency.py        # ~2 min; starts n4_parallel_case.py with mpirun on 1, 2, 4 ranks
python N5-Restart.py                     # ~1 min; writes output_N5/
```

Shared helpers are in `numerical_utils.py` (it re-exports `../2_Benchmarks_Analytic/benchmark_utils.py`).

## Results (2026-12-23, 2 cores)

| | What must hold | Measured | Limit |
|---|---|---|---|
| **N1** | $K A^m S^n = U$ at every interior node at steady state, $m/n = 1/2$ | max residual 9.9e-5 for n = 2/3, 1, 3/2 and 2 (the stopping tolerance, 1e-4) | 2e-4 |
| **N2** | P1 elements: second order in space | 2.06 | ≥ 1.8 |
| | `order=1`: first order in time; `order=2` (BDF2): second order | 0.99; 2.06 | ≥ 0.9; ≥ 1.8 |
| **N3** | $\Delta V = \Delta t(\sum U a - Q_s^{out})$ each step, with deposition $G = 1$ | 4.2e-14 per step; 4.6e-16 mean over 1000 steps | 1e-8; 1e-9 |
| | hillslope volume, closed boundaries, 1000 steps | 1.8e-11 at solver tolerance 1e-8; 3.8e-6 at 1e-4 | 1e-9 (at 1e-8) |
| **N4** | 1, 2 and 4 ranks give the same landscape after 100 steps | 3e-10 (discharge), 1e-11 (height) at hillslope tolerance 1e-10; O(1) at 1e-4 | 1e-8 |
| **N5** | N + M steps straight = N steps, write, read, M steps | 1.8e-14 with `order=1`; 5e-2 with `order=2` (2e-3 after the first step) | 1e-8 (order=1) |

## What the benchmarks found

1. **`theta` has no effect on hillslope diffusion (N2).** underworld3's `Diffusion` gives identical results for
   `theta=0.5` and `theta=1`: `order=1` is backward Euler, first order in time. `HillslopeDiffusion`'s
   default `theta=0.5, order=1` therefore is not Crank–Nicolson. Use `order=2` (BDF2) for second order.
2. **The hillslope solver tolerance decides parallel reproducibility (N4) and volume conservation (N3).** At
   underworld3's default relative tolerance, `1e-4`, the creep step depends on the partition at the 1e-6 level.
   The landscape amplifies it: the weights of two receivers change with height, a receiver switches where two
   neighbours are nearly level, and after 100 steps whole tributaries differ (discharge differs by up to 60×
   at single nodes). Routing, flow solves and the fluvial step agree between partitions to round-off. At
   `1e-10` the runs agree to 1e-10. The same tolerance leaves a volume drift of 4e-6 (closed boundaries);
   `1e-8` reduces it to 2e-11. **`HillslopeDiffusion` now defaults to `tolerance=1e-8`** (2026-12-23);
   pass `tolerance=1e-10` for runs that must agree to round-off across rank counts.
3. **A BDF2 restart needs the previous step (N5).** The file written by `write_timestep` holds one step. A run
   with `order=2` restarted from it takes one BDF1 step, which differs by 2e-3 of the relief, and the channel
   network amplifies that to 5e-2 after 50 steps. With `order=1` the restart is exact (2e-14).
4. **Stream power with n ≠ 1 is stable with the downstream slope** if the step is divided by n for n > 1
   (the kinematic-wave speed is $n K A^m S^{n-1}$). `estimate_dt()` does not include that factor (N1).

## Gallery

| Example | Typical figures |
|---|---|
| **[N1](N1-SteadyState-StreamPower.ipynb)**<br>steady state of uplift and stream power for n = 2/3, 1, 3/2, 2 | <img src="figures/N1_steady_state_n.png" width="520"> <img src="figures/N1_approach.png" width="520"> |
| **[N2](N2-Convergence-Hillslope.ipynb)**<br>hillslope diffusion: error in space and time | <img src="figures/N2_convergence.png" width="520"> |
| **[N3](N3-Conservation.ipynb)**<br>sediment budget and hillslope volume over 1000 steps | <img src="figures/N3_conservation.png" width="520"> |
| **[N4](N4-Parallel-Consistency.ipynb)**<br>1, 2 and 4 ranks | <img src="figures/N4_parallel.png" width="520"> |
| **[N5](N5-Restart.ipynb)**<br>restart from a written step | <img src="figures/N5_restart.png" width="520"> |
