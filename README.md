# Sensor Network Localization Numerical simulations

Python scripts for numerical simulations on 2D sensor network localization.

The main energy minimized in these simulations is

```text
E(psi) = 1/2 sum_ij w_ij (|psi_i - psi_j|^2 - d_ij^2)^2
```

where `psi_i` are complex-valued node coordinates, `d_ij` is the prescribed distance matrix, `w_ij` is the confidence/adjacency matrix, and the first `n_ancho` nodes are fixed anchors.

## Files

- `Sensor_network_minimization_RK45_single.py`: single-instance continuous-dynamics simulation using `fun_Compare.fun_ct`, with a multi-start local-search baseline.
- `Sensor_network_minimization_single_Delayed.py`: single-instance delayed-dynamics simulation using the fixed-step RK4 solver.
- `Compare_Control_program_HPC_Pal_suc_rate_RK4.py`: parallel success-rate comparison using `joblib`, including the proposed dynamics, gradient descent, local search, and GBB-method variants.
- `fun_common.py`: matrix generation, energy evaluation, anchor-aware instance generation, and plotting helpers.
- `fun_Compare.py`: main solvers, comparison methods, optimization baselines, and Numba-accelerated energy functions.
- `fun_GBB.py`: GBB-style dynamics and annealing comparison methods.

## Requirements

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib numba joblib
```

On Windows:

```powershell
.venv\Scripts\activate
```

## Running Examples

From the repository root:

```bash
python Sensor_network_minimization_RK45_single.py
python Sensor_network_minimization_single_Delayed.py
```

The comparison script can also be run directly:

```bash
python Compare_Control_program_HPC_Pal_suc_rate_RK4.py
```

Before running large parallel jobs, edit the script parameters near the top of the file. In particular, increase `Nloop`, `Nloopdij`, `brute_force_n`, or set `kernal_umber` to match the available CPU allocation.

## Main Parameters

Most settings are edited directly near the top of each script:

- `N`, `n_ancho`, `anchor_ratio`: network size and anchor count.
- `T`, `dt`: simulation horizon and RK4 time step.
- `delay_flag`, `delay_time`: delayed-dynamics mode and delay length.
- `learning_rate_tau`, `learning_rate_psi`: dynamics learning rates.
- `dij_type`: distance-matrix generation mode.
- `full_confidence_flag`: random, all-ones, or float confidence matrix.
- `brute_force_n`: number of local-search restarts.
- `repeat_flag`: reuse saved initial data when nonzero.

## Outputs and Reproducibility

The scripts may generate `.npz` data files and figures depending on the selected flags. For reproducible runs, set the RNG seed in the script and keep the generated `.npz` files associated with that run.

For publication runs, record the script name, git commit, Python/package versions, random seed, network parameters, dynamics parameters, loop counts, and CPU allocation.

## License

See `LICENSE`.
