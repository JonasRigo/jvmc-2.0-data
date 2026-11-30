"""Variational ground-state search for the spin-½ J₁–J₂ Heisenberg model with jVMC-2.0.

The precision benchmark uses a periodic 6×6 square lattice at J₁ = 1 and J₂ = 0.5:

    H = J₁ ∑_<i,j> S_i · S_j + J₂ ∑_<<i,j>> S_i · S_j

The first sum runs over nearest neighbors and the second over plaquette diagonals, counting each bond once.
In the Marshall basis the nearest-neighbor exchange terms change sign; diagonal exchange retains its original sign.

GROUND-STATE SEARCH
-------------------
The 10,032-parameter ViT uses 3×3 patches, six layers, embedding width 12 and four attention heads.
The network projects onto zero momentum and the NQS averages over the D₄ rotations and reflections.
The benchmark starts 2,000 random zero-magnetization chains, equilibrates them for 20 sweeps and draws 2,000 configurations per update.
Each sweep comprises 144 exchange proposals per chain.
The search performs 5,000 zero-momentum SPRING updates at learning rate 0.05, diagonal shift 0.001 and maximum step norm 0.5.

OUTPUT AND RESTART
------------------
Run batch_scan.py first, then pass the same HDF5 file and precision pair to this script.
Training uses the selected evaluation batch and starts from the configured network seed.
The reported energies and variances are measured on the samples used for optimization.
Every 25 updates the script commits the network parameters and sampler state, including the RNG, to one of two alternating HDF5 checkpoint slots.
After an interruption, repeat the same command to restore the last committed block and recompute any unfinished block.

    python ground_state_search.py fp16_fp32.h5 --precision fp16/fp32"""
import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from benchmarks.src.storage import lock_output

PAIRS = ("fp64/fp64", "fp32/fp64", "fp32/fp32", "fp16/fp64", "fp16/fp32")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("campaign.json"))
    parser.add_argument("--precision", choices=PAIRS, required=True)
    return parser.parse_args()


def experiment(config, precision, batch, output_group, path):
    inner, outer = precision.split("/")
    os.environ["JVMC_DT_OUT_REAL"], os.environ["JVMC_DT_OUT_CPX"] = (
        ("f64", "c128") if outer == "fp64" else ("f32", "c64"))
    import jax
    import jax.numpy as jnp
    import jVMC_exp as jvmc
    from jVMC_exp.operator.discrete import SigmaZ, SigmaPlus, SigmaMinus
    from jVMC_exp.operator.discrete.branch_free import CompositeOperator
    from jVMC_exp.symmetry.lattice_symetries import square_d4_symmetry
    from benchmarks.src.helpers import HistoricalExchange, SPRING
    from benchmarks.src.vit import LogViterittiSpatialViTJVMC

    dtype = {"fp16": jnp.float16, "fp32": jnp.float32, "fp64": jnp.float64}[inner]
    L = config["Lx"]
    net = LogViterittiSpatialViTJVMC(
        Lx=L, Ly=L, patch_size=config["patch_size"], layers=config["depth"],
        embed_dim=config["channels"], heads=config["heads"], sign_rule="none",
        symmetry_average="none", translation_project=True, phase_scale=config["phase_scale"],
        param_dtype=dtype, compute_dtype=dtype)
    psi = jvmc.vqs.NQS(net, (L, L), batchSize=batch, seed=config["seed"],
                      orbit=square_d4_symmetry(L, L, "spin"), symmetry_average="exp")

    chains = config["num_chains"]
    noise = jax.random.uniform(jax.random.PRNGKey(config["sampler_seed"]), (chains, L*L))
    ranks = jnp.argsort(jnp.argsort(noise, axis=1), axis=1)
    initial = (ranks < L*L//2).astype(jnp.int32).reshape(chains, L, L)
    sampler = jvmc.sampler.MCSampler(
        psi, HistoricalExchange(config["global_exchange_probability"]), key=config["sampler_seed"],
        numChains=chains, numSamples=config["samples"], sweepSteps=config["sweep_steps"],
        thermalizationSweeps=config["thermalization_sweeps"], initState=initial)

    H = 0
    bonds = [(1, 0, config["J1"]), (0, 1, config["J1"]),
             (1, 1, config["J2"]), (-1, 1, config["J2"])]
    for y in range(L):
        for x in range(L):
            i = y*L + x
            for dx, dy, coupling in bonds:
                j = ((y+dy) % L)*L + (x+dx) % L
                xy = -coupling/2 if (dx+dy) % 2 else coupling/2
                H += (coupling/4)*SigmaZ(i)*SigmaZ(j)
                H += xy*SigmaPlus(i)*SigmaMinus(j)
                H += xy*SigmaMinus(i)*SigmaPlus(j)

    class Hamiltonian(CompositeOperator):
        """Keep reference amplitudes in observable precision on the pinned commit."""
        def get_O_loc(self, s, psi, *, logPsiS=None, **kwargs):
            logs = psi(s) if logPsiS is None else logPsiS
            return super().get_O_loc(s, psi, logPsiS=logs.astype(psi.out_dtype), **kwargs)

    H = Hamiltonian(H.O_1, H.O_2, H._label)
    out = jvmc.util.OutputManager(path, group=output_group)
    opt = SPRING(sampler, psi, config["diagonal_shift"], config["learning_rate"],
                 config["maximum_step_norm"], out)
    return sampler, opt, jvmc.objective_function.Observable(H, batched_jacobian=True), jvmc.stepper.Euler(1.0)


def equilibrate(sampler, config):
    sampler.thermalizationSweeps = config["initial_thermalization_sweeps"] - 1
    sampler.sample(config["num_chains"])
    sampler.thermalizationSweeps = config["thermalization_sweeps"]


def main():
    args = arguments()
    config = json.loads(args.config.read_text())
    with lock_output(args.output, config, args.precision):
        with h5py.File(args.output, "r") as f:
            batch = int(f.attrs["selected_batch"])
            start = int(f[f"checkpoint_{f.attrs['checkpoint_slot']}"].attrs["step"]) if "checkpoint_slot" in f.attrs else 0
        sampler, opt, energy, stepper = experiment(config, args.precision, batch, "/training", args.output)
        from benchmarks.src.storage import restore, checkpoint
        if start:
            restore(args.output, sampler)
        else:
            equilibrate(sampler, config)
        # A block starts at a complete sampler checkpoint. SPRING has constant eta and mu=0.
        for first in range(start, config["steps"], config["checkpoint_every"]):
            count = min(config["checkpoint_every"], config["steps"] - first)
            group = f"/training/from_{first}"
            with h5py.File(args.output, "a") as f:
                if group in f:
                    del f[group]
            opt._output_manager = type(opt.output_manager)(args.output, group=group)
            started = time.perf_counter()
            history = opt.ground_state_search(count, energy, stepper)
            opt.output_manager.write_metadata(wall_seconds=time.perf_counter()-started)
            opt.output_manager.flush_timings()
            checkpoint(args.output, first+count, sampler)
            print(f"Step {first+count}: E={float(np.real(history['energy']['mean'][-1]).item()):.9f}", flush=True)


if __name__ == "__main__":
    main()
