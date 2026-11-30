"""Select the network evaluation batch for the 6×6 J₁–J₂ precision benchmark.

The probe uses the same translation- and D₄-projected ViT, Hamiltonian, sampler and SPRING update as ground_state_search.py.
For each precision pair, the first dtype sets the network precision and the second sets the outer VMC precision.

BATCH SELECTION
---------------
With campaign.json, the sampler keeps 2,000 chains and draws 2,000 configurations per update.
Only the evaluation batch changes: the candidates are 512, 256, 128, 64 and 32, in that order.
Each candidate runs in a fresh process, equilibrates the chains and performs four updates with finite mean energy.
The first update includes compilation; the following three measure warm updates.
The largest candidate to pass is selected regardless of its timing.

OUTPUT AND RESTART
------------------
The job HDF5 stores successful probe timings under /scan/b<BATCH>/timing/update_seconds and the chosen size in the root attribute selected_batch.
A reported out-of-memory error advances the scan to the next smaller candidate; a timeout or other error stops it.
Repeating the command reuses a completed selection, skips recorded out-of-memory candidates and retries an unfinished probe.

    python batch_scan.py fp16_fp32.h5 --precision fp16/fp32"""
import json
import math
import os
import subprocess
import sys
import time
import h5py
from ground_state_search import arguments, equilibrate, experiment
from benchmarks.src.storage import lock_output


def main():
    args = arguments()
    config = json.loads(args.config.read_text())
    if "JVMC_PROBE_BATCH" in os.environ:
        batch = int(os.environ["JVMC_PROBE_BATCH"])
        sampler, opt, energy, stepper = experiment(config, args.precision, batch, f"/scan/b{batch}", args.output)
        equilibrate(sampler, config)
        elapsed = []
        for step in range(4):
            started = time.perf_counter()
            history = opt.ground_state_search(1, energy, stepper)
            if not math.isfinite(float(history["energy"]["mean"][-1])):
                raise FloatingPointError("Nonfinite fit energy")
            elapsed.append(time.perf_counter()-started)
        opt.output_manager.write_dataset("update_seconds", elapsed, group="timing")
        return

    with lock_output(args.output, config, args.precision) as lock_fd:
        with h5py.File(args.output, "r") as f:
            if "selected_batch" in f.attrs:
                print("Selected batch", f.attrs["selected_batch"])
                return
        for batch in config["probe_batch_sizes"]:
            group = f"/scan/b{batch}"
            with h5py.File(args.output, "a") as f:
                if group in f and f[group].attrs.get("status") == "oom":
                    continue
                if group in f:
                    del f[group]
            trial = subprocess.run([sys.executable, *sys.argv], env=dict(os.environ, JVMC_PROBE_BATCH=str(batch)),
                                   stderr=subprocess.PIPE, text=True, pass_fds=(lock_fd,), timeout=config["probe_timeout_s"])
            with h5py.File(args.output, "a") as f:
                if trial.returncode == 0:
                    f.attrs["selected_batch"] = batch
                    print("Selected batch", batch)
                    return
                error = trial.stderr.lower()
                if "out of memory" in error or "resource_exhausted" in error:
                    f.require_group(group).attrs["status"] = "oom"
                    continue
                raise RuntimeError(trial.stderr)
        raise RuntimeError("No evaluation batch fit")


if __name__ == "__main__":
    main()
