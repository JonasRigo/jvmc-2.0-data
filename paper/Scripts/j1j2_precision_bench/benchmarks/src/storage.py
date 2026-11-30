from contextlib import contextmanager
import fcntl
import json
import h5py
import numpy as np


@contextmanager
def lock_output(path, config, precision):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".stdout.log").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with h5py.File(path, "a") as f:
            for name, value in (("config", json.dumps(config, sort_keys=True)), ("precision", precision)):
                stored = f.attrs.setdefault(name, value)
                if name == "config":
                    # Older output files also recorded site storage settings.
                    stored, value = (dict((k, v) for k, v in json.loads(raw).items()
                                          if not k.startswith("storage_")) for raw in (stored, value))
                if stored != value:
                    raise ValueError(f"Output belongs to another {name}")
        yield lock.fileno()


def checkpoint(path, step, sampler):
    from flax.serialization import to_bytes
    import jax
    state = dict(parameters=sampler.psi.parameters, states=sampler.states, weights=sampler._weights,
                 key=sampler._key, initialized=sampler._is_state_initialized, arg=sampler.updateProposer._arg)
    payload = np.frombuffer(to_bytes(jax.device_get(state)), dtype=np.uint8)
    with h5py.File(path, "a") as f:
        slot = 1-int(f.attrs.get("checkpoint_slot", 1))
        name = f"checkpoint_{slot}"
        if name in f:
            del f[name]
        dataset = f.create_dataset(name, data=payload)
        dataset.attrs["step"] = step
        f.flush()
        f.attrs["checkpoint_slot"] = slot
        f.flush()


def restore(path, sampler):
    from flax.serialization import msgpack_restore, from_state_dict
    import jax
    with h5py.File(path, "r") as f:
        data = msgpack_restore(f[f"checkpoint_{f.attrs['checkpoint_slot']}"][()].tobytes())
    data["parameters"] = from_state_dict(sampler.psi.parameters, data["parameters"])
    sampler.sampler_state = jax.device_put({k:data[k] for k in ("parameters","states","weights")})
    sampler._key = jax.device_put(data["key"])
    sampler._is_state_initialized = bool(data["initialized"])
    sampler.updateProposer._arg = jax.device_put(data["arg"])
