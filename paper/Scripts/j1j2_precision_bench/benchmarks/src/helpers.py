"""Exchange moves and the zero-momentum SPRING update used in the benchmark."""
from functools import partial
import math
import jax
import jax.numpy as jnp
from jVMC_exp.sampler import propose
from jVMC_exp.optimizer.minsr import MinSR
from jVMC_exp.solver.base import AbstractSolver

class BalancedSpinExchangeProposer(propose.AbstractProposer):
    """Exchange one 1 and one 0 spin, preserving total ``S_z`` exactly."""

    def __init__(self):
        super().__init__(False)

    def __call__(self, key, state, arg):
        del arg
        key_up, key_down = jax.random.split(key)
        flat = state.reshape(-1)
        n = flat.size
        n_ones = n // 2
        n_zeros = n - n_ones
        up_rank = jax.random.randint(key_up, (), 0, n_ones)
        down_rank = jax.random.randint(key_down, (), 0, n_zeros)
        up_idx = jnp.searchsorted(jnp.cumsum(flat), up_rank + 1)
        down_idx = jnp.searchsorted(jnp.cumsum(1 - flat), down_rank + 1)
        flat = flat.at[up_idx].set(0).at[down_idx].set(1)
        return flat.reshape(state.shape), 0.0


class HistoricalExchange(propose.AbstractProposer):
    """Mix a random opposite-spin exchange with a periodic J1 or J2 bond swap."""

    def __init__(self, global_probability):
        super().__init__(False)
        self.global_probability = global_probability
        self.global_move = BalancedSpinExchangeProposer()

    def __call__(self, key, state, arg):
        choice, move = jax.random.split(key)

        def swap_bond(key):
            rows, cols = state.shape
            bond = jax.random.randint(key, (), 0, 4 * state.size)
            site, direction = bond // 4, bond % 4
            dx = jnp.where(direction == 1, 0, jnp.where(direction == 3, -1, 1))
            dy = jnp.where(direction == 0, 0, 1)
            neighbor = (site % cols + dx) % cols + cols * ((site // cols + dy) % rows)
            flat = state.reshape(-1)
            return flat.at[site].set(flat[neighbor]).at[neighbor].set(flat[site]).reshape(state.shape), 0.

        return jax.lax.cond(jax.random.uniform(choice) < self.global_probability,
                            lambda k: self.global_move(k, state, arg), swap_bond, move)


@partial(jax.jit, static_argnames=("concat",))
def _add_centering(matrix, weights, weight, *, concat):
    """Lift each weighted mean mode, separately for interleaved Re/Im rows.

    Uniform weights give P_N for unstacked output and P_N tensor I_2 for
    stacked output. Broadcasting lets XLA fuse the addition without storing
    a separate dense projector.
    """
    mean = jnp.sqrt(jnp.asarray(weights, dtype=matrix.real.dtype))
    if concat:
        mean = jnp.repeat(mean, 2)
        parity = jnp.arange(matrix.shape[0]) % 2
        return matrix + weight * mean[:, None] * mean[None, :] * (parity[:, None] == parity[None, :])
    return matrix + weight * mean[:, None] * mean[None, :]


class CenteredSolve(AbstractSolver):
    @property
    def _needs_dense_matrix(self):
        return True

    def __call__(self, matrix, rhs, **kwargs):
        matrix = _add_centering(matrix, self.weights, 1.0, concat=self.concat)
        solution = jnp.linalg.solve(matrix, rhs)
        return solution, {}


class SPRING(MinSR):
    """At zero momentum SPRING uses a centered ridge solve and a bounded step."""
    def __init__(self, sampler, psi, shift, learning_rate, max_norm, output):
        self.centered = CenteredSolve()
        super().__init__(sampler, psi, diagonalShift=shift, solver=self.centered, output_manager=output)
        self.learning_rate = learning_rate
        self.max_norm = max_norm

    def get_update(self, objective):
        self.centered.weights = objective.o_loc.weights
        self.centered.concat = self._concat
        update = super().get_update(objective)
        if self.psi.realParams:
            update = jnp.real(update).astype(jnp.zeros((), self.psi.out_dtype).real.dtype)
        norm = float(jnp.linalg.norm(update))
        if not math.isfinite(norm):
            raise FloatingPointError("Nonfinite SPRING direction")
        scale = min(self.learning_rate, self.max_norm / norm) if norm else self.learning_rate
        return scale * update
