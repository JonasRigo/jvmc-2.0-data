"""Published mixed-precision ViT using the native jVMC encoder."""
from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from jVMC_exp.nets.vit import (
    PATCH_MIXING_ATTENTION, ViterittiEncoderBlock, _compute_dtype, _param_dtype, _translation_project_log_square,
    _complex_logmeanexp, _d4_square_transforms, _out_cpx_dtype, _stable_log_cosh_real,
)

def _complex_compute_dtype(compute_dtype):
    return jnp.result_type(compute_dtype, jnp.complex64)


def _stable_log_cosh_complex(z):
    z = jnp.asarray(z)
    log2 = jnp.log(jnp.asarray(2.0, dtype=z.real.dtype))
    return jnp.where(
        jnp.real(z) >= 0.0,
        z + jnp.log1p(jnp.exp(-2.0 * z)) - log2,
        -z + jnp.log1p(jnp.exp(2.0 * z)) - log2,
    )


class ViterittiOutputHead(nn.Module):
    """Complex log-cosh head evaluated at network precision."""

    embed_dim: int
    theta0: float = 0.0
    phase_scale: float = 0.0
    param_dtype: Any = None
    compute_dtype: Any = None

    @nn.compact
    def __call__(self, x):
        param_dtype = _param_dtype(self.param_dtype)
        compute_dtype = _compute_dtype(self.compute_dtype, param_dtype)
        z = jnp.sum(jnp.asarray(x, dtype=compute_dtype), axis=0)
        z = nn.LayerNorm(param_dtype=param_dtype, name="out_ln")(z)
        out_real = nn.Dense(
            self.embed_dim,
            param_dtype=param_dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
            name="out_real_dense",
        )(z)
        out_real = nn.LayerNorm(param_dtype=param_dtype, name="out_real_ln")(out_real)
        if abs(float(self.phase_scale)) <= 0.0:
            return (
                jnp.sum(_stable_log_cosh_real(out_real, compute_dtype)).astype(compute_dtype)
                + jnp.asarray(self.theta0, dtype=compute_dtype)
            )
        out_imag = nn.Dense(
            self.embed_dim,
            param_dtype=param_dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
            name="out_imag_dense",
        )(z)
        out_imag = nn.LayerNorm(param_dtype=param_dtype, name="out_imag_ln")(out_imag)
        complex_dtype = _complex_compute_dtype(compute_dtype)
        phase_scale = jnp.asarray(self.phase_scale, dtype=compute_dtype)
        out = out_real.astype(complex_dtype) + 1j * phase_scale * out_imag.astype(complex_dtype)
        return jnp.sum(_stable_log_cosh_complex(out)) + jnp.asarray(self.theta0, dtype=complex_dtype)


class ViterittiSpatialViTReal(nn.Module):
    Lx: int
    Ly: int
    patch_size: int
    layers: int
    embed_dim: int
    heads: int
    theta0: float = 0.0
    phase_scale: float = 0.0
    attention_kind: str = PATCH_MIXING_ATTENTION
    distance_gamma_init: float = 3.0
    param_dtype: Any = None
    compute_dtype: Any = None

    @nn.compact
    def __call__(self, s_spin, s01=None):
        param_dtype = _param_dtype(self.param_dtype)
        compute_dtype = _compute_dtype(self.compute_dtype, param_dtype)
        if self.patch_size <= 0:
            raise ValueError("vit_patch_size must be positive.")
        if self.Lx % self.patch_size != 0 or self.Ly % self.patch_size != 0:
            raise ValueError("vit_patch_size must divide both Lx and Ly.")
        if self.layers < 1:
            raise ValueError("ViterittiSpatialViTReal requires at least one layer.")
        if self.embed_dim % self.heads != 0:
            raise ValueError("vit_embed_dim/channels must be divisible by vit_heads.")
        nx = self.Lx // self.patch_size
        ny = self.Ly // self.patch_size
        n_patches = nx * ny
        patch_dim = self.patch_size * self.patch_size

        x = jnp.asarray(s_spin, dtype=compute_dtype).reshape(self.Ly, self.Lx)
        x = x.reshape(ny, self.patch_size, nx, self.patch_size)
        x = jnp.transpose(x, (0, 2, 1, 3)).reshape(n_patches, patch_dim)
        x = nn.Dense(
            self.embed_dim,
            param_dtype=param_dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            name="patch_embedding",
        )(x)
        for i in range(self.layers):
            x = ViterittiEncoderBlock(
                embed_dim=self.embed_dim,
                heads=self.heads,
                n_patches=n_patches,
                attention_kind=self.attention_kind,
                distance_gamma_init=self.distance_gamma_init,
                param_dtype=param_dtype,
                compute_dtype=compute_dtype,
                name=f"encoder_{i}",
            )(x)
        log_value = ViterittiOutputHead(
            embed_dim=self.embed_dim,
            theta0=self.theta0,
            phase_scale=self.phase_scale,
            param_dtype=param_dtype,
            compute_dtype=compute_dtype,
            name="output_head",
        )(x)
        return log_value


class LogViterittiSpatialViTJVMC(nn.Module):
    Lx: int
    Ly: int
    patch_size: int
    layers: int
    embed_dim: int
    heads: int
    sign_rule: str = "none"
    symmetry_average: str = "none"
    translation_q: tuple[int, int] = (0, 0)
    translation_project: bool = False
    theta0: float = 0.0
    phase_scale: float = 0.0
    attention_kind: str = PATCH_MIXING_ATTENTION
    distance_gamma_init: float = 3.0
    param_dtype: Any = None
    compute_dtype: Any = None

    @nn.compact
    def __call__(self, s):
        param_dtype = _param_dtype(self.param_dtype)
        compute_dtype = _compute_dtype(self.compute_dtype, param_dtype)
        complex_dtype = _complex_compute_dtype(compute_dtype)
        s01 = jnp.asarray(s, dtype=compute_dtype)
        parity = (jnp.indices((self.Ly, self.Lx)).sum(axis=0) % 2).reshape(self.Lx * self.Ly)
        log_amplitude_net = ViterittiSpatialViTReal(
            Lx=self.Lx,
            Ly=self.Ly,
            patch_size=self.patch_size,
            layers=self.layers,
            embed_dim=self.embed_dim,
            heads=self.heads,
            theta0=self.theta0,
            phase_scale=self.phase_scale,
            attention_kind=self.attention_kind,
            distance_gamma_init=self.distance_gamma_init,
            param_dtype=param_dtype,
            compute_dtype=compute_dtype,
            name="log_amplitude",
        )

        def eval_log_one(s01_one):
            sign_phase = jnp.asarray(0.0, dtype=complex_dtype)
            if self.sign_rule == "marshall":
                exponent = jnp.sum(jnp.asarray(s01_one.reshape(self.Lx * self.Ly), dtype=jnp.int32) * parity)
                sign_phase = jnp.asarray(jnp.pi, dtype=complex_dtype) * (exponent % 2)
            elif self.sign_rule != "none":
                raise ValueError("sign_rule must be 'none' or 'marshall'.")
            s_spin = (2.0 * s01_one - 1.0).reshape(self.Lx * self.Ly)
            log_value = log_amplitude_net(s_spin, s01_one)
            return log_value.astype(complex_dtype) + 1j * sign_phase

        def translation_project(s01_one, q):
            representative_shape = None
            if tuple(q) == (0, 0):
                representative_shape = (self.patch_size, self.patch_size)
            return _translation_project_log_square(
                eval_log_one,
                s01_one,
                self.Lx,
                self.Ly,
                q,
                representative_shape,
            )

        flat = s01.reshape(self.Lx * self.Ly)
        if self.symmetry_average == "none":
            if not self.translation_project:
                return eval_log_one(flat)
            return translation_project(flat, self.translation_q)
        if self.symmetry_average == "d4":
            if tuple(self.translation_q) != (0, 0):
                raise ValueError("D4 averaging and nonzero momentum projection cannot be combined in one sector.")
            vals = [
                translation_project(t.reshape(self.Lx * self.Ly), (0, 0))
                if self.translation_project
                else eval_log_one(t.reshape(self.Lx * self.Ly))
                for t in _d4_square_transforms(flat, self.Lx, self.Ly)
            ]
            return _complex_logmeanexp(jnp.asarray(vals, dtype=_out_cpx_dtype()))
        raise ValueError("symmetry_average must be 'none' or 'd4'.")


ViterittiViT = LogViterittiSpatialViTJVMC
