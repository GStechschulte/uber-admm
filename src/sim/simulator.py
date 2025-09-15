import jax
import jax.numpy as jnp
from jax import Array, random


@jax.jit
def marketplace_simulation(rng_key, x: Array) -> Array:
    alpha = jnp.array([10.0, 15.0, 20.0])
    beta_1 = jnp.array([0.015, 0.015, 0.021])
    beta_2 = jnp.array([2.0e-6, 1.5e-6, 1.45e-6])
    noise = random.normal(rng_key, shape=x.shape) * 10

    y = alpha + (beta_1 * x) - (beta_2 * x**2) + noise

    return y
