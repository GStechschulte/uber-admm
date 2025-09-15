from functools import partial
from typing import Callable, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import optax
from jax import Array


class ADMMState(NamedTuple):
    budgets: Array
    consensus: Array
    duals: Array


class ADMMInfo(NamedTuple):
    objective: float
    primal_residual: float
    dual_residual: float
    converged: bool


class ADMMConfig(NamedTuple):
    n_cities: int
    total_budget: float
    reference_budget: Array
    rho: float
    phi: float
    lr: float
    tol: float
    min_budget: float
    max_budget: float
    n_optim_steps: int


class ADMMAlgorithm(NamedTuple):
    init: Callable
    step: Callable


def z_update(budgets: Array, duals: Array, total_budget: float) -> Array:
    n_cities = len(budgets)
    u_k = budgets + duals
    adjustment = (total_budget - jnp.sum(u_k)) / n_cities
    consensus = adjustment + u_k
    return consensus


def y_update(budgets: Array, consensus: Array, duals: Array) -> Array:
    return duals + budgets - consensus


def city_objective(model_fn: Callable) -> Callable:
    def objective(
        budget: float,
        city: int,
        consensus: float,
        dual: float,
        reference: float,
        rho: float,
        phi: float,
    ):
        outcome = model_fn(jnp.array([city]), jnp.array([[budget]])).squeeze()
        admm_penalty = rho / 2 * (budget - consensus + dual) ** 2
        business_penalty = phi * (budget - reference) ** 2
        return -outcome + admm_penalty + business_penalty

    return objective


def b_update(
    objective_fn: Callable,
    min_budget: float,
    max_budget: float,
    lr: float,
    n_steps: int,
) -> Callable:
    optimizer = optax.adam(learning_rate=lr)

    def update(
        city: int,
        budget: float,
        consensus: float,
        dual: float,
        reference: float,
        rho: float,
        phi: float,
    ):
        def obj_fn(x):
            return objective_fn(x, city, consensus, dual, reference, rho, phi)

        def scan_fn(carry, _):
            budget_val, opt_state_val = carry
            # Compute gradient w.r.t this budget
            loss_val, grad_val = jax.value_and_grad(obj_fn)(budget_val)
            # Update and apply
            updates, new_opt_state = optimizer.update(
                grad_val, opt_state_val, budget_val
            )
            new_budget_unconstrained = optax.apply_updates(budget_val, updates)
            # Projection
            projected_budget = optax.projections.projection_box(
                new_budget_unconstrained, min_budget, max_budget
            )
            return (projected_budget, new_opt_state), loss_val

        current_budget = budget
        opt_state = optimizer.init(budget)

        (final_budget, _), losses = jax.lax.scan(
            scan_fn, (current_budget, opt_state), None, length=n_steps
        )
        return final_budget

    return update


def build_admm(model_fn: Callable, config: ADMMConfig) -> ADMMAlgorithm:
    city_obj = city_objective(model_fn)
    b_update_ = b_update(
        city_obj, config.min_budget, config.max_budget, config.lr, config.n_optim_steps
    )
    b_update_vmap = jax.vmap(
        b_update_,
        in_axes=(0, 0, 0, 0, 0, None, None),  # Vectorize over cities
    )

    def init_fn(initial_budgets: Array) -> ADMMState:
        return ADMMState(
            budgets=initial_budgets,
            consensus=initial_budgets,
            duals=jnp.zeros(config.n_cities),
        )

    def step_fn(state: ADMMState) -> Tuple[ADMMState, ADMMInfo]:
        # Vectorized per-city budget updates
        city_indices = jnp.arange(config.n_cities)
        new_budgets = b_update_vmap(
            city_indices,
            state.budgets,
            state.consensus,
            state.duals,
            config.reference_budget,
            config.rho,
            config.phi,
        )
        new_consensus = z_update(new_budgets, state.duals, config.total_budget)
        new_duals = y_update(new_budgets, new_consensus, state.duals)

        # Updated state
        new_state = ADMMState(
            budgets=new_budgets, consensus=new_consensus, duals=new_duals
        )

        new_objective = jnp.sum(jax.vmap(model_fn)(city_indices, new_budgets[:, None]))
        # Magnitude of consensus constraint violation
        primal_residual = jnp.abs(jnp.sum(new_budgets) - config.total_budget)
        # How much consensus variable is changing
        dual_residual = config.rho * jnp.linalg.norm(new_consensus - state.consensus)

        # Updated info
        new_info = ADMMInfo(
            objective=new_objective,
            primal_residual=primal_residual,
            dual_residual=dual_residual,
            converged=primal_residual < config.tol,
        )

        return new_state, new_info

    return ADMMAlgorithm(init_fn, step_fn)
