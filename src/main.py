import time
from functools import partial

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import polars as pl
import seaborn.objects as so
from jax import random

from estimator import MarketModel
from optimizer import ADMMConfig, build_admm
from plotting import create_animation
from sim import marketplace_simulation
from styles import theme


def main():
    key = random.PRNGKey(42)
    key, subkey = random.split(key)

    n_samples = 1_000
    n_cities = 3
    max_budget = 15_000
    max_outcome = 150

    budgets = (
        random.normal(
            subkey,
            (
                n_samples,
                3,
            ),
        )
        * 1_500
        + 5_000
    )
    mask = jnp.all(budgets >= 0, axis=1)
    budgets = budgets[mask]

    outcomes = marketplace_simulation(rng_key=key, x=budgets)
    mask = jnp.all(outcomes >= 0, axis=1)
    budgets = budgets[mask]
    outcomes = outcomes[mask]

    df = pl.DataFrame(
        {
            "city": np.asarray(jnp.tile(jnp.arange(n_cities), budgets.shape[0])),
            "budget": np.asarray(budgets.flatten()) / max_budget,
            "bookings": np.asarray(outcomes.flatten()) / max_outcome,
        }
    )

    p = (
        so.Plot(data=df, x="budget", y="bookings")
        .facet(col="city")
        .add(so.Dots(marker="x", color="gray", alpha=0.3))
        .share(x=True, y=True)
        .label(x="Budget", y="Gross Bookings", title="City {}".format)
        .theme(theme)
    )
    # p.show()

    model = MarketModel(
        num_cities=n_cities,
        city_embedding_dim=6,
        budget_embedding_dim=16,
        rngs=nnx.Rngs(0),
    )

    train_city_idxs = df.select("city").to_jax().flatten()
    train_budgets = df.select("budget").to_jax().flatten()[:, None]
    train_targets = df.select("bookings").to_jax().flatten()

    optimizer = nnx.Optimizer(model, tx=optax.adamw(1e-4), wrt=nnx.Param)

    @nnx.jit
    def train_step(model, optimizer, city_indices, budgets, targets):
        def loss_fn(model):
            y_pred = model(city_indices, budgets)
            return ((y_pred.squeeze() - targets) ** 2).mean()

        loss, grads = nnx.value_and_grad(loss_fn)(model)
        optimizer.update(model, grads)
        return loss, model, optimizer

    print("Training neural network")
    print("=" * 30)
    n_iters = 250
    losses = jnp.zeros(n_iters)
    for epoch in range(n_iters):
        loss, model, optimizer = train_step(
            model, optimizer, train_city_idxs, train_budgets, train_targets
        )
        losses = losses.at[epoch].set(loss)
        print(f"iter: {epoch}, loss: {loss:.4f}")

    # plt.figure(figsize=(8, 4))
    # plt.plot(range(n_iters), losses)
    # plt.show()

    out = model(train_city_idxs, train_budgets).squeeze()

    df = df.with_columns([pl.Series("predicted", np.asarray(out))]).sort("budget")

    p = (
        so.Plot(data=df, x="budget", y="bookings")
        .facet(col="city")
        .share(y=True)
        .add(so.Dots(marker="x", color="gray", alpha=0.3), legend=False)
        .add(so.Line(color="#B5121B"), y="predicted", legend=False)
        .label(
            x="Budget (normalized)",
            y="Gross Bookings (normalized)",
            title="City {}".format,
        )
        .theme(theme)
    )
    # p.show()

    # Budget constraints scaled by the maximum allowed budget
    total_budget = 15000.0 / max_budget
    min_budget_per_city = 3000.0 / max_budget
    max_budget_per_city = 8000.0 / max_budget
    tolerance = 50 / max_budget

    # Initial and reference budgets scaled by the maximum allowed budget
    init_budgets = jnp.array([1000.0, 1000.0, 1000.0]) / max_budget
    ref_budgets = jnp.array([5000.0, 5000.0, 5000.0]) / max_budget

    config = ADMMConfig(
        n_cities=n_cities,
        total_budget=total_budget,
        reference_budget=ref_budgets,
        rho=0.25,
        phi=0.001,
        lr=0.01,
        tol=tolerance,
        min_budget=min_budget_per_city,
        max_budget=max_budget_per_city,
        n_optim_steps=50,
    )

    admm = build_admm(model, config)

    @partial(jax.jit, static_argnames=["algorithm", "n_steps"])
    def run(algorithm, initial_state, n_steps):
        def scan_fn(state, _):
            new_state, info = algorithm.step(state)
            return new_state, (info, new_state.budgets)

        final_state, (trace, budget_trace) = jax.lax.scan(
            scan_fn, initial_state, None, length=n_steps
        )

        return final_state, trace, budget_trace

    # Warmup JIT compilation
    n_admm_steps = 10
    state = admm.init(init_budgets)
    _ = run(admm, state, n_admm_steps)
    jax.block_until_ready(_)

    start = time.time()
    final_state, trace, budget_trace = run(admm, state, n_admm_steps)
    jax.block_until_ready((final_state, trace, budget_trace))
    duration = time.time() - start

    print("\nRunning ADMM optimization")
    print("=" * 30)
    print(f"Completed in            : {duration:.4f} sec.")
    print(f"Final budgets           : {final_state.budgets * max_budget}")
    print(f"Final objective         : {(trace.objective[-1] * max_outcome):.4f}")
    print(f"Final primal residual   : {trace.primal_residual[-1]:.6f}")
    print(f"Final dual residual     : {trace.dual_residual[-1]:.6f}")
    print(
        f"Budget sum              : {jnp.sum(final_state.budgets * max_budget):.2f} (target: {config.total_budget * max_budget})"
    )
    print(f"Converged               : {trace.converged[-1]}\n")

    # Convert trace to history format expected by create_animation
    history = {
        "budgets": [budget_trace[i] for i in range(len(budget_trace))],
        "objectives": trace.objective,
        "primal_residuals": trace.primal_residual,
        "dual_residuals": trace.dual_residual,
    }

    fig_anim, anim = create_animation(df, history, model, n_cities)
    plt.show()

    fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(15, 5))

    ax[0].plot(range(n_admm_steps), np.asarray(history["objectives"]), marker="o")
    ax[1].plot(range(n_admm_steps), np.asarray(history["dual_residuals"]), marker="o")
    ax[2].plot(range(n_admm_steps), np.asarray(history["primal_residuals"]), marker="o")

    ax[0].set_xlabel("ADMM Iterations")
    ax[1].set_xlabel("ADMM Iterations")
    ax[2].set_xlabel("ADMM Iterations")

    ax[0].set_ylabel("Gross Bookings")
    ax[1].set_ylabel("Dual Residual")
    ax[2].set_ylabel("Primal Residual")

    ax[0].set_title("Gross Bookings")
    ax[1].set_title("Dual Residuals")
    ax[2].set_title("Primal Residuals")

    plt.savefig("./figures/admm_convergence_diagnostics.png")

    plt.show()


if __name__ == "__main__":
    main()
