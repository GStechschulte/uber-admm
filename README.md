A simplified small-scale simulation and implementation of Uber's automated budget allocation system. The code here accompanies the blog post [Reproducing Uber's Marketplace Optimization](https://gstechschulte.github.io/posts/2025-09-15-marketplace-optimization/).

![admm-animation](figures/admm_optimization_animation.gif)

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/#installation-methods) and sync with this project's environment.

```bash
uv sync
```

## Running

Run the ADMM algorithm on the simulated dataset

```bash
uv run src/main.py
```

This will save an ADMM animation and convergence diagnostics in [figures](./figures/).
