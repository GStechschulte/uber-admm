import flax.nnx as nnx
import jax.numpy as jnp
from jax import Array


class MarketModel(nnx.Module):
    def __init__(
        self,
        num_cities: int,
        city_embedding_dim: int,
        budget_embedding_dim: int,
        *,
        rngs: nnx.Rngs,
    ):
        input_dim = city_embedding_dim + budget_embedding_dim

        # Sparse embedding layer (for categorical features)
        self.city_embedding = nnx.Embed(
            num_embeddings=num_cities, features=city_embedding_dim, rngs=rngs
        )
        # Dense feature extractor (for numerical features)
        self.budget_embedding = nnx.Linear(1, budget_embedding_dim, rngs=rngs)

        self.linear1 = nnx.Linear(input_dim, 128, rngs=rngs)
        self.linear2 = nnx.Linear(128, 256, rngs=rngs)
        self.linear3 = nnx.Linear(256, 128, rngs=rngs)
        self.linear4 = nnx.Linear(128, 16, rngs=rngs)

        self.out = nnx.Linear(16, 1, rngs=rngs)

    def __call__(self, city_idx: Array, budget: Array) -> Array:
        budget_embedding = nnx.relu(self.budget_embedding(budget))
        city_embedding = self.city_embedding(city_idx)

        # Sparse and dense feature embeddings are concatenated
        combined_input = jnp.concatenate([city_embedding, budget_embedding], axis=-1)

        x = nnx.relu(self.linear1(combined_input))
        x = nnx.relu(self.linear2(x))
        x = nnx.relu(self.linear3(x))
        x = nnx.relu(self.linear4(x))
        x = self.out(x)

        return x
