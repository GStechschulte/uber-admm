import jax.numpy as jnp
import matplotlib.animation as animation
import matplotlib.pyplot as plt

plt.style.use("./src/styles/styles.mplstyle")


def create_animation(df, history, model, n_cities):
    df_pd = df.to_pandas()

    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(15, 5))
    city_colors = ["#2F83B4", "#B5121B", "#F77F00"]

    axes[0].set_ylabel("Budgets (normalized")

    # Initialize plots for each city
    for city_idx in range(n_cities):
        ax = axes[city_idx]

        # Plot observed data (static background)
        city_data = df_pd[df_pd["city"] == city_idx]
        ax.scatter(
            city_data["budget"],
            city_data["bookings"],
            alpha=0.20,
            s=15,
            color="gray",
            marker="x",
            label="Observed Data",
        )

        ax.set_xlabel("Budget (normalized)")
        ax.set_title(f"City {city_idx}")
        ax.legend()
        ax.set_ylim(-0.05, 0.9)

    # Initialize scatter plots for ADMM iterations (will be updated in animation)
    admm_scatters = []
    for city_idx in range(n_cities):
        scatter = axes[city_idx].scatter(
            [],
            [],
            s=100,
            color=city_colors[city_idx],
            marker="*",
            label="Budget Allocation",
            zorder=5,
        )
        admm_scatters.append(scatter)
        axes[city_idx].legend()

    # Add iteration counter text
    # Add iteration counter text - positioned at top center
    iter_text = fig.text(
        0.5,
        0.96,
        "",
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
    )

    def animate(frame):
        """Animation function called for each frame."""
        # Get budgets for this iteration
        if frame < len(history["budgets"]):
            current_budgets = history["budgets"][frame]

            # Get model predictions for these budgets
            city_indices = jnp.arange(n_cities)
            predictions = model(city_indices, current_budgets[:, None]).squeeze()

            # Update scatter plots for each city
            for city_idx in range(n_cities):
                budget = current_budgets[city_idx]
                booking = predictions[city_idx]

                # Update scatter plot data
                admm_scatters[city_idx].set_offsets([[budget, booking]])

        # Update iteration counter
        # iter_text.set_text(f'Iteration: {frame}')

        fig.suptitle(f"ADMM Budget Optimization - Iteration: {frame}", fontsize=16)

        return admm_scatters + [iter_text]

    # Create animation
    n_frames = len(history["budgets"])
    anim = animation.FuncAnimation(
        fig, animate, frames=n_frames, interval=800, blit=False, repeat=True
    )

    # Save as GIF
    print("Saving ADMM animation as GIF...")
    anim.save(
        "./figures/admm_optimization_animation.gif", writer="pillow", fps=1.5, dpi=100
    )
    print("Animation saved as 'admm_optimization_animation.gif'")

    plt.tight_layout()
    return fig, anim
