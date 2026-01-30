import os
import torch
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from src.evaluators.metric import calculate_similarity_metrics
from src.models.r3.config import R3Config
from src.data_module import PrimeVulDataModule


# Font definitions
FONT1 = {"family": "serif", "color": "Black", "weight": "bold", "size": 16} # global figure
FONT2 = {"family": "serif", "color": "Black", "weight": "bold", "size": 13} # plot-level title
FONT3 = {"family": "serif", "color": "Black", "weight": "bold", "size": 8} # axis labels, ticks, legend


def set_ax_style(
    ax,
    *, # force keyword arguments
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    show_legend: bool = False,
    legend_kwargs: dict | None = None,
    grid_axis: str | None = "y",
):
    """Apply unified axis, tick, label, legend, and grid styles.
    
    Args:
        ax: Matplotlib axis object to style.
        title (str | None): Title of the plot.
        xlabel (str | None): Label for the x-axis.
        ylabel (str | None): Label for the y-axis.
        show_legend (bool): Whether to display the legend.
        legend_kwargs (dict | None): Additional keyword arguments for the legend.
        grid_axis (str | None): Axis for grid lines ('x', 'y', or None).
    """
    # 1) Tick and border settings
    ax.tick_params(which="major", axis="x", length=2, width=0.6)
    ax.tick_params(which="major", axis="y", length=2, width=0.6)
    ax.tick_params(which="minor", axis="x", length=1, width=0.6)
    ax.tick_params(which="minor", axis="y", length=1, width=0.6)
    for side in ["bottom", "left", "right", "top"]:
        ax.spines[side].set_linewidth(1)
    
    # 2) Tick label font
    labels = ax.get_xticklabels() + ax.get_yticklabels()
    for label in labels:
        label.set_fontname(FONT3["family"])
        label.set_color(FONT3["color"])
        label.set_fontweight(FONT3["weight"])
        label.set_fontsize(FONT3["size"])
    
    # 3) Axis labels and title
    if xlabel is not None:
        ax.set_xlabel(xlabel, fontdict=FONT3)
    if ylabel is not None:
        ax.set_ylabel(ylabel, fontdict=FONT3)
    if title is not None:
        ax.set_title(title, fontdict=FONT2)
    
    # 4) Legend
    if show_legend:
        lg_kwargs = {"prop": {"family": FONT3["family"], "size": FONT3["size"], "weight": FONT3["weight"]}}
        if legend_kwargs:
            lg_kwargs.update(legend_kwargs)
        leg = ax.legend(**lg_kwargs)
        if leg is not None:
            leg.get_frame().set_linewidth(0.8)
    
    # 5) Grid
    if grid_axis is not None:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.5)


def save_fig(
    fig, 
    output_dir: str, 
    file_name: str
):
    """Apply tight layout, save figure, and close it.
    
    Args:
        fig: Matplotlib figure object to save.
        output_dir (str): Base output directory.
        file_name (str): file_name (without extension) for the saved figure.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/{file_name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def kde_plot_visualization(
    code_similarity: torch.Tensor,
    exp_similarity: torch.Tensor,
    title: str,
    output_dir: str,
):
    """Kernal density estimation (KDE) comparison of cosine similarity distributions.
    The further the curve is to the right, the closer it is to the corresponding CWE type."""
    fig, ax = plt.subplots(figsize=(5, 3.5))
    sns.kdeplot(code_similarity.to(torch.float32), label="w/o rewriter", fill=True, alpha=0.25, color="#244d85", linewidths=2.2)
    sns.kdeplot(exp_similarity.to(torch.float32), label="with rewriter", fill=True, alpha=0.25, color="#a31d45", linewidths=2.2)
    set_ax_style(
        ax,
        title=title,
        xlabel="Cosine similarity to CWE type",
        ylabel="Density",
        show_legend=True,
        grid_axis="y",
    )
    save_fig(fig, output_dir, "kde")


def cdf_plot_visualization(
    code_similarity: torch.Tensor,
    exp_similarity: torch.Tensor,
    title: str,
    output_dir: str,
):
    """Cumulative distribution function (CDF) comparison of cosine similarity distributions.
    The further the curve is to the right, the closer it is to the corresponding CWE type."""
    def ecdf_torch(x: torch.Tensor):
        """Compute empirical CDF."""
        x = x.to(torch.float32).flatten().sort().values  # sort ascending
        n = x.numel()
        y = torch.arange(1, n + 1, dtype=torch.float32, device=x.device) / n
        return x, y
    
    # Compute CDFs
    x1, y1 = ecdf_torch(code_similarity)
    x2, y2 = ecdf_torch(exp_similarity)
    
    # Plot
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(x1, y1, label="w/o rewriter", color="#244d85", linewidth=1.5)
    ax.plot(x2, y2, label="with rewriter", color="#a31d45", linewidth=1.5)
    
    # Style and labels
    set_ax_style(
        ax,
        title=title,
        xlabel="Cosine similarity to CWE type",
        ylabel="Cumulative proportion",
        show_legend=True,
        grid_axis="both",
    )
    
    # Save figure
    save_fig(fig, output_dir, "cdf")


if __name__ == "__main__":
    # Setup dataset
    config = R3Config()
    data_module = PrimeVulDataModule(config)
    dataset = data_module.get_dataset(
        data_module.balanced_train_indices + \
        data_module.balanced_val_indices + \
        data_module.balanced_test_indices
    )
    
    # Prepare the CWE info and selected indices
    cwe_info = data_module.cwe_info[:config.num_classes] # only evaluate on num_classes most frequent vulnerability types
    cwe_ids = [cwe_info[i]["id"] for i in range(len(cwe_info))] # get the corresponding cwe ids
    selected_indices = {cwe_id: [i for i, d in enumerate(dataset) if d["cwe_id"] == cwe_id] for cwe_id in cwe_ids} # get the indices for each cwe id
    
    # Load embeddings
    embeddings = torch.load("results/r3/retriever/embeddings.pt")
    cwe_type_embeddings = embeddings["cwe_type_embeddings"][:config.num_classes, :].cpu()
    code_embeddings = embeddings["code_embeddings"].cpu()
    exp_embeddings = embeddings["exp_embeddings"].cpu()
    
    # Create output directory
    output_dir = "results/summary/similarity_analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # Analyze cosine similarity and visualize
    similarity = {"code": [], "exp": []}
    results = []
    
    # Get cwe_id and corresponding cosine similarity score to the ground truth CWE type
    for i in range(len(cwe_info)):
        cwe_id = cwe_info[i]["id"]
        cwe_type_embedding = cwe_type_embeddings[i].unsqueeze(0)
        code_similarity = (code_embeddings[selected_indices[cwe_id]] @ cwe_type_embedding.T).flatten()
        exp_similarity = (exp_embeddings[selected_indices[cwe_id]] @ cwe_type_embedding.T).flatten()
        similarity["code"].append(code_similarity)
        similarity["exp"].append(exp_similarity)
    
    # Draw and save visualizations
    kde_plot_visualization(
        code_similarity=torch.cat(similarity["code"]),
        exp_similarity=torch.cat(similarity["exp"]),
        title=None,
        output_dir=output_dir,
    )
    
    cdf_plot_visualization(
        code_similarity=torch.cat(similarity["code"]),
        exp_similarity=torch.cat(similarity["exp"]),
        title=None,
        output_dir=output_dir,
    )
    
    result = calculate_similarity_metrics(
        code_similarity=torch.cat(similarity["code"]),
        exp_similarity=torch.cat(similarity["exp"]),
    )
    
    # Save into csv
    df = pd.DataFrame(result)
    df.to_csv(f"{output_dir}/similarity_metrics.csv", index=False)