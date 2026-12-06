"""Plot the Mandl1 benchmark: the road network and the passenger demand.

Run from the same folder as main.py:
uv run --with numpy --with scipy --with deap --with matplotlib python plot_network.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from main import DATA_ROOT, extract_data

INSTANCE_DIR = DATA_ROOT / "Mandl" / "Mandl1"

# Terminal nodes (1-based, as numbered in the plot). Overrides the terminal
# column in mandl1_nodes.txt, which marks every node as a terminal.
TERMINALS = [1, 2, 4, 5, 7, 9, 11, 12, 13, 14]


def plot_road_network(ax, travel, od, terminals, coords):
    """Nodes at their map positions, links labelled with travel time,
    node size = total demand starting or ending there."""
    n = len(travel)
    x, y = coords[:, 1], coords[:, 0]  # lon, lat

    # Links (draw each undirected link once)
    for i in range(n):
        for j in range(i + 1, n):
            if np.isfinite(travel[i, j]):
                ax.plot([x[i], x[j]], [y[i], y[j]], color="0.55", lw=1.5, zorder=1)
                ax.text((x[i] + x[j]) / 2, (y[i] + y[j]) / 2, f"{travel[i, j]:.0f}",
                        fontsize=8, color="0.25", ha="center", va="center", zorder=2,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

    # Nodes sized by demand (trips/hour leaving + arriving)
    activity = od.sum(axis=0) + od.sum(axis=1)
    sizes = 320 + 900 * activity / activity.max()
    is_terminal = np.isin(np.arange(n), terminals)
    ax.scatter(x[is_terminal], y[is_terminal], s=sizes[is_terminal], color="C1",
               edgecolors="white", linewidths=2, zorder=3)
    ax.scatter(x[~is_terminal], y[~is_terminal], s=sizes[~is_terminal], color="C0",
               edgecolors="white", linewidths=2, zorder=3)
    for k in range(n):
        ax.text(x[k], y[k], str(k + 1), fontsize=9, color="white", weight="bold",
                ha="center", va="center", zorder=4)

    ax.set_title("Road network (link labels = travel time, min)")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.0, -0.02, "Node size = total trips/hour to and from the node",
            transform=ax.transAxes, fontsize=8, color="0.35", va="top")

    # Legend with fixed-size markers (node sizes vary, so don't reuse the plotted ones)
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=10, color="C1", mec="white",
                   label=f"Terminal ({is_terminal.sum()}): a route may start/end here"),
        plt.Line2D([], [], marker="o", ls="", ms=10, color="C0", mec="white",
                   label=f"Non-terminal ({(~is_terminal).sum()}): pass-through only"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=8, frameon=False)


def plot_demand(ax, fig, od):
    """Origin-destination demand matrix as a heatmap."""
    n = len(od)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("0.9")  # pairs with no demand shown in grey
    im = ax.imshow(np.where(od > 0, od, np.nan), cmap=cmap, vmin=0)
    ax.set_xticks(range(n), range(1, n + 1))  # label nodes from 1
    ax.set_yticks(range(n), range(1, n + 1))
    ax.tick_params(labelsize=8, length=0)
    ax.set_xlabel("Destination node")
    ax.set_ylabel("Origin node")
    ax.set_title("Passenger demand (trips/hour, grey = none)")
    for side in ax.spines.values():
        side.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="trips/hour")


def main() -> None:
    travel, od, _ = extract_data(INSTANCE_DIR, "mandl1")
    terminals = np.array(TERMINALS) - 1  # to 0-based indices
    nodes = np.genfromtxt(INSTANCE_DIR / "mandl1_nodes.txt", delimiter=",", skip_header=1, ndmin=2)
    coords = nodes[:, 1:3]  # lat, lon

    n_links = int(np.isfinite(travel[np.triu_indices(len(travel), k=1)]).sum())
    print(f"Nodes: {len(travel)}   Links: {n_links}   Terminals: {len(terminals)}   "
          f"Total demand: {od.sum():,.0f} trips/hour")

    fig, (ax_net, ax_od) = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True,
                                        gridspec_kw=dict(width_ratios=[1.1, 1]))
    plot_road_network(ax_net, travel, od, terminals, coords)
    plot_demand(ax_od, fig, od)
    fig.suptitle(f"Mandl1 benchmark: {len(travel)} nodes, {n_links} links, "
                 f"{od.sum():,.0f} trips/hour", fontsize=13)

    output_path = Path(__file__).with_name("mandl1_network.png")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
