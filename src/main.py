"""Blank data-science starter.

Press plus and add a Shell terminal

From python-starter folder, install and run with:
uv run --with numpy --with scikit-learn --with matplotlib python main.py
"""

# solution is a matrix of routes

#things
#type of genetic algorithm type (tournament vs. roulette)
#

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from deap import algorithms, base, creator, tools
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import os
import time
from multiprocessing import Pool

DATA_ROOT = Path(__file__).resolve().parent / "transit-data"
TRANSFER_PENALTY = 5.0   # minutes added per transfer
MIN_STOPS = 2            # shortest allowed route
MAX_STOPS = 8            # longest allowed route

# Objective function variables (arbitrarily chosen)
W1, W2, W3 = 2.0, 1.0, 1.0       # weights on F1, F2, F3
XM, K1, BETA1 = 20.0, 10.0, -0.5 # F1: detour tolerance (min), upper bound, slope
BETA2 = 10.0                      # F2: scale on weighted transfer share
A, B, C = 0.8, 0.15, 0.05        # F2: importance of 0 / 1 / 2 transfers
K3, BETA3 = 10.0, -10.0           # F3: upper bound, penalty slope

# Extract travel time, number of passengers per hour, terminals from data folder
# travel is travel time in minutes between nodes, od is the number of passengers per hour who want to go between nodes, terminals is where the routes may start/end
def extract_data(instance_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one instance, e.g. extract_data(DATA_ROOT / "Mumford/Mumford0", "Mumford0").

    Returns (0-based node indices):
        travel    n x n travel times in minutes, inf where there is no direct link
        od        n x n demand (trips per hour) from node i to node j
        terminals indices of nodes where a route may start or end
    """
    nodes = np.genfromtxt(instance_dir / f"{name}_nodes.txt", delimiter=",", skip_header=1, ndmin=2)
    links = np.genfromtxt(instance_dir / f"{name}_links.txt", delimiter=",", skip_header=1, ndmin=2)
    demand = np.genfromtxt(instance_dir / f"{name}_demand.txt", delimiter=",", skip_header=1, ndmin=2)

    n = len(nodes)
    travel = np.full((n, n), np.inf)
    np.fill_diagonal(travel, 0.0)
    travel[links[:, 0].astype(int) - 1, links[:, 1].astype(int) - 1] = links[:, 2]

    od = np.zeros((n, n))
    od[demand[:, 0].astype(int) - 1, demand[:, 1].astype(int) - 1] = demand[:, 2]

    terminals = np.flatnonzero(nodes[:, 3] == 1)
    return travel, od, terminals

def shortest_road_times(travel):
    """Tmin: shortest time between every node pair on the road network alone. F1 uses to measure how much of a detour a passenger takes."""
    mask = np.isfinite(travel) # True if direct link exists
    np.fill_diagonal(mask, False) # Ignore self-links
    r, c = np.nonzero(mask)
    return dijkstra(csr_matrix((travel[r, c], (r, c)), shape=travel.shape)) # Build a graph of the road network and run Dijkstra from every node


def evaluate_route_set(individual, travel, od, tmin):
    """Return the paper's FIT value plus its components (ATT, d0, d1, d2, dun)."""
    n = len(travel)
    rows, cols, w = [], [], []
    v = n  # one graph vertex per (route, stop), after the n station vertices
    # Build a graph that lets Dijkstra count transfers
    # Where vertices are stations. Boarding = station (costs a transfer penalty)
    # Alighting = route vertex (getting off the station)
    # Riding = moving between route vertices (costs travel time)
    for route in individual:
        for k, s in enumerate(route):
            rows += [s, v]; cols += [v, s]; w += [TRANSFER_PENALTY, 1e-9]  # board / alight
            if k:
                t = travel[route[k - 1], s]
                rows += [v - 1, v]; cols += [v, v - 1]; w += [t, t]        # ride
            v += 1
    # Shortest paths from every station
    dist, pred = dijkstra(csr_matrix((w, (rows, cols)), shape=(v, v)),
                          indices=range(n), return_predecessors=True)
    times = dist[:, :n] - TRANSFER_PENALTY  # first boarding isn't a transfer

    # Only pairs with real demand matter
    pairs = od > 0
    np.fill_diagonal(pairs, False)

    # Count transfers on each passenger's best path (= boardings - 1)
    transfers = np.full((n, n), np.inf)
    for i, j in zip(*np.nonzero(pairs)):
        if not np.isfinite(dist[i, j]):
            continue
        boardings, node = 0, j
        while node != i:
            p = pred[i, node]
            if p < n <= node:  # station -> route vertex edge = a boarding
                boardings += 1
            node = p
        transfers[i, j] = boardings - 1

    # Demand shares by number of transfers
    total = od[pairs].sum()
    served = pairs & (transfers <= 2)  # S(r): served with at most 2 transfers
    d0 = od[pairs & (transfers == 0)].sum() / total # Direct
    d1 = od[pairs & (transfers == 1)].sum() / total # One transfer
    d2 = od[pairs & (transfers == 2)].sum() / total # Two transfers
    dun = 1.0 - d0 - d1 - d2 # Unsatisfied demand

    # F1: demand-weighted detour score (Eq. 2-3)
    x = np.where(served, times - tmin, 0.0)  # extra time vs. road shortest path
    f = np.where(x <= XM, BETA1 * x + K1, 0.0)
    served_demand = od[served].sum()
    F1 = (od[served] * f[served]).sum() / served_demand if served_demand > 0 else 0.0

    # F2: transfer-share score (Eq. 4-5)
    F2 = BETA2 * (A * d0 + B * d1 + C * d2)

    # F3: unsatisfied-demand penalty (Eq. 6)
    F3 = BETA3 * dun + K3

    # Objective function
    fit = W1 * F1 + W2 * F2 + W3 * F3
    att = (od[served] * times[served]).sum() / served_demand if served_demand > 0 else np.inf
    return fit, dict(att=att, d0=d0, d1=d1, d2=d2, dun=dun)


def assess_fitness(individual, travel, od, tmin):
    return (evaluate_route_set(individual, travel, od, tmin)[0],)  # DEAP wants a tuple

# Do a random route
def random_route(travel, terminals):
    """Random walk with no repeated stops, starting and ending at a terminal."""
    terminal_set = set(terminals.tolist())
    while True:
        route = [int(random.choice(terminals))]
        target = random.randint(MIN_STOPS, MAX_STOPS)
        while len(route) < target:
            options = [j for j in np.flatnonzero(np.isfinite(travel[route[-1]])) if j not in route]
            if not options:
                break
            route.append(int(random.choice(options)))
        while len(route) >= MIN_STOPS and route[-1] not in terminal_set:
            route.pop()
        if len(route) >= MIN_STOPS:
            return route

# Mutation stuff
# Which mutation types are in play; each is picked with equal probability
ENABLED_MUTATIONS = ["grow", "shrink", "replace",
                     "bit_flip", "random_reset", "swap", "scramble", "inversion"]


def _valid_route(route, travel, terminal_set):
    """A route is valid if it respects the length limits, has no repeated stops,
    starts/ends at terminals, and every consecutive pair has a direct link."""
    if not (MIN_STOPS <= len(route) <= MAX_STOPS):
        return False
    if len(set(route)) != len(route):
        return False
    if route[0] not in terminal_set or route[-1] not in terminal_set:
        return False
    return all(np.isfinite(travel[a, b]) for a, b in zip(route, route[1:]))


# Each operator takes one route and returns a changed, valid route, or None
# if it can't change this route without breaking it.

def _grow(route, travel, terminals, ts):
    if len(route) >= MAX_STOPS:
        return None
    at_end = random.random() < 0.5
    end = route[-1] if at_end else route[0]
    options = [j for j in np.flatnonzero(np.isfinite(travel[end]))
               if j not in route and j in ts]
    if not options:
        return None
    j = int(random.choice(options))
    return route + [j] if at_end else [j] + route


def _shrink(route, travel, terminals, ts):
    if len(route) <= MIN_STOPS:
        return None
    new = route[:-1] if random.random() < 0.5 else route[1:]
    return new if _valid_route(new, travel, ts) else None


def _replace(route, travel, terminals, ts):
    return random_route(travel, terminals)  # always succeeds


def _bit_flip(route, travel, terminals, ts):
    """Flip one node's 'in this route' bit: if the node is in the route, remove
    it; if not, insert it at some position. Tries nodes in random order."""
    nodes = list(range(len(travel)))
    random.shuffle(nodes)
    for j in nodes:
        if j in route:
            candidates = [[s for s in route if s != j]]
        else:
            candidates = [route[:p] + [j] + route[p:] for p in range(len(route) + 1)]
        candidates = [c for c in candidates if _valid_route(c, travel, ts)]
        if candidates:
            return random.choice(candidates)
    return None


def _random_reset(route, travel, terminals, ts):
    """Replace the stop at one random position with a different random node."""
    positions = list(range(len(route)))
    random.shuffle(positions)
    unused = [j for j in range(len(travel)) if j not in route]
    for k in positions:
        candidates = [route[:k] + [j] + route[k + 1:] for j in unused]
        candidates = [c for c in candidates if _valid_route(c, travel, ts)]
        if candidates:
            return random.choice(candidates)
    return None


def _swap(route, travel, terminals, ts):
    """Swap two stops within the route."""
    pairs = [(a, b) for a in range(len(route)) for b in range(a + 1, len(route))]
    random.shuffle(pairs)
    for a, b in pairs:
        new = route.copy()
        new[a], new[b] = new[b], new[a]
        if _valid_route(new, travel, ts):
            return new
    return None


def _scramble(route, travel, terminals, ts, attempts=50):
    """Randomly shuffle a sub-segment (3+ stops) of the route."""
    if len(route) < 3:
        return None
    for _ in range(attempts):
        i = random.randrange(len(route) - 2)
        j = random.randrange(i + 2, len(route))   # segment route[i..j], at least 3 stops
        segment = route[i:j + 1]
        random.shuffle(segment)
        new = route[:i] + segment + route[j + 1:]
        if new != route and _valid_route(new, travel, ts):
            return new
    return None


def _inversion(route, travel, terminals, ts):
    """Reverse a sub-segment of the route."""
    segments = [(i, j) for i in range(len(route)) for j in range(i + 1, len(route))]
    random.shuffle(segments)
    for i, j in segments:
        new = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
        # reversing the whole route gives the same route (routes run both ways)
        if new != route and new != route[::-1] and _valid_route(new, travel, ts):
            return new
    return None


MUTATION_OPS = {
    "grow": _grow, "shrink": _shrink, "replace": _replace,
    "bit_flip": _bit_flip, "random_reset": _random_reset,
    "swap": _swap, "scramble": _scramble, "inversion": _inversion,
}

def mutate_route_set(individual, travel, terminals):
    """Pick one mutation type uniformly at random and apply it to one route.
    If it can't change the chosen route, try the other routes in random order;
    if it can't change any, the route set is left unchanged."""
    ts = set(terminals.tolist())
    op = MUTATION_OPS[random.choice(ENABLED_MUTATIONS)]
    order = list(range(len(individual)))
    random.shuffle(order)
    for r in order:
        new = op(individual[r], travel, terminals, ts)
        if new is not None:
            individual[r] = new
            break
    return (individual,)


# -------- TESTING LOOP ----------
creator.create("FitnessMax", base.Fitness, weights=(1.0,))   # maximizing
creator.create("Individual", list, fitness=creator.FitnessMax)

BASELINE = dict(
    population_size=50, route_size=12, crossover_prob=0.5, swap_prob=0.5,
    mutation_prob=0.2, tournament_size=3, max_generation=40,
    selection="tournament",   # "tournament" or "roulette"
    crossover="one_point",    # "one_point", "two_point" or "uniform" (uses swap_prob)
)

# Values to try for each parameter (others stay at BASELINE)
SWEEP = {
    "population_size": [10, 25, 50, 100, 200],
    "crossover_prob":  [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    "mutation_prob":   [0.0, 0.1, 0.2, 0.4, 0.6, 0.8],
    "tournament_size": [2, 3, 5, 7, 10, 15],
    "selection":       ["tournament", "roulette"],
    "crossover":       ["one_point", "two_point", "uniform"],
}
N_SEEDS = 10
_DATA = None  # (travel, od, terminals, tmin), set in each worker


def make_evaluator(travel, od, tmin):
    """Fitness with a cache. Key ignores route order and direction."""
    cache = {}
    def evaluate(ind):
        key = tuple(sorted(min(tuple(r), tuple(r[::-1])) for r in ind))
        if key not in cache:
            cache[key] = assess_fitness(ind, travel, od, tmin)
        return cache[key]
    return evaluate

def run_ga(seed, p, travel, od, terminals, tmin):
    random.seed(seed)
    toolbox = base.Toolbox()
    toolbox.register("route", random_route, travel, terminals)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.route, n=p["route_size"])
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", make_evaluator(travel, od, tmin))  # fresh cache per run
    toolbox.register("mutate", mutate_route_set, travel=travel, terminals=terminals)

    #toolbox.register("mate", tools.cxUniform, indpb=swap_prob)
    # Crossover: each gene is a whole route, so every type keeps routes valid
    if p["crossover"] == "one_point":
        toolbox.register("mate", tools.cxOnePoint) # One point crossover (cxTwoPoint)
    elif p["crossover"] == "two_point":
        toolbox.register("mate", tools.cxTwoPoint)
    else:
        toolbox.register("mate", tools.cxUniform, indpb=p["swap_prob"])

    # Selection: roulette is fine here because FIT is never negative
    if p["selection"] == "tournament":
        toolbox.register("select", tools.selTournament, tournsize=p["tournament_size"])
    else:
        toolbox.register("select", tools.selRoulette)

    # Record the best fitness in the population at every generation
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("max", np.max)

    best = tools.HallOfFame(1)
    _, log = algorithms.eaSimple(
        toolbox.population(n=p["population_size"]), toolbox,
        cxpb=p["crossover_prob"], mutpb=p["mutation_prob"],
        ngen=p["max_generation"], stats=stats, halloffame=best, verbose=False,
    )
    history = np.maximum.accumulate(log.select("max"))  # best-so-far, length ngen+1
    return best[0], history


def _init(data):
    global _DATA
    _DATA = data


def _job(args):
    seed, p = args
    t0 = time.perf_counter()
    ind, history = run_ga(seed, p, *_DATA)
    elapsed = time.perf_counter() - t0
    fit, m = evaluate_route_set(ind, _DATA[0], _DATA[1], _DATA[3])
    return dict(fit=fit, att=m["att"], dun=m["dun"], secs=elapsed, history=history)


# -------- PLOTTING ----------
def _get(results, name, v):
    """Result for one setting; the baseline value reuses the baseline run."""
    return results[("baseline", None)] if v == BASELINE[name] else results[(name, v)]


def _grid(n, ncols=3):
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows),
                             sharey=True, constrained_layout=True)
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)  # hide unused slots
    return fig, axes


def _label(name):
    return name.replace("_", " ").capitalize()


def plot_sensitivity(results, path):
    """Final best FIT per setting: each seed as a dot, mean ± std, and the max."""
    fig, axes = _grid(len(SWEEP))
    rng = np.random.default_rng(0)  # jitter only, so dots don't overlap

    for ax, (name, values) in zip(axes, SWEEP.items()):
        values = list(values)  # keep SWEEP order (text options shouldn't be sorted)
        x = np.arange(len(values))  # evenly spaced categories
        fits = [_get(results, name, v)["fit"] for v in values]

        mean = np.array([f.mean() for f in fits])
        std  = np.array([f.std(ddof=1) for f in fits])
        best = np.array([f.max() for f in fits])

        ax.errorbar(x, mean, yerr=std, fmt="-o", color="C0", lw=2, ms=6,
                    capsize=3, label="mean ± 1 std")
        ax.plot(x, best, "--s", color="C1", lw=1.5, ms=5, label="best (max)")
        ax.axvline(values.index(BASELINE[name]), color="0.6", lw=1, ls=":", zorder=0)

        ax.set_xticks(x, [str(v).replace("_", " ") for v in values])
        ax.set_title(_label(name))
        ax.grid(axis="y", color="0.9")
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[::3]:
        ax.set_ylabel("Final best FIT")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower right", bbox_to_anchor=(0.97, 0.12), frameon=False)
    fig.suptitle(f"Mumford0 parameter sensitivity ({N_SEEDS} seeds per setting)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_metric(results, path, key, ylabel, title, scale=1.0):
    """Mean ± std of one metric of the best route set (e.g. ATT or unserved) per setting."""
    fig, axes = _grid(len(SWEEP))

    for ax, (name, values) in zip(axes, SWEEP.items()):
        values = list(values)
        x = np.arange(len(values))
        # ATT is inf if nothing is served, so skip those runs
        data = [np.where(np.isfinite(r := _get(results, name, v)[key]), r, np.nan) * scale
                for v in values]
        mean = np.array([np.nanmean(d) for d in data])
        std  = np.array([np.nanstd(d, ddof=1) for d in data])

        ax.errorbar(x, mean, yerr=std, fmt="-o", color="C0", lw=2, ms=6, capsize=3)
        ax.axvline(values.index(BASELINE[name]), color="0.6", lw=1, ls=":", zorder=0)

        ax.set_xticks(x, [str(v).replace("_", " ") for v in values])
        ax.set_xlim(-0.5, len(values) - 0.5)  # room so end labels don't collide
        ax.set_title(_label(name))
        ax.grid(axis="y", color="0.9")
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[::3]:
        ax.set_ylabel(ylabel)
    fig.suptitle(f"{title} ({N_SEEDS} seeds per setting, mean ± 1 std)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_convergence(results, path):
    """Best-so-far FIT vs. generation, averaged over 10 seeds."""
    fig, axes = _grid(len(SWEEP))

    for ax, (name, values) in zip(axes, SWEEP.items()):
        values = list(values)
        if isinstance(values[0], str):
            colors = [f"C{i}" for i in range(len(values))]  # unordered options: distinct hues
        else:
            colors = plt.cm.viridis(np.linspace(0.1, 0.8, len(values)))  # ordered values: one ramp
        for v, c in zip(values, colors):
            h = _get(results, name, v)["history"]  # shape: seeds x generations
            text = str(v).replace("_", " ")
            label = f"{text} (baseline)" if v == BASELINE[name] else text
            ax.plot(np.arange(h.shape[1]), h.mean(axis=0), color=c, lw=2, label=label)

        ax.set_title(_label(name))
        ax.set_xlabel("Generation")
        ax.legend(title="value", fontsize=8, title_fontsize=8, frameon=False)
        ax.grid(axis="y", color="0.9")
        ax.spines[["top", "right"]].set_visible(False)

    for ax in axes[::3]:
        ax.set_ylabel("Best FIT (mean of best seeds)")
    fig.suptitle("Mumford0 convergence by parameter setting")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def main() -> None:
    travel, od, terminals = extract_data(DATA_ROOT / "Mumford" / "Mumford0", "Mumford0")
    tmin = shortest_road_times(travel)

    configs = [("baseline", None, BASELINE)]
    for name, values in SWEEP.items():
        for v in values:
            if v != BASELINE[name]:
                configs.append((name, v, {**BASELINE, name: v}))

    results = {}
    print(f"{'parameter':<17}{'value':>16}{'mean FIT':>10}{'std':>7}{'best':>8}"
          f"{'ATT':>8}{'unserved':>10}")
    # Leave 2 cores free so the computer stays usable while it runs
    workers = max(1, (os.cpu_count() or 2) - 2)
    with Pool(workers, initializer=_init, initargs=((travel, od, terminals, tmin),)) as pool:
        for name, v, p in configs:
            runs = pool.map(_job, [(s, p) for s in range(N_SEEDS)])
            r = {k: np.array([run[k] for run in runs]) for k in runs[0]}
            results[(name, v)] = r
            fit = r["fit"]
            print(f"{name:<17}{str(v if v is not None else '-'):>16}"
                  f"{fit.mean():>10.3f}{fit.std(ddof=1):>7.3f}{fit.max():>8.3f}"
                  f"{r['att'].mean():>8.2f}{r['dun'].mean():>10.1%}")

    here = Path(__file__).parent
    (here / "plots").mkdir(exist_ok=True)
    plot_sensitivity(results, here / "plots" / "sensitivity.png")
    plot_convergence(results, here / "plots" / "convergence.png")
    # ATT and unserved of each run's best route set (lower is better for both)
    plot_metric(results, here / "plots" / "att.png", "att",
                "ATT (min)", "Mumford0 average travel time of best route set")
    plot_metric(results, here / "plots" / "unserved.png", "dun",
                "Unserved demand (%)", "Mumford0 unserved demand of best route set", scale=100)
    # Computational efficiency: wall-clock time of one GA run (lower is faster)
    plot_metric(results, here / "plots" / "runtime.png", "secs",
                "Runtime per run (s)", "Mumford0 runtime per GA run")


if __name__ == "__main__":
    main()
