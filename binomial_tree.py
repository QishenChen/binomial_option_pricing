"""Price and visualize European or American options on a binomial tree."""

import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class Dividend:
    amount: float
    time: float


@dataclass
class TreeNode:
    level: int
    up_moves: int
    stock_price: float
    option_value: float = 0.0
    continuation_value: float = 0.0
    early_exercise: bool = False


@dataclass
class OptionTree:
    nodes: Dict[Tuple[int, int], TreeNode]
    spot: float
    strike: float
    time: float
    levels: int
    rate: float
    expected_return: float
    exercise: str
    payoff_type: str
    up_factor: float
    down_factor: float
    probability: float
    real_world_probability: float
    dt: float
    dividends: Tuple[Dividend, ...]

    @property
    def price(self) -> float:
        return self.nodes[(0, 0)].option_value


def intrinsic_value(stock_price: float, strike: float, payoff_type: str) -> float:
    if payoff_type == "call":
        return max(stock_price - strike, 0.0)
    if payoff_type == "put":
        return max(strike - stock_price, 0.0)
    raise ValueError("payoff_type must be 'call' or 'put'")


def remaining_dividend_value(
    time: float, dividends: Sequence[Dividend], rate: float
) -> float:
    tolerance = 1e-12
    return sum(
        dividend.amount * math.exp(-rate * (dividend.time - time))
        for dividend in dividends
        if dividend.time > time + tolerance
    )


def calculate_option_tree(
    spot: float,
    strike: float,
    time: float,
    levels: int,
    rate: float,
    exercise: str,
    payoff_type: str,
    volatility: Optional[float] = None,
    up_factor: Optional[float] = None,
    down_factor: Optional[float] = None,
    dividends: Optional[Sequence[Dividend]] = None,
    expected_return: Optional[float] = None,
) -> OptionTree:
    """Calculate all values, using expected_return only for real-world probability."""
    if spot <= 0:
        raise ValueError("spot must be positive")
    if strike <= 0:
        raise ValueError("strike must be positive")
    if time <= 0:
        raise ValueError("time must be positive")
    if not isinstance(levels, int) or isinstance(levels, bool) or levels < 1:
        raise ValueError("levels must be a positive integer")
    if exercise not in ("european", "american"):
        raise ValueError("exercise must be 'european' or 'american'")
    if payoff_type not in ("call", "put"):
        raise ValueError("payoff_type must be 'call' or 'put'")

    if expected_return is None:
        expected_return = rate
    if not math.isfinite(expected_return):
        raise ValueError("expected_return must be finite")

    dt = time / levels
    if volatility is not None:
        if volatility <= 0:
            raise ValueError("volatility must be positive")
        if up_factor is not None or down_factor is not None:
            raise ValueError("use either volatility or explicit up/down factors, not both")
        u = math.exp(volatility * math.sqrt(dt))
        d = 1.0 / u
    else:
        if up_factor is None or down_factor is None:
            raise ValueError(
                "provide volatility or both up_factor and down_factor"
            )
        u = up_factor
        d = down_factor

    if not math.isfinite(u) or not math.isfinite(d) or not 0 < d < u:
        raise ValueError("factors must be finite and satisfy 0 < down_factor < up_factor")

    growth = math.exp(rate * dt)
    if not d < growth < u:
        raise ValueError(
            "no-arbitrage requires down_factor < exp(rate * dt) < up_factor; "
            f"got {d:.6g} < {growth:.6g} < {u:.6g}"
        )
    probability = (growth - d) / (u - d)
    discount = math.exp(-rate * dt)

    expected_growth = math.exp(expected_return * dt)
    if not d < expected_growth < u:
        raise ValueError(
            "real-world probability requires "
            "down_factor < exp(expected_return * dt) < up_factor; "
            f"got {d:.6g} < {expected_growth:.6g} < {u:.6g}"
        )
    real_world_probability = (expected_growth - d) / (u - d)

    dividend_list = sorted(dividends or [], key=lambda dividend: dividend.time)
    for dividend in dividend_list:
        if not math.isfinite(dividend.amount) or dividend.amount < 0:
            raise ValueError("dividend amounts must be finite and nonnegative")
        if not math.isfinite(dividend.time) or not 0 < dividend.time <= time:
            raise ValueError("each dividend time must satisfy 0 < time <= option time")

    adjusted_spot = spot - sum(
        dividend.amount * math.exp(-rate * dividend.time)
        for dividend in dividend_list
    )
    if adjusted_spot <= 0:
        raise ValueError("discounted dividends must be less than the current spot")

    nodes: Dict[Tuple[int, int], TreeNode] = {}
    for level in range(levels + 1):
        current_time = level * dt
        dividend_value = remaining_dividend_value(
            current_time, dividend_list, rate
        )
        for up_moves in range(level + 1):
            volatile_stock = adjusted_spot * u**up_moves * d ** (level - up_moves)
            nodes[(level, up_moves)] = TreeNode(
                level=level,
                up_moves=up_moves,
                stock_price=volatile_stock + dividend_value,
            )

    for up_moves in range(levels + 1):
        node = nodes[(levels, up_moves)]
        node.option_value = intrinsic_value(node.stock_price, strike, payoff_type)

    for level in range(levels - 1, -1, -1):
        for up_moves in range(level + 1):
            node = nodes[(level, up_moves)]
            down_node = nodes[(level + 1, up_moves)]
            up_node = nodes[(level + 1, up_moves + 1)]
            node.continuation_value = discount * (
                probability * up_node.option_value
                + (1.0 - probability) * down_node.option_value
            )
            if exercise == "american":
                exercise_value = intrinsic_value(
                    node.stock_price, strike, payoff_type
                )
                node.option_value = max(node.continuation_value, exercise_value)
                node.early_exercise = exercise_value > node.continuation_value
            else:
                node.option_value = node.continuation_value

    return OptionTree(
        nodes=nodes,
        spot=spot,
        strike=strike,
        time=time,
        levels=levels,
        rate=rate,
        expected_return=expected_return,
        exercise=exercise,
        payoff_type=payoff_type,
        up_factor=u,
        down_factor=d,
        probability=probability,
        real_world_probability=real_world_probability,
        dt=dt,
        dividends=tuple(dividend_list),
    )


def build_networkx_graph(tree: OptionTree) -> nx.DiGraph:
    """Build a graph using only values already stored in the option tree."""
    graph = nx.DiGraph()
    for key, node in tree.nodes.items():
        graph.add_node(
            key,
            stock_price=node.stock_price,
            option_value=node.option_value,
            continuation_value=node.continuation_value,
            early_exercise=node.early_exercise,
        )

    for level in range(tree.levels):
        for up_moves in range(level + 1):
            graph.add_edge(
                (level, up_moves), (level + 1, up_moves), move="down"
            )
            graph.add_edge(
                (level, up_moves), (level + 1, up_moves + 1), move="up"
            )
    return graph


def draw_option_tree(
    tree: OptionTree,
    output_path: Optional[str] = None,
    show: bool = True,
    precision: int = 2,
):
    """Draw a valued option tree and optionally save it to an image file."""
    graph = build_networkx_graph(tree)
    positions = {
        (level, up_moves): (level, 2 * up_moves - level)
        for level, up_moves in graph.nodes()
    }

    width = max(10.0, 1.6 * (tree.levels + 1))
    height = max(6.0, 0.85 * (tree.levels + 1))
    figure, axis = plt.subplots(figsize=(width, height))
    nx.draw_networkx_edges(
        graph,
        positions,
        ax=axis,
        arrows=True,
        arrowsize=12,
        width=1.0,
        edge_color="#888888",
        node_size=0,
    )

    internal_nodes = [
        key
        for key in graph.nodes()
        if key[0] < tree.levels and not graph.nodes[key]["early_exercise"]
    ]
    terminal_nodes = [key for key in graph.nodes() if key[0] == tree.levels]
    exercise_nodes = [
        key for key in graph.nodes() if graph.nodes[key]["early_exercise"]
    ]
    node_size = max(650, 2300 - 110 * tree.levels)

    for node_keys, color in (
        (internal_nodes, "#cce5ff"),
        (terminal_nodes, "#eeeeee"),
        (exercise_nodes, "#ff9999"),
    ):
        nx.draw_networkx_nodes(
            graph,
            positions,
            nodelist=node_keys,
            node_color=color,
            edgecolors="#444444",
            linewidths=1.0,
            node_size=node_size,
            ax=axis,
        )

    labels = {
        key: (
            f"S={graph.nodes[key]['stock_price']:.{precision}f}\n"
            f"V={graph.nodes[key]['option_value']:.{precision}f}"
        )
        for key in graph.nodes()
    }
    font_size = max(5.0, 9.0 - 0.35 * max(0, tree.levels - 4))
    nx.draw_networkx_labels(
        graph, positions, labels=labels, font_size=font_size, ax=axis
    )

    dividend_text = ", ".join(
        f"\${dividend.amount:g} at {dividend.time:g}y"
        for dividend in tree.dividends
    ) or "none"
    axis.set_title(
        f"{tree.exercise.title()} {tree.payoff_type.title()} Binomial Tree\n"
        f"Spot={tree.spot:g}, Strike={tree.strike:g}, T={tree.time:g}y, "
        f"r={tree.rate:g}, mu={tree.expected_return:g}, "
        f"u={tree.up_factor:.4f}, d={tree.down_factor:.4f}\n"
        f"Dividends: {dividend_text} | Root option value: {tree.price:.{precision}f}"
    )
    axis.set_xlabel("Level (elapsed years)")
    axis.set_xticks(range(tree.levels + 1))
    axis.set_xticklabels(
        [f"{level}\n({level * tree.dt:.2f}y)" for level in range(tree.levels + 1)]
    )
    axis.set_yticks([])
    axis.margins(x=0.08, y=0.12)
    axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#cce5ff",
                markeredgecolor="#444444",
                markersize=10,
                label="Internal node",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#eeeeee",
                markeredgecolor="#444444",
                markersize=10,
                label="Terminal node",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor="#ff9999",
                markeredgecolor="#444444",
                markersize=10,
                label="Optimal early exercise",
            ),
        ],
        loc="upper left",
    )
    figure.tight_layout()

    if output_path:
        figure.savefig(output_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return figure, axis


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Value and visualize an option on a recombining binomial tree.",
        epilog=(
            "Example with two dividends:\n"
            "  python3 binomial_tree.py --spot 100 --strike 100 --time 1 "
            "--levels 4 --rate 0.05 --expected-return 0.08 --volatility 0.2 "
            "--dividend 2 0.25 --dividend 3 0.75 "
            "--exercise american --payoff put --output american_put.png"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--spot", type=float, required=True, help="current stock price")
    parser.add_argument("--strike", type=float, required=True, help="exercise price")
    parser.add_argument("--time", type=float, required=True, help="total time in years")
    parser.add_argument("--levels", type=int, required=True, help="number of tree levels")
    parser.add_argument(
        "--rate", type=float, required=True, help="continuously compounded annual rate"
    )
    parser.add_argument(
        "--expected-return",
        type=float,
        help="expected annual stock return for real-world probability; defaults to rate",
    )
    parser.add_argument(
        "--volatility", type=float, help="annual volatility; derives u and d"
    )
    parser.add_argument("--up-factor", type=float, help="explicit up factor u")
    parser.add_argument("--down-factor", type=float, help="explicit down factor d")
    parser.add_argument(
        "--exercise", choices=("european", "american"), required=True
    )
    parser.add_argument("--payoff", choices=("call", "put"), required=True)
    parser.add_argument(
        "--dividend",
        type=float,
        nargs=2,
        action="append",
        default=[],
        metavar=("AMOUNT", "TIME"),
        help="cash dividend amount and time in years; repeat for multiple dividends",
    )
    parser.add_argument("--output", help="save the figure instead of displaying it")
    return parser


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    dividends: List[Dividend] = [
        Dividend(amount=amount, time=time) for amount, time in args.dividend
    ]

    try:
        tree = calculate_option_tree(
            spot=args.spot,
            strike=args.strike,
            time=args.time,
            levels=args.levels,
            rate=args.rate,
            exercise=args.exercise,
            payoff_type=args.payoff,
            volatility=args.volatility,
            up_factor=args.up_factor,
            down_factor=args.down_factor,
            dividends=dividends,
            expected_return=args.expected_return,
        )
    except ValueError as error:
        parser.error(str(error))

    print(f"u: {tree.up_factor:.8f}")
    print(f"d: {tree.down_factor:.8f}")
    print(f"dt: {tree.dt:.8f}")
    print(f"Risk-neutral probability: {tree.probability:.8f}")
    print(f"Expected return: {tree.expected_return:.8f}")
    print(f"Real-world probability: {tree.real_world_probability:.8f}")
    for index, dividend in enumerate(tree.dividends, start=1):
        print(f"Dividend {index}: amount={dividend.amount:g}, time={dividend.time:g} years")
    print(f"Option price: {tree.price:.8f}")

    draw_option_tree(tree, output_path=args.output, show=args.output is None)
    if args.output:
        print(f"Figure saved to: {args.output}")


if __name__ == "__main__":
    main()
