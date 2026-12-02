# Binomial Option Pricing

A Python command-line tool for pricing and visualizing European and American call and put options with a recombining binomial tree. It calculates every stock price and option value before constructing a NetworkX graph and drawing it with Matplotlib.

## Features

- European or American exercise
- Call or put payoffs
- User-specified time to maturity and number of tree levels
- Up/down factors derived from volatility or supplied directly
- Multiple fixed cash dividends at different times
- Risk-neutral and real-world up probabilities
- Node labels for stock price and option value
- Highlighting of optimal American early-exercise nodes
- Interactive display or image export

## Requirements

- Python 3.9 or newer
- NetworkX
- Matplotlib

Install the packages with:

```bash
python3 -m pip install networkx matplotlib
```

## Quick start

```bash
python3 binomial_tree.py \
  --spot 100 \
  --strike 100 \
  --time 1 \
  --levels 4 \
  --rate 0.05 \
  --expected-return 0.08 \
  --volatility 0.2 \
  --dividend 2 0.25 \
  --dividend 3 0.75 \
  --exercise american \
  --payoff put \
  --output american_put.png
```

This example values an American put with two dividends: $2 per share after 0.25 years and $3 per share after 0.75 years. It prints the option price and model parameters and saves the tree to `american_put.png`.

Omit `--output` to display the figure interactively instead of saving it.

## Inputs

All times are measured in years from the valuation date. Rates, expected return, and volatility are decimals, so `0.05` means 5%.

- `--spot`: current stock price
- `--strike`: option exercise price
- `--time`: total time to maturity in years
- `--levels`: number of tree steps; a tree with `N` levels has `N + 1` time columns
- `--rate`: continuously compounded annual risk-free rate
- `--expected-return`: expected annual stock return used only for the real-world up probability; defaults to `--rate`
- `--exercise`: `european` or `american`
- `--payoff`: `call` or `put`
- `--dividend AMOUNT TIME`: fixed cash dividend per share and its time in years; repeat for multiple dividends
- `--output`: output image path, such as `tree.png`

Choose exactly one method for the stock-price factors:

1. `--volatility 0.32` derives the factors from annual volatility.
2. `--up-factor 1.15 --down-factor 0.9` supplies both factors directly.

For example, this uses explicit factors and no dividends:

```bash
python3 binomial_tree.py \
  --spot 100 --strike 105 --time 0.5 --levels 3 --rate 0.03 \
  --up-factor 1.15 --down-factor 0.9 \
  --exercise european --payoff call
```

## Model

For total time `T`, `N` levels, and step length `dt = T/N`, volatility-derived factors are:

```text
u = exp(volatility * sqrt(dt))
d = 1 / u
```

The risk-neutral up probability and one-step discount factor are:

```text
p = (exp(rate * dt) - d) / (u - d)
discount = exp(-rate * dt)
```

The input factors must satisfy `d < exp(rate * dt) < u`.

Terminal option values are intrinsic values. Earlier European values are discounted expected values. Earlier American values are the greater of the discounted continuation value and immediate exercise value.

### Fixed cash dividends

The program accepts fixed currency amounts per share, not proportional dividend yields. It uses a prepaid-forward adjustment to retain a recombining tree:

1. Discount all dividends to time zero and subtract their total present value from the current stock price.
2. Build the multiplicative tree on this dividend-adjusted stock component.
3. At each node, add back the present value of dividends whose ex-dividend times are still in the future.

Every dividend time must be greater than zero and no later than the option maturity. The present value of all dividends must be less than the current stock price.

### Expected return versus option pricing

The expected return `mu` determines the real-world up probability:

```text
p_real = (exp(mu * dt) - d) / (u - d)
```

It does not determine option prices. Option valuation remains risk-neutral and uses `rate`. If `--expected-return` is omitted, it defaults to `rate`, so the reported real-world and risk-neutral probabilities are equal.

## Included three-step American put example

The included `american_put_3_step.png` shows an American put with:

- Current stock price: $52
- Exercise price: $68
- Maturity: 12 months
- Risk-free rate: 4%, continuously compounded
- Volatility: 32%
- Three tree levels
- Dividends: 2% of the current stock price after five months and 1% after eleven months
- A later 1.95% dividend at 17 months is excluded because it occurs after maturity

The two included dividends are therefore $1.04 and $0.52 per share. Reproduce the figure with:

```bash
python3 binomial_tree.py \
  --spot 52 --strike 68 --time 1 --levels 3 \
  --rate 0.04 --volatility 0.32 \
  --dividend 1.04 0.4166666666666667 \
  --dividend 0.52 0.9166666666666667 \
  --exercise american --payoff put \
  --output american_put_3_step.png
```

The resulting option price is approximately **$17.389058**. Red nodes indicate optimal early exercise.

## Python API

Valuation, graph construction, and drawing are separate functions:

```python
from binomial_tree import (
    Dividend,
    build_networkx_graph,
    calculate_option_tree,
    draw_option_tree,
)

tree = calculate_option_tree(
    spot=100,
    strike=100,
    time=1,
    levels=4,
    rate=0.05,
    expected_return=0.08,
    exercise="american",
    payoff_type="put",
    volatility=0.2,
    dividends=[Dividend(amount=2, time=0.25), Dividend(amount=3, time=0.75)],
)

print(tree.price)
print(tree.probability)
print(tree.real_world_probability)

graph = build_networkx_graph(tree)
print(graph.nodes[(0, 0)])

draw_option_tree(tree, output_path="american_put.png", show=False)
```

Each graph node is identified by `(level, up_moves)` and contains `stock_price`, `option_value`, `continuation_value`, and `early_exercise` attributes.
