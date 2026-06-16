# Dynasty Analytics Engine

A CLI agent that reasons over your real dynasty fantasy football league. Not trivia in a prompt — it pulls live rosters from the Sleeper API, values players with a transparent actuarial model, blends model output against DynastyProcess market consensus, and exposes both through a Claude-powered tool-use loop so you can ask natural-language questions and get answers grounded in your actual data.

## Problem

Most dynasty tools give you someone else's rankings or a black-box score. Neither tells you:

- Whether a player on **your** roster is mispriced relative to your specific league format
- Whether a trade you're evaluating is a value win or a loss disguised by narrative
- Where the market is wrong and **why** — what the aging curve says vs. what the consensus prices in

This engine surfaces those edges explicitly: `edge = model_value − market_value`. Positive means the market is underpricing a player relative to projected production. Negative means you're holding hype.

## Architecture

```
data.py       → pulls and normalizes 10 seasons of NFL stats + player crosswalk + market values
model.py      → aging curves → multi-season projections → discounted dynasty valuations
blend.py      → anchored rescaling + weighted model/market blend + edge scoring
sleeper.py    → read-only Sleeper API connector → live rosters, league settings, player IDs
agent.py      → Anthropic tool-use loop → natural-language Q&A over your real league
```

Each layer is independently runnable (`python data.py`, `python model.py`, etc.) and produces interpretable output. No black boxes.

## Valuation Model

### Stage 1 — Aging Curves (`model.py`)

For each position (QB/RB/WR/TE), we compute the **median year-over-year retention ratio** (next_season_points / this_season_points) at each integer age across 2015–2024 player-seasons, then fit a degree-2 polynomial to smooth it:

```python
coef = np.polyfit(ages, median_retention_by_age, deg=2)
```

Retention is clipped to [0.55, 1.35] to bound absurd breakout seasons. Minimum 5 player-seasons per age bucket required to contribute.

### Stage 2 — Projection

Baseline is a recency-weighted average of the player's last two seasons (0.7 × latest + 0.3 × prior). We then walk the baseline forward `horizon` seasons by applying the age-appropriate retention multiplier each step:

```
projected[t+1] = projected[t] × retention(position, age + t)
```

### Stage 3 — Valuation

Dynasty value = discounted present value of the projected production stream:

```
value = Σ projected[t] × discount^t    (t = 0 … horizon)
```

Default: `horizon=4`, `discount=0.82`. Lower discount = more win-now weighting. Values are scaled to 0–10000 to match DynastyProcess market value units.

### Blend (`blend.py`)

Model and market values are on different absolute scales (model is fantasy-points-based; market is an arbitrary index). We anchor both to the same top-30 average before blending:

```python
scale = top30_market_avg / top30_model_avg
blended = model_weight * (model * scale) + (1 - model_weight) * market
edge    = (model * scale) - market
```

Default `model_weight=0.45`. The edge signal is where the trade value lives: large positive edge = market is sleeping on a player; large negative = market is pricing in narrative the model doesn't see.

## Data Sources

| Source | What we use | License |
|--------|------------|---------|
| [hvpkod/NFL-Data](https://github.com/hvpkod/NFL-Data) | Per-season fantasy stats (2015–2024), all skill positions | Public |
| [dynastyprocess/data](https://github.com/dynastyprocess/data) | Market consensus values (1QB + 2QB/SF), player ID crosswalk with birthdates + draft capital | CC-BY-SA |
| [Sleeper API](https://docs.sleeper.com) | Live league rosters, scoring settings, player dictionary | Free, no auth required |

All data is fetched at runtime from public URLs. The Sleeper player dictionary (~5MB) is cached locally for 24 hours (`players_nfl.json`).

## Agent Tools

The agent (`agent.py`) exposes five tools to Claude via the Anthropic tool-use API. Claude decides which to call based on your question:

| Tool | What it does |
|------|-------------|
| `get_my_roster()` | Live roster from Sleeper: name, position, team, age |
| `get_league_rosters()` | All 16 teams resolved to owner names + full player lists |
| `value_player(name)` | Blended value, model value, market value, edge signal for any player |
| `evaluate_trade(give, get)` | Per-player value breakdown for both sides + WIN/LOSE/ROUGHLY FAIR verdict |
| `find_buy_low_sell_high()` | Roster scan: top 5 buy signals (model >> market) + top 5 sell signals |

The loop runs until `stop_reason == "end_turn"`. Claude may call multiple tools in sequence to answer a single question (e.g., fetching your roster then valuing each relevant player before giving a trade recommendation).

## Sleeper Connector

`sleeper.py` is a zero-dependency connector (stdlib only: `urllib.request`, `json`) that handles:

- League settings extraction (PPR, SF/1QB, TE premium via `bonus_rec_te` field)
- Roster resolution: tries `owner_id` match first; falls back to a configured `MY_ROSTER_ID` for pre-draft seasons where Sleeper hasn't linked new owners yet
- Player name joins against the Sleeper player dictionary (player IDs → human-readable)
- Local cache with configurable TTL

## Tech Stack

| Layer | Library |
|-------|---------|
| Data manipulation | [Polars](https://pola.rs) |
| Numeric / curve fitting | NumPy (`np.polyfit`) |
| ML utilities | scikit-learn (imported, available for extension) |
| LLM + tool-use | [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python) |
| Sleeper API client | stdlib only (`urllib.request`) |

Python 3.10+ required (uses `match`-compatible typing; `list[dict]` annotations).

## Setup

```bash
# 1. Install dependencies (Anaconda or any Python 3.10+ env)
pip install polars numpy scikit-learn anthropic

# 2. Add your Anthropic API key
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# 3. Verify the Sleeper connector resolves your league
python sleeper.py

# 4. Run the agent
python agent.py
```

The agent loads valuation data on startup (~10s first run, faster on repeat since stats are fetched from GitHub raw URLs). Then it's a REPL: type a question, get a reasoned answer backed by live data.

## Configuration

`sleeper.py` has three constants to configure for your league:

```python
LEAGUE_ID    = "your-sleeper-league-id"
MY_USERNAME  = "your-sleeper-username"
MY_ROSTER_ID = None   # set to your roster_id if owner_id isn't linked yet (pre-draft)
```

To find your league ID: open your league in the Sleeper app → Settings → the ID is in the URL.

`blend.py` accepts:
- `model_weight` (default 0.45): higher = trust the aging model more over market consensus
- `sf=True/False`: switches between 2QB (superflex) and 1QB market values

## Known Gaps / Roadmap

The model is intentionally simple so every number is explainable. Current gaps:

1. **TEP not in model** — TE premium (+1.0 rec bonus) inflates TE value in your scoring but the projection model uses raw fantasy points agnostic to format. Fix: reweight TE receiving stats before projecting.
2. **Superflex scarcity not priced** — the model doesn't add a QB scarcity premium. `sf=True` in the blend switches to the 2QB market values column, which partially compensates.
3. **No persistence** — the agent has no memory of prior sessions, past trades, or injury context. The data layer is stateless.
4. **No news/injury signal** — projections are based purely on historical production + aging curves.

## Example Output

```
You: Which players on my roster should I sell high?

Agent: [calls get_my_roster, find_buy_low_sell_high]

Sell signals on your roster (market >> model):

  Bijan Robinson  RB  age 22  model=7,945  market=8,013  edge=-68   → HOLD (gap is thin)

Buy signals — market is sleeping on these:

  Xavier Worthy   WR  age 21  model=4,774  market=805    edge=+3,969 → BUY
  Tua Tagovailoa  QB  age 26  model=4,565  market=864    edge=+3,701 → BUY
  Bryce Young     QB  age 23  model=4,596  market=1,183  edge=+3,413 → BUY
```

## License

MIT
