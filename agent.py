"""
Dynasty Fantasy Football Co-Manager Agent
==========================================
CLI tool-use loop: ask questions about your real roster, get reasoned answers.

Usage:
    python agent.py

Requires:
    ANTHROPIC_API_KEY environment variable
"""

import json
import os
import sys

# Fix Windows console encoding so Unicode player names don't crash output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import anthropic
import polars as pl

import sleeper
import blend as B


def _load_dotenv():
    """Load a .env file from the script's directory if present."""
    for candidate in [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"),
        os.path.join(os.getcwd(), ".env"),
    ]:
        if not os.path.exists(candidate):
            continue
        with open(candidate, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and not os.environ.get(key):
                    os.environ[key] = val
        break


_load_dotenv()

# ---------------------------------------------------------------------------
# Startup: load valuation data once (takes ~10s, cached for the session)
# ---------------------------------------------------------------------------

print("Loading valuation data... ", end="", flush=True)
_blended: pl.DataFrame = B.build_blended(model_weight=0.45, sf=True)
print("done.")


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def _resolve_player(name: str) -> dict | None:
    """Case-insensitive partial match against the blended DataFrame."""
    needle = name.lower().strip()
    # try exact merge_name first, then partial
    exact = _blended.filter(pl.col("merge_name") == needle)
    if len(exact) > 0:
        return exact.row(0, named=True)
    partial = _blended.filter(pl.col("merge_name").str.contains(needle))
    if len(partial) > 0:
        return partial.row(0, named=True)
    # fall back: check PlayerName column directly
    partial2 = _blended.filter(
        pl.col("PlayerName").str.to_lowercase().str.contains(needle)
    )
    if len(partial2) > 0:
        return partial2.row(0, named=True)
    return None


def tool_get_my_roster() -> dict:
    return sleeper.my_roster()


def tool_get_league_rosters() -> list[dict]:
    users = sleeper.get_users()
    rosters = sleeper.get_rosters()
    players_dict = sleeper.get_players()

    uid_to_name = {u["user_id"]: u.get("display_name", "Unknown") for u in users}

    result = []
    for r in sorted(rosters, key=lambda x: x.get("roster_id", 0)):
        owner_id = r.get("owner_id")
        owner_name = uid_to_name.get(owner_id, f"roster_{r.get('roster_id')}")
        pids = r.get("players") or []
        team_players = []
        for pid in pids:
            p = players_dict.get(pid, {})
            team_players.append({
                "name": p.get("full_name") or f'{p.get("first_name","")} {p.get("last_name","")}'.strip(),
                "position": p.get("position"),
                "age": p.get("age"),
                "team": p.get("team"),
            })
        result.append({
            "roster_id": r.get("roster_id"),
            "owner": owner_name,
            "player_count": len(pids),
            "players": team_players,
        })
    return result


def tool_value_player(name: str) -> dict:
    row = _resolve_player(name)
    if row is None:
        return {"error": f"Player '{name}' not found in valuation database"}
    return {
        "name": row.get("PlayerName"),
        "position": row.get("position"),
        "age": row.get("age"),
        "blended_value": row.get("blended_value"),
        "model_value": row.get("model_value_scaled"),
        "market_value": row.get("market_value"),
        "edge": row.get("edge"),
        "edge_signal": "BUY (model >> market)" if (row.get("edge") or 0) > 200
                       else "SELL (market >> model)" if (row.get("edge") or 0) < -200
                       else "HOLD (fairly priced)",
    }


def tool_evaluate_trade(give: list[str], get: list[str]) -> dict:
    def side_values(names):
        results = []
        total = 0
        for n in names:
            v = tool_value_player(n)
            results.append(v)
            if "error" not in v:
                total += v.get("blended_value") or 0
        return results, round(total)

    give_details, give_total = side_values(give)
    get_details, get_total = side_values(get)
    delta = get_total - give_total

    return {
        "you_give": give_details,
        "you_give_total": give_total,
        "you_get": get_details,
        "you_get_total": get_total,
        "delta": delta,
        "verdict": "WIN" if delta > 300 else "LOSE" if delta < -300 else "ROUGHLY FAIR",
    }


def tool_find_buy_low_sell_high() -> dict:
    roster = sleeper.my_roster()
    if "error" in roster:
        return roster

    roster_names = [p["name"].lower() for p in roster["players"]]

    rows = []
    for name in roster_names:
        row = _resolve_player(name)
        if row and row.get("market_value", 0) and row.get("market_value", 0) > 500:
            rows.append(row)

    if not rows:
        return {"error": "No roster players found in valuation database"}

    df = pl.DataFrame(rows)

    buys = (df.sort("edge", descending=True)
            .head(5)
            .select(["PlayerName", "position", "age", "model_value_scaled",
                     "market_value", "edge"]))

    sells = (df.sort("edge")
             .head(5)
             .select(["PlayerName", "position", "age", "model_value_scaled",
                      "market_value", "edge"]))

    return {
        "buy_signals": buys.to_dicts(),
        "sell_signals": sells.to_dicts(),
        "note": "Positive edge = model values higher than market (underpriced). Negative = overpriced.",
    }


# ---------------------------------------------------------------------------
# Tool registry (Anthropic tool_use format)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "get_my_roster",
        "description": (
            "Returns the user's current dynasty roster: all players with name, "
            "position, NFL team, and age."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_league_rosters",
        "description": (
            "Returns every team in the league with their owner's display name "
            "and full player list. Use to compare rosters or find trade targets."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "value_player",
        "description": (
            "Look up a player's dynasty value. Returns blended value (model + market), "
            "raw model value, market consensus value, and an edge signal (BUY/SELL/HOLD). "
            "Uses superflex (2QB) values since this is a superflex league."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Player's full or partial name, e.g. 'Bijan Robinson' or 'bijan'",
                }
            },
            "required": ["name"],
        },
    },
    {
        "name": "evaluate_trade",
        "description": (
            "Evaluate a proposed trade. Sums blended values for each side, "
            "shows per-player breakdown, and gives a WIN/LOSE/ROUGHLY FAIR verdict. "
            "Recommendations are drafted for the user's review — never auto-executed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "give": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Players you would give away",
                },
                "get": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Players you would receive",
                },
            },
            "required": ["give", "get"],
        },
    },
    {
        "name": "find_buy_low_sell_high",
        "description": (
            "Scans the user's roster for buy-low and sell-high candidates: "
            "players where the valuation model disagrees most with market consensus. "
            "Returns top 5 buy signals (model >> market) and top 5 sell signals "
            "(market >> model) from the user's own roster."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]

TOOL_DISPATCH = {
    "get_my_roster": lambda args: tool_get_my_roster(),
    "get_league_rosters": lambda args: tool_get_league_rosters(),
    "value_player": lambda args: tool_value_player(args["name"]),
    "evaluate_trade": lambda args: tool_evaluate_trade(args["give"], args["get"]),
    "find_buy_low_sell_high": lambda args: tool_find_buy_low_sell_high(),
}

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM = """You are a dynasty fantasy football co-manager for a specific league.

League details:
- Name: The not-so-High-Rollers Club ($200)
- Format: 16-team, Superflex (1 SUPER_FLEX slot), PPR (1.0 rec), TE Premium (+1.0 bonus per TE reception)
- Roster spots: QB, RB, RB, WR, WR, TE, FLEX, FLEX, FLEX, SUPER_FLEX + 15 bench
- Season: 2026 (pre-draft / offseason)
- User: Bsb2828 (roster 9)

Valuation system:
- Values are on a 0-10000 scale (comparable to DynastyProcess consensus)
- "blended_value" = 45% model + 55% market consensus, using superflex (2QB) values
- "edge" = model_value - market_value: positive = model thinks player is underpriced (BUY signal), negative = overpriced (SELL signal)
- The valuation model does NOT yet fully account for TEP or superflex scarcity — QB values may be slightly undervalued in 2QB context

Guidelines:
- Always use tools to get real data before making recommendations
- Draft recommendations for the user's review; never claim to execute anything
- Be specific: cite values and edge numbers when giving trade or roster advice
- When evaluating trades, note both value delta AND age/positional impact (win-now vs rebuild)
- Keep answers concise but complete — the user wants actionable insight, not essays"""

# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ERROR: ANTHROPIC_API_KEY environment variable not set.")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=api_key)
    messages = []

    print("\nDynasty Co-Manager ready. Type your question (or 'quit' to exit).\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if user_input.lower() in ("quit", "exit", "q"):
            print("Exiting.")
            break
        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # Tool-use loop: keep going until Claude returns end_turn
        while True:
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=4096,
                system=SYSTEM,
                tools=TOOLS,
                messages=messages,
            )

            # Collect any text blocks to print
            text_parts = [b.text for b in response.content if b.type == "text"]
            tool_uses = [b for b in response.content if b.type == "tool_use"]

            if response.stop_reason == "end_turn" or not tool_uses:
                # Final answer
                if text_parts:
                    print(f"\nAgent: {' '.join(text_parts)}\n")
                break

            # Append assistant turn
            messages.append({"role": "assistant", "content": response.content})

            # Execute each tool and collect results
            tool_results = []
            for tu in tool_uses:
                fn = TOOL_DISPATCH.get(tu.name)
                if fn is None:
                    result = {"error": f"Unknown tool: {tu.name}"}
                else:
                    try:
                        result = fn(tu.input)
                    except Exception as e:
                        result = {"error": str(e)}

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": json.dumps(result),
                })

            messages.append({"role": "user", "content": tool_results})
            # loop: send tool results back to Claude


if __name__ == "__main__":
    run()
