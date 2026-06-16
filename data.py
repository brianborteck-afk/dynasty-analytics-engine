"""
Dynasty Fantasy Football — Data Layer
=====================================
Pulls and assembles the raw inputs the model needs:
  1. Historical seasonal fantasy production (2015-2024, QB/RB/WR/TE)
  2. A player-ID crosswalk with birthdates + draft capital
  3. Current market-consensus dynasty values (DynastyProcess scrape)

All sources are free / CC-BY-SA via the nflverse + DynastyProcess ecosystems.
"""

import polars as pl

STATS_BASE = "https://raw.githubusercontent.com/hvpkod/NFL-Data/main/NFL-data-Players"
DP_VALUES  = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/values-players.csv"
DP_IDS     = "https://raw.githubusercontent.com/dynastyprocess/data/master/files/db_playerids.csv"

POSITIONS = ["QB", "RB", "WR", "TE"]
SEASONS   = list(range(2015, 2025))

# Opportunity columns we care about, harmonised across positions.
# Different position files share most columns; we keep the union and fill nulls.
KEEP = [
    "PlayerName", "PlayerId", "Pos", "Team", "TotalPoints", "Rank",
    "Targets", "TargetsReceptions", "Touches", "TouchCarries",
    "RushingYDS", "ReceivingYDS", "ReceivingRec", "PassingYDS",
    "RzTarget", "RzTouch",
]


def load_seasonal_stats() -> pl.DataFrame:
    """Stack every position-season into one tidy frame with a `season` column."""
    frames = []
    for yr in SEASONS:
        for pos in POSITIONS:
            url = f"{STATS_BASE}/{yr}/{pos}_season.csv"
            try:
                df = pl.read_csv(url, infer_schema_length=3000, ignore_errors=True)
            except Exception:
                continue
            # keep only columns that exist in this file
            cols = [c for c in KEEP if c in df.columns]
            df = df.select(cols).with_columns(
                pl.lit(yr).alias("season"),
                pl.lit(pos).alias("position"),
            )
            # ensure every KEEP col exists (fill missing with null) for clean concat
            for c in KEEP:
                if c not in df.columns:
                    df = df.with_columns(pl.lit(None).alias(c))
            frames.append(df.select(KEEP + ["season", "position"]))
    out = pl.concat(frames, how="vertical_relaxed")
    # numeric coercion
    num = ["TotalPoints", "Targets", "Touches", "TouchCarries",
           "RushingYDS", "ReceivingYDS", "ReceivingRec", "PassingYDS",
           "RzTarget", "RzTouch", "Rank"]
    for c in num:
        if c in out.columns:
            out = out.with_columns(pl.col(c).cast(pl.Float64, strict=False))
    return out


def load_ids() -> pl.DataFrame:
    """Player crosswalk: name -> birthdate, draft capital, fantasypros id."""
    ids = pl.read_csv(DP_IDS, infer_schema_length=0)  # all-string, parse what we need
    keep = ["name", "merge_name", "position", "birthdate",
            "draft_year", "draft_round", "draft_pick", "draft_ovr", "fantasypros_id"]
    keep = [c for c in keep if c in ids.columns]
    ids = ids.select(keep)
    return ids


def load_market_values() -> pl.DataFrame:
    """Current DynastyProcess consensus values (1QB + superflex)."""
    dp = pl.read_csv(DP_VALUES, infer_schema_length=3000, ignore_errors=True)
    dp = dp.with_columns([
        pl.col("age").cast(pl.Float64, strict=False),
        pl.col("value_1qb").cast(pl.Float64, strict=False),
        pl.col("value_2qb").cast(pl.Float64, strict=False),
    ])
    return dp


if __name__ == "__main__":
    s = load_seasonal_stats()
    print("Seasonal stats:", s.shape)
    print(s.group_by("season", "position").len().sort("season", "position").head(8))
    print("\nMarket values:", load_market_values().shape)
    print("IDs:", load_ids().shape)
