"""
Dynasty Fantasy Football — Model
================================
Three stages:

  AGING CURVES   For each position, how does a player's fantasy production
                 change from one season to the next as a function of age?
                 We fit a smooth curve to historical year-over-year deltas.

  PROJECTION     Take a player's recent production (weighted toward most
                 recent), then walk it forward N seasons by applying the
                 age-appropriate multiplier each year.

  VALUATION      Discount projected future points back to today (future
                 production is less certain and less useful now), sum them,
                 and scale to a 0-10000 range comparable to market values.

This is intentionally transparent (no black-box ML yet) so every number
is explainable — which is what you want before layering complexity on top.
"""

import numpy as np
import polars as pl
from datetime import date
import data as D


# ----------------------------------------------------------------------
# 1. AGING CURVES
# ----------------------------------------------------------------------

def build_player_seasons_with_age(stats: pl.DataFrame, ids: pl.DataFrame) -> pl.DataFrame:
    """Attach age-at-season to every player-season using birthdate."""
    ids2 = ids.with_columns(
        pl.col("birthdate").str.strptime(pl.Date, "%Y-%m-%d", strict=False)
    ).select(["merge_name", "birthdate", "draft_year", "draft_round", "draft_ovr"])

    # normalise names for joining (lowercase, strip punctuation/suffixes)
    def norm(col):
        return (pl.col(col).str.to_lowercase()
                .str.replace_all(r"[.']", "")
                .str.replace_all(r"\s+(jr|sr|ii|iii|iv|v)$", "")
                .str.strip_chars())

    stats = stats.with_columns(norm("PlayerName").alias("merge_name"))
    ids2  = ids2.with_columns(norm("merge_name").alias("merge_name"))

    df = stats.join(ids2, on="merge_name", how="left")
    # age during that season (use Sept 1 of the season year as reference)
    df = df.with_columns([
        (pl.lit(None)).alias("_tmp")  # placeholder to keep chain readable
    ]).drop("_tmp")

    df = df.with_columns(
        pl.when(pl.col("birthdate").is_not_null())
        .then(
            (pl.col("season").cast(pl.Int32) - pl.col("birthdate").dt.year())
            - (pl.col("birthdate").dt.month() > 9).cast(pl.Int32)
        )
        .otherwise(None)
        .alias("age")
    )
    return df


def fit_aging_curves(player_seasons: pl.DataFrame, min_points=20.0):
    """
    For each position, compute the median year-over-year retention ratio
    (next-year points / this-year points) at each age, then smooth it.

    Returns dict: position -> function(age) -> multiplier
    """
    ps = player_seasons.filter(
        pl.col("age").is_not_null() & (pl.col("TotalPoints") >= min_points)
    ).sort(["PlayerId", "season"])

    # next-season points for same player
    ps = ps.with_columns([
        pl.col("TotalPoints").shift(-1).over("PlayerId").alias("next_points"),
        pl.col("season").shift(-1).over("PlayerId").alias("next_season"),
    ])
    # only keep consecutive seasons
    ps = ps.filter(
        (pl.col("next_season") - pl.col("season") == 1) &
        pl.col("next_points").is_not_null()
    )
    ps = ps.with_columns(
        (pl.col("next_points") / pl.col("TotalPoints")).alias("retention")
    ).filter(pl.col("retention") < 3.0)  # clip absurd breakout ratios

    curves = {}
    raw = {}
    for pos in D.POSITIONS:
        sub = ps.filter(pl.col("position") == pos)
        # median retention by integer age
        by_age = (sub.group_by("age")
                  .agg([pl.col("retention").median().alias("ret"),
                        pl.len().alias("n")])
                  .filter(pl.col("n") >= 5)
                  .sort("age"))
        ages = by_age["age"].to_numpy().astype(float)
        rets = by_age["ret"].to_numpy().astype(float)
        raw[pos] = (ages, rets, by_age["n"].to_numpy())
        if len(ages) >= 4:
            # smooth with a low-order polynomial in age
            coef = np.polyfit(ages, rets, deg=2)
            curves[pos] = (coef, ages.min(), ages.max())
        else:
            curves[pos] = (np.array([0, 0, 1.0]), 20, 35)
    return curves, raw


def retention(curves, pos, age):
    """Multiplier applied to this year's points to estimate next year's."""
    coef, amin, amax = curves[pos]
    a = float(np.clip(age, amin, amax))
    m = float(np.polyval(coef, a))
    return float(np.clip(m, 0.55, 1.35))  # sane bounds


# ----------------------------------------------------------------------
# 2. PROJECTION ENGINE
# ----------------------------------------------------------------------

def baseline_points(player_seasons: pl.DataFrame) -> pl.DataFrame:
    """
    Most-recent-season baseline, lightly weighted with prior year if present.
    Weight 0.7 latest / 0.3 prior to damp single-season noise.
    """
    latest_year = player_seasons["season"].max()
    recent = player_seasons.filter(pl.col("season") >= latest_year - 1)
    recent = recent.sort(["PlayerId", "season"])
    agg = (recent.group_by(["PlayerId", "PlayerName", "position"])
           .agg([
               pl.col("TotalPoints").last().alias("pts_latest"),
               pl.col("TotalPoints").first().alias("pts_prior"),
               pl.col("age").last().alias("age"),
               pl.len().alias("n_seasons"),
           ]))
    agg = agg.with_columns(
        pl.when(pl.col("n_seasons") > 1)
        .then(0.7 * pl.col("pts_latest") + 0.3 * pl.col("pts_prior"))
        .otherwise(pl.col("pts_latest"))
        .alias("baseline")
    )
    return agg


def project(curves, baseline_row, horizon=3):
    """Walk a baseline forward `horizon` seasons applying aging multipliers."""
    pts = baseline_row["baseline"]
    age = baseline_row["age"]
    pos = baseline_row["position"]
    if pts is None or age is None:
        return None
    proj = []
    cur = pts
    a = age
    for h in range(horizon):
        m = retention(curves, pos, a)
        cur = cur * m
        proj.append(cur)
        a += 1
    return proj


# ----------------------------------------------------------------------
# 3. VALUATION
# ----------------------------------------------------------------------

def value_player(curves, baseline_row, horizon=4, discount=0.82):
    """
    Dynasty value = discounted sum of projected future points.
    discount per year reflects time-value + uncertainty (lower = more
    'win-now' weighting; higher = more patient / future-weighted).
    """
    proj = project(curves, baseline_row, horizon=horizon)
    if proj is None:
        return None
    # include current-year baseline as year 0 (full weight)
    stream = [baseline_row["baseline"]] + proj
    val = sum(p * (discount ** i) for i, p in enumerate(stream))
    return val


def build_valuations(horizon=4, discount=0.82):
    stats = D.load_seasonal_stats()
    ids = D.load_ids()
    ps = build_player_seasons_with_age(stats, ids)
    curves, raw = fit_aging_curves(ps)

    base = baseline_points(ps).filter(
        pl.col("baseline").is_not_null() & pl.col("age").is_not_null()
    )

    rows = []
    for r in base.iter_rows(named=True):
        v = value_player(curves, r, horizon, discount)
        if v is not None:
            rows.append({**r, "model_value_raw": v})

    out = pl.DataFrame(rows)
    # scale to 0-10000 like market values, per overall (not per position)
    mx = out["model_value_raw"].max()
    out = out.with_columns(
        (pl.col("model_value_raw") / mx * 10000).round(0).alias("model_value")
    ).sort("model_value", descending=True)
    return out, curves, raw


if __name__ == "__main__":
    out, curves, raw = build_valuations()
    print("=== AGING CURVE SUMMARY (retention multiplier by age) ===")
    for pos in D.POSITIONS:
        print(f"\n{pos}:  ", end="")
        for a in [22, 24, 26, 28, 30, 32]:
            print(f"age{a}={retention(curves,pos,a):.2f}", end="  ")
    print("\n\n=== TOP 25 BY MODEL VALUE ===")
    print(out.select(["PlayerName", "position", "age", "baseline", "model_value"]).head(25))
