"""
Dynasty Fantasy Football — Market Blend & Edge Finder
=====================================================
The model values raw projected production. The market (DynastyProcess
consensus) prices in things our simple model doesn't yet: format,
injury news, coaching changes, rookie hype, draft capital.

Two outputs:
  BLENDED VALUE   weighted average of model + market. This is your
                  'house' value — grounded in reality but with the
                  model's aging discipline baked in.

  EDGE           model_value - market_value (both on same scale).
                 Large positive  -> model thinks they're underpriced (BUY)
                 Large negative   -> model thinks they're overpriced (SELL)
                 This is where dynasty profit actually comes from.
"""

import polars as pl
import model as M
import data as D


def normalise_name(df, col):
    return df.with_columns(
        pl.col(col).str.to_lowercase()
        .str.replace_all(r"[.']", "")
        .str.replace_all(r"\s+(jr|sr|ii|iii|iv|v)$", "")
        .str.strip_chars()
        .alias("merge_name")
    )


def build_blended(model_weight=0.45, sf=False):
    """
    sf=False -> 1QB league values; sf=True -> superflex.
    model_weight: how much to trust our model vs the market (0-1).
    """
    out, curves, raw = M.build_valuations()
    mkt = D.load_market_values()

    val_col = "value_2qb" if sf else "value_1qb"
    mkt = normalise_name(mkt, "player").select(
        ["merge_name", "pos", "age", val_col]
    ).rename({val_col: "market_value", "age": "market_age"})

    out = normalise_name(out, "PlayerName")
    df = out.join(mkt, on="merge_name", how="inner")

    # rescale model values so the two scales are comparable:
    # anchor both to the same top-N average so the blend is fair
    top_model = df.sort("model_value", descending=True).head(30)["model_value"].mean()
    top_mkt   = df.sort("market_value", descending=True).head(30)["market_value"].mean()
    scale = top_mkt / top_model

    df = df.with_columns(
        (pl.col("model_value") * scale).round(0).alias("model_value_scaled")
    )
    df = df.with_columns([
        (model_weight * pl.col("model_value_scaled")
         + (1 - model_weight) * pl.col("market_value")).round(0).alias("blended_value"),
        (pl.col("model_value_scaled") - pl.col("market_value")).round(0).alias("edge"),
    ])
    return df.sort("blended_value", descending=True)


if __name__ == "__main__":
    df = build_blended(model_weight=0.45, sf=False)

    print("=== TOP 20 BLENDED (1QB) ===")
    print(df.select(["PlayerName", "position", "age",
                     "model_value_scaled", "market_value", "blended_value"]).head(20))

    print("\n=== BIGGEST 'BUY' SIGNALS (model >> market) ===")
    print(df.filter(pl.col("market_value") > 1500)  # ignore deep bench noise
          .sort("edge", descending=True)
          .select(["PlayerName", "position", "age", "model_value_scaled",
                   "market_value", "edge"]).head(12))

    print("\n=== BIGGEST 'SELL' SIGNALS (market >> model) ===")
    print(df.filter(pl.col("market_value") > 1500)
          .sort("edge")
          .select(["PlayerName", "position", "age", "model_value_scaled",
                   "market_value", "edge"]).head(12))
