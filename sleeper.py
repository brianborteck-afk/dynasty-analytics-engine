"""
Dynasty Agent — Sleeper Connector (read-only, no auth)
======================================================
Fetches live league state from the Sleeper API and joins it to the
player dictionary so the rest of the agent works with names/ages/positions
instead of opaque player IDs.

API surface (all GET, no key required):
  /v1/league/{id}              -> settings, scoring, roster_positions
  /v1/league/{id}/rosters      -> each team's player_ids + starters
  /v1/league/{id}/users        -> owner_id -> display_name
  /v1/players/nfl              -> full player dict (LARGE; cache locally)

NOTE: this file is a scaffold. It was written outside Claude's sandbox
(which can't reach api.sleeper.app), so run it once on your machine to
confirm the league resolves, then let Claude Code extend it.
"""

import json
import os
import time
import urllib.request

BASE = "https://api.sleeper.app/v1"
LEAGUE_ID = "1312065167839756288"   # The not-so-High-Rollers Club ($200)
MY_USERNAME = "Bsb2828"
MY_ROSTER_ID = 9   # pre-draft 2026: owner_id not yet linked; roster 9 confirmed by user
PLAYER_CACHE = "players_nfl.json"
PLAYER_CACHE_MAX_AGE = 60 * 60 * 24  # refresh daily


def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "dynasty-agent/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def get_league(league_id=LEAGUE_ID):
    return _get(f"{BASE}/league/{league_id}")


def get_rosters(league_id=LEAGUE_ID):
    return _get(f"{BASE}/league/{league_id}/rosters")


def get_users(league_id=LEAGUE_ID):
    return _get(f"{BASE}/league/{league_id}/users")


def get_players():
    """Full NFL player dict, cached locally because it's a big payload."""
    if os.path.exists(PLAYER_CACHE):
        age = time.time() - os.path.getmtime(PLAYER_CACHE)
        if age < PLAYER_CACHE_MAX_AGE:
            with open(PLAYER_CACHE) as f:
                return json.load(f)
    players = _get(f"{BASE}/players/nfl")
    with open(PLAYER_CACHE, "w") as f:
        json.dump(players, f)
    return players


def league_settings_summary(league=None):
    """Extract the settings the valuation engine cares about (SF, PPR, TEP)."""
    league = league or get_league()
    sc = league.get("scoring_settings", {})
    rp = league.get("roster_positions", [])
    return {
        "name": league.get("name"),
        "season": league.get("season"),
        "status": league.get("status"),
        "teams": league.get("total_rosters"),
        "superflex": rp.count("SUPER_FLEX") > 0 or rp.count("QB") > 1,
        "ppr": sc.get("rec", 0),
        "te_premium": sc.get("bonus_rec_te", sc.get("rec_te", 0)),
        "roster_positions": rp,
    }


def my_roster(league_id=LEAGUE_ID, username=MY_USERNAME, roster_id=MY_ROSTER_ID):
    """Resolve my team's roster to player names + positions.

    Tries owner_id match first; falls back to roster_id for pre-draft seasons
    where Sleeper hasn't linked new owners to their rosters yet.
    """
    rosters = get_rosters(league_id)
    mine = None

    # Try owner_id match
    users = get_users(league_id)
    me = next((u for u in users
               if u.get("display_name", "").lower() == username.lower()), None)
    if me:
        owner_id = me["user_id"]
        mine = next((r for r in rosters if r.get("owner_id") == owner_id), None)

    # Fall back to roster_id (pre-draft: owner_id not yet linked)
    if mine is None and roster_id is not None:
        mine = next((r for r in rosters if r.get("roster_id") == roster_id), None)

    if not mine:
        return {"error": "no roster found (check MY_ROSTER_ID in sleeper.py)"}

    players = get_players()
    out = []
    for pid in (mine.get("players") or []):
        p = players.get(pid, {})
        out.append({
            "id": pid,
            "name": p.get("full_name") or f'{p.get("first_name","")} {p.get("last_name","")}'.strip(),
            "position": p.get("position"),
            "team": p.get("team"),
            "age": p.get("age"),
        })
    return {"roster_id": mine.get("roster_id"), "starters": mine.get("starters"), "players": out}


if __name__ == "__main__":
    s = league_settings_summary()
    print("League:", s["name"], "|", s["season"], s["status"])
    print(f"Teams: {s['teams']} | SF: {s['superflex']} | PPR: {s['ppr']} | TEP: {s['te_premium']}")
    r = my_roster()
    if "error" in r:
        print("Roster:", r["error"])
    else:
        print(f"\nMy roster ({len(r['players'])} players):")
        for p in sorted(r["players"], key=lambda x: (x["position"] or "Z", x["name"])):
            print(f"  {p['position']:>3}  {p['name']:<24} {p['team'] or 'FA':<4} age {p['age']}")
