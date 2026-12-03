"""Step 18 -- anticipate what each rival does next gameweek.

Until now every place that uses rivals (ownership tilt, captaincy risk, win
chances, close calls, season simulation) assumed each rival keeps last
week's squad and captain. This module replaces that with probabilities,
built only from data available before the deadline:

* **Squad.** Each current player's chance of being kept, and a distribution
  over likely incoming players. Sell rates are the league's own pooled
  rates by situation (flagged or not, starter or bench, weak recent form or
  not), scaled by how active that manager has been and limited by his free
  transfers if he has never taken a hit. A Free Hit squad reverts to the
  squad before it (FPL's rule). Incoming players are a mixture of simple
  "experts" (best expected points, last week's haulers, overall ownership,
  what the league already owns, where overall ownership moved last week),
  limited to players he can afford (bank + his dearest player there).
* **Captain.** A mixture of experts over his expected squad: same as last
  week, highest expected points, his own favourite so far, last week's best
  scorer in his team, the league's captain last week, anyone in the XI. The
  mixture weights are fitted per manager on his own earlier weeks (EM),
  starting from the league's pooled weights.
* **Chips.** A weekly chance for each chip he still has: the league's pooled
  usage rate so far, scaled by how readily he has used chips, tripled in a
  double gameweek (Free Hit also in a big blank), and raised near the chip
  deadline (use it or lose it).

**Settings (fixed before the test, round numbers, nothing tuned):** see the
constants below.

**Test** (``uv run python -m fpl.rival_forecast --test``): for every
gameweek from GW2 to the latest finished one, forecast each rival's GW N
squad, captain and chip from data up to GW N-1 and compare with what he
did. Baseline: "same as last week". **Pass rule, fixed before running:**
the forecast goes live only if it beats the baseline on captain log loss,
league captaincy error, held-player Brier score and league ownership
error, with captain accuracy no worse. Result and switch: ``USE_RIVAL_
FORECAST`` below. ``FPL_RIVAL_FORECAST=0`` / ``1`` overrides it for one run.

Expected points before a deadline: the frozen pre-deadline snapshot
(``data/predictions/gw{N}.parquet``) where one exists, otherwise a form x
fixture stand-in from earlier gameweeks only. "Flagged" in past weeks is
"played 0 minutes in his team's last gameweek" (no injury-news archive);
live it is FPL's own flag as well.

Run with ``uv run python -m fpl.rival_forecast`` (writes the forecast
tables for the next gameweek) or ``--test`` / ``--case N``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fpl.league import CHIP_HALF_BOUNDARY, CHIP_NAMES, TOTAL_GAMEWEEKS, TRANSFER_CHIPS, _free_transfers_for_manager

ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = ROOT / "data" / "tables"
PREDICTIONS_DIR = ROOT / "data" / "predictions"
FORECAST_PATH = TABLES_DIR / "rival_forecast.json"
TEST_PATH = TABLES_DIR / "rival_forecast_test.json"
TEST_BY_GW_PATH = TABLES_DIR / "rival_forecast_test_by_gw.csv"
FULL_PATH = TABLES_DIR / "rival_forecast_full.json"

# ---------------------------------------------------------------------------
# The switch. Set from the GW2-13 test (see RIVAL_TEST_RESULT); the pass rule
# is in the module docstring.
# ---------------------------------------------------------------------------
USE_RIVAL_FORECAST = False
RIVAL_TEST_RESULT = (
    "GW2-13, 106 rival-weeks, forecast vs 'same as last week': captain accuracy 74.5% vs 75.5%; captain log loss "
    "1.272 vs 1.292 (1.204 for the baseline at its best possible setting); league captaincy error 0.0070 vs 0.0049; "
    "held-player Brier 0.0690 vs 0.0849; league ownership error 0.0311 vs 0.0275. It beats the baseline only on "
    "held players, so it is built and shown but not used for picks."
)
N_SCENARIOS = 200               # plausible leagues drawn for the simulations when the forecast is in use

# Settings, fixed before the test.
SELL_PRIOR_RATE = 1 / 15        # one sale per squad per week before any data
SELL_PRIOR_STRENGTH = 15        # worth one squad-week of evidence
ACTIVITY_PRIOR_WEEKS = 2        # a manager starts as "league average" for 2 weeks
MAX_SELL_PROB = 0.9
FORM_WEEKS = 3                  # "recent form": last 3 gameweeks
LOW_FORM_COUNT = 5              # weakest third of a 15-man squad
SOFTMAX_POINTS = 1.0            # one expected point = one e-fold in "best option" experts
HAUL_PERCENTILE = 0.90          # same as fpl.league
CAPTAIN_PRIOR_WEEKS = 3         # league weights count as 3 weeks of a manager's own history
EM_ITERATIONS = 20
MISS_PROB = 1e-3                # chance given to an outcome no expert allowed for
CHIP_PRIOR_RATE = 0.05          # a chip is played about one week in 20 before any data
CHIP_PRIOR_STRENGTH = 20
DOUBLE_GW_FACTOR = 3.0          # bench boost / triple captain / free hit in a double gameweek
BLANK_GW_FACTOR = 3.0           # free hit when BIG_BLANK_TEAMS or more teams have no match
BIG_BLANK_TEAMS = 4
CHIP_DEADLINE_WEEKS = 3         # use-it-or-lose-it window before the chip expires
CHIP_USE_SHARE = 0.7            # share of chips an active manager ends up using
MAX_CHIP_PROB = 0.9
WILDCARD_KEEP_PRIOR = 0.5
FIXTURE_FACTOR = {1: 1.2, 2: 1.1, 3: 1.0, 4: 0.9, 5: 0.8}  # stand-in xP only, by FPL difficulty
BASELINE_STICK = 0.9            # the baseline's log-loss needs a probability: 90% on last week's captain

CAPTAIN_EXPERTS = ["anyone in the XI", "same as last week", "highest expected points", "his favourite so far",
                   "last week's best scorer", "the league's captain last week", "a player he buys this week"]
INCOMING_EXPERTS = ["anyone", "highest expected points", "last week's haulers", "overall ownership",
                    "owned in the league", "overall ownership rising"]


def enabled() -> bool:
    forced = (os.environ.get("FPL_RIVAL_FORECAST") or "").strip()
    if forced in {"0", "1"}:
        return forced == "1"
    return USE_RIVAL_FORECAST


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


class Data:
    """Everything indexed by (player, gameweek) or (manager, gameweek)."""

    def __init__(self, tables: dict[str, pd.DataFrame] | None = None, predictions_dir: Path = PREDICTIONS_DIR):
        t = tables or {}

        def tab(name: str) -> pd.DataFrame:
            if name in t and t[name] is not None:
                return t[name]
            path = TABLES_DIR / f"{name}.parquet"
            return pd.read_parquet(path) if path.exists() else pd.DataFrame()

        self.players = tab("players")
        picks, self.history, self.chips_df = tab("league_picks"), tab("league_history"), tab("league_chips")
        self.managers = tab("league_managers")
        pm, fixtures, self.gameweeks = tab("player_matches"), tab("fixtures"), tab("gameweeks")
        self.predictions_dir = predictions_dir

        info = self.players.set_index("id")
        self.pos: dict[int, str] = info["position"].to_dict()
        self.club: dict[int, int] = info["team"].to_dict()
        self.name: dict[int, str] = info["web_name"].to_dict()
        self.now_cost: dict[int, int] = info["now_cost"].to_dict()
        self.by_pos: dict[str, list[int]] = {p: sorted(g.index) for p, g in info.groupby("position")}

        agg = pm.groupby(["player_id", "gameweek"]).agg(
            points=("total_points", "sum"), minutes=("minutes", "sum"), value=("value", "last"),
            selected=("selected", "last"), tbal=("transfers_balance", "last"))
        self.points = agg["points"].to_dict()
        self.minutes = agg["minutes"].to_dict()
        self.value = agg["value"].to_dict()
        self.selected = agg["selected"].to_dict()
        self.tbal = agg["tbal"].to_dict()
        self.last_data_gw = int(pm["gameweek"].max()) if not pm.empty else 0

        fx = fixtures[fixtures["event"].notna()]
        self.fixtures_of: dict[tuple[int, int], list[tuple[int, bool]]] = {}  # (team, gw) -> [(difficulty, home)]
        for r in fx.itertuples():
            g = int(r.event)
            self.fixtures_of.setdefault((int(r.team_h), g), []).append((int(r.team_h_difficulty), True))
            self.fixtures_of.setdefault((int(r.team_a), g), []).append((int(r.team_a_difficulty), False))
        self.teams = sorted(set(self.club.values()))

        self.squad: dict[tuple[int, int], dict[str, Any]] = {}
        for (m, g), grp in picks.groupby(["manager_id", "gameweek"]):
            grp = grp.sort_values("position")
            cap = grp[grp["is_captain"]]["player_id"]
            chip = grp["active_chip"].iloc[0]
            self.squad[(int(m), int(g))] = {
                "ids": [int(p) for p in grp["player_id"]],
                "xi": {int(p) for p in grp[grp["position"] <= 11]["player_id"]},
                "captain": int(cap.iloc[0]) if len(cap) else None,
                "chip": chip if isinstance(chip, str) else None,
            }
        self.manager_ids = sorted({m for m, _ in self.squad})
        self.last_picks_gw = max((g for _, g in self.squad), default=0)
        self.chip_used: dict[int, list[tuple[str, int]]] = {}
        for r in self.chips_df.itertuples():
            self.chip_used.setdefault(int(r.manager_id), []).append((r.name, int(r.event)))
        self._score: dict[int, dict[int, float]] = {}
        self._sit: dict[tuple[int, int], dict[str, Any] | None] = {}
        self._haul: dict[int, float] = {}

    # -- player signals, all "as of the GW k deadline" (data from weeks < k) --

    def team_played(self, p: int, g: int) -> bool:
        return bool(self.fixtures_of.get((self.club.get(p, -1), g)))

    def flagged(self, p: int, k: int, live: bool = False) -> bool:
        """0 minutes in his team's last gameweek; live also FPL's own flag."""
        if live:
            row = self.players.loc[self.players["id"] == p]
            if not row.empty:
                r = row.iloc[0]
                chance = r.get("chance_of_playing_next_round")
                if r.get("status") in {"i", "s", "u", "n"} or (pd.notna(chance) and chance <= 50):
                    return True
        return k - 1 >= 1 and self.team_played(p, k - 1) and self.minutes.get((p, k - 1), 0) == 0

    def form(self, p: int, k: int) -> float:
        return float(sum(self.points.get((p, g), 0) for g in range(max(1, k - FORM_WEEKS), k)))

    def haul_cutoff(self, g: int) -> float:
        if g not in self._haul:
            pts = [v for (p, gg), v in self.points.items() if gg == g and self.minutes.get((p, gg), 0) > 0]
            self._haul[g] = float(np.quantile(pts, HAUL_PERCENTILE)) if pts else 99.0
        return self._haul[g]

    def price(self, p: int, k: int) -> int:
        for g in range(k - 1, 0, -1):
            v = self.value.get((p, g))
            if v is not None and not pd.isna(v):
                return int(v)
        return int(self.now_cost.get(p, 0))

    def scores(self, k: int) -> dict[int, float]:
        """Expected points for GW k as known before its deadline."""
        if k in self._score:
            return self._score[k]
        out: dict[int, float] = {}
        path = self.predictions_dir / f"gw{k}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            df = df[df["event"] == k] if "event" in df.columns else df
            out = df.groupby("player_id")["xp"].sum().to_dict()
        if not out:
            for p in self.pos:
                fixtures = self.fixtures_of.get((self.club.get(p, -1), k), [])
                if not fixtures:
                    out[p] = 0.0
                    continue
                played = [g for g in range(1, k) if self.team_played(p, g)]
                if not played:
                    out[p] = 0.0
                    continue
                season = sum(self.points.get((p, g), 0) for g in played) / len(played)
                recent_gws = played[-4:]
                recent = sum(self.points.get((p, g), 0) for g in recent_gws) / len(recent_gws)
                base = 0.5 * season + 0.5 * recent
                if self.minutes.get((p, played[-1]), 0) == 0:
                    base *= 0.5  # missed his team's last gameweek
                out[p] = base * sum(FIXTURE_FACTOR.get(d, 1.0) * (1.05 if home else 1.0) for d, home in fixtures)
        self._score[k] = out
        return out

    def double_blank(self, k: int) -> tuple[int, int]:
        """(teams with 2+ matches, teams with none) in GW k."""
        counts = [len(self.fixtures_of.get((t, k), [])) for t in self.teams]
        return sum(c >= 2 for c in counts), sum(c == 0 for c in counts)

    # -- manager state before the GW k deadline --

    def chips_left(self, m: int, k: int) -> list[str]:
        half_lo = 1 if k <= CHIP_HALF_BOUNDARY else CHIP_HALF_BOUNDARY + 1
        used = {c for c, g in self.chip_used.get(m, []) if half_lo <= g < k}
        return [c for c in CHIP_NAMES if c not in used]

    def free_transfers(self, m: int, k: int) -> int:
        h = self.history[(self.history["manager_id"] == m) & (self.history["gameweek"] < k)]
        if h.empty:
            return 1
        chips = {g for c, g in self.chip_used.get(m, []) if c in TRANSFER_CHIPS}
        return _free_transfers_for_manager(h, chips)

    def bank(self, m: int, k: int) -> int:
        h = self.history[(self.history["manager_id"] == m) & (self.history["gameweek"] < k)]
        return int(h.sort_values("gameweek")["bank"].iloc[-1]) if not h.empty else 0

    def took_hit(self, m: int, k: int) -> bool:
        h = self.history[(self.history["manager_id"] == m) & (self.history["gameweek"] < k)]
        return bool((h["event_transfers_cost"] > 0).any()) if not h.empty else False

    def base_gw(self, m: int, k: int) -> int | None:
        """The gameweek whose squad he carries into GW k: last week's, or
        the week before a Free Hit (the Free Hit squad is handed back)."""
        prev = self.squad.get((m, k - 1))
        if prev is None:
            return None
        if prev["chip"] == "freehit" and (m, k - 2) in self.squad:
            return k - 2
        return k - 1

    def situation(self, m: int, k: int, live: bool = False) -> dict[str, Any] | None:
        """What is known about manager m before the GW k deadline, with
        every expert's distribution ready."""
        key = (m, k)
        if key in self._sit and not live:
            return self._sit[key]
        b = self.base_gw(m, k)
        if b is None:
            self._sit[key] = None
            return None
        base, last = self.squad[(m, b)], self.squad[(m, k - 1)]
        ids, xi = base["ids"], base["xi"]
        s = self.scores(k)
        form = {p: self.form(p, k) for p in ids}
        low = set(sorted(ids, key=lambda p: (form[p], s.get(p, 0.0)))[:LOW_FORM_COUNT])
        bucket = {p: (self.flagged(p, k, live), p in xi, p in low) for p in ids}

        # captain experts, each a distribution over his 15
        n = len(ids)
        idx = {p: i for i, p in enumerate(ids)}
        uniform = np.array([1.0 if p in xi else 0.0 for p in ids])
        uniform = uniform / uniform.sum() if uniform.sum() else np.full(n, 1 / n)

        def point(p: int | None) -> np.ndarray:
            if p is None or p not in idx:
                return uniform.copy()
            v = np.zeros(n)
            v[idx[p]] = 1.0
            return v

        def shares(counts: dict[int, float]) -> np.ndarray:
            v = np.array([float(counts.get(p, 0.0)) for p in ids])
            return v / v.sum() if v.sum() > 0 else uniform.copy()

        sc = np.array([s.get(p, 0.0) for p in ids])
        top = np.exp((sc - sc.max()) / SOFTMAX_POINTS)
        top = top / top.sum()
        fav: dict[int, float] = {}
        for g in range(1, k):
            c = self.squad.get((m, g), {}).get("captain")
            if c is not None:
                fav[c] = fav.get(c, 0) + 1
        last_xi = [p for p in ids if p in last["xi"]] or ids
        best_last = max(last_xi, key=lambda p: (self.points.get((p, k - 1), 0), s.get(p, 0.0)))
        league: dict[int, float] = {}
        for other in self.manager_ids:
            c = self.squad.get((other, k - 1), {}).get("captain") if other != m else None
            if c is not None:
                league[c] = league.get(c, 0) + 1
        # the last expert ("a player he buys this week") has no weight on his current 15
        cap_experts = np.vstack([uniform, point(last["captain"]), top, shares(fav), point(best_last), shares(league),
                                 np.zeros(n)])

        sit = {"manager_id": m, "gameweek": k, "base_gw": b, "ids": ids, "xi": xi, "bucket": bucket,
               "last_captain": last["captain"], "cap_experts": cap_experts, "scores": s,
               "ft": self.free_transfers(m, k), "bank": self.bank(m, k), "hit_taker": self.took_hit(m, k),
               "chips_left": self.chips_left(m, k)}
        if not live:
            self._sit[key] = sit
        return sit

    def incoming_experts(self, sit: dict[str, Any], position: str) -> tuple[list[int], np.ndarray]:
        """(candidates, experts x candidates) for one position: players he
        doesn't own, can afford, and whose team plays."""
        cache = sit.setdefault("_incoming", {})
        if position in cache:
            return cache[position]
        m, k, s = sit["manager_id"], sit["gameweek"], sit["scores"]
        owned = set(sit["ids"])
        mine = [self.price(p, k) for p in sit["ids"] if self.pos.get(p) == position]
        budget = sit["bank"] + (max(mine) if mine else 0)
        cands = [p for p in self.by_pos.get(position, []) if p not in owned and self.price(p, k) <= budget
                 and (s.get(p, 0.0) > 0 or self.minutes.get((p, k - 1), 0) > 0)]
        if not cands:
            cache[position] = ([], np.zeros((len(INCOMING_EXPERTS), 0)))
            return cache[position]
        n = len(cands)
        uniform = np.full(n, 1 / n)

        def norm(v: np.ndarray) -> np.ndarray:
            v = np.clip(v, 0.0, None)
            return v / v.sum() if v.sum() > 0 else uniform.copy()

        sc = np.array([s.get(p, 0.0) for p in cands])
        cut = self.haul_cutoff(k - 1)
        haul = np.array([max(self.points.get((p, k - 1), 0) - cut + 1, 0) for p in cands], dtype=float)
        own = np.array([self.selected.get((p, k - 1), 0) or 0 for p in cands], dtype=float)
        lg: dict[int, int] = {}
        for other in self.manager_ids:
            if other != m:
                for p in self.squad.get((other, k - 1), {}).get("ids", []):
                    lg[p] = lg.get(p, 0) + 1
        league = np.array([lg.get(p, 0) for p in cands], dtype=float)
        rising = np.array([self.tbal.get((p, k - 1), 0) or 0 for p in cands], dtype=float)
        experts = np.vstack([uniform, norm(np.exp((sc - sc.max()) / SOFTMAX_POINTS)), norm(haul), norm(own),
                             norm(league), norm(rising)])
        cache[position] = (cands, experts)
        return cache[position]

    def new_captain_dist(self, sit: dict[str, Any]) -> dict[int, float]:
        """The "a player he buys this week" captain expert: the players he
        could buy, by expected points."""
        if "_new_cap" not in sit:
            s = sit["scores"]
            cands = [p for position in ("GKP", "DEF", "MID", "FWD") for p in self.incoming_experts(sit, position)[0]]
            if cands:
                sc = np.array([s.get(p, 0.0) for p in cands])
                w = np.exp((sc - sc.max()) / SOFTMAX_POINTS)
                sit["_new_cap"] = {p: float(v) for p, v in zip(cands, w / w.sum())}
            else:
                sit["_new_cap"] = {}
        return sit["_new_cap"]


# ---------------------------------------------------------------------------
# fitting (everything from weeks < N)
# ---------------------------------------------------------------------------


def em_weights(lik: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Mixture weights for rows of expert likelihoods, with a Dirichlet
    prior given as pseudo-counts."""
    w = prior / prior.sum()
    if lik.size == 0:
        return w
    for _ in range(EM_ITERATIONS):
        r = lik * w
        r = r / np.maximum(r.sum(axis=1, keepdims=True), 1e-300)
        w = r.sum(axis=0) + prior
        w = w / w.sum()
    return w


def fit(data: Data, n: int) -> dict[str, Any]:
    """Habits learned from every manager's gameweeks before GW n."""
    sold: dict[tuple, list[int]] = {}
    act: dict[int, list[float]] = {m: [0.0, 0.0] for m in data.manager_ids}  # sold, weeks
    wc_kept = [0, 0]
    cap_rows: dict[int, list[np.ndarray]] = {m: [] for m in data.manager_ids}
    in_rows: list[np.ndarray] = []
    chip_n = {c: [0.0, 0.0] for c in CHIP_NAMES}       # played, manager-weeks available
    chip_m: dict[int, list[float]] = {m: [0.0, 0.0] for m in data.manager_ids}
    for m in data.manager_ids:
        for k in range(2, n):
            now = data.squad.get((m, k))
            sit = data.situation(m, k)
            if now is None or sit is None:
                continue
            ids_now = set(now["ids"])
            for c in sit["chips_left"]:
                played = float(now["chip"] == c)
                chip_n[c][0] += played
                chip_n[c][1] += 1
                chip_m[m][0] += played
                chip_m[m][1] += 1
            if now["captain"] is not None:
                col = sit["ids"].index(now["captain"]) if now["captain"] in sit["ids"] else None
                if col is not None:
                    cap_rows[m].append(sit["cap_experts"][:, col])
                else:  # he captained a player he had just bought
                    row = np.zeros(len(CAPTAIN_EXPERTS))
                    row[-1] = max(data.new_captain_dist(sit).get(now["captain"], 0.0), MISS_PROB)
                    cap_rows[m].append(row)
            if now["chip"] == "freehit":
                continue  # a one-week squad says nothing about his transfers
            if now["chip"] == "wildcard":
                wc_kept[0] += sum(p in ids_now for p in sit["ids"])
                wc_kept[1] += len(sit["ids"])
                continue
            for p in sit["ids"]:
                rec = sold.setdefault(sit["bucket"][p], [0, 0])
                rec[0] += p not in ids_now
                rec[1] += 1
            act[m][0] += sum(p not in ids_now for p in sit["ids"])
            act[m][1] += 1
            for j in ids_now - set(sit["ids"]):
                cands, experts = data.incoming_experts(sit, data.pos.get(j, "MID"))
                in_rows.append(experts[:, cands.index(j)] if j in cands else np.full(len(INCOMING_EXPERTS), MISS_PROB))

    total_sold = sum(v[0] for v in act.values())
    total_weeks = sum(v[1] for v in act.values())
    league_rate = (total_sold + SELL_PRIOR_RATE * 15) / (total_weeks + 1)  # sales per manager-week
    activity = {m: ((v[0] + ACTIVITY_PRIOR_WEEKS * league_rate) / (v[1] + ACTIVITY_PRIOR_WEEKS)) / league_rate
                for m, v in act.items()}
    sell_rate = {b: (v[0] + SELL_PRIOR_RATE * SELL_PRIOR_STRENGTH) / (v[1] + SELL_PRIOR_STRENGTH) for b, v in sold.items()}
    ones_c, ones_i = np.ones(len(CAPTAIN_EXPERTS)), np.ones(len(INCOMING_EXPERTS))
    all_cap = [r for rows in cap_rows.values() for r in rows]
    cap_pool = em_weights(np.array(all_cap) if all_cap else np.zeros((0, len(ones_c))), ones_c)
    cap_w = {m: em_weights(np.array(rows) if rows else np.zeros((0, len(ones_c))), CAPTAIN_PRIOR_WEEKS * cap_pool)
             for m, rows in cap_rows.items()}
    in_w = em_weights(np.array(in_rows) if in_rows else np.zeros((0, len(ones_i))), ones_i)
    chip_rate = {c: (v[0] + CHIP_PRIOR_RATE * CHIP_PRIOR_STRENGTH) / (v[1] + CHIP_PRIOR_STRENGTH) for c, v in chip_n.items()}
    played_all = sum(v[0] for v in chip_m.values())
    weeks_all = sum(v[1] for v in chip_m.values())
    league_chip = (played_all + CHIP_PRIOR_RATE * CHIP_PRIOR_STRENGTH) / (weeks_all + CHIP_PRIOR_STRENGTH)
    chip_activity = {m: ((v[0] + CHIP_PRIOR_STRENGTH * league_chip) / (v[1] + CHIP_PRIOR_STRENGTH)) / league_chip
                     for m, v in chip_m.items()}
    return {"sell_rate": sell_rate, "activity": activity, "league_rate": league_rate, "cap_w": cap_w, "cap_pool": cap_pool,
            "in_w": in_w, "chip_rate": chip_rate, "chip_activity": chip_activity,
            "wc_keep": (wc_kept[0] + WILDCARD_KEEP_PRIOR * 15) / (wc_kept[1] + 15)}


# ---------------------------------------------------------------------------
# the forecast for one manager
# ---------------------------------------------------------------------------


def chip_probs(data: Data, model: dict[str, Any], m: int, k: int, chips_left: list[str]) -> dict[str, float]:
    doubles, blanks = data.double_blank(k)
    last = CHIP_HALF_BOUNDARY if k <= CHIP_HALF_BOUNDARY else TOTAL_GAMEWEEKS
    weeks_left = last - k + 1
    act = model["chip_activity"].get(m, 1.0)
    out = {}
    for c in chips_left:
        h = model["chip_rate"].get(c, CHIP_PRIOR_RATE) * act
        if doubles and c in {"bboost", "3xc", "freehit"}:
            h *= DOUBLE_GW_FACTOR
        if blanks >= BIG_BLANK_TEAMS and c == "freehit":
            h *= BLANK_GW_FACTOR
        if weeks_left <= CHIP_DEADLINE_WEEKS:
            h = max(h, min(act, 1.0) * CHIP_USE_SHARE / weeks_left)
        out[c] = float(min(h, MAX_CHIP_PROB))
    total = sum(out.values())  # one chip a week
    if total > MAX_CHIP_PROB:
        out = {c: v * MAX_CHIP_PROB / total for c, v in out.items()}
    return out


def forecast_manager(data: Data, model: dict[str, Any], m: int, k: int, live: bool = False) -> dict[str, Any] | None:
    sit = data.situation(m, k, live=live)
    if sit is None:
        return None
    ids = sit["ids"]
    act = model["activity"].get(m, 1.0)
    p_sell = {p: min(MAX_SELL_PROB, act * model["sell_rate"].get(sit["bucket"][p], SELL_PRIOR_RATE)) for p in ids}
    expected = sum(p_sell.values())
    if not sit["hit_taker"] and expected > sit["ft"] > 0:
        p_sell = {p: v * sit["ft"] / expected for p, v in p_sell.items()}  # he has never paid for a transfer
    chips = chip_probs(data, model, m, k, sit["chips_left"])
    p_wc = chips.get("wildcard", 0.0)
    keep = {p: (1 - p_wc) * (1 - p_sell[p]) + p_wc * model["wc_keep"] for p in ids}

    incoming: dict[int, float] = {}
    start_share: dict[str, float] = {}
    for position in ("GKP", "DEF", "MID", "FWD"):
        mass = sum(1 - keep[p] for p in ids if data.pos.get(p) == position)
        from_xi = sum(1 - keep[p] for p in ids if data.pos.get(p) == position and p in sit["xi"])
        start_share[position] = from_xi / mass if mass > 0 else 0.0
        cands, experts = data.incoming_experts(sit, position)
        if mass <= 0 or not cands:
            continue
        mix = model["in_w"] @ experts
        for j, v in zip(cands, mix):
            if v * mass >= 1e-4:
                incoming[j] = float(v * mass)

    w = model["cap_w"].get(m, model["cap_pool"])
    cap = (w @ sit["cap_experts"]) * np.array([keep[p] for p in ids])
    captain = {p: float(v) for p, v in zip(ids, cap)}
    for j, pj in data.new_captain_dist(sit).items():  # a player he buys this week and captains at once
        captain[j] = float(w[-1] * pj)
    total = sum(captain.values())
    captain = {p: v / total for p, v in captain.items() if v / total >= 1e-4} if total > 0 else {}

    start = {p: keep[p] * (1.0 if p in sit["xi"] else 0.0) for p in ids}
    for j, pj in incoming.items():
        start[j] = pj * start_share[data.pos.get(j, "MID")]
    return {"manager_id": m, "gameweek": k, "base_gw": sit["base_gw"], "ids": ids, "xi": sorted(sit["xi"]),
            "keep": keep, "incoming": incoming, "captain": captain, "chips": chips, "start": start,
            "last_captain": sit["last_captain"], "free_transfers": sit["ft"], "bank": sit["bank"],
            "captain_weights": {e: round(float(x), 3) for e, x in zip(CAPTAIN_EXPERTS, w)},
            "expected_transfers": round(sum(1 - v for v in keep.values()), 2)}


def league_expectation(forecasts: list[dict[str, Any]], weights: dict[int, float] | None = None) -> dict[str, dict[int, float]]:
    """Expected league ownership, captaincy and EO per player over the
    given rivals (optionally weighted, as fpl.league's rank weights)."""
    own: dict[int, float] = {}
    cap: dict[int, float] = {}
    eo: dict[int, float] = {}
    total = 0.0
    for f in forecasts:
        wt = 1.0 if weights is None else weights.get(f["manager_id"], 0.0)
        total += wt
        tc = f["chips"].get("3xc", 0.0)
        bb = f["chips"].get("bboost", 0.0)
        for p, v in {**f["keep"], **f["incoming"]}.items():
            own[p] = own.get(p, 0.0) + wt * v
            starts = f["start"].get(p, 0.0)
            eo[p] = eo.get(p, 0.0) + wt * (starts + bb * (v - starts))
        for p, v in f["captain"].items():
            cap[p] = cap.get(p, 0.0) + wt * v
            eo[p] = eo.get(p, 0.0) + wt * v * (1 + tc)
    if total <= 0:
        return {"ownership": {}, "captaincy": {}, "eo": {}}
    return {"ownership": {p: v / total for p, v in own.items()}, "captaincy": {p: v / total for p, v in cap.items()},
            "eo": {p: v / total for p, v in eo.items()}}


def sample_plans(forecasts: list[dict[str, Any]], pos: dict[int, str], n_scenarios: int, seed: int = 23) -> list[list[dict[str, Any]]]:
    """``n_scenarios`` plausible leagues: for each rival a drawn squad, XI,
    captain and chip, in fpl.simulation's rival-plan shape (``xi_ids``,
    ``captain_id``, plus ``captain_mult`` 2 or 3). A sold player's
    replacement takes his place in the XI or on the bench; a Bench Boost
    plays all 15."""
    rng = np.random.default_rng(seed)
    out = []
    by_pos_in: list[dict[str, tuple[list[int], np.ndarray]]] = []
    for f in forecasts:
        d: dict[str, tuple[list[int], np.ndarray]] = {}
        for position in ("GKP", "DEF", "MID", "FWD"):
            js = [j for j in f["incoming"] if pos.get(j) == position]
            if js:
                pr = np.array([f["incoming"][j] for j in js])
                d[position] = (js, pr / pr.sum())
        by_pos_in.append(d)
    for _ in range(n_scenarios):
        league = []
        for f, ins in zip(forecasts, by_pos_in):
            xi_set = set(f["xi"])
            squad, xi = [], []
            for p in f["ids"]:
                q = p
                if rng.random() > f["keep"][p]:
                    position = pos.get(p, "MID")
                    if position in ins:
                        js, pr = ins[position]
                        free = [(j, w) for j, w in zip(js, pr) if j not in squad and j not in f["ids"]]
                        if free:
                            ws = np.array([w for _, w in free])
                            q = free[int(rng.choice(len(free), p=ws / ws.sum()))][0]
                squad.append(q)
                if p in xi_set:
                    xi.append(q)
            chip = None
            u, acc = rng.random(), 0.0
            for c, pc in f["chips"].items():
                acc += pc
                if u < acc:
                    chip = c
                    break
            opts = [(p, f["captain"].get(p, 0.0)) for p in xi if f["captain"].get(p, 0.0) > 0]
            if opts:
                ws = np.array([w for _, w in opts])
                captain = opts[int(rng.choice(len(opts), p=ws / ws.sum()))][0]
            else:
                captain = xi[0] if xi else None
            league.append({"manager_id": f["manager_id"], "xi_ids": sorted(squad if chip == "bboost" else xi),
                           "captain_id": captain, "captain_mult": 3 if chip == "3xc" else 2, "chip": chip})
        out.append(league)
    return out


# ---------------------------------------------------------------------------
# the test: GW2 .. latest finished gameweek
# ---------------------------------------------------------------------------


def _logloss(p: float) -> float:
    return -math.log(max(p, 1e-6))


def run_test(data: Data, team_id: int | None, first: int = 2, last: int | None = None) -> dict[str, Any]:
    finished = data.gameweeks[data.gameweeks["finished"]]["gameweek"]
    last_done = int(finished.max()) if len(finished) else data.last_picks_gw
    last = min(last or data.last_picks_gw, data.last_picks_gw)
    rivals = [m for m in data.manager_ids if m != team_id]
    rows, per_gw = [], []
    chip_rows = []
    in_rank = []
    for n in range(first, last + 1):
        model = fit(data, n)
        fcs, actual_own, actual_cap = [], {}, {}
        base_own: dict[int, float] = {}
        base_cap: dict[int, float] = {}
        fh_own: dict[int, float] = {}
        n_riv = 0
        for m in rivals:
            now, prev = data.squad.get((m, n)), data.squad.get((m, n - 1))
            f = forecast_manager(data, model, m, n)
            if now is None or prev is None or f is None:
                continue
            n_riv += 1
            fcs.append(f)
            ids_now = set(now["ids"])
            for p in ids_now:
                actual_own[p] = actual_own.get(p, 0) + 1
            for p in prev["ids"]:
                base_own[p] = base_own.get(p, 0) + 1
            for p in f["ids"]:
                fh_own[p] = fh_own.get(p, 0) + 1
            c = now["captain"]
            actual_cap[c] = actual_cap.get(c, 0) + 1
            base_cap[prev["captain"]] = base_cap.get(prev["captain"], 0) + 1
            others = max(len(prev["ids"]) - 1, 1)
            p_model = f["captain"].get(c, 0.0)
            p_base = BASELINE_STICK if c == prev["captain"] else (1 - BASELINE_STICK) / others
            top = max(f["captain"], key=f["captain"].get) if f["captain"] else None
            held_model = [(f["keep"][p], p in ids_now) for p in f["ids"]]
            held_base = [(1.0, p in ids_now) for p in prev["ids"]]
            for j in ids_now - set(f["ids"]):
                ranked = sorted(f["incoming"], key=f["incoming"].get, reverse=True)
                in_rank.append(ranked.index(j) + 1 if j in ranked else 999)
            rows.append({
                "gameweek": n, "manager_id": m, "chip": now["chip"], "chip_last_week": prev["chip"],
                "captain_model_hit": top == c, "captain_base_hit": prev["captain"] == c,
                "captain_model_p": p_model, "captain_base_p": p_base, "captain_switched": prev["captain"] != c,
                "held_model_sq": sum((p - y) ** 2 for p, y in held_model), "held_n": len(held_model),
                "held_base_sq": sum((p - y) ** 2 for p, y in held_base), "held_base_n": len(held_base),
                "held_fh_sq": sum((1.0 - (p in ids_now)) ** 2 for p in f["ids"]),
                "sold": sum(not y for _, y in held_model),
                "sold_top3": sum(1 for p in sorted(f["ids"], key=lambda q: f["keep"][q])[:3] if p not in ids_now),
            })
            for chip in CHIP_NAMES:
                if chip in data.chips_left(m, n):
                    chip_rows.append({"gameweek": n, "manager_id": m, "chip": chip, "p": f["chips"].get(chip, 0.0),
                                      "y": float(now["chip"] == chip),
                                      "rate": model["chip_rate"].get(chip, CHIP_PRIOR_RATE)})
        if not n_riv:
            continue
        exp = league_expectation(fcs)
        players = set(actual_own) | set(base_own) | {p for p, v in exp["ownership"].items() if v >= 0.01}

        def mae(pred: dict[int, float], scale: float, truth: dict[int, float]) -> float:
            return float(np.mean([abs(pred.get(p, 0.0) * scale - truth.get(p, 0) / n_riv) for p in players]))

        def rmse(pred: dict[int, float], scale: float, truth: dict[int, float]) -> float:
            return float(np.sqrt(np.mean([(pred.get(p, 0.0) * scale - truth.get(p, 0) / n_riv) ** 2 for p in players])))

        per_gw.append({
            "own_rmse_model": rmse(exp["ownership"], 1.0, actual_own), "own_rmse_base": rmse(base_own, 1 / n_riv, actual_own),
            "cap_rmse_model": rmse(exp["captaincy"], 1.0, actual_cap), "cap_rmse_base": rmse(base_cap, 1 / n_riv, actual_cap),
            "gameweek": n, "rivals": n_riv, "finished": n <= last_done,
            "own_mae_model": mae(exp["ownership"], 1.0, actual_own), "own_mae_base": mae(base_own, 1 / n_riv, actual_own),
            "own_mae_fh": mae(fh_own, 1 / n_riv, actual_own),
            "cap_mae_model": mae(exp["captaincy"], 1.0, actual_cap), "cap_mae_base": mae(base_cap, 1 / n_riv, actual_cap),
        })
    df, gw, chips = pd.DataFrame(rows), pd.DataFrame(per_gw), pd.DataFrame(chip_rows)
    acc_base = float(df["captain_base_hit"].mean())
    # the baseline's best possible log loss: its stick probability set, in hindsight, to its own accuracy
    others = 14
    best_base = float(np.mean([_logloss(acc_base if h else (1 - acc_base) / others) for h in df["captain_base_hit"]]))
    sw = df[df["captain_switched"]]
    summary = {
        "gameweeks": [first, last], "manager_weeks": int(len(df)),
        "captain_accuracy": {"model": float(df["captain_model_hit"].mean()), "baseline": acc_base},
        "captain_log_loss": {"model": float(df["captain_model_p"].map(_logloss).mean()),
                             "baseline": float(df["captain_base_p"].map(_logloss).mean()),
                             "baseline_best_possible": best_base},
        "captain_switch_weeks": {"count": int(len(sw)), "model_accuracy": float(sw["captain_model_hit"].mean()) if len(sw) else None,
                                 "model_mean_p_actual": float(sw["captain_model_p"].mean()) if len(sw) else None,
                                 "baseline_accuracy": 0.0},
        "held_brier": {"model": float(df["held_model_sq"].sum() / df["held_n"].sum()),
                       "baseline": float(df["held_base_sq"].sum() / df["held_base_n"].sum()),
                       "baseline_with_free_hit_rule": float(df["held_fh_sq"].sum() / df["held_n"].sum())},
        "sold_players": {"count": int(df["sold"].sum()), "in_model_top3_most_likely": int(df["sold_top3"].sum())},
        "incoming_players": {"count": len(in_rank), "in_model_top5": int(sum(r <= 5 for r in in_rank)),
                             "in_model_top20": int(sum(r <= 20 for r in in_rank))},
        "league_ownership_mae": {"model": float(gw["own_mae_model"].mean()), "baseline": float(gw["own_mae_base"].mean()),
                                 "baseline_with_free_hit_rule": float(gw["own_mae_fh"].mean())},
        "league_captaincy_mae": {"model": float(gw["cap_mae_model"].mean()), "baseline": float(gw["cap_mae_base"].mean())},
        # reported, not part of the pass rule
        "league_ownership_rmse": {"model": float(gw["own_rmse_model"].mean()), "baseline": float(gw["own_rmse_base"].mean())},
        "league_captaincy_rmse": {"model": float(gw["cap_rmse_model"].mean()), "baseline": float(gw["cap_rmse_base"].mean())},
        "chips": {"chances": int(len(chips)), "played": int(chips["y"].sum()),
                  "brier_model": float(((chips["p"] - chips["y"]) ** 2).mean()),
                  "brier_no_chip": float((chips["y"] ** 2).mean()),
                  "brier_league_rate": float(((chips["rate"] - chips["y"]) ** 2).mean()),
                  "mean_p_when_played": float(chips.loc[chips["y"] == 1, "p"].mean()),
                  "mean_p_when_not": float(chips.loc[chips["y"] == 0, "p"].mean())},
    }
    s = summary
    checks = {
        "captain log loss": s["captain_log_loss"]["model"] < s["captain_log_loss"]["baseline_best_possible"],
        "league captaincy error": s["league_captaincy_mae"]["model"] < s["league_captaincy_mae"]["baseline"],
        "held-player Brier": s["held_brier"]["model"] < s["held_brier"]["baseline"],
        "league ownership error": s["league_ownership_mae"]["model"] < s["league_ownership_mae"]["baseline"],
        "captain accuracy no worse": s["captain_accuracy"]["model"] >= s["captain_accuracy"]["baseline"],
    }
    summary["checks"] = checks
    summary["passed"] = all(checks.values())
    return {"summary": summary, "by_gameweek": gw, "rows": df, "chips": chips}


# ---------------------------------------------------------------------------
# live forecast for the next gameweek
# ---------------------------------------------------------------------------


def next_gameweek(data: Data) -> int:
    return data.last_picks_gw + 1


def build_live(data: Data | None = None, team_id: int | None = None) -> dict[str, Any]:
    """Forecasts for every rival for the next gameweek, plus the league
    expectation. ``forecasts`` keep integer player ids as keys."""
    data = data or Data()
    k = next_gameweek(data)
    model = fit(data, k)
    fcs = [f for m in data.manager_ids if m != team_id
           for f in [forecast_manager(data, model, m, k, live=True)] if f is not None]
    return {"gameweek": k, "forecasts": fcs, "league": league_expectation(fcs), "data": data}


def to_json(live: dict[str, Any], data: Data) -> dict[str, Any]:
    names = data.managers.set_index("manager_id")["entry_name"].to_dict() if not data.managers.empty else {}
    nm = lambda p: data.name.get(p, str(p))  # noqa: E731

    def top(d: dict[int, float], n: int, floor: float = 0.02) -> list[dict[str, Any]]:
        return [{"player_id": int(p), "web_name": nm(p), "chance": round(float(v), 3)}
                for p, v in sorted(d.items(), key=lambda kv: -kv[1])[:n] if v >= floor]

    rivals = []
    for f in live["forecasts"]:
        rivals.append({
            "manager_id": f["manager_id"], "entry_name": names.get(f["manager_id"]), "free_transfers": f["free_transfers"],
            "bank": f["bank"], "expected_transfers": f["expected_transfers"],
            "last_captain": {"player_id": f["last_captain"], "web_name": nm(f["last_captain"])} if f["last_captain"] else None,
            "captain": top(f["captain"], 4),
            "likely_out": [{"player_id": int(p), "web_name": nm(p), "chance": round(1 - v, 3)}
                           for p, v in sorted(f["keep"].items(), key=lambda kv: kv[1])[:3] if 1 - v >= 0.05],
            "likely_in": top(f["incoming"], 3),
            "chips": {c: round(v, 3) for c, v in f["chips"].items()},
            "captain_weights": f["captain_weights"],
        })
    lg = live["league"]
    return {"available": True, "gameweek": live["gameweek"], "in_use": enabled(), "test_result": RIVAL_TEST_RESULT,
            "rivals": rivals, "league_captaincy": top(lg["captaincy"], 6),
            "league_ownership": top(lg["ownership"], 25, 0.1)}


# ---------------------------------------------------------------------------
# what the rest of the pipeline reads (only when the forecast is in use)
# ---------------------------------------------------------------------------

_INT_MAPS = ("keep", "incoming", "captain", "start")


def save_full(live: dict[str, Any], weights: dict[int, float] | None) -> None:
    fcs = [{**{k: v for k, v in f.items() if k not in _INT_MAPS},
            **{k: {str(p): float(v) for p, v in f[k].items()} for k in _INT_MAPS}} for f in live["forecasts"]]
    FULL_PATH.write_text(json.dumps({"gameweek": live["gameweek"], "forecasts": fcs,
                                     "weights": {str(m): w for m, w in (weights or {}).items()}}))


def load_full(next_gw: int | None = None) -> dict[str, Any] | None:
    """The saved forecasts (integer keys restored) when the forecast is in
    use and was built for the gameweek being decided; otherwise None, and
    every caller falls back to "same as last week"."""
    if not enabled() or not FULL_PATH.exists():
        return None
    raw = json.loads(FULL_PATH.read_text())
    if next_gw is not None and raw.get("gameweek") != next_gw:
        return None
    for f in raw["forecasts"]:
        for k in _INT_MAPS:
            f[k] = {int(p): v for p, v in f[k].items()}
    raw["weights"] = {int(m): w for m, w in raw.get("weights", {}).items()}
    return raw


def expected_eo(next_gw: int | None = None) -> tuple[dict[int, float], dict[int, float]] | None:
    """(rank-weighted expected EO, plain expected EO) per player, or None."""
    full = load_full(next_gw)
    if full is None or not full["forecasts"]:
        return None
    plain = league_expectation(full["forecasts"])["eo"]
    weighted = league_expectation(full["forecasts"], full["weights"])["eo"] if full["weights"] else plain
    return (weighted or plain), plain


def expected_multipliers(next_gw: int | None = None) -> dict[int, dict[int, float]] | None:
    """manager -> player -> expected multiplier (starts + captains)."""
    full = load_full(next_gw)
    if full is None:
        return None
    out = {}
    for f in full["forecasts"]:
        tc = f["chips"].get("3xc", 0.0)
        m = dict(f["start"])
        for p, v in f["captain"].items():
            m[p] = m.get(p, 0.0) + v * (1 + tc)
        out[f["manager_id"]] = m
    return out


def live_scenarios(n: int = N_SCENARIOS, next_gw: int | None = None) -> list[list[dict[str, Any]]] | None:
    """Drawn rival leagues for the simulations, or None when not in use."""
    full = load_full(next_gw)
    if full is None or not full["forecasts"]:
        return None
    players = pd.read_parquet(TABLES_DIR / "players.parquet", columns=["id", "position"])
    return sample_plans(full["forecasts"], players.set_index("id")["position"].to_dict(), n)


def _team_id() -> int | None:
    from fpl.fetch import load_config
    from fpl.league import resolve_team_id

    data_managers = pd.read_parquet(TABLES_DIR / "league_managers.parquet") if (TABLES_DIR / "league_managers.parquet").exists() else pd.DataFrame()
    return resolve_team_id(load_config(), data_managers)


def print_test(res: dict[str, Any]) -> None:
    s = res["summary"]
    print(f"\nRival forecast test, GW{s['gameweeks'][0]}-{s['gameweeks'][1]}, {s['manager_weeks']} rival-weeks")
    line = lambda label, a, b, extra="": print(f"  {label:<34}{a:>10}{b:>12}{extra}")  # noqa: E731
    line("", "forecast", "last week")
    line("captain accuracy", f"{s['captain_accuracy']['model']:.1%}", f"{s['captain_accuracy']['baseline']:.1%}")
    line("captain log loss", f"{s['captain_log_loss']['model']:.3f}", f"{s['captain_log_loss']['baseline']:.3f}",
         f"   (baseline at its best possible: {s['captain_log_loss']['baseline_best_possible']:.3f})")
    line("league captaincy error (MAE)", f"{s['league_captaincy_mae']['model']:.4f}", f"{s['league_captaincy_mae']['baseline']:.4f}")
    line("held players (Brier)", f"{s['held_brier']['model']:.4f}", f"{s['held_brier']['baseline']:.4f}",
         f"   (baseline + Free Hit rule: {s['held_brier']['baseline_with_free_hit_rule']:.4f})")
    line("league ownership error (MAE)", f"{s['league_ownership_mae']['model']:.4f}", f"{s['league_ownership_mae']['baseline']:.4f}",
         f"   (baseline + Free Hit rule: {s['league_ownership_mae']['baseline_with_free_hit_rule']:.4f})")
    line("  (not in the rule) ownership RMSE", f"{s['league_ownership_rmse']['model']:.4f}", f"{s['league_ownership_rmse']['baseline']:.4f}")
    line("  (not in the rule) captaincy RMSE", f"{s['league_captaincy_rmse']['model']:.4f}", f"{s['league_captaincy_rmse']['baseline']:.4f}")
    sw = s["captain_switch_weeks"]
    print(f"  weeks a rival changed captain: {sw['count']}; forecast's top pick right in {sw['model_accuracy']:.0%}, "
          f"mean chance given to the new captain {sw['model_mean_p_actual']:.2f} (baseline: 0 by construction)")
    sp, ip = s["sold_players"], s["incoming_players"]
    print(f"  players sold: {sp['count']}; {sp['in_model_top3_most_likely']} were among the forecast's 3 most likely sales")
    print(f"  players bought: {ip['count']}; {ip['in_model_top5']} in the forecast's top 5, {ip['in_model_top20']} in its top 20")
    c = s["chips"]
    print(f"  chips: {c['played']} played in {c['chances']} chances; Brier forecast {c['brier_model']:.4f}, "
          f"'no chip' {c['brier_no_chip']:.4f}, league rate {c['brier_league_rate']:.4f}; "
          f"mean chance when played {c['mean_p_when_played']:.3f}, when not {c['mean_p_when_not']:.3f}")
    for name, ok in s["checks"].items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  => {'PASSES' if s['passed'] else 'does NOT pass'} the rule fixed before running")


def case_study(data: Data, team_id: int | None, gw: int, player: str) -> dict[str, Any]:
    """Old method's assumption vs what happened vs the forecast, for one
    player's captaincy in one gameweek."""
    pid = next((p for p, n in data.name.items() if n == player), None)
    model = fit(data, gw)
    rows = []
    for m in data.manager_ids:
        if m == team_id:
            continue
        prev, now = data.squad.get((m, gw - 1)), data.squad.get((m, gw))
        f = forecast_manager(data, model, m, gw)
        if prev is None or f is None:
            continue
        best = max(f["captain"], key=f["captain"].get) if f["captain"] else None
        rows.append({"manager_id": m, "last_week": data.name.get(prev["captain"]),
                     "actual": data.name.get(now["captain"]) if now else None,
                     "forecast_top": data.name.get(best), "forecast_top_p": round(f["captain"].get(best, 0.0), 2),
                     f"p_{player}": round(f["captain"].get(pid, 0.0), 2), "owns": pid in f["ids"]})
    df = pd.DataFrame(rows)
    return {"gameweek": gw, "player": player, "rows": df,
            "old_assumed": int((df["last_week"] == player).sum()), "actual": int((df["actual"] == player).sum()),
            "forecast_expected": round(float(df[f"p_{player}"].sum()), 2), "rivals": len(df)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="GW2..latest test against 'same as last week'")
    parser.add_argument("--case", type=int, default=None, help="captaincy case study for this gameweek")
    parser.add_argument("--player", default="N.Jackson")
    args = parser.parse_args()
    required = ["players", "league_picks", "league_history", "player_matches", "fixtures", "gameweeks"]
    missing = [n for n in required if not (TABLES_DIR / f"{n}.parquet").exists()]
    if missing:
        print(f"Rival forecast: skipped -- missing {missing} (run fpl.fetch first).")
        return
    data = Data()
    team_id = _team_id()
    if data.last_picks_gw < 2:
        print("Rival forecast: skipped -- needs at least 2 gameweeks of league picks.")
        return
    if args.test:
        res = run_test(data, team_id)
        print_test(res)
        TEST_PATH.write_text(json.dumps(res["summary"], indent=2))
        res["by_gameweek"].to_csv(TEST_BY_GW_PATH, index=False)
        print(res["by_gameweek"].round(4).to_string(index=False))
        return
    if args.case:
        cs = case_study(data, team_id, args.case, args.player)
        print(cs["rows"].to_string(index=False))
        print({k: v for k, v in cs.items() if k != "rows"})
        return
    live = build_live(data, team_id)
    out = to_json(live, data)
    FORECAST_PATH.write_text(json.dumps(out, indent=2))
    weights = None
    try:
        from fpl.league import build_rival_weights

        weights = build_rival_weights(data.history, team_id, int(data.history["gameweek"].max())) if team_id else None
    except Exception:  # noqa: BLE001 -- plain (unweighted) expectation is the fallback
        weights = None
    save_full(live, weights)
    print(f"  wrote {FORECAST_PATH} (GW{out['gameweek']}, {len(out['rivals'])} rivals; "
          f"{'in use' if out['in_use'] else 'built, not in use'})")
    for r in out["rivals"]:
        caps = ", ".join(f"{c['web_name']} {c['chance']:.0%}" for c in r["captain"][:3])
        outs = ", ".join(f"{c['web_name']} {c['chance']:.0%}" for c in r["likely_out"][:2]) or "-"
        print(f"  {str(r['entry_name'])[:22]:<22} captain: {caps} | out: {outs} | transfers ~{r['expected_transfers']}")


if __name__ == "__main__":
    main()
