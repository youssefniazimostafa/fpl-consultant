"""Step 19 -- plan every remaining chip over the whole period until it expires.

Today's rule (``fpl.decision.chip_advice``) looks only at the 5-week plan:
play a chip this week if this is its best week in the plan. This module
plans each chip you still hold from now to its deadline (first-half chips by
GW19, second-half chips from GW20 to GW38):

* **Every week to the deadline gets an estimated gain.** Inside the 5-week
  horizon it comes from the plan itself (Bench Boost: the bench's expected
  points; Triple Captain: the captain's; Free Hit: the best one-week team
  against yours; Wildcard: the plan with unlimited moves this week against
  the plan without). Beyond the horizon it is a fixture-based estimate: each
  player's expected points per "average fixture" over the horizon, times his
  club's fixtures that week (two in a double gameweek, none in a blank; FPL
  difficulty and home advantage when known), for the squad the plan ends
  with. Free Hit is solved for double and blank weeks and takes its typical
  horizon value otherwise.
* **Wider uncertainty further out.** An estimate h weeks ahead has a
  standard deviation of ``REL_SD_PER_WEEK`` x h of its size inside the
  horizon and ``REL_SD_FAR`` beyond it.
* **Waiting against using now.** Working back from the deadline (use it or
  lose it: in the last week any gain is taken), the value of still holding
  the chip at week g is E[max(gain that week, value of holding it after)].
  Play now only if this week's gain is at least the value of waiting.
* **One chip a week.** If several qualify, the one that beats waiting by
  most is played; with as many chips left as weeks left, one is played now
  so none expires unused.
* **The team is planned around the chip** (``targets``): a Bench Boost or
  Triple Captain targeted inside the horizon is passed to the optimiser
  (``solve_horizon(chip_weeks=...)``), so the bench is built up before a
  Bench Boost and the captain counts three times; a Free Hit targeted in a
  later week takes that week out of the normal plan.

**Test** (``uv run python -m fpl.chip_calibration``): the season replay with
chips, today's rule against this planner, on 2025-26, 2024-25 and 2023-24.
The pass rule and the result are in that module; the switch is
``USE_CHIP_PLANNER`` below (``FPL_CHIP_PLANNER=0`` / ``1`` overrides it for
one run).
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable

from fpl.league import CHIP_HALF_BOUNDARY, CHIP_NAMES, TOTAL_GAMEWEEKS

# The switch, set from the season replay (fpl.chip_calibration).
USE_CHIP_PLANNER = False
CHIP_TEST_RESULT = (
    "Season replay with chips, mean points GW6-38 over 3 starting squads, planner vs today's rule: 2025-26 1992.7 vs "
    "1949.7; 2024-25 2088.7 vs 2076.0; 2023-24 1899.3 vs 1967.3. Overall -4.1 +- 20.2 points a season (5 of 9 "
    "replays better). It does not beat today's rule in every season, so it is built but not used."
)

# Settings, fixed before the test.
REL_SD_PER_WEEK = 0.1       # an estimate h weeks ahead inside the horizon: SD = 10% x h of its size
REL_SD_FAR = 0.5            # beyond the horizon (fixture-based): SD = 50%
WILDCARD_WEEKS = 5          # a wildcard's gain is counted over about this many weeks; fewer if the season ends sooner
SOLVER_CHIPS = {"bboost", "3xc", "freehit"}  # chips the plan is built around when targeted inside the horizon
FORMATION = {"GKP": (1, 1), "DEF": (3, 5), "MID": (2, 5), "FWD": (1, 3)}


def enabled() -> bool:
    forced = (os.environ.get("FPL_CHIP_PLANNER") or "").strip()
    if forced in {"0", "1"}:
        return forced == "1"
    return USE_CHIP_PLANNER


def expiry(gameweek: int) -> int:
    return CHIP_HALF_BOUNDARY if gameweek <= CHIP_HALF_BOUNDARY else TOTAL_GAMEWEEKS


def best_xi(ids: list[int], value: dict[int, float], position: dict[int, str]) -> list[int]:
    """Best valid XI by ``value``: the keeper, the minimum of each line,
    then the best of the rest up to each line's maximum."""
    by = {pos: sorted((p for p in ids if position.get(p) == pos), key=lambda p: -value.get(p, 0.0)) for pos in FORMATION}
    xi = [p for pos, (lo, _) in FORMATION.items() for p in by[pos][:lo]]
    rest = sorted((p for pos, (lo, hi) in FORMATION.items() for p in by[pos][lo:hi]), key=lambda p: -value.get(p, 0.0))
    return xi + rest[: 11 - len(xi)]


def expected_max(mu: float, sd: float, floor: float) -> float:
    """E[max(X, floor)] for X ~ Normal(mu, sd)."""
    if sd <= 1e-9:
        return max(mu, floor)
    z = (mu - floor) / sd
    cdf = 0.5 * (1 + math.erf(z / math.sqrt(2)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return floor + (mu - floor) * cdf + sd * pdf


def waiting_values(rows: list[dict[str, Any]]) -> list[float]:
    """For rows ordered by gameweek (the first is now): the value of holding
    the chip going into each week, V[i] = E[max(gain_i, V[i+1])], with the
    last week taking whatever it offers."""
    values = [0.0] * (len(rows) + 1)
    for i in range(len(rows) - 1, -1, -1):
        values[i] = expected_max(rows[i]["gain"], rows[i]["sd"], values[i + 1])
    return values


def estimate_gains(
    plan: dict[str, Any],
    base_objective: float,
    weekly_value: dict[tuple[int, int], float],
    pool_ids: list[int],
    pool_info: dict[int, dict[str, Any]],
    my_squad_ids: set[int],
    sell_price: dict[int, int],
    bank: float,
    free_transfers: int,
    weeks: list[int],
    discount: dict[int, float],
    chips: list[str],
    fixture_mult: Callable[[int, int], float],
    special_week: Callable[[int], bool],
    solve: Callable[..., dict[str, Any]],
    solve_kwargs: dict[str, Any] | None = None,
    last_week: int | None = None,
) -> dict[str, dict[int, dict[str, Any]]]:
    """{chip: {gameweek: {"gain", "source"}}} from this week to the chips'
    deadline. ``solve`` is ``fpl.optimise.solve_horizon``; ``fixture_mult(p,
    g)`` is the player's fixture multiplier in gameweek g (1 = one average
    fixture) and ``special_week(g)`` says whether g has doubles or blanks."""
    from fpl.optimise import UNLIMITED_FREE_TRANSFERS

    now = weeks[0]
    end = last_week or expiry(now)
    position = {p: pool_info[p]["position"] for p in pool_ids}
    out: dict[str, dict[int, dict[str, Any]]] = {c: {} for c in chips}
    need_fh = "freehit" in chips

    # inside the horizon: from the plan
    fh_normal: list[float] = []
    for i, g in enumerate(weeks):
        if g > end:
            break
        wk = plan["weeks"][i]
        if "bboost" in chips:
            out["bboost"][g] = {"gain": sum(weekly_value[(p, g)] for p in wk["squad_ids"] - wk["xi_ids"]), "source": "plan"}
        if "3xc" in chips:
            cap = wk["captain_id"]
            out["3xc"][g] = {"gain": weekly_value[(cap, g)] if cap is not None else 0.0, "source": "plan"}
        if need_fh:
            prev_squad = my_squad_ids if i == 0 else plan["weeks"][i - 1]["squad_ids"]
            prev_bank = bank if i == 0 else plan["weeks"][i - 1]["bank_after"]
            fh = solve(pool_ids, weekly_value, pool_info, prev_squad, sell_price, prev_bank,
                       UNLIMITED_FREE_TRANSFERS, [g], {g: 1.0})
            gain = max(fh["weeks"][0]["xi_value"] - wk["xi_value"], 0.0)
            out["freehit"][g] = {"gain": gain, "source": "plan"}
            if not special_week(g):
                fh_normal.append(gain)
    wc_now = 0.0
    if "wildcard" in chips:
        wc = solve(pool_ids, weekly_value, pool_info, my_squad_ids, sell_price, bank, free_transfers, weeks, discount,
                   chip_weeks={now: "wildcard"}, **(solve_kwargs or {}))
        wc_now = max((wc["objective"] or 0.0) - base_objective, 0.0)
        out["wildcard"][now] = {"gain": wc_now, "source": "plan"}

    # beyond the horizon (and the wildcard's later weeks): fixtures
    horizon_weeks = [g for g in weeks if g <= end]
    mult_sum = {p: sum(fixture_mult(p, g) for g in horizon_weeks) for p in pool_ids}
    base = {p: (sum(weekly_value[(p, g)] for g in horizon_weeks) / mult_sum[p]) if mult_sum[p] > 0 else 0.0
            for p in pool_ids}
    squad_end = sorted(plan["weeks"][min(len(horizon_weeks), len(plan["weeks"])) - 1]["squad_ids"])
    typical_fh = (sum(fh_normal) / len(fh_normal)) if fh_normal else (
        sum(r["gain"] for r in out.get("freehit", {}).values()) / max(len(out.get("freehit", {})), 1))
    for g in range(now + 1, end + 1):
        if "wildcard" in chips:
            left = TOTAL_GAMEWEEKS - g + 1
            out["wildcard"][g] = {"gain": wc_now * min(1.0, left / WILDCARD_WEEKS), "source": "same as now"}
        if g in weeks:
            continue
        v = {p: base[p] * fixture_mult(p, g) for p in pool_ids}
        xi = best_xi(squad_end, v, position)
        bench = [p for p in squad_end if p not in xi]
        top = max((v[p] for p in xi), default=0.0)
        if "bboost" in chips:
            out["bboost"][g] = {"gain": sum(v[p] for p in bench), "source": "fixtures"}
        if "3xc" in chips:
            out["3xc"][g] = {"gain": top, "source": "fixtures"}
        if need_fh:
            if special_week(g):
                value = {(p, g): v[p] for p in pool_ids}
                fh = solve(pool_ids, value, pool_info, set(squad_end), sell_price,
                           plan["weeks"][-1]["bank_after"], UNLIMITED_FREE_TRANSFERS, [g], {g: 1.0})
                mine = sum(v[p] for p in xi) + top
                out["freehit"][g] = {"gain": max(fh["weeks"][0]["xi_value"] - mine, 0.0), "source": "fixtures"}
            else:
                out["freehit"][g] = {"gain": typical_fh, "source": "typical week"}
    return out


def plan_chips(gains: dict[str, dict[int, dict[str, Any]]], now: int, horizon_last: int) -> dict[str, Any]:
    """The plan for every chip in ``gains``: its weeks (gain, SD, source),
    the value of waiting, its best later week, and whether to play it now.
    ``play`` is the one chip to play this week (or None)."""
    chips: dict[str, Any] = {}
    for chip in CHIP_NAMES:
        by_week = gains.get(chip) or {}
        if not by_week or now not in by_week:
            continue
        typical = sum(r["gain"] for r in by_week.values()) / len(by_week)
        rows = []
        for g in sorted(by_week):
            ahead = g - now
            rel = REL_SD_PER_WEEK * ahead if g <= horizon_last else REL_SD_FAR
            gain = float(by_week[g]["gain"])
            rows.append({"gameweek": g, "gain": gain, "sd": rel * max(gain, typical), "source": by_week[g]["source"]})
        values = waiting_values(rows)
        wait = values[1] if len(rows) > 1 else 0.0
        later = rows[1:]
        best = max(later, key=lambda r: r["gain"]) if later else None
        chips[chip] = {
            "rows": rows, "gain_now": rows[0]["gain"], "wait_value": wait, "margin": rows[0]["gain"] - wait,
            "qualifies": rows[0]["gain"] > 0 and rows[0]["gain"] >= wait,
            "best_later_week": best["gameweek"] if best else None, "best_later_gain": best["gain"] if best else None,
            "last_week": rows[-1]["gameweek"],
        }
    qualifying = [c for c, v in chips.items() if v["qualifies"]]
    # use it or lose it, one chip a week: with as many chips left as weeks
    # left before a deadline, one of them has to go now
    for last in sorted({v["last_week"] for v in chips.values()}):
        due = [c for c, v in chips.items() if v["last_week"] <= last and v["gain_now"] > 0]
        if len(due) >= last - now + 1 and not any(c in qualifying for c in due):
            qualifying.append(max(due, key=lambda c: chips[c]["margin"]))
    play = max(qualifying, key=lambda c: chips[c]["margin"]) if qualifying else None
    for c, v in chips.items():
        v["play_now"] = c == play
    return {"chips": chips, "play": play}


def targets(plan: dict[str, Any], now: int, horizon: list[int]) -> dict[int, str]:
    """{gameweek: chip} for the optimiser: the chip to play now (Bench Boost
    / Triple Captain only: a Free Hit or Wildcard this week replaces the
    plan, it doesn't shape it), and each other chip's best later week when
    that falls inside the horizon. One chip per week, biggest gain first."""
    wanted: list[tuple[float, int, str]] = []
    for chip, v in plan["chips"].items():
        if chip not in SOLVER_CHIPS:
            continue
        if v["play_now"]:
            if chip != "freehit":
                wanted.append((float("inf"), now, chip))
        elif v["best_later_week"] in horizon and (v["best_later_gain"] or 0) > 0:
            wanted.append((v["best_later_gain"], v["best_later_week"], chip))
    out: dict[int, str] = {}
    for _, g, chip in sorted(wanted, key=lambda w: -w[0]):
        if g not in out:
            out[g] = chip
    return out


# ---------------------------------------------------------------------------
# live: fixtures, the published table, and the targets every re-solve uses
# ---------------------------------------------------------------------------

FIXTURE_FACTOR = {1: 1.2, 2: 1.1, 3: 1.0, 4: 0.9, 5: 0.8}  # by FPL difficulty, as fpl.rival_forecast
HOME_FACTOR = 1.05


def live_fixture_functions(fixtures: Any, pool_info: dict[int, dict[str, Any]]) -> tuple[Callable, Callable]:
    """(fixture_mult(p, g), special_week(g)) from the FPL fixture list:
    doubles and blanks are whatever FPL has scheduled today."""
    by_team: dict[tuple[int, int], float] = {}
    count: dict[tuple[int, int], int] = {}
    fx = fixtures[fixtures["event"].notna()]
    teams = sorted(set(fx["team_h"]) | set(fx["team_a"]))
    for r in fx.itertuples():
        g = int(r.event)
        for team, diff, home in ((int(r.team_h), r.team_h_difficulty, True), (int(r.team_a), r.team_a_difficulty, False)):
            by_team[(team, g)] = by_team.get((team, g), 0.0) + FIXTURE_FACTOR.get(int(diff), 1.0) * (HOME_FACTOR if home else 1.0)
            count[(team, g)] = count.get((team, g), 0) + 1

    def mult(p: int, g: int) -> float:
        return by_team.get((pool_info[p]["team"], g), 0.0)

    def special(g: int) -> bool:
        return any(count.get((t, g), 0) != 1 for t in teams)

    return mult, special


def table_rows(plan: dict[str, Any], now: int, urgency_window: int) -> list[dict[str, Any]]:
    """The plan as ``optimise_chip_plan`` rows (same columns as before plus
    the planner's own), one per chip per week to its deadline."""
    rows = []
    for chip, v in plan["chips"].items():
        half = 1 if now <= CHIP_HALF_BOUNDARY else 2
        for i, r in enumerate(v["rows"]):
            rows.append({
                "gameweek": r["gameweek"], "chip": chip, "half": half, "available": True,
                "estimated_gain": round(r["gain"], 2),
                "urgent": bool(v["last_week"] - now < urgency_window),
                "planner": True, "play_now": bool(i == 0 and v["play_now"]),
                "wait_value": round(v["wait_value"], 2) if i == 0 else None,
                "sd": round(r["sd"], 2), "source": r["source"],
            })
    return rows


def todays_rule(horizon_gains: dict[str, dict[int, float]], available: Callable[[str, int], bool], now: int,
                this_half_only: bool = False) -> str | None:
    """Today's ``fpl.decision.chip_advice`` on the 5-week plan: play an
    available chip this week only if this is its best week in the plan
    (ties between chips go to the first of wildcard, freehit, bboost, 3xc).
    A row counts as available by its own gameweek's half, as in
    ``fpl.optimise.plan_chips`` -- so near GW19 a first-half chip is
    compared with second-half weeks. ``this_half_only`` drops those rows."""
    play, play_gain = None, None
    for chip in CHIP_NAMES:
        rows = {g: v for g, v in (horizon_gains.get(chip) or {}).items() if available(chip, g)
                and (not this_half_only or expiry(g) == expiry(now))}
        if not rows or not available(chip, now):
            continue
        best = max(sorted(rows), key=lambda g: rows[g])  # the earliest best week, as the sorted table gives it
        if best == now and (play is None or rows[best] > play_gain):
            play, play_gain = chip, rows[best]
    return play
