"""Step 19 test: the season replay (``fpl.transfer_calibration``) with chips.

Same replay as the transfer calibration (leakage-free forecasts rebuilt at
every deadline, three starting squads, 1 free transfer a week banking up to
5, no hits, the optimiser's XI and captain, real points with autosubs and
vice-captain), with the live transfer rules (saved-transfer value 1.5,
flat 1.75 bar), and now chips played with their real effect:

* Bench Boost: all 15 score. Triple Captain: the captain (or vice) scores
  three times. Free Hit: the best one-week team from your squad's value,
  squad handed back. Wildcard: unlimited free moves that week over the
  5-week plan. Chips follow this season's rules in every replayed season:
  one of each in GW1-19 and one of each in GW20-38 (the replay starts at
  GW5, so the first set is played in GW6-19).

Policies, each replayed on the same seasons and starting squads (paired):

* ``none``: never play a chip.
* ``today``: ``fpl.decision.chip_advice`` exactly: play an available chip if
  this week is its best week in the 5-week plan (wildcard and free hit both
  valued as the one-week best team against yours, as ``fpl.optimise.
  plan_chips`` does).
* ``today_halves``: the same, but a chip is only compared with weeks of its
  own half (today's rule compares a first-half chip with second-half weeks
  when the plan crosses GW19, and can let it expire).
* ``planner``: ``fpl.chip_planner`` (plan to the deadline, value of waiting,
  team planned around the chip). Double and blank gameweeks beyond the
  horizon are known ``NOTICE_WEEKS`` ahead, never further.

**Pass rule, fixed before running:** the planner goes live only if it scores
more points than ``today`` in each of the three seasons (mean over the three
starting squads). The comparison with ``today_halves`` is reported too.

Run with ``uv run python -m fpl.chip_calibration`` (about 8 minutes).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from fpl import backtest as B
from fpl import chip_planner as P
from fpl import optimise as O
from fpl import transfer_calibration as C
from fpl.league import CHIP_NAMES

SEASONS: list[str | None] = [None, "2024-25", "2023-24"]  # None = 2025-26, as in transfer_calibration
POLICIES = ["none", "today", "today_halves", "planner"]
VARIANTS = (0, 1, 2)
NOTICE_WEEKS = 8            # doubles / blanks are known about this far ahead (fixed before running)
LIVE_RULES = {"ft_value": O.FT_VALUE_XP, "risk_sd": None, "risk_weight": 0.0}
RESULTS_CSV = C.TABLES_DIR / "chip_calibration.csv"
SUMMARY_JSON = C.TABLES_DIR / "chip_calibration_summary.json"

_S: dict[str, Any] = {}


def _init(season: str | None) -> None:
    _S["season"] = C.Season(C.load_forecasts(season=season), season)
    _, gw = B.load_backtest_season(season)
    _S["fixtures"] = gw.groupby(["team_name", "GW"])["fixture"].nunique().to_dict()
    _S["teams"] = sorted(gw["team_name"].unique())


def _score(wk: dict[str, Any], raw: dict, season: C.Season, g: int, info: dict, chip: str | None) -> float:
    """Real points for the week with the chip's effect."""
    played = lambda p: season.minutes.get((p, g), 0) > 0  # noqa: E731
    cap = wk["captain_id"]
    others = [p for p in wk["xi_ids"] if p != cap]
    vice = max(others, key=lambda p: raw.get((p, g), 0.0)) if others else None
    armband = cap if cap is not None and played(cap) else (vice if vice is not None and played(vice) else None)
    extra = season.points.get((armband, g), 0) if armband is not None else 0
    if chip == "bboost":
        return float(sum(season.points.get((p, g), 0) for p in wk["squad_ids"]) + extra)
    total = C.score_week(wk, raw, season, g, info)  # autosubs, captain x2
    return float(total + (extra if chip == "3xc" else 0))


def replay(policy: str, variant: int) -> dict[str, Any]:
    season: C.Season = _S["season"]
    fixtures = _S["fixtures"]
    squad = set(C.initial_squad(season, variant))
    info0 = season.info_at(C.START_GW)
    purchase = {p: info0[p]["now_cost"] for p in squad}
    bank = C.BUDGET - sum(purchase.values())
    ft = 1
    used: dict[tuple[str, int], int] = {}          # (chip, half) -> gameweek played
    weekly: dict[int, float] = {}
    chip_points: dict[str, float] = {}
    O.TRANSFER_BAR_MODE = "per_week"
    half = lambda g: 1 if g <= P.CHIP_HALF_BOUNDARY else 2  # noqa: E731
    available = lambda chip, g: (chip, half(g)) not in used  # noqa: E731
    for t in range(C.START_GW, C.LAST_GW + 1):
        ctx = season.context(t)
        info, raw = ctx["info"], ctx["raw"]
        weeks = ctx["weeks"]
        disc = {g: 0.9**i for i, g in enumerate(weeks)}
        for p in squad:
            info.setdefault(p, {"web_name": str(p), "position": season.position[p], "team": "?", "now_cost": purchase[p],
                                "status": "a", "chance_of_playing_next_round": None})
        pool = sorted(ctx["top"] | squad)
        value = {(p, g): raw.get((p, g), 0.0) for p in pool for g in weeks}
        sell = {p: C.sell_value(purchase[p], info[p]["now_cost"]) if p in squad else info[p]["now_cost"] for p in pool}
        no_hits = frozenset(weeks)
        args = (pool, value, info, squad, sell, bank, ft, weeks, disc)
        O.RESIDUAL_SD = ctx["residual_sd"]

        def solve_plan(chip_weeks: dict[int, str] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
            kw = dict(LIVE_RULES, **({"chip_weeks": chip_weeks} if chip_weeks else {}))
            base = O.solve_horizon(*args, no_hit_weeks=no_hits, **kw)
            plan, _, _, _ = O.recommend_transfers(base, *args, raw_weekly_xp=raw, uncertainty_k=None,
                                                  no_hit_weeks=no_hits, gate_later_weeks=False, **kw)
            return base, plan

        if t == C.START_GW:
            plan = O.solve_horizon(*args, held_weeks=frozenset(weeks))
            weekly[t] = _score(plan["weeks"][0], raw, season, t, info, None)
            continue
        base, plan = solve_plan()
        chip = None
        mine = [c for c in CHIP_NAMES if available(c, t)]
        if policy != "none" and mine:
            if policy in ("today", "today_halves"):
                gains: dict[str, dict[int, float]] = {c: {} for c in CHIP_NAMES}
                any_transfer_chip = any(available(c, g) for c in ("wildcard", "freehit") for g in weeks)
                for i, g in enumerate(weeks):
                    wk = plan["weeks"][i]
                    gains["bboost"][g] = sum(value[(p, g)] for p in wk["squad_ids"] - wk["xi_ids"])
                    gains["3xc"][g] = value[(wk["captain_id"], g)] if wk["captain_id"] is not None else 0.0
                    if any_transfer_chip:
                        prev_squad = squad if i == 0 else plan["weeks"][i - 1]["squad_ids"]
                        prev_bank = bank if i == 0 else plan["weeks"][i - 1]["bank_after"]
                        fh = O.solve_horizon(pool, value, info, prev_squad, sell, prev_bank,
                                             O.UNLIMITED_FREE_TRANSFERS, [g], {g: 1.0})
                        gains["wildcard"][g] = gains["freehit"][g] = fh["weeks"][0]["xi_value"] - wk["xi_value"]
                chip = P.todays_rule(gains, available, t, this_half_only=policy == "today_halves")
            else:
                def mult(p: int, g: int) -> float:
                    if g - t > NOTICE_WEEKS:
                        return 1.0
                    return float(fixtures.get((info[p]["team"], g), 0))

                def special(g: int) -> bool:
                    if g - t > NOTICE_WEEKS:
                        return False
                    return any(fixtures.get((team, g), 0) != 1 for team in _S["teams"])

                est = P.estimate_gains(plan, base["objective"] or 0.0, value, pool, info, squad,
                                       sell, bank, ft, weeks, disc, mine, mult, special, O.solve_horizon,
                                       solve_kwargs=dict(LIVE_RULES, no_hit_weeks=no_hits))
                chip_plan = P.plan_chips(est, t, weeks[-1])
                chip = chip_plan["play"]
                tg = P.targets(chip_plan, t, weeks)
                if tg:
                    base, plan = solve_plan(tg)  # the team planned around the chip
        wk = plan["weeks"][0]
        normal = _score(wk, raw, season, t, info, None)
        if chip == "freehit":
            fh = O.solve_horizon(pool, value, info, squad, sell, bank, O.UNLIMITED_FREE_TRANSFERS, [t], {t: 1.0})
            weekly[t] = _score(fh["weeks"][0], raw, season, t, info, None)
        elif chip == "wildcard":
            wc = O.solve_horizon(*args, no_hit_weeks=no_hits, **dict(LIVE_RULES, chip_weeks={t: "wildcard"}))
            wk = wc["weeks"][0]
            weekly[t] = _score(wk, raw, season, t, info, None)
        else:
            weekly[t] = _score(wk, raw, season, t, info, chip)
        if chip:
            used[(chip, half(t))] = t
            chip_points[f"{chip}_h{half(t)}"] = weekly[t] - normal
        if chip != "freehit":
            ins, outs = wk["transfers_in"], wk["transfers_out"]
            for p in outs:
                bank += sell[p]
                purchase.pop(p, None)
            for p in ins:
                bank -= info[p]["now_cost"]
                purchase[p] = info[p]["now_cost"]
            squad = (squad - outs) | ins
            assert len(squad) == 15 and bank >= -1e-6, (t, len(squad), bank)
            if chip != "wildcard":
                ft = min(O.MAX_FREE_TRANSFERS, ft - len(ins) + 1)
    scored = {g: v for g, v in weekly.items() if g > C.START_GW}
    return {"points": sum(scored.values()), "chips": {f"{c}_h{h}": g for (c, h), g in used.items()},
            "chip_points": chip_points}


def _job(job: tuple[str, int]) -> tuple[str, int, dict[str, Any]]:
    policy, variant = job
    return policy, variant, replay(policy, variant)


def run(season: str | None, workers: int) -> pd.DataFrame:
    jobs = [(p, v) for p in POLICIES for v in VARIANTS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(season,)) as ex:
        for policy, variant, res in ex.map(_job, jobs):
            rows.append({"season": season or "2025-26", "policy": policy, "variant": variant, "points": res["points"],
                         "chips": json.dumps(res["chips"]), "chip_points": json.dumps(res["chip_points"])})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict[str, Any]:
    wide = df.pivot_table(index=["season", "variant"], columns="policy", values="points")
    by_season = wide.groupby(level="season").mean().round(1)
    diff = (wide["planner"] - wide["today"])
    diff_h = (wide["planner"] - wide["today_halves"])
    passed = bool((by_season["planner"] > by_season["today"]).all())
    return {
        "by_season": by_season.reset_index().to_dict("records"),
        "planner_minus_today": {"mean": round(float(diff.mean()), 1), "se": round(float(diff.std(ddof=1) / np.sqrt(len(diff))), 1),
                                "wins": int((diff > 0).sum()), "replays": int(len(diff))},
        "planner_minus_today_halves": {"mean": round(float(diff_h.mean()), 1),
                                       "se": round(float(diff_h.std(ddof=1) / np.sqrt(len(diff_h))), 1),
                                       "wins": int((diff_h > 0).sum()), "replays": int(len(diff_h))},
        "passed": passed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--season", default="all", help="2025-26, 2024-25, 2023-24 or all")
    args = ap.parse_args()
    seasons = SEASONS if args.season == "all" else [None if args.season == "2025-26" else args.season]
    frames = []
    for s in seasons:
        t0 = time.time()
        df = run(s, args.workers)
        frames.append(df)
        print(f"{s or '2025-26'}: {time.time() - t0:.0f}s")
        print(df.pivot_table(index="variant", columns="policy", values="points").round(0).to_string())
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(RESULTS_CSV, index=False)
    summary = summarise(out)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print("\nMean season points (GW6-38) by policy:")
    print(pd.DataFrame(summary["by_season"]).to_string(index=False))
    for k in ("planner_minus_today", "planner_minus_today_halves"):
        v = summary[k]
        print(f"  {k}: {v['mean']:+.1f} +- {v['se']:.1f} points a season ({v['wins']} of {v['replays']} replays better)")
    print(f"  => planner {'PASSES' if summary['passed'] else 'does NOT pass'} the rule fixed before running "
          f"(more points than today's rule in every season)")
    print("\nChips played (gameweek) and points they added that week:")
    print(out[out["policy"] != "none"][["season", "policy", "variant", "chips", "chip_points"]].to_string(index=False))


if __name__ == "__main__":
    main()
