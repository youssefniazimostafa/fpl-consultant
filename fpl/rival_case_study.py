"""Step 18 case study: one past captain call replayed three ways.

For gameweek ``--gw`` (default 13) and your actual starting XI that week,
the close-call simulation (``fpl.goal_calls.captain_call``, same expected
points as frozen before that deadline) is run against:

* **old**: every rival's team and captain from the week before (what the
  model assumed);
* **forecast**: drawn rival squads / captains from ``fpl.rival_forecast``,
  fitted on gameweeks before that deadline only;
* **actual**: the teams and captains the rivals really played (hindsight,
  for reference).

Run with ``uv run python -m fpl.rival_case_study [--gw 13] [--player N.Jackson]``.
"""

from __future__ import annotations

import argparse

import pandas as pd

from fpl import goal_calls
from fpl import goals as G
from fpl import rival_forecast as RF
from fpl.simulation import load_rival_plans, simulate_options


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gw", type=int, default=13)
    ap.add_argument("--player", default="N.Jackson")
    args = ap.parse_args()
    gw = args.gw
    data = RF.Data()
    me = RF._team_id()
    T = RF.TABLES_DIR
    picks = pd.read_parquet(T / "league_picks.parquet")
    history = pd.read_parquet(T / "league_history.parquet")
    managers = pd.read_parquet(T / "league_managers.parquet")
    names = managers.set_index("manager_id")["entry_name"].to_dict()
    xp = {int(p): float(v) for p, v in data.scores(gw).items()}
    info = {p: {"web_name": data.name[p], "position": data.pos[p]} for p in data.pos}
    pid = next(p for p, n in data.name.items() if n == args.player)

    cs = RF.case_study(data, me, gw, args.player)
    rows = cs["rows"].copy()
    rows.insert(1, "team", rows["manager_id"].map(names))
    hist_before = history[history["gameweek"] < gw]
    totals = hist_before[hist_before["gameweek"] == gw - 1].set_index("manager_id")["total_points"]
    rows.insert(2, f"total_after_gw{gw - 1}", rows["manager_id"].map(totals))
    print(f"\nRival captains, GW{gw} (you had {int(totals[me])} points after GW{gw - 1}):")
    print(rows.drop(columns=["manager_id"]).sort_values(f"total_after_gw{gw - 1}", ascending=False).to_string(index=False))
    print(f"\n{args.player} as captain among {cs['rivals']} rivals: old method assumed {cs['old_assumed']}, "
          f"forecast expected {cs['forecast_expected']}, actually {cs['actual']}")

    mine = data.squad[(me, gw)]
    xi = sorted(mine["xi"])
    print(f"\nYour GW{gw} XI, expected points frozen before the deadline (you captained {data.name[mine['captain']]}):")
    print("  " + ", ".join(f"{data.name[p]} {xp.get(p, 0):.2f}" for p in sorted(xi, key=lambda p: -xp.get(p, 0))))
    print(f"  actual GW{gw} points: " + ", ".join(
        f"{data.name[p]} {data.points.get((p, gw), 0)}" for p in sorted(xi, key=lambda p: -xp.get(p, 0))[:6] + [pid]))

    old_plans = load_rival_plans(picks[picks["gameweek"] < gw], managers, me, xp)
    real_plans = load_rival_plans(picks[picks["gameweek"] <= gw], managers, me, xp)
    model = RF.fit(data, gw)
    fcs = [f for m in data.manager_ids if m != me for f in [RF.forecast_manager(data, model, m, gw)] if f]
    scenarios = RF.sample_plans(fcs, data.pos, RF.N_SCENARIOS)
    goals = G.load_goals()
    views = {"old (last week's teams)": (old_plans, None), "forecast (drawn teams)": (old_plans, scenarios),
             "actual (hindsight)": (real_plans, None)}
    for target in (G.LAST_GW, goal_calls.HALF_GW):
        print(f"\nClose-call simulation, goals {G.describe_goals(goals, target)}:")
        for label, (plans, scen) in views.items():
            state = goal_calls.league_state(hist_before, plans, me, scen)
            call = goal_calls.captain_call(xi, mine["captain"], xp, info, state, goals["goals"], target - gw)
            opts = "; ".join(
                f"{o['web_name']} {100 * o['chances']['first']:.2f}% win / {100 * o['chances']['top2']:.2f}% top 2"
                + (" [goal pick]" if o["is_goal_pick"] else "") for o in call["options"])
            jack = next((o for o in call["options"] if o["player_id"] == pid), None)
            print(f"  {label:<26} verdict: {call['verdict']:<9} goal pick: {call['goal_pick']['web_name']:<10} "
                  f"({'%s is a close option' % args.player if jack else '%s is not a close option' % args.player})")
            print(f"      {opts}")
    leader = int(totals.drop(index=me).idxmax())
    caps = sorted(xi, key=lambda p: -xp.get(p, 0))[:3] + ([pid] if pid in xi else [])
    caps = list(dict.fromkeys(caps))
    print(f"\nThis week only (chance of the league's top score / of outscoring the leader, {names.get(leader)}):")
    for label, (plans, scen) in views.items():
        sims = simulate_options([{"xi_ids": xi, "captain_id": c, "hits": 0} for c in caps], plans, xp, leader,
                                rival_scenarios=scen)
        print(f"  {label:<26} " + "; ".join(
            f"{data.name[c]} {100 * s['p_top_score']:.1f}% / {100 * s['p_beat_leader']:.1f}%" for c, s in zip(caps, sims)))


if __name__ == "__main__":
    main()
