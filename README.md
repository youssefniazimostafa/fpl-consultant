# XPert, your fantasy consultant

(Formerly "FPL Consultant". The app is now called XPert; its bundle identifiers, the
`~/Library/Application Support/FPL Consultant/` data folder and the Keychain service "FPL Consultant"
keep their old names on purpose, so saved keys, your saved plan, local data and the iPhone install
keep working. Logo, icons and font: `docs/brand/`.)

A personal Fantasy Premier League advisor: a Python pipeline models every
player's expected points, works out the transfers/captain/chip plan that
actually respects your free-transfer count and your mini-league standing,
and publishes the result as a static site (GitHub Pages) that refreshes
automatically every 3 hours.

It's built around one rule: **recommend what's actually correct given your
real situation**, not a generic "best XI". That means using your real free
transfer count (not just assuming you have one), only taking a -4 points
hit when it's genuinely justified, and being honest on the site when an
external data source (odds, Elo, xG) has gone stale or failed.

## What it does

- **Models expected points (xP)** per player per gameweek from recent form,
  minutes/starts, fixture difficulty (bookmaker odds blended with Elo and
  xG), set-piece duties, and the FPL scoring rules themselves -- not just
  FPL's own `ep_next`.
- **Recommends transfers** that respect your actual free-transfer count
  (rolled-over transfers included), only recommending a points hit when an
  important starter is flagged injured/suspended *and* the replacement's
  projected gain clearly beats the -4.
- **Builds a full squad plan**: starting XI, bench order, captain and
  vice-captain, for the next gameweek, after the recommended transfer(s).
- **Tracks your mini-league**: ownership/EO, rival swing threats, a
  chips-remaining grid, and a win-probability simulation for this
  gameweek and the rest of the season.
- **Grades itself**: every gameweek's predictions are logged before the
  deadline and scored against what actually happened, so the site's
  "Methods & track record" page shows real, live accuracy -- not just a
  one-off backtest.
- **Flags its own blind spots**: if ClubElo, Understat, or The Odds API
  fails or returns something implausible, the pipeline falls back to the
  last known-good data and the site shows a visible warning naming which
  source and how stale the fallback is.

## Pipeline stages

The scheduled job (`.github/workflows/update.yml`) runs `fpl.pipeline`,
which runs every stage below in order. Each stage's `main()` degrades
gracefully (prints a message and returns) if something it needs isn't
configured yet, so a partially-filled `config.json` still produces
whatever downstream panels it can.

| # | Stage (`python -m fpl.<name>`) | What it builds |
|---|---|---|
| 1 | `fetch` | `data/tables/*.parquet` from the public FPL API: players, teams, fixtures, gameweeks, your transfer history, your mini-league's managers/picks/history. |
| 2 | `odds`, `elo`, `understat` | External fixture-difficulty inputs -- bookmaker odds (The Odds API), club strength (ClubElo scrape), team/player xG (Understat). Each is independent; a failure in one doesn't stop the others. Each records its own health status and, on failure, falls back to its last known-good table (see [Source health](#source-health-and-fallbacks) below). |
| 3 | `features` | `features.parquet`: per-player, per-fixture inputs the model needs (scoring rates, start probability, fixture lambda/clean-sheet probability, set-piece duties), with a truthful `source` label per fixture (`odds`, `elo+xg`, `elo_only`, `xg_only`, or `league_avg`). |
| 4 | `xp` | Expected points per player per gameweek over the lookahead horizon, plus a frozen pre-deadline snapshot per gameweek for later scoring. |
| 5 | `league` | Your mini-league's ownership/EO, ownership swings, chips-remaining grid, strategy mode (chasing/protecting/balanced), and ("manual mode") converts a hand-transcribed `data/manual/league_snapshot.json` into the same tables if `league_id` isn't usable. |
| 6 | `rival_transfers` | A model of when each rival is likely to transfer, to anticipate incoming threats. |
| 6b | `rival_forecast` | Each rival's likely squad changes, captain and chip next gameweek, with probabilities (see [Anticipating rivals](#anticipating-rivals-built-not-in-use)). Built and published every run; used by the model only if `USE_RIVAL_FORECAST` is on. |
| 7 | `scoring` | Post-gameweek feedback: once a gameweek's deadline has passed and its scores lock, compares the frozen pre-deadline xP snapshot against what actually happened and appends to `data/accuracy/accuracy_log.csv`. Safe to run every 3 hours -- it's a no-op except right after a gameweek finishes. Also scores "You vs the consultant" (`fpl/consultant.py`): each gameweek's recommendation is frozen at the deadline in `data/recommendations/gw{N}.json` (written by `publish` before every deadline), then scored with real points under FPL's rules (captain/vice, automatic subs, chips, hits) next to your actual result, both read from the FPL API. Results go to `data/accuracy/consultant_vs_you.csv`. |
| 8 | `optimise` | The actual recommendation: best XI, transfer plan (respecting free transfers and the hit-justification policy), captain/vice-captain, chip plan. |
| 9 | `simulation` | Monte Carlo win-probability for this gameweek and the rest of the season, comparing the optimiser's recommended plan (exactly as `optimise` recommends it) against rolling the transfer. |
| 10 | `publish` | Writes `site/data/latest.json`, the one file the static site fetches. Every panel is `null` with a short `reason` if its config/table isn't available yet. Builds the one `decision` for the upcoming gameweek (`fpl/decision.py`): transfer or roll, hits and free transfers, XI, bench, captain, chip and the "why" text. Rule for transfer vs hold: in "chasing" mode follow the better chance of winning this week; otherwise follow the higher projected points. `verdict`, `xi`, `recommended_team` and `transfer_plan` are built from the same choice. |
| 11 | `check_consistency` | Fails the run (before the site deploys) if the recommendation contradicts itself, e.g. an incoming player missing from the team, the captain differing between panels (including the site's captain board, captaincy-risk and simulation panels), or hit/free-transfer numbers that don't add up. `publish` also runs it before writing, so a contradictory `latest.json` is never written. |

Two more modules are **not** part of the scheduled pipeline (one-off model
validation, not something that needs to re-run every 3 hours):

- `fpl.historical` / `fpl.backtest` -- clones reference repos of past
  seasons and backtests the model against simple baselines (PPG, last-5
  average, FPL's own `ep_next`), logging results to
  `fpl/backtest_results_log.csv`.
- `fpl.check_transfer_policy` -- a standing regression check (not a
  pytest suite) that the transfer-hit policy behaves correctly against a
  known scenario; prints `PASS`/`FAIL`.
- `fpl.migrate_prediction_snapshots` -- a one-off migration script, already
  run, that collapsed the old per-run timestamped prediction logs down to
  one frozen file per gameweek.

## Running it locally

Requires [`uv`](https://docs.astral.sh/uv/) and Python 3.14+ (see
`.python-version`); `uv` installs the right Python and every dependency in
`pyproject.toml`/`uv.lock` automatically.

```bash
# Run the whole pipeline once (fetch through publish and the consistency check):
uv run python -m fpl.pipeline

# Or run an individual stage while developing, e.g.:
uv run python -m fpl.optimise

# Regression-check the transfer-hit policy:
uv run python -m fpl.check_transfer_policy

# Check the published recommendation is consistent (runs in the pipeline too);
# --self-test breaks each rule once on a copy and checks it's caught:
uv run python -m fpl.check_consistency
uv run python -m fpl.check_consistency --self-test

# Check the consultant scorer reproduces FPL's official points (your GW10,
# every league manager's GW1-10, plus rule cases):
uv run python -m fpl.check_consultant_scoring

# Check the optimiser uses FPL's formation rules, not a fixed 4-4-2:
uv run python -m fpl.check_formation

# Re-calibrate the free-transfer rules (constants at the top of fpl/optimise.py)
# by replaying a whole season of transfer decisions (a few minutes per stage):
uv run python -m fpl.transfer_calibration --stage 1            # saved-FT value x margin
uv run python -m fpl.transfer_calibration --stage 2 --V 1.5 --k 0.3   # discount x reliability
uv run python -m fpl.transfer_calibration --stage oos --season 2024-25 --V 1.5 --k 0.3
uv run python -m fpl.transfer_calibration --stage sens --sweep V --season 2024-25

# Test the model's form weighting (half-life, shrinkage, spike damping,
# form-change detection) on 2025-26 and the unseen 2024-25 / 2023-24 (~5 min):
uv run python -m fpl.form_calibration

# Test the league-position risk dial (protect <-> chase) in simulated 10-manager
# leagues: tune on 2025-26, then check the chosen settings on 2024-25 / 2023-24:
uv run python -m fpl.strategy_calibration --stage tune
uv run python -m fpl.strategy_calibration --stage check --lam 0.15 --cap 1.0

# Test the goal-aware close-call rule (fpl/goals.py) against today's balanced
# mode in the same simulated leagues, 200 per season on 2025-26 / 2024-25 /
# 2023-24 (~2 hours; nothing is tuned, the pass rule is in fpl/goals.py):
uv run python -m fpl.goal_calibration

# Serve the site locally to view the result in a browser:
cd site && python3 -m http.server 8000
# then open http://localhost:8000
```

`fpl.odds` needs `ODDS_API_KEY` set in your environment (see below); every
other stage works with just the public FPL API.

## Close calls scored on your league goals

When captain or transfer options are close on expected points, XPert
compares each one's simulated chance of reaching your league goals
(`fpl/goals.py`, `fpl/goal_calls.py`, latest.json's `goal_calls`).

- **Goals**: set in the Mac app's Settings ("Your league goals"): finish 1st,
  top 2 or top 3, each with a weight, and "by" the end of the season, GW19 or
  another gameweek. Defaults (also what the published site uses): finish 1st
  (weight 2) and top 2 (weight 1), by the end of the season. Saved in the
  app's settings.json and passed to the pipeline, chat and plan review as
  `FPL_GOALS`.
- **Close call**: an option is close to the best one when its expected-points
  gap is within one standard deviation of the points difference between them,
  using the measured per-player projection errors (`RESIDUAL_SD`). Only close
  options are simulated; a clear expected-points winner always wins.
- **Simulation**: one shared draw per player (negative binomial with his xP as
  mean and his measured error as SD) for you and every rival's last confirmed
  XI and captain; the weeks after this one from each manager's weekly-score
  history; transfer options also carry their own rest-of-horizon points and
  saved-transfer value. 20,000 to 200,000 draws until the best option's lead is
  more than 2 simulation SEs; otherwise "too close to call" and expected points
  decide.
- **Shown** on the Recommended team captain card and the Planner ("This
  week's close calls"), and to the Live consultant and Your plan review
  through the `get_goal_chances` tool. `check_consistency` rule 13 checks the
  panel names the decision's own captain.
- **Auto**: not switched on (`USE_GOAL_AWARE = False`). Tested by
  `fpl.goal_calibration` against today's balanced mode in 200 simulated
  10-manager leagues per season, rule fixed before running (better weighted
  goal chance by more than 1 SE on every season, no goal or points loss beyond
  1 SE). 2025-26: weighted goal chance +0.003 ± 0.020 (fails); 2024-25:
  +0.263 ± 0.030, points +35 ± 3 (passes); 2023-24 didn't complete. So Auto
  keeps the 0.02 ownership tie-breaker and the goal chances are shown, not
  used for picks.

## Anticipating rivals (built, not in use)

`fpl/rival_forecast.py` forecasts what each rival does next gameweek, from
data available before the deadline, instead of assuming he keeps last week's
squad and captain:

- **Squad**: each current player's chance of being kept and a distribution
  over likely signings. Sell rates are the league's own pooled rates by
  situation (flagged, starter or bench, weak recent form), scaled by how
  active that manager has been and limited by his free transfers if he has
  never taken a hit; a Free Hit squad reverts. Signings mix simple experts
  (best expected points, last week's haulers, overall ownership, owned in
  the league, ownership rising), limited to what he can afford.
- **Captain**: a mixture of experts (same as last week, highest expected
  points, his favourite so far, last week's best scorer, the league's
  captain last week, a player he buys this week), with weights fitted on
  that manager's own earlier weeks.
- **Chips**: a weekly chance for each chip he holds (league usage rate, his
  own readiness, x3 in a double gameweek, higher near the chip deadline).

**Test** (`uv run python -m fpl.rival_forecast --test`), rule fixed before
running: beat "same as last week" on captain log loss, league captaincy
error, held-player Brier and league ownership error, with captain accuracy
no worse. Result on GW2-13 (106 rival-weeks):

| Measure | Forecast | Same as last week |
|---|---|---|
| Captain accuracy | 74.5% | 75.5% |
| Captain log loss | 1.272 | 1.292 (1.204 at its best possible setting) |
| League captaincy error (MAE per player) | 0.0070 | 0.0049 |
| Held players (Brier) | 0.0690 | 0.0849 |
| League ownership error (MAE per player) | 0.0311 | 0.0275 |

It beats the baseline only on held players, so `USE_RIVAL_FORECAST = False`:
the forecast is built every run and published (`latest.json`'s
`rival_forecast`, with `in_use: false`), and nothing uses it for picks.
`FPL_RIVAL_FORECAST=1` turns it on for one run: expected ownership and
captaincy then replace last week's in the ownership tilt, captain board,
captaincy risk and captain text, and the win chances, close calls and season
simulation play each block of draws against a different drawn league (squad,
captain and chip per rival). `uv run python -m fpl.rival_case_study` replays
the GW13 captain call against last week's teams, the forecast and what
rivals really did.

## Chip planning to the deadline (built, not in use)

`fpl/chip_planner.py` plans each chip you hold from now to its deadline
(GW19, then GW38), not only over the 5-week plan: an estimated gain for
every week (from the plan inside the horizon; beyond it from fixtures,
counting doubles and blanks, with a wider uncertainty), the value of waiting
worked back from the deadline (use it or lose it), one chip a week, and the
team planned around the chip (`solve_horizon(chip_weeks=...)`: the bench is
built before a Bench Boost, the captain counts three times for Triple
Captain, a later Free Hit week is taken out of the normal plan). The
simulation's options also list this week's win chances with each chip
(`simulation_options.json`'s `chips`); rivals' own chips are in those
chances when the rival forecast is in use.

**Test** (`uv run python -m fpl.chip_calibration`, about 8 minutes): the
season replay with chips played for real, rule fixed before running: more
points than today's rule in each of the three seasons. Mean points GW6-38
over three starting squads:

| Season | No chips | Today's rule | Today's rule, chips kept to their half | Planner |
|---|---|---|---|---|
| 2025-26 | 1809.3 | 1949.7 | 1951.0 | 1992.7 |
| 2024-25 | 2051.3 | 2076.0 | 2076.0 | 2088.7 |
| 2023-24 | 1903.3 | 1967.3 | 1967.3 | 1899.3 |

Planner minus today's rule: -4.1 ± 20.2 points a season (5 of 9 replays
better). It loses 2023-24, so `USE_CHIP_PLANNER = False` and chips follow
today's rule; `FPL_CHIP_PLANNER=1` turns the planner on for one run.

## How to run the app

`app/` is a macOS desktop app (Tauri v2 + React/TypeScript) for personal use,
not signed or distributed. Every page has a status bar (next-deadline
countdown, when the data was generated, data source, Refresh button). The
home page, **Recommended team**, is built: the recommended XI on a pitch, the bench,
transfers, captain, chips and a plain-English "Why this team" (screenshots in
`docs/screenshots/`). **Last gameweek** shows where your points came from in the latest finished
gameweek: your team as played (auto-subs, captain) with each player's points
against what was expected and a plain reason from FPL's own breakdown, from
the `last_gameweek` section (`fpl/last_gameweek.py`); it's only shown when
the total matches your official FPL points. **League** is built too: your position and chances, the
standings (tap a team to see its last confirmed team on a pitch), rivals in
your area, who owns what, popular players you don't own and differentials,
from `latest.json`'s `league_page` section (`fpl/league_page.py`). **FPL
overview** covers FPL as a whole: top projected points by position, best
captain options, slept-on players (with a streak badge), players in form,
cheap high scorers and injury news, from the `overview` section
(`fpl/overview.py`). **Planner** shows the next six gameweeks at a glance:
planned transfers with free transfers and any hit, the best week for each chip
you still have, and your players' fixtures coloured by FPL's own difficulty
(`planner` section, `fpl/planner.py`); its first week is the decision itself.
**Analytics** is the page for technical detail, in three tabs (what happened,
what's expected, what to do), with charts bundled locally (Chart.js) and the
`analytics` section (`fpl/analytics.py`). **Team of the week** shows the best
squad anyone could legally have picked for the latest finished gameweek, and
Last gameweek has a "Best you could have done" card (`fpl/hindsight.py`,
validated with `uv run python -m fpl.check_hindsight`).

The shared design system lives in `app/src/theme/` (colours, radii and font
in `theme.ts`, styles in `theme.css`, club colours in `clubColours.ts`) and
`app/src/components/` (Shirt, PlayerTile, Pitch/Bench, Card/Pill, app
chrome). Shirts use each club's real shirt image from the FPL site (personal
use only), cached in `~/Library/Application Support/FPL Consultant/shirts/`,
with a drawn club-colours shirt as the fallback. Set `SHIRT_STYLE` in
`app/src/config.ts` to `"club-colours"` to use only the drawn shirts, e.g.
before sharing the app.

Needs Node, the Rust toolchain (`rustup`), `uv` and `git` on your PATH.

```sh
cd app
npm install
npm run tauri dev                          # development, with hot reload
npm run tauri build -- --bundles app       # builds the .app
```

The built app is `app/src-tauri/target/release/bundle/macos/XPert.app`.
Drag it into Applications.

- **Data:** on launch it loads the latest local `latest.json` (from your last
  Refresh) if there is one, otherwise the published site's, otherwise (when
  offline) the last published copy it saved. The status bar shows which one
  is in use.
- **Refresh:** runs the full pipeline locally and reloads the data when it
  finishes. It runs in its own copy of the repo,
  `~/Library/Application Support/FPL Consultant/engine/` (cloned on first
  use, reset to GitHub's `main` before every run), never in this dev repo,
  and it never commits or pushes from there. `ODDS_API_KEY` is passed through
  only if it's set in your shell; without it the pipeline skips the odds feed.
  The first Refresh is slower because it clones the repo and installs the
  Python environment.
- **Betting odds in app refreshes:** the ⚙ button in the status bar opens
  Settings, where you paste your The Odds API key once. It's stored only in
  the macOS Keychain (service "FPL Consultant") and passed to the pipeline at
  each Refresh; it's never written to a file, the logs or `latest.json`.
- **Live consultant:** the "Live consultant" button in the status bar opens a
  chat for quick questions about the recommendation. Answers come from Claude
  (default Claude Opus 5.5 at low effort; Sonnet 5.5 or Haiku 5.5 can be
  picked in Settings) using only the app's own data: the decision, "Why this
  team", the strategy mode, and four tools in `fpl/chat_tools.py`
  (`get_player`, `compare_players`, `what_if` -- a re-solve with the
  optimiser -- and `get_league_context`). The app's backend runs `fpl/chat.py`
  in the engine copy with your Anthropic key, which is stored only in the
  macOS Keychain (add it in Settings). The conversation lives only in memory:
  Clear, closing the panel or quitting wipes it. Each answer shows a rough cost.
- **Your plan (Planner, Mac app only):** pick your own transfers (out from your
  squad, in from any player via search), captain, vice-captain and chip. It's
  checked live (budget with selling prices, 3 per club, squad shape, free
  transfers and hits). "Save plan" stores it only in
  `~/Library/Application Support/FPL Consultant/my_plan.json` (outside the
  repo and the engine copy; never committed, pushed or published, and the
  pipeline never reads it, so the recommendation can't change because of it)
  and runs `fpl/my_plan.py review` in the engine copy: the points comparison
  with the recommendation (the chat's `what_if` engine), the chances against
  your rivals (the simulation), and, with an Anthropic key, the consultant's
  written review (`fpl/chat.py` with its grounding rules). Without a key you
  get the checks and the comparison only. Hidden in the web/iPhone viewer.
- **Diagnostics:** `~/Library/Application Support/FPL Consultant/app.log`
  (restarted on each launch) records what was loaded and each refresh's
  stages and result. Launching with `FPL_CONSULTANT_AUTOREFRESH=1` (e.g.
  `open --env FPL_CONSULTANT_AUTOREFRESH=1 "XPert.app"`) starts one
  Refresh automatically, which is useful for testing. Two more test aids:
  `FPL_CONSULTANT_WINDOW=390,844` opens the window at that size (for
  screenshots), and `FPL_CONSULTANT_SIMULATE_OFFLINE=1` makes the app act as
  if there were no network, using only its saved data and cached shirts. `FPL_CONSULTANT_TAB=league`,
  `FPL_CONSULTANT_RIVAL=<manager id>` and `FPL_CONSULTANT_SCROLL=1` open a tab,
  a rival's team and scroll to the bottom, also for screenshots.
  `FPL_CONSULTANT_TEST_FAIL=1` makes Refresh run a stand-in pipeline that
  fails (to test the error banner); `FPL_CONSULTANT_AUTOREFRESH=2` starts two
  refreshes at once (to test the guard).

## On your iPhone (view-only)

The app's front end has two modes (`app/src/platform.ts`): **desktop** (the
Mac app: Refresh, Live consultant, Settings) and **viewer** (web and iPhone:
read-only). Viewer mode reads the published
`https://youssefniazimostafa.github.io/fpl-consultant/data/latest.json`,
loads shirts straight from FPL's image server (drawn shirt if that fails),
keeps the last good data on the device for offline use ("Offline: showing
data from ..."), and has no Refresh, no chat, no Settings, no keys and no
Python. Updates arrive with the workflow's runs (twice a day plus the
pre-deadline run).

### Home-screen web app

Published with every workflow run at
**https://youssefniazimostafa.github.io/fpl-consultant/app/** (built by the
workflow from `app/` with `npm run build:web`; the rest of the site is
untouched). To add it to your iPhone:

1. Open the link above in **Safari** (not Chrome).
2. Tap the **Share** button (square with an arrow; on newer iOS it's in the
   "..." menu at the bottom right).
3. Scroll down and tap **Add to Home Screen**.
4. Keep the name "XPert", make sure **Open as Web App** is on (if
   shown), and tap **Add**.

It opens full-screen from the home-screen icon, without Safari's bars.

### Real iPhone app (Tauri iOS, free Apple ID)

Built from the same front end (`npm run build:ios`) into an Xcode project
in `app/src-tauri/gen/apple` (bundle id `com.youssefmostafa.fplconsultant`,
set in `app/src-tauri/tauri.ios.conf.json`, so the Mac app's identity is
unchanged). The Rust backend's desktop code (refresh, chat, Keychain) is
compiled only for macOS (`#[cfg(desktop)]` in `src-tauri/src/lib.rs`).

Tools (already installed on this Mac): Xcode, the Rust targets
`aarch64-apple-ios` and `aarch64-apple-ios-sim`, and `xcodegen`,
`cocoapods` and `libimobiledevice` from Homebrew.

- Simulator: `cd app && ./scripts/iphone-install.sh --simulator`
- Your iPhone: `cd app && ./scripts/iphone-install.sh` (one-time setup below)

**One-time setup (needs you):**

1. Open **Xcode** once and accept anything it asks to install.
2. Xcode > **Settings...** > **Accounts** > **+** > **Apple ID** > sign in.
   A team called "<your name> (Personal Team)" appears.
3. Select that team, click **Manage Certificates...** > **+** >
   **Apple Development** > **Done**. (The script reads your team ID from
   this certificate; nothing about your Apple ID is stored in the repo.)
4. Plug the iPhone into the Mac with a cable, unlock it, tap **Trust** on
   "Trust This Computer?" and enter your passcode.
5. On the iPhone: **Settings > Privacy & Security > Developer Mode** > on >
   **Restart**, then after the restart tap **Turn On** and enter your
   passcode. (If Developer Mode isn't listed, open Xcode > **Window** >
   **Devices and Simulators** with the phone plugged in, wait for it to
   finish "preparing", then look again.)
6. In Terminal: `cd ".../fpl-consultant/app" && ./scripts/iphone-install.sh`
   (keep the phone unlocked). It builds the signed app, installs it with
   `xcrun devicectl` and opens it. With several iPhones plugged in, choose
   one with `IPHONE_DEVICE="iPhone YM" ./scripts/iphone-install.sh`.
   If it says the bundle identifier isn't available, change `identifier` in
   `app/src-tauri/tauri.ios.conf.json` (e.g. add `.app` at the end), run
   `npx tauri ios init --ci` and try again.
7. The first time, the app won't open ("Untrusted Developer"). On the
   iPhone: **Settings > General > VPN & Device Management** > under
   "Developer App" tap your Apple ID > **Trust**. Then open the app.

### Reinstalling the iPhone app every 7 days

Apps signed with a free Apple ID stop opening after 7 days. To renew:

1. Plug the iPhone into the Mac and unlock it.
2. In Terminal:
   ```
   cd "/Users/youssef/Desktop/Graduate Classes and Materials/PROGRAMMING FOR BUSINESS /Online Website Repo/fpl-consultant/app"
   ./scripts/iphone-install.sh
   ```
3. Wait for "Done: FPL Consultant is installed and open on <your iPhone>"
   (a few minutes). That's it: no need to trust it again unless you deleted
   the app. If it instead says iOS won't open it until you trust your
   developer certificate, do step 7 of the one-time setup once, then open
   the app from the home screen.

To check it's on the phone: `xcrun devicectl device info apps --device
"iPhone YM" --bundle-id com.youssefmostafa.fplconsultant` (with
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` in front if
`xcode-select -p` doesn't point at Xcode).

(The script uses `tauri ios build` + `devicectl`, not `tauri ios run`: in
tauri-cli 2.12.4 `ios run` deletes its temporary ExportOptions.plist before
exporting, so it fails with "Couldn't load -exportOptionsPlist". Fixed
upstream in tauri PR #14712, not yet released.)

(If the script says no signing certificate was found, repeat steps 2-3 of
the one-time setup; Xcode may have signed you out.) Free accounts can have
at most 3 such apps on a phone at once.

## Pre-deadline snapshot run

Besides the 3-hourly schedule, `update.yml` has an hourly cron (minute 45)
whose first job, `gate`, runs `.github/scripts/deadline_gate.py` (standard
library only, no `uv sync`). It lets the full pipeline run only once per
deadline: when the deadline is 1-2 hours away (or, if GitHub delayed the cron
past that, down to 15 minutes before) and no recommendation snapshot from the
final 2 hours is on `origin/main` yet. Every other hourly run skips the full
job and ends in seconds as a success, without deploying or committing.
Scheduled, push and manual runs always run in full. `fpl.publish` never
overwrites a snapshot taken in the final 2 hours, so
`data/recommendations/gw{N}.json` is the one from 1-2 hours before the
deadline.

### Backup trigger for the hourly pre-deadline run

GitHub's own scheduled runs can be late or skipped for hours. A free
external scheduler can call the workflow at :45 every hour instead; the call
goes through the same deadline gate, so it only runs the pipeline once per
deadline and skips (in seconds, green) otherwise.

1. **Create a token** (github.com → Settings → Developer settings →
   Personal access tokens → Fine-grained tokens → Generate new token):
   name `fpl-consultant hourly trigger`; expiry 1 year; Repository access →
   Only select repositories → `fpl-consultant`; Permissions → Repository
   permissions → **Actions: Read and write** (nothing else). Copy the token.
   It goes only into the scheduler below, never into this repo.
2. **Create the cron job** at [cron-job.org](https://cron-job.org) (free
   account): Create cronjob →
   - URL: `https://api.github.com/repos/youssefniazimostafa/fpl-consultant/actions/workflows/update.yml/dispatches`
   - Schedule: every hour at minute 45 (time zone UTC)
   - Advanced → Request method: `POST`
   - Headers: `Authorization: Bearer <your token>`,
     `Accept: application/vnd.github+json`,
     `X-GitHub-Api-Version: 2022-11-28`
   - Request body: `{"ref":"main","inputs":{"pre_deadline_check":"true"}}`
   - Save, then "Test run": it should return HTTP 204, and a
     `workflow_dispatch` run appears in the Actions tab with the `update`
     job skipped (unless a deadline is 1-2 hours away).

### Cron backup in use

Two cron-job.org jobs trigger the workflow through `workflow_dispatch`:

- **"FPL pre-deadline check"**: hourly at :45, with input `pre_deadline_check` = true
  (goes through the deadline gate, so only one run freezes each recommendation);
- **"FPL full refresh"**: at 06:00 and 18:00, with no inputs (a normal full run).

Both use a fine-grained GitHub token limited to this repo's Actions
(read and write). **It expires on 15 June 2027 and must be renewed then**
(create a new one with the same settings and paste it into both jobs).
Never put the token in the repo.

## `config.json` fields

All fields are optional -- an empty or missing `config.json` still runs
the pipeline, just with the panels that need it unavailable.

| Field | Type | Meaning |
|---|---|---|
| `my_entry_id` | number | Your FPL entry/team ID, from the URL of your team's "Points" page (`team_id` is accepted too, as a backward-compatible alias). Needed for every "your team" panel: transfer plan, XI, captain, free transfers. |
| `league_id` | number | Your mini-league's ID, for the standing/ownership/rival panels. If your league's API endpoint isn't usable, a hand-transcribed `data/manual/league_snapshot.json` can be used instead -- see `fpl/league_snapshot.py`. |
| `free_transfers` | number or `null` | Overrides the free-transfer count the pipeline would otherwise calculate from your entry's transfer history. Leave `null` to use the calculated value (shown on the site either way); only set this if you've found a real discrepancy with the FPL app. |
| `strategy` | `"chasing"` / `"protecting"` / `"balanced"` | Overrides the automatically-derived strategy mode (based on your mini-league gap to the leader), which trades off expected points against variance. |
| `bank_override` | number | Overrides your in-the-bank money, if it can't be read correctly from the API. |
| `horizon` | number | How many gameweeks ahead the optimiser/simulation look (default 5). |
| `avoid` | list of player IDs | Players the optimiser should never recommend (e.g. a club you don't trust, or someone you already know you're not touching). |
| `rival_window_points` | number | Point gap that counts as "in rival-catching-up window" for the standing panels. |
| `differential_exclude_managers` | list of manager names | Rivals to exclude from the "differential" (low-ownership pick) calculation. |
| `p_start_overrides` | list of `{player, value, reason, date}` | Manual press-conference-news overrides for a player's start probability (replaces, not scales, the modelled value) for news the data can't see yet. |
| `override_reasons` | object | Free-form notes documenting *why* an override above was set -- not read by any code, just a changelog for your own future reference. |

## `ODDS_API_KEY` secret

`fpl.odds` fetches bookmaker odds from [The Odds API](https://the-odds-api.com)
(free tier is enough). Get a free key, then:

- **Locally**: `export ODDS_API_KEY=...` before running the pipeline.
- **GitHub Actions**: add it as a repository secret named `ODDS_API_KEY`
  (Settings → Secrets and variables → Actions) -- the workflow reads it
  from `secrets.ODDS_API_KEY`. Never commit it to any file.

If it's missing, `fpl.odds` records a "failed" source-health status with a
clear "ODDS_API_KEY not set" message, falls back to the last good odds
table if one exists, and the pipeline otherwise continues unaffected --
fixture difficulty just falls back further to Elo/xG/league-average.

## Source health and fallbacks

ClubElo and Understat are both scraped from endpoints that aren't an
official, documented API, and have each broken silently before. Every
external source (`fpl_api`, `odds`, `elo`, `understat`) now goes through
`fpl/source_health.py`:

- A **sanity check** (team coverage, plausible value ranges) runs on every
  fetch; a failed check is treated the same as an empty fetch.
- On failure, the pipeline **falls back to the last known-good table**
  (committed at `data/last_good/<source>.parquet`) instead of silently
  losing that input, and records a `"stale"` status.
- If there's no fallback either, it records `"failed"`.
- The result is published in `latest.json`'s `source_health` panel, and
  the site shows a warning banner naming which source is degraded and how
  old the fallback data is.

## How the site is deployed

`.github/workflows/update.yml` runs on a schedule (every 3 hours), on
manual dispatch, and on any push touching `fpl/`, `site/`, `config.json`
or the app's front end (`app/src/`, ...). Each run:

1. Runs `uv run python -m fpl.pipeline` (writes `site/data/latest.json`
   and the small data files the pipeline needs to persist: prediction
   snapshots, the accuracy log, and the source-health fallback tables).
2. Commits those data files back to `main` (`fpl-bot`).
3. Deploys the `site/` folder straight to GitHub Pages via
   `actions/upload-pages-artifact` + `actions/deploy-pages` -- no build
   step; `site/index.html` is plain HTML/CSS/JS that fetches
   `data/latest.json` at load time. Before that it builds the home-screen
   web app (`app/`, `npm run build:web`) into `site/app/`, so it's
   published at `/fpl-consultant/app/` (if that build fails, the site still
   deploys and the run is marked failed).

## Champions League mode (UCL Fantasy 2026/27)

The PL | UCL switch opens XPert's Champions League mode. It is kept apart
from the PL game: code in `ucl/`, data in `data/ucl/`, its own workflow
(`.github/workflows/ucl.yml`, which only commits `data/ucl/` and never
deploys Pages). The app reads `data/ucl/latest.json` straight from the
repo on GitHub.

- `ucl/rules.py`: every game rule (squad, budget, club limits by stage,
  free transfers, chips, between-days changes, auto-subs, scoring) with a
  self-test (`uv run python -m ucl.rules`), which also checks the scoring
  against UEFA's own points for every stored appearance.
- `ucl/feed.py`, `ucl/backfill.py`: UEFA's public feeds (no login), polite
  (one request at a time, 1.5 s apart), with last-good fallbacks.
- `ucl/model.py`, `ucl/knockout.py`, `ucl/backtest.py`: expected points,
  league-table/knockout simulation, and a no-lookahead backtest.
- `ucl/optimise.py`, `ucl/between_days.py`, `ucl/pipeline.py`: squad and
  plan, between-days advice, the published file.
- `uv run python -m ucl.pipeline` runs everything;
  `uv run python -m ucl.check_consistency [--self-test]` checks the output.

Runs are timed from the fixture list (`ucl/schedule.py`): the evening
before a deadline, 2 hours before it (this run freezes the recommendation),
3.5 hours after each match day but the last, and 08:00 the next morning.
The hourly check (`15 * * * *`) only runs when a slot is due; a full
refresh runs at 06:00 and 18:00 UTC. cron-job.org backups (same token as
the PL jobs): "XPert UCL slot check", hourly at :15, `workflow_dispatch` of
`ucl.yml` with input `slot_check` = true; "XPert UCL full refresh", 06:00
and 18:00, no inputs.

Reading your own UCL team needs a UEFA login, so XPert recommends the squad
to create and gives its advice for that squad. The game average is an
estimate from ownership for the same reason.
