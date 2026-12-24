"""Trade Copier app: one page with buttons for everything. Run: python app.py, then open http://127.0.0.1:8765
Checks the top crypto traders every 5 minutes and every House member's trade filings every 30 (or when you press Check now).
New trades wait for your Copy/Skip; exits of copied trades happen automatically. Paper money only.
Relearns every 6 hours. Each market (crypto, stocks) has its own autopilot that copies STRONG trades by itself; it only unlocks
once that market's live track record proves an edge, or runs as a paper experiment if you start it.
"""
import json, os, statistics, threading, time, traceback
from collections import Counter
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import copier, crypto_copier, learn, replay, scout, shadow, signals
copier.load_env()  # .env settings (trade sizes) before the first page load

HERE = Path(__file__).parent
APP_FILE = HERE / "app_state.json"  # waiting proposals + activity log, so a restart loses nothing
PORT, CHECK_EVERY, RETRY_AFTER = 8765, 5 * 60, 2 * 60  # crypto traders every 5 min; a failed check is retried after 2 min
CONGRESS_EVERY = 30 * 60  # House filings change a few times a day: no need to download their index every 5 min
last_congress = 0.0
# relearn schedules: crypto's patterns change within weeks and new trades are graded every hour, so every 2 hours;
# stocks get new data about once a day (filings; insider copies graded 10 trading days later)
RETRAIN_EVERY = {("crypto",): 2 * 3600, ("congress", "insiders"): 24 * 3600}
AUTO_MAX_PER_CHECK = 20
MAX_SAME_SIDE = 5  # crypto autopilot: at most 5 open copies long and 5 short (strong picks bunch up in one direction)  # autopilot copies up to 20 strong trades per 5-minute check
EXPIRE_AFTER = 10 * 60  # seconds a crypto trade waits for you
INSIDER_EXPIRE = 3 * 86400  # seconds after filing a company insider's buy waits for you
MARKETS = ("crypto", "stocks")
# loss guard: last 10 autopilot trades losing more than ~1% each on average -> pause + relearn ($100 crypto, $1000 stock copies)
GUARD_LAST, GUARD_MAX_TRIPS, GUARD_LOSS = 10, 3, {"crypto": -10.0, "stocks": -100.0}
BASE_SIZE = {"crypto": ("CRYPTO_DOLLARS_PER_TRADE", "100"), "stocks": ("DOLLARS_PER_TRADE", "1000")}  # .env setting, default
STAKE_BLOCK, STAKE_MAX = 10, 4  # autopilot earns x2..x4 trade size by its latest blocks of 10 closed trades each making money
KEEP = ("pending", "log", "traders", "last_check", "ap", "security", "graduates", "promoted")
NEW_AP = {"on": False, "forced": False, "guard_since": "", "guard_trips": [], "resume": False, "user_off": False}

lock = threading.RLock()
wake = threading.Event()
saved = json.loads(APP_FILE.read_text()) if APP_FILE.exists() else {}
if "ap" not in saved and "autopilot" in saved:  # state saved before stocks had an autopilot: it was crypto's
    saved["ap"] = {"crypto": {"on": saved["autopilot"], "forced": saved.get("forced", False), "guard_since": saved.get("guard_since", ""),
                              "guard_trips": saved.get("guard_trips", []), "resume": saved.get("resume_after_retrain", False)}}
S = {"pending": [], "log": [], "traders": [], "last_check": None, "security": [], "graduates": [], "grad": [], "promoted": [], **{k: v for k, v in saved.items() if k in KEEP},
     "crypto": None, "stocks": None, "next_check": None, "checking": False, "error": None, "training": False,
     "model": None, "auto": {}, "scout": None, "accounts_at": None}
S["ap"] = {m: {**NEW_AP, **S.get("ap", {}).get(m, {})} for m in MARKETS}
snapshot = b"{}"
S["promoted"] = [S["promoted"]] if isinstance(S["promoted"], str) else S["promoted"] or []  # saved when only one could be promoted


def ap(m):
    """That market's autopilot state: on, forced (a paper experiment), guard_since, guard_trips, resume."""
    return S["ap"][m]


def closed_trades(m):
    """(autopilot's closed trades with real P&L, how many of its copies are open) for one market."""
    if m == "crypto":
        ledger = crypto_copier.load_ledger()
        return ([h for h in ledger["history"] if h.get("auto") and "pnl" in h],
                sum(bool(p.get("auto")) for p in ledger["positions"].values()))
    sources = json.loads(copier.SOURCES_FILE.read_text()) if copier.SOURCES_FILE.exists() else {}
    return [h for h in copier.stock_history() if h.get("auto")], sum(copier.is_auto(v) for v in sources.values())


GRAD_TRADES, GRAD_DAYS, GRAD_AVG = 50, 30, 0.005  # graduation: 50+ closed paper trades over 30+ days averaging +0.5%+
FAST_N, FAST_DAYS = 20, 7  # fast track: passes every test on its blind 30-day replay, then confirms live: 20+ trades, 7+ days, avg +0.5%+
REPLAY_EVERY = 24 * 3600
EVID_DAYS, EVID_MOVE = 14, 0.02  # evidence graduation: 14+ trading days, through a week BTC rose 2%+ and one it fell 2%+


def grade(trades):
    """Has a strategy earned real money? Judged only on autopilot's own closed paper trades (real exits and fees),
    oldest first. All five must hold: enough trades, over enough time, a meaningful average, profitable in each third
    of its history (not one lucky streak), and total profit bigger than its worst losing stretch."""
    n = len(trades)
    rets, pnls = [h.get("ret", 0.0) for h in trades], [h["pnl"] for h in trades]
    days = (datetime.fromisoformat(trades[-1]["time"]) - datetime.fromisoformat(trades[0]["time"])).days if n else 0
    thirds = [rets[i * n // 3:(i + 1) * n // 3] for i in range(3)]
    peak = run = drawdown = 0.0
    for x in pnls:
        run += x
        peak = max(peak, run)
        drawdown = max(drawdown, peak - run)
    avg = sum(rets) / n if n else 0.0
    checks = {f"{GRAD_TRADES}+ trades": n >= GRAD_TRADES, f"{GRAD_DAYS}+ days": days >= GRAD_DAYS,
              "avg +0.5%+": avg >= GRAD_AVG, "profitable every third": n >= 3 and all(sum(t) > 0 for t in thirds),
              "profit > worst drop": sum(pnls) > drawdown}
    return {"n": n, "days": days, "avg": avg, "net": sum(pnls), "drawdown": drawdown, "checks": checks, "ok": all(checks.values())}


def who(h):
    """Which trader / member an autopilot trade copied."""
    if h.get("rep"):
        return h["rep"]
    if h.get("source"):
        return crypto_copier.short_addr(h["source"])
    return ((h.get("feats") or {}).get("trader") or "").replace("trader ", "") or None


def popup(text):
    """Tell the user something that needs them: in the activity log, and as a desktop message box on top of everything."""
    log(" ".join(text.split()))  # one line in the activity log
    if os.name == "nt":  # its own thread: the box waits for OK without holding up the copier
        import ctypes
        threading.Thread(target=ctypes.windll.user32.MessageBoxW, args=(0, text, "Trade copier", 0x40 | 0x40000), daemon=True).start()


def graduation():
    """Grade every strategy: each market's whole autopilot, and copying each trader/member (once they have 10+ trades).
    Tells you when one graduates (ready to consider real money) or loses it."""
    rows = []
    for m in MARKETS:
        trades = closed_trades(m)[0]
        rows.append({"name": f"{m.title()} autopilot", "market": m, **grade(trades)})
        by = {}
        for h in trades:
            if who(h):
                by.setdefault(who(h), []).append(h)
        rows += [{"name": f"{m.title()}: copy {k}", "market": m, **grade(v)} for k, v in by.items() if len(v) >= 10]
    rows += [{"name": f"Practice: {k}", "market": "crypto", "open": n_open, **fast_track(k, closed)}
             for k, (closed, n_open) in shadow.trades().items()]  # practice strategies, graded the same way
    now = {r["name"] for r in rows if r["ok"]}
    for name in sorted(now - set(S["graduates"])):
        log(f"GRADUATED: '{name}' passed every test on its paper trades. It's a candidate for real money; "
            "moving it is your decision (the copier is paper-only until reviewed).")
    for name in sorted(set(S["graduates"]) - now):
        log(f"'{name}' lost its graduation: its recent paper trades no longer pass every test.")
    S["graduates"] = sorted(now)
    # every practice strategy that graduated (fully, or by fast track) trades for the autopilot at once, best avg first
    promoted = [r["name"][len("Practice: "):] for r in sorted(rows, key=lambda r: -r["avg"])
                if r["name"].startswith("Practice: ") and r["name"][len("Practice: "):] in shadow.STRATEGIES and (r["ok"] or r.get("fast"))]
    # (own-trade books that graduate are announced like every strategy; the autopilot copies proposals, so trading
    # their signals for real paper money is a separate step for your review)
    for k in promoted:
        if k not in S["promoted"]:
            log(f"Crypto autopilot now also trades by the graduated practice strategy '{k}' (paper only)")
            if k.startswith("US coins:"):
                popup(f"A US-tradable crypto strategy graduated: '{k}'.\n\nYour steps for real money:\n"
                      "1. Open a Kraken Pro account, verify your identity and enable US derivatives (perpetuals).\n"
                      "2. Tell Claude \"connect Kraken\" to build the trade-only connection (no withdrawals, daily loss "
                      "limit, kill switch). Start small.\n\nThe copier stays paper-only until you approve.")
    for k in S["promoted"]:
        if k not in promoted:
            log(f"Crypto autopilot stopped using '{k}': it no longer passes")
    if S["promoted"] and not promoted:
        log("Crypto autopilot back to its own rule (strong picks, 24h holds)")
    S["promoted"] = promoted
    a = ap("crypto")
    # graduation is the proof the autopilot needs: trade by it (paper), unless you switched it off or the guard paused it
    if promoted and not (a["on"] or a["user_off"] or a["resume"]):
        a.update(on=True, forced=False, guard_since=datetime.now().isoformat(timespec="seconds"), guard_trips=[], resume=False)
        log("Crypto autopilot ON: trading by its graduated practice strategies (paper, loss guard active)")
    S["grad"] = sorted(rows, key=lambda r: (-r["ok"], -sum(r["checks"].values()), -r["n"]))[:60]


_btc = {"at": 0.0, "d": {}}


def btc_daily():
    """{YYYY-MM-DD: BTC daily close} for the last 90 days, refreshed hourly: tells a rising week from a falling one."""
    if time.time() - _btc["at"] > 3600:
        try:
            end = int(time.time() * 1000)
            rows = crypto_copier.hl({"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "1d", "startTime": end - 90 * 86_400_000, "endTime": end}})
            _btc.update(at=time.time(), d={datetime.utcfromtimestamp(k["t"] / 1000).date().isoformat(): float(k["c"]) for k in rows})
        except Exception:  # keep the last known closes; try again next check
            pass
    return _btc["d"]


def evidence(closed, btc):
    """Graduation on evidence instead of a fixed 30 days. Trades closed on the same day rise and fall together, so each
    DAY counts once: 14+ trading days, money made in every week, at least one week BTC rose 2%+ AND one it fell 2%+
    (so one trending market can't pass), the average day +0.5%+, and clearly above zero (average minus two standard
    errors of the daily results > 0). Promotes to the paper autopilot only; real money still needs the full graduation."""
    by = {}
    for h in closed:
        by.setdefault(h["time"][:10], []).append(h["ret"])
    days = sorted(by)
    daily = [statistics.fmean(by[d]) for d in days]
    first = date.fromisoformat(days[0]) if days else date.today()
    weeks = {}
    for h in closed:
        weeks.setdefault((date.fromisoformat(h["time"][:10]) - first).days // 7, []).append(h["pnl"])
    moves = []
    for w in weeks:
        a, z = (btc.get(date.fromordinal(first.toordinal() + 7 * w + k).isoformat()) for k in (0, 6))
        if a and z:
            moves.append(z / a - 1)
    mean = statistics.fmean(daily) if daily else 0.0
    sure = len(daily) >= 2 and mean - 2 * statistics.stdev(daily) / len(daily) ** 0.5 > 0
    checks = {f"{EVID_DAYS}+ trading days": len(days) >= EVID_DAYS,
              "money every week": bool(weeks) and all(sum(v) > 0 for v in weeks.values()),
              "rising and falling weeks": any(m >= EVID_MOVE for m in moves) and any(m <= -EVID_MOVE for m in moves),
              "avg day +0.5%+": mean >= GRAD_AVG,
              "clearly above zero": sure}
    return {"days": len(days), "avg_day": mean, "checks": checks, "ok": all(checks.values())}


def fast_track(name, closed):
    """A practice strategy's live grade, its blind replay grade, and whether it graduates by fast track: its blind
    replay trades from before its first live trade plus its live trades, as one record, pass every test (so the
    30 days can start in the past), AND it confirms live (FAST_N+ trades over FAST_DAYS+ days, avg +0.5%+, in profit).
    Fast track only promotes it to the paper autopilot; real money still needs the full live graduation."""
    live, rp = grade(closed), replay.load()["strategies"].get(name)
    live["checks"]["profitable without its top trader"] = broad = without_top(closed) > 0
    live["ok"] = live["ok"] and broad
    g = grade(rp) if rp is not None else None
    # blind replay fills every day the strategy has no live trades (before it started, or while the copier was off)
    live_days = {h["time"][:10] for h in closed}
    before = [h for h in rp or [] if h["time"][:10] not in live_days]
    both = grade(sorted(before + closed, key=lambda h: h["time"])) if rp is not None else None
    sides = [h.get("side") for h in before + closed]
    two_way = min(sides.count("long"), sides.count("short")) >= FAST_N  # one trending market can't fast-track a one-way bet
    fast = bool(both and both["ok"] and two_way and live["n"] >= FAST_N and live["days"] >= FAST_DAYS and live["avg"] >= GRAD_AVG and live["net"] > 0)
    # BTC's closes are only needed (and fetched) once a strategy has enough trading days to pass
    ev = evidence(closed, btc_daily() if len({h["time"][:10] for h in closed}) >= EVID_DAYS else {})
    return {**live, "replay": g and {k: g[k] for k in ("n", "days", "avg", "net", "checks", "ok")}, "evidence": ev,
            "fast": (fast or ev["ok"]) and broad}


def without_top(closed):
    """Net profit of a practice book's trades without the copied trader who made it the most: a book that only wins
    through one trader stops winning when that trader stops. Own-trade books (one signal, no trader) count whole."""
    net = Counter()
    for h in closed:
        net[h.get("addr")] += h["pnl"]
    top = max((a for a in net if a not in (None, "own")), key=net.get, default=None)
    return sum(net.values()) - (net[top] if top else 0)


def replay_daily():
    """Re-run the blind 30-day replay once a day, in the background (about half an hour of gentle Hyperliquid reads)."""
    while True:
        try:
            if not replay.FILE.exists() or time.time() - replay.FILE.stat().st_mtime > REPLAY_EVERY:
                data = replay.run()
                tmp = replay.FILE.with_suffix(".tmp")
                tmp.write_text(json.dumps(data))
                os.replace(tmp, replay.FILE)
                log(f"Blind replay done: {len(data['strategies'])} practice strategies replayed over the last 30 days "
                    f"({data['positions']} real positions, each day scored by a model that never saw it)")
        except Exception:
            traceback.print_exc()
        time.sleep(3600)


def practice_board():
    """Every practice strategy's live record for the /practice page: its rule, grade, win rate and money curve.
    Built from shadow.STRATEGIES each time, so strategies added or removed show up (or vanish) on the next refresh."""
    exits = {True: "follow the trader (learned rule)", False: "fixed: +6% / -2%", "tp": "quick: take profit, any time"}
    out = []
    for name, (closed, n_open) in shadow.trades().items():
        tiers, e, scout_only, *only = shadow.STRATEGIES.get(name) or (("own signal",), f"{shadow.SIGNALS[name]}h", False, "own")
        run, curve = 0.0, []
        for h in closed:
            run += h["pnl"]
            curve.append(round(run, 2))
        out.append({"name": name, "open": n_open, "tiers": [t or "unscored" for t in tiers], "exit": exits.get(e) or f"hold {e}",
                    "filter": ", ".join({"with": "with BTC's week", "against": "against BTC's week", "weekdays": "weekdays only", "shorts": "shorts only",
                                         "own": "its own trades (no trader copied)", "us": "US-tradable coins only"}[o] for o in only)
                              or ("scout finds only" if scout_only else "any market"),
                    "win": sum(h["pnl"] > 0 for h in closed) / len(closed) if closed else None,
                    "curve": curve[-150:], "last": closed[-1] if closed else None, "promoted": name in S["promoted"],
                    **fast_track(name, closed)})
    return {"strategies": out, "promoted": S["promoted"], "replay_made": replay.load()["made"], "time": datetime.now().isoformat(timespec="seconds")}


def stake(m):
    """How much bigger autopilot's trades may be, earned by being consistently profitable: count its latest blocks
    of 10 closed trades that each made money, newest first. 2 blocks -> x2, 3 -> x3, 4+ -> x4; a losing latest block -> x1."""
    newest = [h["pnl"] for h in closed_trades(m)[0]][::-1]
    k = 0
    while len(newest) >= (k + 1) * STAKE_BLOCK and sum(newest[k * STAKE_BLOCK:(k + 1) * STAKE_BLOCK]) > 0:
        k += 1
    return 1 if k < 2 else min(k, STAKE_MAX)


def confidence(win):
    """Size factor from the model's chance this trade wins: 50% or less -> x0.5, 60% -> x1, 70% -> x1.5, 80%+ -> x2.
    Unknown (rule-based score) -> x1."""
    return 1.0 if win is None else min(2.0, max(0.5, 1 + (win - 0.6) * 5))


def auto_stats(m):
    """How a market's autopilot is doing. 'recent' = its trades closed since it was last (re)started."""
    closes, n_open = closed_trades(m)
    recent = [h for h in closes if h["time"] > ap(m)["guard_since"]][-GUARD_LAST:]
    x = stake(m)
    return {"open": n_open, "closed": len(closes), "pnl": sum(h["pnl"] for h in closes),
            "won": sum(h["pnl"] > 0 for h in closes) / len(closes) if closes else None,
            "recent_n": len(recent), "recent_pnl": sum(h["pnl"] for h in recent),
            "stake": x, "size": x * float(os.environ.get(*BASE_SIZE[m]))}


def guard(m):
    """Learn from losses to keep winning: if a market's last 10 autopilot trades lost too much, pause it, relearn
    (those losses are now training data), then resume. Three trips in 24h -> stop and wait for the user."""
    a, st = ap(m), auto_stats(m)
    S["auto"][m] = st
    if not a["on"] or st["recent_n"] < GUARD_LAST or st["recent_pnl"] >= GUARD_LOSS[m]:
        return
    now = time.time()
    a["guard_trips"] = [t for t in a["guard_trips"] if now - t < 86400] + [now]
    a["on"] = False
    a["guard_since"] = datetime.now().isoformat(timespec="seconds")  # judge the relearned model on fresh trades only
    if len(a["guard_trips"]) >= GUARD_MAX_TRIPS:
        a["forced"] = a["resume"] = False
        a["user_off"] = True  # waits for the user, even if a strategy graduates
        log(f"{m.title()} autopilot STOPPED: loss guard tripped {GUARD_MAX_TRIPS} times in 24h. Review before turning it back on.")
        return
    a["resume"] = True
    log(f"{m.title()} loss guard: last {GUARD_LAST} autopilot trades lost {crypto_copier.money(st['recent_pnl'])}. "
        "Paused; relearning from them, then resuming.")
    threading.Thread(target=retrain, daemon=True).start()


def model_summary():
    """What the page shows about learning, per market: backtests, personal models, patterns, live track record."""
    try:
        m = json.loads(copier.MODEL_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return None

    def sec(x, live):
        if not x:
            return {"live": live}
        return {"n": x.get("n"), "base_win": x["base"][2], "patterns": x.get("patterns", []), "backtest": x["validation"],
                "personal": x.get("validation_personal"), "profiles": x.get("profiles", [])[:24], "live": live,
                "bars": x.get("bars")}  # its own top / bottom 20% of scores
    return {"trained": m["trained"], "rule": {"strong": learn.STRONG, "weak": learn.WEAK, "min_each": learn.MIN_EACH},
            "crypto": sec(m.get("crypto"), m.get("live")), "stocks": sec(m.get("congress"), m.get("live_stocks"))}


def unlocked(m):
    return bool((((S["model"] or {}).get(m) or {}).get("live") or {}).get("edge"))


def proven(m):
    """May this market's autopilot trade on its own: its model shows a live edge, or (crypto) a practice strategy graduated."""
    return unlocked(m) or (m == "crypto" and any(k in shadow.STRATEGIES for k in S["promoted"]))


def retrain(only=None):
    """Runs learn.py in the background (only: which models, default all). Turns a market's autopilot off if its edge
    is gone; resumes guard pauses."""
    with lock:
        if S["training"]:
            return
        S["training"] = True
        publish()
    try:
        learn.main(only)
        result = f"Relearned {' and '.join(only) if only else 'every model'} from all trades so far"
    except (Exception, SystemExit) as e:
        traceback.print_exc()
        result = f"Relearning failed ({e}); keeping the previous model"
    with lock:
        S["training"] = False
        S["model"] = model_summary()
        log(result)
        n = rescore()
        if n:
            log(f"Rescored {n} waiting stock trade(s) with the relearned model")
        for m in MARKETS:
            a = ap(m)
            if a["on"] and not a["forced"] and not proven(m):
                a["on"] = False
                log(f"{m.title()} autopilot turned OFF: the live track record no longer shows an edge")
            if a["resume"]:
                a["resume"] = False
                if a["forced"] or proven(m):
                    a["on"] = True
                    log(f"{m.title()} autopilot resumed with the relearned model")
        publish()


def rescore():
    """Re-score the waiting stock trades with the model just learned (crypto ones expire within 10 minutes anyway);
    drop those of members whose copies have lost."""
    models = {"house": copier.load_model("congress"), "insider": copier.load_model("insiders")}
    n = 0
    for x in list(S["pending"]):
        m = models.get(x.get("src", "house"))
        if x["kind"] == "pelosi" and x.get("feats") and m:
            x["feats"].update(copier.record_feature((m.get("records") or {}).get(x["trade"]["Representative"])))
            score, why = copier.predict_for_trader(m, x["feats"])
            score = copier.member_gate(m, x["trade"]["Representative"], score, why, proven_only=x.get("src") != "insider")
            if score is None:
                S["pending"].remove(x)
                continue
            x["score"], x["why"] = score, why
            x["win"], x["verdict"], x["tier"] = copier.win_chance(m, x["feats"]), copier.verdict_of(m, score), copier.tier(m, score)
            n += 1
    return n


def retrain_due():
    """The models whose schedule says relearn now (a model never trained counts as due), or () if none / busy."""
    if S["training"]:
        return ()
    try:
        m = json.loads(copier.MODEL_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return None  # no model yet: learn everything
    # a model without its own time counts as due: the file-wide time moves with every crypto relearn
    age = lambda n: time.time() - datetime.fromisoformat(m[n]["trained"]).timestamp() if (m.get(n) or {}).get("trained") else float("inf")
    return tuple(n for names, every in RETRAIN_EVERY.items() if any(age(x) > every for x in names) for n in names)


def run_autopilot(m):
    """Copy a market's most profitable-looking STRONG proposals by itself, at most a few per check. Stocks: buys only.
    Only while switched on, and unlocked by a live edge or started as an experiment by the user."""
    a = ap(m)
    if not (a["on"] and (a["forced"] or proven(m))):
        return
    mine = (lambda x: x["kind"] == "crypto") if m == "crypto" else (lambda x: x["kind"] == "pelosi" and x["side"] == "buy")
    rules = [k for k in S["promoted"] if k in shadow.STRATEGIES] if m == "crypto" else []  # graduated practice strategies
    scouted, now = ({a for a, _, _ in crypto_copier.watchlist()} if rules else set()), datetime.now()
    # each proposal is taken by the first (best) graduated strategy that would take it, and exits by that strategy's rule
    rule_for = lambda x: next((k for k in rules if shadow.takes(k, x, scouted, now)), None)
    takes = (lambda x: rule_for(x) is not None) if rules else (lambda x: x.get("tier") == "strong")  # its model's top 20%
    strong = sorted((x for x in S["pending"] if mine(x) and takes(x)), key=lambda x: -x["score"])
    x = stake(m)
    held = Counter(p["side"] for p in crypto_copier.load_ledger()["positions"].values() if p.get("auto")) if m == "crypto" else Counter()
    for item in strong[:AUTO_MAX_PER_CHECK]:
        if m == "crypto" and held[item.get("side")] >= MAX_SAME_SIDE:
            continue  # enough bets on this market direction already: one market move mustn't decide everything
        held[item.get("side")] += 1
        S["pending"].remove(item)
        rule = rule_for(item)
        hold, quick = (shadow.hold_of(rule), shadow.quick(rule)) if rule else (crypto_copier.AUTO_HOLD_H, False)
        size = min(STAKE_MAX, x * confidence(item.get("win")))  # earned stake x confidence, never above x4 the base size
        why = []
        if x > 1:
            why.append(f"stake x{x}")
        if item.get("win") is not None:
            why.append(f"{item['win']:.0%} win chance -> x{confidence(item['win']):.2g}")
        try:
            msg = (crypto_copier.decide_crypto(item, auto=True, stake=size, hold=hold, quick=quick) if m == "crypto"
                   else copier.decide_pelosi(item, auto=True, stake=size)) + (f" ({', '.join(why)})" if why else "")
            log(f"{m.title()} autopilot ({item['score']}): {msg}")
        except Exception as e:
            log(f"{m.title()} autopilot failed on {item['title']}: {e}")


def expire():
    """Crypto trades waiting for you disappear 10 minutes after they were spotted: after that the copy price is stale.
    Company insider buys disappear 3 days after filing: most of their move comes in the first days."""
    cutoff, ins_cutoff = (time.time() - EXPIRE_AFTER) * 1000, (time.time() - INSIDER_EXPIRE) * 1000
    old = [x for x in S["pending"] if (x.get("seen_at") and x["seen_at"] < cutoff)
           or (x.get("src") == "insider" and x["filed_at"] < ins_cutoff)]
    for x in old:
        S["pending"].remove(x)
    if old:
        log(f"Expired {len(old)} waiting trade(s): {', '.join(x['title'] for x in old)}")


def log(msg):
    S["log"].insert(0, {"time": datetime.now().strftime("%b %d %H:%M"), "msg": msg})
    del S["log"][200:]


def publish():
    """Save to disk and refresh the JSON the page reads (so page reads never wait on a running check)."""
    global snapshot
    S["dollars"] = {"crypto": float(os.environ.get("CRYPTO_DOLLARS_PER_TRADE", "100")),  # default trade sizes, for the cards
                    "stocks": float(os.environ.get("DOLLARS_PER_TRADE", "1000"))}
    APP_FILE.write_text(json.dumps({k: S[k] for k in KEEP}, indent=1))
    snapshot = json.dumps(S).encode()


def security_check():
    """Alpaca orders the copier didn't place mean someone else may have your keys: flag each new one once."""
    try:
        foreign = copier.foreign_orders()
    except Exception:
        return  # can't reach Alpaca: check again next time
    new = [o for o in foreign if o not in S["security"]]
    if new:
        log(f"SECURITY: {len(new)} order(s) in your Alpaca paper account the copier didn't place: {'; '.join(new)}. "
            "If you didn't place them, rotate your Alpaca keys now.")
    S["security"] = foreign


def scout_summary():
    """What the page shows about the edge scout: progress through all traders, and its most consistent finds."""
    try:
        st = json.loads(crypto_copier.SCOUT_FILE.read_text())
    except (OSError, json.JSONDecodeError):  # OSError: missing, or locked mid-replace by the scout / OneDrive
        return S.get("scout")
    finds = [{"name": nm or crypto_copier.short_addr(a), "addr": a, "watched": True, **{k: t[k] for k in
              ("n", "win", "avg", "worst", "consistent", "patterns")}, "exit": t.get("exit")} for a, nm, t in crypto_copier.watchlist()]
    return {"scanned": sum(t.get("v") == crypto_copier.SCOUT_VERSION for t in st["traders"].values()), "of": st.get("candidates", 0), "error": st.get("error"), "finds": finds}


def scout_log(msg):
    with lock:
        log(msg)
        publish()


def refresh_accounts():
    S["scout"] = scout_summary()
    S["accounts_at"] = datetime.now().strftime("%H:%M")  # runs every minute: the page shows when the totals were last priced
    for key, fn in (("crypto", crypto_copier.crypto_account), ("stocks", copier.stock_account)):
        try:
            S[key] = fn()
        except Exception as e:
            S[key] = {"error": str(e)}


def run_check():
    global last_congress
    with lock:
        S["checking"] = True
        publish()
        try:
            expire()
            before = len(S["pending"])
            if time.time() - last_congress >= CONGRESS_EVERY:
                copier.check_pelosi(S["pending"], log)
                last_congress = time.time()
            try:  # company insiders (SEC Form 4) every check: they're filed within 2 days, so speed matters
                copier.check_pelosi(S["pending"], log, insiders=True)
            except Exception as e:
                log(f"Insider filings unavailable this check: {e}")
            ids = {id(x) for x in S["pending"]}
            S["traders"] = crypto_copier.check_crypto(S["pending"], log)
            practice([x for x in S["pending"] if x.get("kind") == "crypto" and id(x) not in ids], full=True)
            for m in MARKETS:
                guard(m)  # judge the trades that just closed before opening new ones
                run_autopilot(m)
            security_check()
            graduation()
            added = len(S["pending"]) - before
            log(f"Checked: {added} new trade(s) to review" if added > 0 else "Checked: nothing new")
            S["error"] = None
        except Exception as e:
            traceback.print_exc()
            S["error"] = f"Last check failed: {e}"
        S["checking"] = False
        S["last_check"] = datetime.now().strftime("%b %d %H:%M")
        wait = RETRY_AFTER if S["error"] else CHECK_EVERY
        S["next_check"] = datetime.fromtimestamp(time.time() + wait).strftime("%H:%M")
        refresh_accounts()
        publish()
        return wait


def loop():
    """Never dies: an unexpected error in one pass is logged and the next pass runs anyway."""
    while True:
        try:
            loop_once()
        except Exception as e:
            traceback.print_exc()
            with lock:
                S["checking"] = False
                log(f"Internal error, recovering: {e}")
                publish()
            time.sleep(60)


def loop_once():
    """One check, then a quick exit check every minute until the next one."""
    deadline = time.time() + run_check()
    due = retrain_due()
    if due != ():
        threading.Thread(target=retrain, args=(due,), daemon=True).start()
    while time.time() < deadline:
        if wake.wait(60):  # "Check now" pressed
            wake.clear()
            break
        with lock:  # every minute: close copies whose trader exited or that hit their exit rule; fresh prices and P&L
            expire()
            for name, fn in (("crypto", crypto_copier.exit_check), ("stocks", copier.stock_exits)):
                try:
                    fn(log)
                    guard(name)
                except Exception:
                    traceback.print_exc()  # a failed quick check is retried next minute; the full check also catches exits
            practice()
            refresh_accounts()
            publish()


def practice(new=(), full=False):
    """Practice strategies: take the new crypto proposals, close what hit its rule. full = after a full check, when
    the watched traders' positions are fresh, so 'trader exited' can be judged. Never breaks the real checks."""
    try:
        if new:
            shadow.open_new(new, {a for a, _, _ in crypto_copier.watchlist()})
        holdings = json.loads(crypto_copier.STATE_FILE.read_text()) if full and crypto_copier.STATE_FILE.exists() else None
        mids = {**signals.fund_prices(), **crypto_copier.hl({"type": "allMids"})}
        if full:  # once per check: the own-trade books open what their signals say (funding, open interest, news)
            shadow.open_signals(signals.entries(), mids)
        shadow.update(mids, holdings)
    except Exception:
        traceback.print_exc()


def num(x):
    """A positive, finite number from the page, else None."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if 0 < x < 1e12 else None


def decide(item_id, approve, limit=None, qty=None):
    """limit + qty: your own price and amount (shares / coins) instead of the default size at the market price."""
    limit, qty = num(limit), num(qty)
    if (limit is None) != (qty is None):
        return "Enter both a price and an amount, or neither"
    with lock:
        item = next((x for x in S["pending"] if x["id"] == item_id), None)
        if not item:
            return "That trade is no longer waiting"
        S["pending"].remove(item)
        if not approve:
            msg = f"Skipped: {item['title']}"
        else:
            try:
                msg = (copier.decide_pelosi if item["kind"] == "pelosi" else crypto_copier.decide_crypto)(item, limit=limit, qty=qty)
            except Exception as e:
                msg = f"Failed: {e}"
        log(msg)
        refresh_accounts()
        publish()
        return msg


def skip_all(market):
    """Skip every trade waiting in one market (crypto or stocks)."""
    if market not in MARKETS:
        return "Unknown market"
    with lock:
        mine = [x for x in S["pending"] if (x["kind"] == "crypto") == (market == "crypto")]
        S["pending"] = [x for x in S["pending"] if x not in mine]
        log(f"Skipped all {len(mine)} waiting {market} trade(s)")
        publish()
        return f"Skipped {len(mine)} trade(s)"


def close(coin):
    with lock:
        try:
            msg = crypto_copier.close_manual(coin)
        except Exception as e:
            msg = f"Failed: {e}"
        log(msg)
        refresh_accounts()
        publish()
        return msg


def set_autopilot(on, force=False, m="crypto"):
    """force = the user's own choice to run an unproven model as a paper experiment."""
    if m not in MARKETS:
        return "Unknown market"
    with lock:
        a = ap(m)
        if on and not (force or proven(m)):
            return (f"{m.title()} autopilot is locked until STRONG trades average +0.5% or more and beat WEAK ones live. "
                    "Use Run experiment to try it anyway.")
        a.update(on=on, forced=bool(on and not proven(m)), user_off=not on, guard_since=datetime.now().isoformat(timespec="seconds"),
                 guard_trips=[], resume=False)
        what = ("copies STRONG crypto trades (its model's top 20%) by expected profit" if m == "crypto"
                else "buys STRONG House and insider trades (their model's top 20%) by expected profit")
        log(f"{m.title()} autopilot OFF" if not on else
            f"{m.title()} autopilot ON{' as an EXPERIMENT (model not proven yet)' if a['forced'] else ''}: {what}, "
            f"max {AUTO_MAX_PER_CHECK} per check, loss guard active (paper)")
        publish()
        return f"{m.title()} autopilot {'on' if on else 'off'}"


class Handler(BaseHTTPRequestHandler):
    def _ok_origin(self):
        # only this computer's own page may use the app: blocks other websites and DNS-rebinding tricks
        return self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._ok_origin():
            return self._send(403, b"forbidden", "text/plain")
        if self.path == "/":
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/state":
            return self._send(200, snapshot)
        if self.path == "/practice":
            return self._send(200, (HERE / "practice.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/practice":
            return self._send(200, json.dumps(practice_board()).encode())
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if not self._ok_origin() or self.headers.get("X-App") != "1":  # custom header = cross-site forms can't send it
            return self._send(403, b"forbidden", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/api/decide":
            msg = decide(str(body.get("id")), bool(body.get("approve")), body.get("limit"), body.get("qty"))
        elif self.path == "/api/skip_all":
            msg = skip_all(str(body.get("market")))
        elif self.path == "/api/close":
            msg = close(str(body.get("coin")))
        elif self.path == "/api/check":
            wake.set()
            msg = "Checking now..."
        elif self.path == "/api/autopilot":
            msg = set_autopilot(bool(body.get("on")), bool(body.get("force")), str(body.get("market") or "crypto"))
        elif self.path == "/api/security_reset":
            with lock:
                copier.reset_orders()
                S["security"] = []
                log("Security alert cleared (keys rotated); watching for unknown orders from now on")
                publish()
            msg = "Alert cleared"
        elif self.path == "/api/retrain":
            if S["training"]:
                msg = "Already relearning"
            else:
                threading.Thread(target=retrain, daemon=True).start()
                msg = "Relearning started (about 10 min; the first time with every member's filings, ~30 min)"
        else:
            return self._send(404, b"not found", "text/plain")
        self._send(200, json.dumps({"msg": msg}).encode())

    def log_message(self, *a):
        pass  # keep the console quiet; the page has its own activity log


if __name__ == "__main__":
    import sys
    if sys.stderr is None:  # started windowless (pythonw, at login): keep error traces in a file instead of losing them
        sys.stderr = sys.stdout = open(HERE / "app_errors.log", "a", buffering=1, encoding="utf-8")
    if os.name == "nt":  # one copier only: two would share the same ledgers and double-trade. Windows frees the lock if it dies
        import msvcrt
        _lock = open(HERE / "app.lock", "w")
        try:
            msvcrt.locking(_lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            print("Another copier is already running; this one exits.", flush=True)
            sys.exit(0)
    S["model"] = model_summary()
    rescore()  # the model may have been relearned while the app was stopped
    for m in MARKETS:
        if ap(m)["on"] and not ap(m)["forced"] and not proven(m):
            ap(m)["on"] = False  # never resume autopilot on an unproven model unless the user started it as an experiment
        S["auto"][m] = auto_stats(m)
    graduation()
    publish()
    if os.name == "nt":  # keep the PC from sleeping while the copier runs (the screen can still turn off); ends with the process
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    threading.Thread(target=loop, daemon=True).start()
    threading.Thread(target=replay_daily, daemon=True).start()
    threading.Thread(target=scout.run, args=(scout_log,), daemon=True).start()  # nonstop search for consistent traders
    print(f"Trade Copier running at http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
