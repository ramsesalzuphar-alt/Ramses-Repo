"""Autopilot per market: lock, experiment mode, profit-ranked copying, loss guard (pause -> relearn -> resume; 3 trips -> stop)."""
import tempfile, pathlib, app, copier, crypto_copier
boxes = []
app.popup = boxes.append  # no desktop boxes during tests
app.APP_FILE = pathlib.Path(tempfile.mkdtemp()) / "state.json"   # never touch the running app's real state
app.shadow.FILE = app.APP_FILE.with_name("shadow.json")           # nor its practice books
copied, bought, retrains = [], [], []
stakes = []
crypto_copier.decide_crypto = lambda item, auto=False, stake=1, hold=None, quick=False: copied.append((item["coin"], auto)) or stakes.append(stake) or f"Copied {item['coin']}"
copier.decide_pelosi = lambda item, auto=False, stake=1: bought.append((item["title"], auto)) or stakes.append(stake) or f"Bought {item['title']}"
app.threading.Thread = lambda target, daemon, args=(): type("T", (), {"start": lambda self: retrains.append(target)})()
ledger = {"start": 10000, "cash": 10000, "positions": {}, "history": []}
crypto_copier.load_ledger = lambda: ledger
stock_hist = []
copier.stock_history = lambda: stock_hist
copier.SOURCES_FILE = pathlib.Path(tempfile.mkdtemp()) / "src.json"

from datetime import datetime as _dt
class Clock:  # controllable clock: guard windows are judged by time
    t = "2099-01-01T00:00:00"
    @classmethod
    def now(cls): return _dt.fromisoformat(cls.t)
    fromisoformat = staticmethod(_dt.fromisoformat)
    fromtimestamp = staticmethod(_dt.fromtimestamp)
app.datetime = Clock

rule = {"strong": 60, "weak": 45, "min_each": 20}
app.S.update(pending=[], log=[], promoted=[], ap={m: dict(app.NEW_AP, guard_trips=[]) for m in app.MARKETS})  # not the real app's saved state
app.S["model"] = {"trained": "2026-11-09T10:00", "rule": rule, "crypto": {"live": {"edge": False}}, "stocks": {"live": {"edge": False}}}
A = app.ap("crypto")

# locked: plain "on" refused; the user's experiment is allowed and labelled
assert "locked" in app.set_autopilot(True) and A["on"] is False
app.set_autopilot(True, force=True)
assert A["on"] and A["forced"] and "EXPERIMENT" in app.S["log"][0]["msg"]
assert not app.ap("stocks")["on"]   # markets are independent

# copies only STRONG crypto, most profitable first, at most AUTO_MAX_PER_CHECK (5 here), marked as autopilot trades
_max, app.AUTO_MAX_PER_CHECK = app.AUTO_MAX_PER_CHECK, 5
app.S["pending"] = [{"kind": "crypto", "coin": f"C{i}", "title": f"C{i}", "score": 55 + i, "tier": "strong"} for i in range(7)] + \
                   [{"kind": "crypto", "coin": "WEAK1", "title": "WEAK1", "score": 54, "tier": "mid"},
                    {"kind": "pelosi", "coin": "NVDA", "title": "NVDA", "side": "buy", "score": 90, "tier": "strong"}]
app.run_autopilot("crypto")
assert copied == [(f"C{i}", True) for i in (6, 5, 4, 3, 2)], copied
assert {x["coin"] for x in app.S["pending"]} == {"C0", "C1", "WEAK1", "NVDA"}
app.AUTO_MAX_PER_CHECK = _max

# loss guard: 10 closed autopilot trades losing $15 total -> pause and relearn
def close_trades(n, pnl, t):
    ledger["history"] += [{"time": t, "action": "close short", "auto": True, "pnl": pnl, "ret": pnl / 100, "feats": {}}] * n
close_trades(9, -1.5, "2099-01-01T00:00:01")
app.guard("crypto"); assert A["on"]                                  # only 9: not judged yet
close_trades(1, -1.5, "2099-01-01T00:00:01")
Clock.t = "2099-01-01T00:00:02"
app.guard("crypto")
assert not A["on"] and A["resume"] and retrains == [app.retrain], app.S["log"][0]
assert app.S["auto"]["crypto"]["recent_pnl"] == -15.0

# relearning resumes it (experiment still on), and the old losses no longer count against it
app.learn.main = lambda only=None: None
app.model_summary = lambda: app.S["model"]
app.retrain()
assert A["on"] and "resumed" in app.S["log"][0]["msg"]
app.guard("crypto"); assert A["on"] and app.S["auto"]["crypto"]["recent_n"] == 0   # fresh window after the trip

# winning trades don't trip it
close_trades(10, +2.0, "2099-01-02T00:00:00"); app.guard("crypto"); assert A["on"]

# three trips in 24h -> stop for good and wait for the user
A["guard_trips"] = [__import__("time").time()] * 2
close_trades(10, -2.0, "2099-01-03T00:00:00"); app.guard("crypto")
assert not A["on"] and not A["forced"] and "STOPPED" in app.S["log"][0]["msg"]

# a proven (unlocked) model doesn't need force, and isn't marked as an experiment
app.S["model"]["crypto"]["live"]["edge"] = True
app.set_autopilot(True); assert A["on"] and not A["forced"]
print("crypto autopilot tests pass")

# stocks: its own switch; buys STRONG congressional purchases only (no sells, no crypto)
B = app.ap("stocks")
assert "locked" in app.set_autopilot(True, m="stocks")
app.set_autopilot(True, force=True, m="stocks"); assert B["on"] and B["forced"]
app.S["pending"] = [{"kind": "pelosi", "title": "BUY1", "side": "buy", "score": 70, "tier": "strong"}, {"kind": "pelosi", "title": "BUY2", "side": "buy", "score": 80, "tier": "strong"},
                    {"kind": "pelosi", "title": "SELL", "side": "sell", "score": 95, "tier": "strong"}, {"kind": "pelosi", "title": "MEH", "side": "buy", "score": 54, "tier": "mid"},
                    {"kind": "crypto", "coin": "X", "title": "X", "score": 99, "tier": "strong"}]
copied.clear(); A["on"] = False
app.run_autopilot("stocks")
assert bought == [("BUY2", True), ("BUY1", True)] and copied == [], (bought, copied)
# stock loss guard: its own history and its own (bigger) limit
stock_hist += [{"time": "2099-01-04T00:00:00", "auto": True, "pnl": -15.0, "ret": -0.015}] * 10
app.guard("stocks"); assert not B["on"] and B["resume"] and app.S["auto"]["stocks"]["recent_pnl"] == -150.0
assert "Stocks loss guard" in app.S["log"][0]["msg"]
print("stock autopilot tests pass")

# earned stake: x1 until its latest blocks of 10 closed trades each made money; x2/x3/x4 for 2/3/4+ blocks; a losing latest block -> x1
def hist(*blocks):  # each block: total P&L of 10 trades, oldest block first
    ledger["history"] = [{"time": "2099-02-01", "auto": True, "pnl": b / 10} for b in blocks for _ in range(10)]
hist(+5); assert app.stake("crypto") == 1                      # one good block isn't "consistent"
hist(-9, +5, +5); assert app.stake("crypto") == 2               # latest 2 blocks profitable
hist(+5, +5, +5, +5, +5, +5); assert app.stake("crypto") == 4   # capped at x4
hist(+5, +5, +5, -1); assert app.stake("crypto") == 1           # latest block lost: back to x1
ledger["history"] += [{"time": "2099-02-02", "auto": True, "pnl": 0.1}] * 3; assert app.stake("crypto") == 1   # partial block doesn't count
hist(+5, +5, +5)
app.S["pending"] = [{"kind": "crypto", "coin": "Z", "title": "Z", "score": 90, "tier": "strong"}]
A["on"], A["forced"] = True, True; stakes.clear()
app.run_autopilot("crypto")
assert stakes == [3] and "stake x3" in app.S["log"][0]["msg"], (stakes, app.S["log"][0])
assert app.auto_stats("crypto")["size"] == 300.0
print("stake tests pass")

# expire: crypto trades older than 10 min disappear; congressional trades (no seen_at) stay
import time as _time
now_ms = _time.time() * 1000
app.S["pending"] = [{"title": "old", "seen_at": now_ms - 11 * 60_000}, {"title": "fresh", "seen_at": now_ms - 60_000},
                    {"title": "pelosi"}]
app.expire()
assert [x["title"] for x in app.S["pending"]] == ["fresh", "pelosi"] and "Expired 1" in app.S["log"][0]["msg"], app.S["pending"]
print("expire tests pass")

# graduation: judged on autopilot's own closed paper trades; all five tests; announced when gained and when lost
from datetime import datetime as _d2, timedelta as _t2
def trades(n, ret, days=40, src="0xabc0000000000000000000000000000000000def"):
    t0 = _d2(2099, 3, 1)
    return [{"time": (t0 + _t2(days=days * i / max(n - 1, 1))).isoformat(), "auto": True, "pnl": ret * 100, "ret": ret,
             "source": src} for i in range(n)]
g = app.grade(trades(60, 0.01))
assert g["ok"] and g["n"] == 60 and g["days"] == 40, g
assert not app.grade(trades(40, 0.01))["checks"]["50+ trades"]
assert not app.grade(trades(60, 0.01, days=10))["checks"]["30+ days"]
assert not app.grade(trades(60, 0.002))["checks"]["avg +0.5%+"]
late_loss = trades(60, 0.02); late_loss[40:] = [dict(h, pnl=-1.0, ret=-0.01) for h in late_loss[40:]]
assert not app.grade(late_loss)["checks"]["profitable every third"]   # one good stretch isn't enough
ledger["history"] = trades(60, 0.01); stock_hist.clear()
app.S["graduates"] = []; app.S["log"] = []
app.graduation()
assert "Crypto autopilot" in app.S["graduates"] and "Crypto: copy 0xabc0..0def" in app.S["graduates"], app.S["graduates"]
assert any("GRADUATED: 'Crypto autopilot'" in l["msg"] for l in app.S["log"])
ledger["history"] += [dict(h, pnl=-200.0, ret=-0.02) for h in trades(30, 0)]   # a bad run afterwards
app.graduation()
assert "Crypto autopilot" not in app.S["graduates"] and any("lost its graduation" in l["msg"] for l in app.S["log"])
print("graduation tests pass")

# checks: crypto every time (5 min), congress filings at most every 30 min
calls = {"congress": 0, "crypto": 0}
copier.check_pelosi = lambda pending, log, insiders=False: insiders or calls.__setitem__("congress", calls["congress"] + 1)
crypto_copier.check_crypto = lambda pending, log: calls.__setitem__("crypto", calls["crypto"] + 1) or []
_graduation = app.graduation
app.refresh_accounts = app.security_check = app.graduation = lambda: None
app.practice = lambda *a, **k: None   # no network in tests (practice books: test_shadow.py)
app.last_congress = 0.0
assert app.run_check() == 5 * 60
app.run_check()
assert calls == {"congress": 1, "crypto": 2}, calls
app.last_congress -= 31 * 60; app.run_check()
assert calls == {"congress": 2, "crypto": 3}, calls
print("check interval tests pass")

# sizing by win chance: x0.5 at 50% or less, x1 at 60%, x1.5 at 70%, x2 at 80%+; times the earned stake, capped at x4
assert app.confidence(0.4) == 0.5 and app.confidence(0.6) == 1.0 and abs(app.confidence(0.7) - 1.5) < 1e-9
assert app.confidence(0.95) == 2.0 and app.confidence(None) == 1.0
A["on"], A["forced"] = True, True
ledger["history"] = []                                   # no earned stake: x1
app.S["pending"] = [{"kind": "crypto", "coin": "W", "title": "W", "score": 90, "win": 0.7, "tier": "strong"}]
stakes.clear(); app.run_autopilot("crypto")
assert stakes == [1.5] and "70% win chance" in app.S["log"][0]["msg"], (stakes, app.S["log"][0])
hist(+5, +5, +5)                                         # earned x3 ...
app.S["pending"] = [{"kind": "crypto", "coin": "V", "title": "V", "score": 90, "win": 0.9, "tier": "strong"}]
stakes.clear(); app.run_autopilot("crypto")
assert stakes == [4], stakes                             # ... x2 confidence would be x6: capped at x4
print("win-chance sizing tests pass")

# skip all: one market's waiting trades only
app.S["pending"] = [{"kind": "crypto", "title": "a"}, {"kind": "pelosi", "title": "b"}, {"kind": "crypto", "title": "c"}]
assert app.skip_all("crypto") == "Skipped 2 trade(s)" and app.S["pending"] == [{"kind": "pelosi", "title": "b"}]
assert app.skip_all("nope") == "Unknown market" and len(app.S["pending"]) == 1
print("skip all tests pass")

# after a relearn, waiting stock trades are re-scored by the new model (with the member's updated record)
_m = {"base": [100, 0.0, 0.5], "features": {"trader": {"member X": [50, 0.02, 0.8]}}, "traders": {}, "records": {"X": [30, 20, 0.03]}}  # X: proven (copies beat the market)
app.copier.load_model = lambda name: _m if name == "congress" else None
app.S["pending"] = [{"kind": "pelosi", "trade": {"Representative": "X"}, "feats": {"trader": "member X"}, "score": 20},
                    {"kind": "crypto", "feats": {"trader": "trader y"}, "score": 20}]
assert app.rescore() == 1 and app.S["pending"][0]["score"] > 50 and app.S["pending"][1]["score"] == 20, app.S["pending"]
assert app.S["pending"][0]["feats"]["record"] == "record: high win rate (55%+)"
print("rescore tests pass")
_m["records"] = {"Loser": [25, 5, -1.0]}
app.S["pending"] = [{"kind": "pelosi", "trade": {"Representative": "Loser"}, "feats": {"trader": "member Loser"}, "score": 70}]
assert app.rescore() == 0 and app.S["pending"] == []   # a member whose copies lost is dropped from the waiting list
print("rescore gate tests pass")

# relearn schedules: crypto every 2 hours, stocks (House + insiders) once a day; never two relearns at once
import json as _j
from datetime import datetime as _dt, timedelta as _td
_mf = app.APP_FILE.with_name("model.json"); copier.MODEL_FILE = _mf
ago = lambda h: (_dt.now() - _td(hours=h)).isoformat(timespec="minutes")
_mf.write_text(_j.dumps({"trained": ago(1), "crypto": {"trained": ago(3)}, "congress": {"trained": ago(5)}, "insiders": {"trained": ago(5)}}))
app.S["training"] = False
assert app.retrain_due() == ("crypto",)
_mf.write_text(_j.dumps({"trained": ago(1), "crypto": {"trained": ago(1)}, "congress": {"trained": ago(25)}, "insiders": {"trained": ago(1)}}))
assert app.retrain_due() == ("congress", "insiders")
_mf.write_text(_j.dumps({"trained": ago(1), "crypto": {"trained": ago(1)}, "congress": {"trained": ago(1)}}))
assert app.retrain_due() == ("congress", "insiders")   # insiders never trained: due
app.S["training"] = True; assert app.retrain_due() == (); app.S["training"] = False
_mf.unlink(); assert app.retrain_due() is None          # no model at all: learn everything
print("relearn schedule tests pass")
# a model kept from before per-model times (no 'trained' of its own) is due, even if the file was just written by crypto
_mf.write_text(_j.dumps({"trained": ago(0), "crypto": {"trained": ago(0)}, "congress": {}, "insiders": {"trained": ago(1)}}))
assert app.retrain_due() == ("congress", "insiders")
print("stale stock model tests pass")

# crypto autopilot holds at most MAX_SAME_SIDE open copies per direction
ledger["positions"] = {f"L{i}": {"side": "long", "auto": True} for i in range(4)}
copied.clear(); A["on"], A["forced"] = True, True
app.S["pending"] = [{"kind": "crypto", "coin": f"N{i}", "title": f"N{i}", "side": "long", "score": 70 + i, "tier": "strong"} for i in range(3)] + \
                   [{"kind": "crypto", "coin": "S1", "title": "S1", "side": "short", "score": 60, "tier": "strong"}]
app.run_autopilot("crypto")
assert [c for c, _ in copied] == ["N2", "S1"], copied   # 4 longs held + 1 = 5: one more long only; the short is free
ledger["positions"] = {}
print("same-side limit tests pass")

# a promoted (graduated) practice strategy sets the crypto autopilot's picks, direction filter, hold and quick exits
got = []
app.crypto_copier.decide_crypto = lambda item, auto=False, stake=1, hold=None, quick=False: got.append((item["coin"], hold, quick)) or "ok"
app.crypto_copier.watchlist = lambda: []
app.S["promoted"] = ["Tourney: strong, 48h, with BTC's week", "Tourney: not weak, quick take profit, against BTC's week"]
app.S["pending"] = [{"kind": "crypto", "coin": "M1", "title": "M1", "side": "long", "score": 50, "tier": "mid", "feats": {"regime": "BTC 7d: against trade"}},
                    {"kind": "crypto", "coin": "M2", "title": "M2", "side": "long", "score": 60, "tier": "mid", "feats": {"regime": "BTC 7d: with trade"}},
                    {"kind": "crypto", "coin": "W1", "title": "W1", "side": "long", "score": 10, "tier": "weak", "feats": {"regime": "BTC 7d: against trade"}}]
app.run_autopilot("crypto")
assert got == [("M1", 24, True)], got   # M2 (with the market, but mid) matches neither; W1 is weak
got.clear()
app.S["pending"] = [{"kind": "crypto", "coin": "S9", "title": "S9", "side": "short", "score": 80, "tier": "strong", "feats": {"regime": "BTC 7d: with trade"}}]
app.run_autopilot("crypto")
assert got == [("S9", 48, False)], got   # taken by the other graduate, with its own 48h hold
# a graduate is proof enough: the autopilot trades by it with no model edge and no experiment flag
A.update(on=True, forced=False); app.S["model"]["crypto"]["live"]["edge"] = False
app.S["pending"] = [{"kind": "crypto", "coin": "S9", "title": "S9", "side": "short", "score": 80, "tier": "strong", "feats": {"regime": "BTC 7d: with trade"}}]
got.clear(); app.run_autopilot("crypto"); assert got == [("S9", 48, False)], got
app.S["promoted"] = []
print("promoted strategy tests pass")

# graduation switches a stopped crypto autopilot on, unless you switched it off or the loss guard paused/stopped it
_shadow_trades, _fast = app.shadow.trades, app.fast_track
app.shadow.trades = lambda: {"Tourney: strong, 48h, with BTC's week": ([], 0)}
app.fast_track = lambda k, closed: {**app.grade([]), "fast": True}
for user_off, resume, turns_on in ((False, False, True), (True, False, False), (False, True, False)):
    A.update(on=False, forced=False, user_off=user_off, resume=resume); app.S["log"] = []
    _graduation()
    assert A["on"] is turns_on and app.S["promoted"] == ["Tourney: strong, 48h, with BTC's week"], (user_off, resume, A)
app.set_autopilot(False); assert A["user_off"]
app.shadow.trades, app.fast_track = _shadow_trades, _fast
app.S["promoted"] = []; A.update(on=False, user_off=False, resume=False)
print("graduation auto-on tests pass")

# a practice book must still make money without the copied trader who made it the most; own-trade books count whole
_t = lambda addr, pnl: {"addr": addr, "pnl": pnl}
assert app.without_top([_t("a", 50), _t("b", 10), _t("b", -2)]) == 8
assert app.without_top([_t("a", 50), _t("b", -20)]) == -20          # only one trader wins: fails the check
assert app.without_top([_t("own", 5), _t("own", 3)]) == 8 and app.without_top([]) == 0
print("top-trader dependence tests pass")
assert app.without_top([{"pnl": 4}, {"pnl": 1}]) == 5               # trades with no trader on record count whole

# a US-tradable book graduating prompts the user's real-money steps once (not again while it stays promoted)
_st, _ft = app.shadow.trades, app.fast_track
app.shadow.trades = lambda: {"US coins: strong, 24h, with BTC's week": ([], 0)}
app.fast_track = lambda k, closed: {**app.grade([]), "fast": True}
app.S["promoted"] = []; boxes.clear()
_graduation(); _graduation()
assert len(boxes) == 1 and "Kraken Pro" in boxes[0] and "US coins: strong, 24h" in boxes[0], boxes
app.shadow.trades, app.fast_track = _st, _ft; app.S["promoted"] = []
print("US graduation prompt tests pass")
