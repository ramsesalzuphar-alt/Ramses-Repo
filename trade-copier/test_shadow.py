"""Practice strategies: who takes which proposal, exits by rule / trader exit / 3-day limit, fees, and grading."""
import tempfile, pathlib
from datetime import datetime, timedelta
import shadow, crypto_copier as cc, app
app.popup = lambda text: app.log(text)  # no desktop boxes during tests

shadow.FILE = pathlib.Path(tempfile.mkdtemp()) / "shadow.json"   # never the real books
app.shadow.FILE = shadow.FILE
cc.scout_exit = lambda addr: {"name": "habit", "tp": 0.03, "sl": 0.01} if addr == "S" else None
t0 = datetime(2026, 11, 1, 12)
item = lambda addr, coin, side, tier, px=100.0: {"kind": "crypto", "addr": addr, "coin": coin, "side": side, "score": 50, "tier": tier, "price_now": px}
shadow.open_new([item("A", "ETH", "long", "mid"), item("S", "SOL", "short", "strong"), item("A", "BTC", "long", "weak"),
                 {"kind": "pelosi", "score": 99}], scouted={"S"}, now=t0)
b = shadow.load()
assert set(b["Every proposal"]["open"]) == {"A:ETH:long", "S:SOL:short", "A:BTC:long"}
assert set(b["Not weak (top 80%)"]["open"]) == {"A:ETH:long", "S:SOL:short"} and set(b["Strong (the autopilot's rule)"]["open"]) == {"S:SOL:short"}
assert set(b["Scout finds only, strong"]["open"]) == {"S:SOL:short"}
assert b["Strong (the autopilot's rule)"]["open"]["S:SOL:short"]["exit"]["tp"] == 0.03 and b["Strong, fixed exits"]["open"]["S:SOL:short"]["exit"] is None
shadow.open_new([item("A", "ETH", "long", "mid", px=200)], scouted=set(), now=t0)   # same trade again: not doubled
assert shadow.load()["Not weak (top 80%)"]["open"]["A:ETH:long"]["entry"] == 100.0

# SOL falls 3.5%: a short's learned TP (3%) closes it; the fixed-exit book waits for 6%. ETH +1%: nothing yet.
shadow.update({"SOL": "96.5", "ETH": "101", "BTC": "100"}, now=t0 + timedelta(hours=1))
tr = shadow.trades()
c = tr["Strong (the autopilot's rule)"][0]
assert len(c) == 1 and c[0]["why"] == "take profit" and abs(c[0]["ret"] - (0.035 - 2 * cc.FEE)) < 1e-9 and abs(c[0]["pnl"] - 100 * c[0]["ret"]) < 1e-9
assert tr["Strong, fixed exits"] == ([], 1)
# the full check shows A left ETH -> closed; BTC (still held) only by the 3-day limit
shadow.update({"ETH": "101", "BTC": "100", "SOL": "96.5"}, holdings={"A": {"BTC": "long"}}, now=t0 + timedelta(hours=2))
assert [x["why"] for x in shadow.trades()["Every proposal"][0]] == ["take profit", "trader exited"]
shadow.update({"BTC": "100"}, holdings={"A": {"BTC": "long"}}, now=t0 + timedelta(hours=73))
assert shadow.trades()["Every proposal"] == ([*shadow.trades()["Every proposal"][0]], 0) and shadow.trades()["Every proposal"][0][-1]["why"] == "3-day limit"

# graduation lists every practice strategy, graded like the autopilot
app.S["graduates"] = []
app.closed_trades = lambda m: ([], 0)
app.graduation()
names = {r["name"]: r for r in app.S["grad"]}
assert {f"Practice: {k}" for k in shadow.STRATEGIES} <= set(names) and names["Practice: Strong (the autopilot's rule)"]["n"] == 1, list(names)
print("practice strategy tests pass")

# the 24h book ignores the trader's exit and its rule: it closes only after 24 hours, like the model was graded
shadow.FILE.unlink()
shadow.open_new([item("S", "SOL", "short", "strong")], scouted=set(), now=t0)
shadow.update({"SOL": "90"}, holdings={"S": {}}, now=t0 + timedelta(hours=1))   # trader left, +10%: others close
assert shadow.trades()["Strong, held 24h (as graded)"] == ([], 1) and len(shadow.trades()["Strong (the autopilot's rule)"][0]) == 1
shadow.update({"SOL": "95"}, now=t0 + timedelta(hours=24))
c = shadow.trades()["Strong, held 24h (as graded)"][0]
assert len(c) == 1 and c[0]["why"] == "24h hold" and abs(c[0]["ret"] - (0.05 - 2 * cc.FEE)) < 1e-9
print("24h book tests pass")

# weekdays-only book: takes strong trades Monday-Friday, skips weekends
shadow.FILE.unlink()
shadow.open_new([item("S", "SOL", "short", "strong")], scouted=set(), now=datetime(2026, 11, 14, 12))   # a Saturday
assert shadow.trades()["Strong, weekdays only"] == ([], 0) and shadow.trades()["Strong (the autopilot's rule)"] == ([], 1)
shadow.open_new([item("S", "ETH", "long", "strong")], scouted=set(), now=datetime(2026, 11, 16, 12))   # a Monday
assert shadow.trades()["Strong, weekdays only"] == ([], 1)
print("weekday book tests pass")

# tournament: direction-filtered books, exact holds, quick take-profit trades; and promotion of a graduate
shadow.FILE.unlink()
w = {**item("S", "SOL", "short", "strong"), "feats": {"regime": "BTC 7d: with trade"}}
shadow.open_new([w, item("A", "ETH", "long", "mid")], scouted=set(), now=t0)
tr = shadow.trades()
assert tr["Tourney: strong, 12h, with BTC's week"] == ([], 1) and tr["Tourney: strong, 12h, against BTC's week"] == ([], 0)
assert tr["Tourney: not weak, 48h, any market"] == ([], 2) and shadow.hold_of("Tourney: strong, 48h, any market") == 48
shadow.update({"SOL": "96.5", "ETH": "101"}, now=t0 + timedelta(minutes=20))   # SOL short +3.5%: its learned TP is 3%
c = shadow.trades()["Tourney: strong, quick take profit, any market"][0]
assert len(c) == 1 and c[0]["why"] == "quick take profit", c
assert shadow.trades()["Tourney: not weak, quick take profit, any market"] == (c, 1)   # ETH +1% < default 6%: still open
assert shadow.trades()["Tourney: strong, 12h, any market"] == ([], 1)
p = {"hold": 24, "quick": True, "exit": {"tp": 0.03}}
assert cc.rule_of(p) == (0.03, cc.HOLD_STOP, 24) and cc.rule_of({"hold": 24, "quick": True})[0] == cc.TAKE_PROFIT
assert cc.rule_of({"hold": 24})[0] is None
real_grade = app.grade
app.grade = lambda t: {"n": 60, "days": 31, "avg": 0.01 if t is shadow.trades()["Tourney: strong, 12h, with BTC's week"][0] else 0,
                       "net": 1, "drawdown": 0, "checks": {}, "ok": False}
app.S["promoted"] = []; app.graduation(); assert app.S["promoted"] == []
app.grade = lambda t: {"n": 60, "days": 31, "avg": 0.02 if len(t) else 0.01, "net": 1, "drawdown": 0, "checks": {}, "ok": True}
real_top, app.without_top = app.without_top, lambda c: 1   # faked grades: every book counts as broad-based
app.graduation()
app.without_top = real_top
assert set(app.S["promoted"]) == set(shadow.STRATEGIES), app.S["promoted"]   # every graduate is used, not one winner
assert len(shadow.trades()[app.S["promoted"][0]][0]) > 0   # best average first
app.grade = real_grade
print("tournament + promotion tests pass")

# the live tournament page's data: every strategy, its rule in words, and its money curve
board = app.practice_board()["strategies"]
assert {b["name"] for b in board} == {*shadow.STRATEGIES, *shadow.SIGNALS}
q = next(b for b in board if b["name"] == "Tourney: strong, quick take profit, any market")
assert q["exit"] == "quick: take profit, any time" and q["filter"] == "any market" and q["n"] == 1 and len(q["curve"]) == 1 and q["win"] == 1
assert next(b for b in board if b["name"] == "Tourney: strong, 48h, with BTC's week")["exit"] == "hold 48h"
print("tournament page tests pass")

# shorts-only book: strong shorts only
shadow.FILE.unlink()
shadow.open_new([item("S", "SOL", "short", "strong"), item("A", "ETH", "long", "strong")], scouted=set(), now=t0)
assert list(shadow.load()["Strong shorts only, held 24h"]["open"]) == ["S:SOL:short"]
assert next(b for b in app.practice_board()["strategies"] if b["name"] == "Strong shorts only, held 24h")["filter"] == "shorts only"
print("shorts-only book tests pass")

# US books: the same rule on only the coins a US account can trade; filters combine
_x = lambda coin, side="short": {"tier": "strong", "addr": "a", "coin": coin, "side": side, "feats": {"regime": "BTC 7d: with trade"}}
_now = datetime(2026, 12, 2, 12)
assert shadow.takes("US coins: strong, 24h, with BTC's week", _x("BTC"), set(), _now)
assert not shadow.takes("US coins: strong, 24h, with BTC's week", _x("FARTCOIN"), set(), _now)
assert not shadow.takes("US coins: strong shorts only, 24h", _x("ETH", "long"), set(), _now)
assert shadow.takes("Tourney: strong, 24h, with BTC's week", _x("FARTCOIN"), set(), _now)
assert shadow.hold_of("US coins: strong, 48h, with BTC's week") == 48 and shadow.quick("US coins: strong, quick take profit, with BTC's week")
print("US coin book tests pass")

# copier off past a trade's exit time: the trade is dropped, not recorded at a much later price; the 2026-12-01 batch isn't counted
shadow.FILE.unlink()
shadow.open_new([item("S", "SOL", "short", "strong")], scouted=set(), now=t0)
shadow.update({"SOL": "99.9"}, now=t0 + timedelta(hours=27))
tr = shadow.trades()
assert tr["Strong, held 24h (as graded)"] == ([], 0) and tr["Tourney: strong, 48h, any market"] == ([], 1)
shadow.update({"SOL": "99.9"}, now=t0 + timedelta(days=11))
assert all(t == ([], 0) for t in shadow.trades().values())
_b = shadow.load()
_b["Every proposal"]["closed"] = [{"time": shadow.OUTAGE, "pnl": 9}, {"time": "2026-12-01T19:12:13", "pnl": 1}]
shadow.save(_b)
assert [h["pnl"] for h in shadow.trades()["Every proposal"][0]] == [1]
print("outage tests pass")
