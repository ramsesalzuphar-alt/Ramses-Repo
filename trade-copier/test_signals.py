"""Own-trade signals: funding, open-interest surges, news tone; and their practice books (open once, close after the hold)."""
import tempfile, pathlib
from datetime import datetime, timedelta
import signals, shadow, app

# funding: +0.03%/h -> short, -0.03%/h -> long, +0.01%/h -> nothing
ctx = lambda f, oi=1000, px=10: {"funding": str(f), "openInterest": str(oi), "markPx": str(px)}
snaps = []
got = signals.from_market({"AAA": ctx(0.0003), "BBB": ctx(-0.0003), "CCC": ctx(0.00005)}, 0, snaps)
F = signals.fund_name
assert sorted(got) == sorted([(F("short", t, h), "AAA", "short") for t in (0.0001, 0.0002) for h in (8, 24)]
                             + [(F("long", t, h), "BBB", "long") for t in (0.0001, 0.0002) for h in (8, 24)]), got   # 0.05%/h variants: not hot enough

# open interest: +12% with price +3% an hour later -> long; +12% with price flat -> nothing; +5% -> nothing
snaps = []
signals.from_market({"X": ctx(0, 1000, 10), "Y": ctx(0, 1000, 10), "Z": ctx(0, 1000, 10)}, 0, snaps)
signals.from_market({"X": ctx(0, 1050, 10.1)}, 1800, snaps)   # half an hour: too soon to compare with
got = signals.from_market({"X": ctx(0, 1120, 10.3), "Y": ctx(0, 1120, 10.05), "Z": ctx(0, 1030, 10.5)}, 3700, snaps)
O = signals.oi_name   # X: +12% open interest and +3% price -> the 5% and 10% variants, each with the move and against it
assert sorted(got) == sorted([(O("with the move", j, h), "X", "long") for j in (0.05, 0.10) for h in (4, 12)]
                             + [(O("against the move", j, h), "X", "short") for j in (0.05, 0.10) for h in (4, 12)]), got
assert all(3700 - t <= 2 * signals.OI_LAG for t, _ in snaps)

# news tone: bullish / bearish per coin named; mixed or toneless headlines trade nothing
assert signals.news_score("Bitcoin surges to record high as ETF inflows jump") == [("BTC", 1)]
assert signals.news_score("Solana DeFi protocol drained in $40M exploit") == [("SOL", -1)]
assert signals.news_score("Ethereum developers meet to discuss roadmap") == []
assert signals.news_score("Nvidia shares rise on earnings") == []          # not a listed coin
got = signals.from_news(["Bitcoin rallies past $120k", "Exchange hack hits bitcoin holders", "XRP soars after court approval"])
assert got == [(signals.news_name(h), "XRP", "long") for h in (6, 24, 72)], got             # BTC: one up, one down -> no trade

# Coinbase premium: a sudden US premium is a buy, but only in a BTC uptrend; a failing coin doesn't cost the others
H0 = 500_000
sp = {k: 100.0 for k in range(H0 - 899, H0 + 1)}
cb = {k: 100 + 0.01 * (k % 5) + (1 if k > H0 - 6 else 0) for k in sp}
usd = {k: 1.0 for k in sp}
pz = lambda *a: signals.premium_z(signals.premiums(*a), a[-1])
assert pz(cb, sp, usd, H0) > 2.5 and abs(pz(cb, sp, usd, H0 - 6)) < 2.5
assert pz(cb, sp, {k: 1.01 if k > H0 - 6 else 1.0 for k in sp}, H0) < 2.5   # USDT's own price, not a premium
assert pz({k: v for k, v in cb.items() if k > H0 - 400}, sp, usd, H0) is None  # too little history
assert pz({k: v for k, v in cb.items() if k != H0}, sp, usd, H0) is None       # no trade this hour
def fake_coinbase(coin, h):
    if coin == "ETH":
        raise OSError("down")
    return usd if coin == "USDT" else cb if coin == "SOL" else {**sp, H0: 100.0}
real = signals.coinbase, signals.binance, signals.traceback.print_exc
signals.coinbase = fake_coinbase
up = lambda last: lambda coin, iv, n: ([[0, 0, 0, 0, "100"]] * 199 + [[0, 0, 0, 0, last]] + [[0, 0, 0, 0, "999"]] if iv == "1d"
                                       else [[k * 3_600_000, 0, 0, 0, str(v)] for k, v in sp.items()])
signals.traceback.print_exc = lambda: None
signals.binance = up("110")     # flat price = not up over 24h, so the dip book buys too
assert signals.from_premium(H0) == [(signals.PREMIUM_ERRATIC, "SOL", "long"), (signals.PREMIUM, "SOL", "long"), (signals.PREMIUM_DIP, "SOL", "long"), (signals.PREMIUM_RISING, "SOL", "long")]
signals.binance = up("90")     # yesterday closed below the average (today's unfinished 999 doesn't count)
assert signals.from_premium(H0) == [(signals.PREMIUM_ERRATIC, "SOL", "long"), (signals.PREMIUM_DIP, "SOL", "long"), (signals.PREMIUM_RISING, "SOL", "long")]
cb.update({k: cb[k] + (-1 if k > H0 - 3 else 1) for k in (H0 - 8, H0 - 7, H0 - 6, H0 - 2, H0 - 1, H0)})  # same z, premium fading
assert signals.from_premium(H0) == [(signals.PREMIUM_ERRATIC, "SOL", "long"), (signals.PREMIUM_DIP, "SOL", "long")]
sp[H0 - 24] = 99.0             # price up over the last 24h: premium still there, but no dip buy
assert pz(cb, sp, usd, H0) > 2.5 and signals.from_premium(H0) == []
sp[H0 - 24] = 100.0
calm = {k: 100 + 0.01 * (k % 5) for k in sp}   # erratic = jumping around, not high: a steady high premium doesn't count
ez = lambda c: signals.premium_z(signals.premiums(c, sp, usd, H0), H0, signals.erratic)
assert ez({k: v + (k > H0 - 12) for k, v in calm.items()}) < 3 < ez({k: v + (k > H0 - 12) * (-1) ** k for k, v in calm.items()})
cb = {k: v + (k > H0 - 12) * (-1) ** k for k, v in calm.items()}  # erratic with no premium on average: only the erratic book
assert signals.from_premium(H0) == [(signals.PREMIUM_ERRATIC, "SOL", "long")]
signals.coinbase, signals.binance, signals.traceback.print_exc = real
# USDT premium: day 100 closes far above its usual ~$1 -> long every premium coin; ordinary days and thin history: nothing
cl = {d: 1 + 0.0002 * (d % 3) for d in range(30, 100)}
assert signals.usdt_z({**cl, 100: 1.002}, 100) > 1.5 and abs(signals.usdt_z({**cl, 100: 1.0002}, 100)) < 1.5
assert signals.usdt_z({d: v for d, v in cl.items() if d > 70} | {100: 1.002}, 100) is None   # only 29 prior days
real = signals.get
signals.get = lambda url: __import__("json").dumps([[d * 86400, 0, 0, 0, v, 1] for d, v in {**cl, 100: 1.002}.items()]).encode()
assert signals.from_usdt(100) == [(signals.USDT, c, "long") for c in signals.PREMIUM_COINS]
assert signals.from_usdt(99) == []
signals.get = real
# month-end bond funds: only in the last 15 minutes before the close, 4 sessions ahead of the month's last one
days = [{"date": f"2026-12-{d}", "close": "13:00" if d == 24 else "16:00"} for d in (23, 24, 28, 29, 30, 31)] + [{"date": "2027-01-04", "close": "16:00"}]
at = lambda d, h, m: signals.month_end_hold(days, datetime(2026, 12, d, h, m))
assert at(24, 12, 50) == 7 * 24 + 3                                       # early close today, normal close on Dec 31
assert [at(24, 12, 40), at(24, 13, 1), at(23, 15, 50), at(28, 15, 50)] == [None] * 4
assert signals.month_end_hold(days[1:-1], datetime(2026, 12, 24, 12, 50)) is None   # next month's first session not listed
real = signals.alpaca
assert signals.month_end_hold(days, datetime(2026, 12, 24, 12, 50), 1) == 11 * 24 + 3    # on into the next month
assert signals.month_end_hold(days, datetime(2026, 12, 24, 12, 50), 3) is None            # that far isn't listed
days += [{"date": "2027-01-05", "close": "16:00"}, {"date": "2027-01-06", "close": "16:00"}]
signals.alpaca = lambda *a: (200, days)
real_data = signals.alpaca_data
signals.alpaca_data = lambda path: 1 / 0   # no fund prices: the bond trades still go
assert signals.from_month_end(datetime(2026, 12, 24, 12, 50)) == [(signals.MONTH_END, s, "long", 171) for s in signals.BOND_FUNDS]
bar = lambda d, c: {"t": f"2026-12-{d}T05:00:00Z", "c": c}
signals.alpaca_data = lambda path: {"bars": {"HYG": [bar(17, 1), bar(18, 9), bar(21, 1), bar(22, 1), bar(23, 1), bar(24, 8)],   # fell since the 18th
                                             "PFF": [bar(18, 8), bar(21, 9), bar(22, 9), bar(23, 9), bar(24, 8)],               # flat
                                             "JNK": [bar(17, 9), bar(18, 9), bar(21, 9), bar(22, 9), bar(23, 8)]}}              # no price today
assert signals.from_month_end(datetime(2026, 12, 24, 12, 50))[4:] == [(signals.DASH, "HYG", "long", 13 * 24 + 3)]
# a dividend gone ex this month counts in the exit price; one still ahead, or from last month, doesn't
divs = [{"symbol": "HYG", "ex_date": d, "rate": 0.4} for d in ("2027-01-29", "2027-02-01", "2027-02-04")]
signals.alpaca_data = lambda path: {"trades": {"HYG": {"p": 75.0}}} if "trades" in path else {"corporate_actions": {"cash_dividends": divs}}
assert signals.fund_prices(datetime(2027, 2, 3)) == {"HYG": 75.4} and signals.fund_prices(datetime(2027, 2, 24)) == {"HYG": 75.0}
assert signals.fund_prices(datetime(2027, 2, 8)) == {}
signals.alpaca_data = real_data
signals.alpaca = lambda *a: 1 / 0
assert signals.from_month_end(datetime(2026, 12, 20, 12, 50)) == [] == list(signals.fund_prices(datetime(2026, 12, 20)))   # no reads before the 21st
signals.alpaca = real
print("signal tests pass")

# own-trade books: open once per coin/side at the current price, close only after their hold, graded like the rest
BOOK = signals.fund_name("short", 0.0002, 24)
shadow.FILE = pathlib.Path(tempfile.mkdtemp()) / "shadow.json"
app.shadow.FILE = shadow.FILE
t0 = datetime(2026, 11, 18, 12)
shadow.open_signals([(BOOK, "AAA", "short"), ("Not a book", "AAA", "short")], {"AAA": "10"}, now=t0)
shadow.open_signals([(BOOK, "AAA", "short")], {"AAA": "12"}, now=t0 + timedelta(minutes=5))  # still hot: not doubled
b = shadow.load()[BOOK]
assert list(b["open"]) == ["own:AAA:short"] and b["open"]["own:AAA:short"]["entry"] == 10.0
shadow.update({"AAA": "9"}, holdings={}, now=t0 + timedelta(hours=23))
assert shadow.trades()[BOOK] == ([], 1)          # no trader to follow, no early exit
shadow.update({"AAA": "9"}, now=t0 + timedelta(hours=24))
c = shadow.trades()[BOOK][0]
assert len(c) == 1 and c[0]["why"] == "24h hold" and abs(c[0]["ret"] - (0.10 - 2 * shadow.cc.FEE)) < 1e-9
shadow.open_signals([(signals.MONTH_END, "TLT", "long", 171)], {"TLT": 85.0}, now=t0)   # a signal's own hours beat the book's 96
shadow.update({"TLT": 86.0}, now=t0 + timedelta(hours=170))
assert shadow.trades()[signals.MONTH_END] == ([], 1)
shadow.update({"TLT": 86.0}, now=t0 + timedelta(hours=171))
assert shadow.trades()[signals.MONTH_END][0][0]["why"] == "171h hold"
board = {x["name"]: x for x in app.practice_board()["strategies"]}
assert board[BOOK]["filter"] == "its own trades (no trader copied)" and board[signals.news_name(24)]["exit"] == "hold 24h"
print("own-trade book tests pass")
