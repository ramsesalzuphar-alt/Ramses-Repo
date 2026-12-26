"""Own trades: practice strategies that decide trades themselves, from market data and the news, instead of copying
a trader. Each check, entries() says which coins each signal would trade now; shadow.open_signals practices them in
their own books ($100 a trade, held a fixed time), graded and shown in the tournament like every other strategy.
Never raises: a source that fails just gives no signals this check.

Backtests where history exists: shorting very high funding won in 2 of 3 periods (worth testing live); Fear & Greed
extremes had no edge over 5 years (left out). Open-interest surges and news have no free history, so they can only
prove themselves here, live.
"""
import json, math, os, re, statistics, time, traceback
from datetime import datetime, timedelta, timezone
from copier import alpaca, get, http
import crypto_copier as cc

OI_MOVE, OI_LAG = 0.02, 3600  # open interest compared hour on hour; the price must have moved 2%+ too
NEWS_EVERY = 15 * 60
FEEDS = ("https://www.coindesk.com/arc/outboundfeeds/rss/", "https://cointelegraph.com/rss", "https://decrypt.co/feed")
# a grid of variants, all practiced at once: which threshold and which hold work is what the tournament finds out
# (backtest: shorts above +0.02%/h funding won 64%; more variants also means more lucky ones, which graduation filters)
FUNDING = [(t, h) for t in (0.0001, 0.0002, 0.0005) for h in (8, 24)]
OI = [(j, h) for j in (0.05, 0.10, 0.20) for h in (4, 12)]
NEWS_HOLDS = (6, 24, 72)
fund_name = lambda side, t, h: f"Own: {side} when funding {'above +' if side == 'short' else 'below -'}{t * 100:.2f}%/h, {h}h"
oi_name = lambda way, j, h: f"Own: open interest +{j:.0%} in 1h, {way}, {h}h"
news_name = lambda h: f"Own: news sentiment, {h}h"
# Coinbase premium: US buyers paying unusually more than Binance's price, bought while BTC is above its 200-day average.
# Backtest Sep 2021-Oct 2026 after fees and funding: +1.1% a trade on these coins and up in all 6 periods, also on 36
# coins never looked at before. These are the tested coins that trade on Hyperliquid (Dec 2026)
PREMIUM = "Own: Coinbase premium while BTC is above its 200-day average, 24h"
PREMIUM_COINS = "BTC ETH SOL XRP ADA LINK DOGE LTC AVAX AAVE APT CRV NEAR SUI UNI ARB INJ ZEC".split()
PREMIUM_Z, PREMIUM_AVG, PREMIUM_BACK = 2.5, 12, 720  # 12h average premium, 2.5+ sd above its own last 30 days
# USDT premium: Tether trading above $1 on Coinbase = offshore buyers paying up for dollars to buy crypto. Backtest
# Sep 2021-Dec 2026 after fees and funding, z >= 1.5 -> long 72h: up in all 6 periods and above always-long in all 6 on
# 140 coins never used to find it (+1.26% a trade); 5-6/6 on the coins it was found on
USDT = "Own: USDT premium on Coinbase (z 1.5+), 72h"
# The same premium while the coin's price fell over the last 24h (US buyers absorbing a dip), in ANY BTC regime. Backtest
# Sep 2021-Oct 2026 after fees and funding: up in all 6 periods on the US 9, 22 earlier and 36 never-tested coins
# (+0.65..+1.04% a trade); premium with a rising price was 3-5/6. Below BTC's 200d average alone it was only 4-6/6
PREMIUM_DIP = "Own: Coinbase premium while the price fell 24h, any market, 24h"
# The dip buys whose premium is still building (last 3h above the 12h average), not fading. Same backtest: up in all 6
# periods on 4 coin groups, the last one (68 coins) checked once at the end (+0.80..+1.30% a trade); fading was 4-5/6
PREMIUM_RISING = "Own: Coinbase premium still building while the price fell 24h, any market, 24h"
# An ERRATIC Coinbase premium (jumping around, not high) while the price fell: arbitrage money is stretched, so forced
# prices rebound. Backtest Sep 2021-Oct 2026 after fees and funding: up in all 6 periods on 4 coin groups, the last one (68
# coins) checked once at the end (+1.84..+2.32% a trade); trades the dip book doesn't take were up in 5-6 of 6
PREMIUM_ERRATIC = "Own: erratic Coinbase premium while the price fell 24h, any market, 24h"
ERRATIC_Z = 3
USDT_Z, USDT_BACK, USDT_MIN = 1.5, 60, 40  # day's close - $1 vs the prior 60 days (40+ of them)
# Bond funds over the last 4 sessions of each month: index funds must buy the new, longer bonds their index takes in at
# month end. Backtest 2002-Dec 2026 after 0.06% costs: up in all 6 periods on US Treasury, US credit and foreign bond funds
# (+0.22/+0.15/+0.10% a trade); no random timing did as well. Too small a gain per trade to pass the +0.5% graduation test
MONTH_END = "Own: bond funds over the month's last 4 sessions"
BOND_FUNDS = ("TLT", "IEF", "LQD", "AGG")
# Junk-bond, loan, preferred and convertible funds that FELL just before month end: big funds sell to raise cash for
# month-end payments, and prices recover after. Backtest Jul 2007-Nov 2026 on exactly these funds (every one tested that
# trades $20M+ a day) after 0.09% costs: up in all 6 periods, +0.46% a trade, 2008 far the best. Partly just stocks bouncing
DASH = "Own: income funds that fell before month end, 7 sessions"
INCOME_FUNDS = ("HYG", "JNK", "SJNK", "ANGL", "USHY", "EMB", "BKLN", "SRLN", "PFF", "PGX", "FPE", "CWB", "ICVT")
SIGNALS = {  # practice book -> hours each trade is held
    **{fund_name(side, t, h): h for t, h in FUNDING for side in ("short", "long")},
    **{oi_name(way, j, h): h for j, h in OI for way in ("with the move", "against the move")},
    **{news_name(h): h for h in NEWS_HOLDS},
    PREMIUM: 24,
    USDT: 72,
    PREMIUM_DIP: 24,
    PREMIUM_RISING: 24,
    PREMIUM_ERRATIC: 24,
    MONTH_END: 96,  # without weekends and holidays: each trade carries its real hours
    DASH: 168,  # same
}
NAMES = {"BTC": r"bitcoin|btc", "ETH": r"ethereum|ether\b|eth\b", "SOL": r"solana|\bsol\b", "XRP": r"\bxrp\b|ripple",
         "DOGE": r"dogecoin|\bdoge\b", "ADA": r"cardano", "AVAX": r"avalanche|\bavax\b", "LINK": r"chainlink",
         "DOT": r"polkadot", "LTC": r"litecoin", "BNB": r"\bbnb\b|binance coin", "SUI": r"\bsui\b", "HYPE": r"hyperliquid|\bhype\b",
         "TON": r"toncoin|\bton\b", "NEAR": r"near protocol", "UNI": r"uniswap", "AAVE": r"\baave\b", "TRX": r"\btron\b|\btrx\b"}
UP = r"surge|soar|rall(y|ies)|jump|record high|all-time high|approv|etf inflow|partnership|adopt|upgrade|bullish|breakout|buy(s|ing)? \$"
DOWN = r"hack|exploit|drain|lawsuit|sues|charged|ban(s|ned)?\b|crash|plunge|tumble|delist|outage|halt|bearish|liquidat|selloff|sell-off|fraud"
_state = {"oi": [], "news_at": 0.0, "seen": set(), "premium_hour": 0, "usdt_day": 0}


def news_score(title):
    """(coin, +1 bullish / -1 bearish) for each listed coin a headline names with a clear tone, else []."""
    t = title.lower()
    tone = bool(re.search(UP, t)) - bool(re.search(DOWN, t))
    return [(c, tone) for c, pat in NAMES.items() if tone and re.search(pat, t)]


def from_news(titles):
    """Headline tones summed per coin -> [(book, coin, side)]; mixed news (net 0) trades nothing."""
    net = {}
    for title in titles:
        for coin, tone in news_score(title):
            net[coin] = net.get(coin, 0) + tone
    return [(news_name(h), c, "long" if n > 0 else "short") for c, n in net.items() if n for h in NEWS_HOLDS]


def from_market(ctxs, now, snaps):
    """Funding and open-interest signals from Hyperliquid's market snapshot: ctxs = {coin: ctx}. snaps is the list of
    earlier (time, {coin: (open interest, price)}) snapshots, kept here for the hour-on-hour comparison."""
    out = []
    for coin, c in ctxs.items():
        f = float(c.get("funding") or 0)
        for t, h in FUNDING:
            if f >= t:
                out.append((fund_name("short", t, h), coin, "short"))
            elif f <= -t:
                out.append((fund_name("long", t, h), coin, "long"))
    snap = {coin: (float(c.get("openInterest") or 0), float(c.get("markPx") or 0)) for coin, c in ctxs.items()}
    old = next((s for t, s in snaps if now - t >= OI_LAG), None)  # snaps: newest first
    if old:
        for coin, (oi, px) in snap.items():
            o = old.get(coin)
            if o and o[0] > 0 and o[1] > 0 and abs(move := px / o[1] - 1) >= OI_MOVE:
                up = "long" if move > 0 else "short"
                for j, h in OI:
                    if oi / o[0] - 1 >= j:  # momentum and its mirror (fading the move), so the tournament tells which
                        out += [(oi_name("with the move", j, h), coin, up),
                                (oi_name("against the move", j, h), coin, "short" if up == "long" else "long")]
    snaps.insert(0, (now, snap))
    snaps[:] = [s for s in snaps if now - s[0] <= 2 * OI_LAG]  # two hours of 5-minute snapshots is plenty
    return out


def premiums(cb, sp, usd, h):
    """{hour: Coinbase premium} for the 30 days up to hour h. cb, sp, usd = {hour: close} of the coin on Coinbase in USD,
    on Binance in USDT, and of USDT in USD."""
    p, rate = {}, None
    for k in range(h - PREMIUM_BACK - PREMIUM_AVG, h + 1):
        rate = usd.get(k, rate)
        if k in cb and k in sp and rate:
            p[k] = cb[k] / (sp[k] * rate) - 1
    return p


def premium_z(p, h, of=statistics.fmean):
    """How unusual the Coinbase premium (p = premiums()) is at hour h: its 12h average (or another measure `of` those 12h)
    in standard deviations from that measure's own previous 30 days; None without enough data."""
    avg = {}
    for k in range(h - PREMIUM_BACK, h + 1):
        w = [p[j] for j in range(k - PREMIUM_AVG + 1, k + 1) if j in p]
        if k in p and len(w) >= 0.75 * PREMIUM_AVG:
            avg[k] = of(w)
    last = avg.pop(h, None)
    sd = statistics.pstdev(avg.values()) if last is not None and len(avg) >= 500 else 0
    return (last - statistics.fmean(avg.values())) / sd if sd else None


def erratic(w):
    """How much the premium jumps around: log of its standard deviation (floored: a flat premium has none)."""
    return math.log(max(statistics.pstdev(w), 1e-7))


def building(p, h):
    """Is the premium's last 3h average above its 12h average? Only asked once premium_z found enough hours."""
    mean = lambda n: statistics.fmean(p[k] for k in range(h - n + 1, h + 1) if k in p)
    return mean(3) > mean(PREMIUM_AVG)


def coinbase(coin, h):
    """{hour: close} on Coinbase for the 900 hours up to h. Hours without a trade repeat an old price: left out."""
    iso = lambda k: datetime.fromtimestamp(k * 3600, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {r[0] // 3600: r[4] for a in (h - 899, h - 599, h - 299) for r in json.loads(get(
        f"https://api.exchange.coinbase.com/products/{coin}-USD/candles?granularity=3600&start={iso(a)}&end={iso(a + 299)}")) if r[5] > 0}


def binance(coin, interval, limit):
    return json.loads(get(f"https://data-api.binance.vision/api/v3/klines?symbol={coin}USDT&interval={interval}&limit={limit}"))


def from_premium(h):
    """Coinbase-premium buys after hour h closed (about 75 price reads): PREMIUM while BTC's last finished day closed
    above its 200-day average, PREMIUM_DIP in any market when the coin's price is down over the last 24h, PREMIUM_RISING
    when the premium is also still building, PREMIUM_ERRATIC on the same price fall when the premium is jumping around."""
    days = [float(k[4]) for k in binance("BTC", "1d", 201)[:-1]]  # the last row is today, unfinished
    up = len(days) >= 200 and days[-1] > statistics.fmean(days)
    usd, out = coinbase("USDT", h), []
    for coin in PREMIUM_COINS:
        try:
            sp = {k[0] // 3_600_000: float(k[4]) for k in binance(coin, "1h", 1000)}
            p = premiums(coinbase(coin, h), sp, usd, h)
            z = premium_z(p, h)
            fell = h in sp and h - 24 in sp and sp[h] <= sp[h - 24]
            if fell and (premium_z(p, h, erratic) or 0) >= ERRATIC_Z:
                out.append((PREMIUM_ERRATIC, coin, "long"))
            if z is not None and z >= PREMIUM_Z:
                out += [(PREMIUM, coin, "long")] * up
                if fell:
                    out.append((PREMIUM_DIP, coin, "long"))
                    out += [(PREMIUM_RISING, coin, "long")] * building(p, h)
        except Exception:  # one coin's prices failing must not cost the others their signal
            traceback.print_exc()
    return out


def usdt_z(closes, day):
    """How unusual USDT's Coinbase price was on finished UTC day `day`: its close vs the prior 60 days', in standard
    deviations; None without 40+ of them. closes = {day: close}."""
    w = [closes[d] for d in range(day - USDT_BACK, day) if d in closes]
    sd = statistics.pstdev(w) if day in closes and len(w) >= USDT_MIN else 0
    return (closes[day] - statistics.fmean(w)) / sd if sd else None


def from_usdt(day):
    """Long every premium coin when USDT closed day `day` unusually far above its usual price (1 read a day)."""
    rows = json.loads(get("https://api.exchange.coinbase.com/products/USDT-USD/candles?granularity=86400"))
    z = usdt_z({r[0] // 86400: r[4] for r in rows}, day)
    return [(USDT, coin, "long") for coin in PREMIUM_COINS] if z is not None and z >= USDT_Z else []


def month_end_hold(days, now, after=0):
    """Hours from today's close to the month's last close (or the close `after` sessions later), if now is the 15 minutes
    before the close 4 sessions ahead of month end; else None. days = Alpaca's market calendar. shortcut: `now` is this
    PC's clock, which must be on New York time."""
    closes = [datetime.fromisoformat(f"{d['date']}T{d['close']}") for d in days]
    i = next((i for i, c in enumerate(closes) if timedelta(0) <= c - now <= timedelta(minutes=15)), None)
    if i is None or i + 4 + max(after, 1) >= len(closes) or not closes[i + 4].month == now.month != closes[i + 5].month:
        return None
    return int((closes[i + 4 + after] - closes[i]).total_seconds() // 3600)


def from_month_end(now):
    if now.day <= 20:  # never that early in the month
        return []
    st, days = alpaca("GET", f"/v2/calendar?start={now.date()}&end={now.date() + timedelta(days=20)}")
    if st != 200:
        raise RuntimeError(f"Alpaca calendar error {st}: {days}")
    hold = month_end_hold(days, now)
    if not hold:
        return []
    out = [(MONTH_END, s, "long", hold) for s in BOND_FUNDS]
    try:
        out += [(DASH, s, "long", month_end_hold(days, now, 3)) for s in fell(now)]
    except Exception:  # the bond trades don't need these prices
        traceback.print_exc()
    return out


def alpaca_data(path):
    st, d = http("GET", "https://data.alpaca.markets" + path,
                 {"APCA-API-KEY-ID": os.environ["ALPACA_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET"]})
    if st != 200:
        raise RuntimeError(f"Alpaca data error {st}: {d}")
    return d


def fell(now):
    """The income funds now below their close 4 sessions ago, dividends counted."""
    bars = alpaca_data(f"/v2/stocks/bars?symbols={','.join(INCOME_FUNDS)}&timeframe=1Day&start={now.date() - timedelta(days=14)}"
                       "&adjustment=all&feed=iex&limit=1000")["bars"]
    return [s for s in INCOME_FUNDS if len(b := bars.get(s) or []) >= 5 and b[-1]["t"][:10] == str(now.date()) and b[-1]["c"] < b[-5]["c"]]


def fund_prices(now=None):
    """{fund: latest price} for the MONTH_END and DASH books, only in the part of the month they trade. Early in a month the
    dividends gone ex since the 1st are added back (most of these funds pay then, in the middle of a DASH trade). Never raises.
    shortcut: one gone ex between a trade's start and month end is missed, which only makes the record slightly worse."""
    now = now or datetime.now()
    if 8 <= now.day <= 20:
        return {}
    try:
        funds = ",".join(BOND_FUNDS + INCOME_FUNDS)
        px = {s: t["p"] for s, t in alpaca_data(f"/v2/stocks/trades/latest?symbols={funds}&feed=iex")["trades"].items()}
        if now.day < 8:
            first = now.date().replace(day=1)  # Alpaca filters on the later processing date, so ask far ahead
            for d in alpaca_data(f"/v1/corporate-actions?symbols={funds}&types=cash_dividend&start={first}&end={first + timedelta(days=60)}"
                                 "&limit=1000")["corporate_actions"].get("cash_dividends", []):
                if d["symbol"] in px and str(first) <= d["ex_date"] <= str(now.date()):
                    px[d["symbol"]] += d["rate"]
        return px
    except Exception:
        traceback.print_exc()
        return {}


def entries(now=None):
    """[(book, coin, side)] every signal would trade right now, plus the hours to hold where that varies."""
    now = now or time.time()
    out = []
    try:
        meta, ctxs = cc.hl({"type": "metaAndAssetCtxs"})
        live = {u["name"]: c for u, c in zip(meta["universe"], ctxs) if not u.get("isDelisted") and float(c.get("dayNtlVlm") or 0) > 1e6}
        out += from_market(live, now, _state["oi"])
    except Exception:
        traceback.print_exc()
    hour = int(now // 3600) - 1  # the last finished hour
    if hour > _state["premium_hour"]:
        try:
            out += from_premium(hour)
            _state["premium_hour"] = hour  # only once read: a failed read tries again next check
        except Exception:
            traceback.print_exc()
    day = int(now // 86400) - 1  # the last finished UTC day
    if day > _state["usdt_day"]:
        try:
            out += from_usdt(day)
            _state["usdt_day"] = day
        except Exception:
            traceback.print_exc()
    try:
        out += from_month_end(datetime.fromtimestamp(now))
    except Exception:
        traceback.print_exc()
    if now - _state["news_at"] >= NEWS_EVERY:
        _state["news_at"] = now
        new = []
        for url in FEEDS:
            try:
                xml = get(url).decode("utf-8", "replace")
                for t in re.findall(r"<title>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</title>", xml, re.S)[1:]:
                    if t not in _state["seen"]:
                        _state["seen"].add(t)
                        new.append(t)
            except Exception:
                traceback.print_exc()
        if len(_state["seen"]) > 5000:
            _state["seen"] = set(list(_state["seen"])[-2000:])
        if _state.get("primed"):  # the first read only learns what's old news
            out += from_news(new)
        _state["primed"] = True
    return out
