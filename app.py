import time
import requests
import numpy as np
import pandas as pd
import streamlit as st

BASE = "https://api.gateio.ws/api/v4"
QUOTE = "USDT"
TIMEOUT = 15
EXCLUDE_BASES = {
    "USDT", "USDC", "BUSD", "TUSD", "FDUSD", "DAI", "USDE", "USDD",
    "USTC", "EURT", "PAXG", "XAUT"
}

st.set_page_config(page_title="Signal Crypto AI V4", page_icon="📊", layout="wide")
st.title("📊 Signal Crypto AI V4")
st.caption("Gate.io • Market scanner multi-timeframe • 4H utama, konfirmasi 1H dan 15M")

@st.cache_data(ttl=60)
def get_pairs():
    r = requests.get(f"{BASE}/spot/currency_pairs", timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    pairs = []
    for x in data:
        name = x.get("id", "")
        if not name.endswith("_USDT") or x.get("trade_status") != "tradable":
            continue
        base = name[:-5].upper()
        if base in EXCLUDE_BASES or any(tag in base for tag in ("3L", "3S", "5L", "5S")):
            continue
        # Filter common fiat/stablecoin and tokenized-asset symbols
        if base.endswith(("USD", "EUR", "GBP")) or base.startswith(("WB", "ST")) and base in {"WBTC"}:
            continue
        pairs.append(name)
    return sorted(set(pairs))

@st.cache_data(ttl=45)
def candles(pair, interval, limit=220):
    r = requests.get(
        f"{BASE}/spot/candlesticks",
        params={"currency_pair": pair, "interval": interval, "limit": limit},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    raw = r.json()
    # Gate response: [timestamp, volume, close, high, low, open]
    df = pd.DataFrame(raw, columns=["ts", "volume", "close", "high", "low", "open"])
    for c in ["volume", "close", "high", "low", "open"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["ts"] = pd.to_datetime(pd.to_numeric(df["ts"]), unit="s", utc=True)
    return df.sort_values("ts").dropna().reset_index(drop=True)

def indicators(df):
    d = df.copy()
    c, h, l = d.close, d.high, d.low
    d["ema9"] = c.ewm(span=9, adjust=False).mean()
    d["ema21"] = c.ewm(span=21, adjust=False).mean()
    d["ema200"] = c.ewm(span=200, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - (100 / (1 + rs))
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["macd"] = ema12 - ema26
    d["macd_signal"] = d.macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1/14, adjust=False).mean()
    up = h.diff()
    down = -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0), index=d.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0), index=d.index)
    atr = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1/14, adjust=False).mean()
    d["plus_di"], d["minus_di"] = plus_di, minus_di
    d["vol_ma20"] = d.volume.rolling(20).mean()
    return d

def candle_pattern(d):
    x = d.iloc[-1]
    body = abs(x.close - x.open)
    rng = max(x.high - x.low, 1e-12)
    lower = min(x.open, x.close) - x.low
    upper = x.high - max(x.open, x.close)
    if lower > body * 2 and upper < body * 1.2 and x.close > x.open:
        return "Hammer bullish"
    if upper > body * 2 and lower < body * 1.2 and x.close < x.open:
        return "Shooting star"
    if len(d) >= 2:
        p = d.iloc[-2]
        if x.close > x.open and p.close < p.open and x.close > p.open and x.open < p.close:
            return "Bullish engulfing"
        if x.close < x.open and p.close > p.open and x.close < p.open and x.open > p.close:
            return "Bearish engulfing"
    return "Netral"

def score_tf(d):
    x = d.iloc[-1]
    score = 0
    score += 2 if x.close > x.ema21 else -2
    score += 2 if x.ema9 > x.ema21 else -2
    score += 1 if x.close > x.ema200 else -1
    score += 1 if x.macd > x.macd_signal else -1
    score += 1 if x.plus_di > x.minus_di else -1
    if x.adx >= 25:
        score += 1 if x.plus_di > x.minus_di else -1
    if x.volume > x.vol_ma20 * 1.2:
        score += 1 if x.close > x.open else -1
    return int(score)

def analyze(pair):
    frames = {}
    for tf in ("4h", "1h", "15m"):
        frames[tf] = indicators(candles(pair, tf))
    d4, d1, d15 = frames["4h"], frames["1h"], frames["15m"]
    x = d4.iloc[-1]
    s4, s1, s15 = score_tf(d4), score_tf(d1), score_tf(d15)
    total = s4 * 2 + s1 + s15
    bullish = total >= 8 and s4 >= 3
    bearish = total <= -8 and s4 <= -3
    rsi = float(x.rsi)
    if bullish and rsi >= 70:
        signal, category = "WAIT", "Bullish tetapi overbought"
    elif bearish and rsi <= 30:
        signal, category = "WAIT", "Bearish tetapi oversold"
    elif bullish and 45 <= rsi < 70:
        signal, category = "BUY", "Bullish trend / pullback"
    elif bearish and 30 < rsi <= 55:
        signal, category = "SELL", "Bearish trend / rebound"
    elif bullish:
        signal, category = "WAIT", "Bullish belum ideal"
    elif bearish:
        signal, category = "WAIT", "Bearish belum ideal"
    else:
        signal, category = "WAIT", "Belum ada konfirmasi"
    price = float(x.close)
    atr = float(x.atr) if pd.notna(x.atr) else price * 0.02
    if signal == "BUY":
        entry_low, entry_high = price - atr*.25, price + atr*.10
        sl, tp1, tp2 = price - atr*1.5, price + atr*1.5, price + atr*2.5
    elif signal == "SELL":
        entry_low, entry_high = price - atr*.10, price + atr*.25
        sl, tp1, tp2 = price + atr*1.5, price - atr*1.5, price - atr*2.5
    else:
        entry_low = entry_high = sl = tp1 = tp2 = np.nan
    pattern = candle_pattern(d4)
    return {
        "Pair": pair.replace("_", "/"), "Sinyal": signal, "Kategori": category,
        "Skor": total, "Skor 4H": s4, "Skor 1H": s1, "Skor 15M": s15,
        "Harga": price, "RSI 4H": rsi, "ADX 4H": float(x.adx),
        "Pola 4H": pattern, "Entry bawah": entry_low, "Entry atas": entry_high,
        "Stop loss": sl, "TP1": tp1, "TP2": tp2,
        "Volume vs MA": float(x.volume / x.vol_ma20) if x.vol_ma20 and pd.notna(x.vol_ma20) else np.nan
    }

def fmt_price(v):
    if pd.isna(v): return "—"
    if abs(v) >= 100: return f"{v:,.3f}"
    if abs(v) >= 1: return f"{v:.5f}"
    return f"{v:.8f}".rstrip("0").rstrip(".")

with st.sidebar:
    st.header("Pengaturan Scanner")
    mode = st.radio("Cakupan", ["Semua pair USDT", "Top volume (lebih cepat)"])
    max_pairs = st.slider("Jumlah pair yang dipindai", 10, 150, 40, 10)
    min_score = st.slider("Ambang skor absolut", 4, 14, 8)
    refresh = st.button("🔄 Hapus cache & refresh")
    st.caption("Data publik Gate.io. Tidak memerlukan API key.")
if refresh:
    st.cache_data.clear()

try:
    pairs = get_pairs()
    if mode == "Top volume (lebih cepat)":
        # Approximate top-volume universe using 24h ticker data
        tick = requests.get(f"{BASE}/spot/tickers", timeout=TIMEOUT).json()
        vols = {t["currency_pair"]: float(t.get("quote_volume", 0) or 0) for t in tick}
        pairs = sorted(pairs, key=lambda p: vols.get(p, 0), reverse=True)
    selected = pairs[:max_pairs]
    st.info(f"{len(pairs)} pair USDT memenuhi filter. Memindai {len(selected)} pair pertama.")
    progress = st.progress(0)
    status = st.empty()
    rows, errors = [], []
    for i, pair in enumerate(selected, 1):
        status.write(f"Menganalisis {pair} ({i}/{len(selected)})")
        try:
            rows.append(analyze(pair))
        except Exception as e:
            errors.append(f"{pair}: {str(e)[:100]}")
        progress.progress(i / len(selected))
        time.sleep(0.04)
    status.empty()
    progress.empty()
    if rows:
        df = pd.DataFrame(rows)
        df = df[(df["Skor"].abs() >= min_score) | (df["Sinyal"] != "WAIT")]
        df["Harga"] = df["Harga"].map(fmt_price)
        for c in ["Entry bawah", "Entry atas", "Stop loss", "TP1", "TP2"]:
            df[c] = df[c].map(fmt_price)
        df["RSI 4H"] = df["RSI 4H"].round(1)
        df["ADX 4H"] = df["ADX 4H"].round(1)
        df["Volume vs MA"] = df["Volume vs MA"].round(2)
        df = df.sort_values("Skor", key=lambda s: s.abs(), ascending=False)
        buys = int((df["Sinyal"] == "BUY").sum())
        sells = int((df["Sinyal"] == "SELL").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("BUY", buys)
        c2.metric("SELL", sells)
        c3.metric("WAIT", int((df["Sinyal"] == "WAIT").sum()))
        st.subheader("10 sinyal dengan skor terkuat")
        st.dataframe(df.head(10), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Unduh hasil CSV", df.to_csv(index=False).encode("utf-8"), "signal_crypto_v4.csv", "text/csv")
        with st.expander("Semua hasil"):
            st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.warning("Belum ada data yang berhasil dianalisis. Coba refresh atau kurangi jumlah pair.")
    if errors:
        with st.expander(f"Pair gagal dianalisis ({len(errors)})"):
            st.write("\n".join(errors[:30]))
except Exception as e:
    st.error(f"Gagal mengambil data Gate.io: {e}")
    st.caption("Periksa koneksi internet atau coba beberapa saat lagi.")

st.divider()
st.caption("Catatan: sinyal berbasis indikator teknikal, bukan kepastian arah harga. Entry/SL/TP adalah estimasi ATR, bukan instruksi transaksi. Uji dahulu dengan akun simulasi; risiko leverage dan likuidasi tidak dihitung oleh scanner.")
