import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.graph_objects as go
from datetime import datetime, timezone

API = "https://api.gateio.ws/api/v4"
HEADERS = {"Accept": "application/json", "User-Agent": "GateMarketIntelligence/3.0"}
TIMEFRAMES = {"15 menit": "15m", "1 jam": "1h", "4 jam": "4h"}

st.set_page_config(page_title="Gate AI Trading Intelligence V3", page_icon="📊", layout="wide")
st.title("📊 GATE AI TRADING INTELLIGENCE — V3")
st.caption("Pemindai pair USDT Gate.io • Konfirmasi 15m / 1h / 4h • Analisis transparan, hanya-baca")
st.warning("Sistem ini alat bantu analisis, bukan penasihat keuangan. Sinyal dapat salah; tidak ada transaksi atau jaminan keuntungan yang dilakukan aplikasi.")

@st.cache_data(ttl=45, show_spinner=False)
def fetch_tickers():
    r = requests.get(f"{API}/spot/tickers", headers=HEADERS, timeout=25)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, list) or not data:
        raise ValueError("Daftar ticker Gate.io kosong atau format tidak sesuai.")
    d = pd.DataFrame(data)
    for col in ["last", "change_percentage", "quote_volume"]:
        d[col + "_n"] = pd.to_numeric(d[col], errors="coerce")
    d = d[d.currency_pair.astype(str).str.endswith("_USDT")]
    d = d.dropna(subset=["last_n", "quote_volume_n"])
    return d.sort_values("quote_volume_n", ascending=False).reset_index(drop=True)

@st.cache_data(ttl=45, show_spinner=False)
def fetch_candles(pair, interval):
    r = requests.get(f"{API}/spot/candlesticks", params={"currency_pair": pair, "interval": interval, "limit": 180}, headers=HEADERS, timeout=25)
    r.raise_for_status()
    rows = r.json()
    if not rows:
        raise ValueError(f"Tidak ada candle untuk {pair} pada {interval}.")
    d = pd.DataFrame(rows).iloc[:, :7]
    d.columns = ["time", "quote_volume", "close", "high", "low", "open", "base_volume"]
    for c in ["quote_volume", "close", "high", "low", "open", "base_volume"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["time"] = pd.to_datetime(pd.to_numeric(d.time, errors="coerce"), unit="s", utc=True)
    return d.dropna().sort_values("time").drop_duplicates("time").reset_index(drop=True)

def enrich(d):
    x = d.copy()
    close = x.close
    x["ema20"] = close.ewm(span=20, adjust=False).mean()
    x["ema50"] = close.ewm(span=50, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - 100 / (1 + rs)
    x.loc[(loss == 0) & (gain > 0), "rsi"] = 100
    x.loc[(loss == 0) & (gain == 0), "rsi"] = 50
    e12, e26 = close.ewm(span=12, adjust=False).mean(), close.ewm(span=26, adjust=False).mean()
    x["macd"] = e12 - e26
    x["macd_signal"] = x.macd.ewm(span=9, adjust=False).mean()
    prev = close.shift(1)
    tr = pd.concat([x.high-x.low, (x.high-prev).abs(), (x.low-prev).abs()], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    x["vol_ma20"] = x.base_volume.rolling(20).mean()
    return x

def assess(frame):
    r = frame.iloc[-1]
    score = 0
    reasons = []
    if r.ema20 > r.ema50:
        score += 1; reasons.append("EMA20 di atas EMA50")
    else:
        score -= 1; reasons.append("EMA20 di bawah EMA50")
    if r.macd > r.macd_signal:
        score += 1; reasons.append("MACD di atas signal")
    else:
        score -= 1; reasons.append("MACD di bawah signal")
    if pd.notna(r.rsi):
        if 50 <= r.rsi < 70: score += 1; reasons.append(f"RSI {r.rsi:.1f}: momentum positif, belum ekstrem")
        elif 30 < r.rsi < 50: score -= 1; reasons.append(f"RSI {r.rsi:.1f}: momentum lemah")
        elif r.rsi >= 70: reasons.append(f"RSI {r.rsi:.1f}: momentum tinggi, waspadai kondisi jenuh beli")
        else: reasons.append(f"RSI {r.rsi:.1f}: momentum rendah, tunggu konfirmasi")
    if pd.notna(r.vol_ma20) and r.vol_ma20 > 0 and r.base_volume > r.vol_ma20:
        score += 0.5 if score >= 0 else -0.5
        reasons.append("Volume candle di atas rata-rata 20 candle")
    label = "Bullish" if score >= 1.5 else "Bearish" if score <= -1.5 else "Netral"
    return {"score": score, "trend": label, "rsi": r.rsi, "atr": r.atr, "last": r.close, "reasons": reasons}

def decision(assessments):
    weights = {"15m": 0.25, "1h": 0.35, "4h": 0.40}
    raw = sum(assessments[k]["score"] * weights[k] for k in weights)
    # Skor keyakinan 0-100; ambang dibuat konservatif dan mensyaratkan arah 1h & 4h sejalan.
    confidence = int(round(50 + raw / 3.5 * 50))
    confidence = max(0, min(100, confidence))
    t1, t4 = assessments["1h"]["trend"], assessments["4h"]["trend"]
    if raw >= 1.0 and t1 == "Bullish" and t4 == "Bullish":
        action = "BUY BIAS"
    elif raw <= -1.0 and t1 == "Bearish" and t4 == "Bearish":
        action = "SELL BIAS"
    else:
        action = "WAIT"
    return action, confidence, raw

with st.sidebar:
    st.header("Pengaturan")
    if st.button("🔄 Refresh semua data", use_container_width=True):
        st.cache_data.clear(); st.rerun()
    st.caption("Sumber: Gate.io Public API. Tidak memerlukan API key.")

try:
    with st.spinner("Memindai pasangan USDT Gate.io..."):
        tickers = fetch_tickers()
    if tickers.empty:
        st.error("Tidak ditemukan pair USDT yang dapat dibaca."); st.stop()

    st.subheader(f"Market Scanner — {len(tickers)} pair USDT terdeteksi")
    scan = tickers.head(100)[["currency_pair", "last_n", "change_percentage_n", "quote_volume_n"]].copy()
    scan.columns = ["Pair", "Harga (USDT)", "Perubahan 24 jam (%)", "Volume quote 24 jam (USDT)"]
    st.caption("Tabel menampilkan 100 pair teratas berdasarkan volume; pemilihan pair mencakup seluruh pair USDT yang dikembalikan API.")
    st.dataframe(scan, use_container_width=True, hide_index=True)

    pair_list = tickers.currency_pair.tolist()
    preferred = "AKE_USDT" if "AKE_USDT" in pair_list else ("BTC_USDT" if "BTC_USDT" in pair_list else pair_list[0])
    pair = st.selectbox("Pilih pair untuk dianalisis", pair_list, index=pair_list.index(preferred))
    with st.spinner(f"Menganalisis {pair} pada 15m, 1h, dan 4h..."):
        frames = {tf: enrich(fetch_candles(pair, tf)) for tf in ["15m", "1h", "4h"]}
    if any(len(frames[tf]) < 60 for tf in frames):
        st.warning("Sebagian data candle kurang dari 60 baris. Hasil indikator mungkin belum stabil.")
    results = {tf: assess(frames[tf]) for tf in frames}
    action, confidence, raw = decision(results)

    st.divider(); st.header(f"Keputusan sistem: {pair}")
    c1,c2,c3,c4 = st.columns(4)
    ticker_row = tickers[tickers.currency_pair == pair].iloc[0]
    c1.metric("Harga ticker", f"{ticker_row.last_n:.8g} USDT")
    c2.metric("Perubahan 24 jam", f"{ticker_row.change_percentage_n:.2f}%")
    c3.metric("Skor konfirmasi", f"{confidence}/100")
    c4.metric("Bias sistem", action)
    if action == "BUY BIAS": st.success("Kecenderungan bullish terkonfirmasi pada timeframe 1 jam dan 4 jam. Ini bukan instruksi order.")
    elif action == "SELL BIAS": st.error("Kecenderungan bearish terkonfirmasi pada timeframe 1 jam dan 4 jam. Ini bukan instruksi order.")
    else: st.info("Belum ada kesepakatan arah yang cukup kuat. WAIT lebih tepat daripada memaksakan entry.")

    st.subheader("Konfirmasi multi-timeframe")
    cols = st.columns(3)
    for col, tf in zip(cols, ["15m", "1h", "4h"]):
        a = results[tf]
        with col:
            st.markdown(f"### {tf} — {a['trend']}")
            st.metric("RSI 14", "—" if pd.isna(a["rsi"]) else f"{a['rsi']:.1f}")
            st.write("**Faktor:**")
            for reason in a["reasons"]: st.write("• " + reason)

    st.subheader("Grafik harga dan EMA")
    chart_tf = st.selectbox("Timeframe grafik", ["15m", "1h", "4h"], index=1)
    chart = frames[chart_tf].tail(120)
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=chart.time, open=chart.open, high=chart.high, low=chart.low, close=chart.close, name="Candlestick"))
    fig.add_trace(go.Scatter(x=chart.time, y=chart.ema20, name="EMA20", line=dict(width=1.3)))
    fig.add_trace(go.Scatter(x=chart.time, y=chart.ema50, name="EMA50", line=dict(width=1.3)))
    fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(l=10,r=10,t=25,b=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Level volatilitas historis — bukan target harga")
    main = results["1h"]
    last, atr = main["last"], main["atr"]
    if pd.notna(atr) and atr > 0:
        a,b,c = st.columns(3)
        a.metric("Harga referensi 1h", f"{last:.8g}")
        b.metric("ATR 14 (1h)", f"{atr:.8g}")
        c.metric("Rentang 1× ATR", f"±{atr/last*100:.2f}%")
        st.caption("ATR menunjukkan volatilitas historis per candle, bukan prediksi atau rekomendasi stop-loss. Perhitungkan spread, slippage, dan risiko kehilangan modal.")
    else:
        st.write("ATR belum tersedia dari data candle.")

    with st.expander("Detail data candle terbaru"):
        d = frames[chart_tf][["time","open","high","low","close","base_volume","ema20","ema50","rsi","atr"]].tail(20).copy()
        d["time"] = d.time.dt.strftime("%Y-%m-%d %H:%M UTC")
        st.dataframe(d.sort_values("time", ascending=False), use_container_width=True, hide_index=True)
    st.caption("Bobot keputusan: 15m 25%, 1h 35%, 4h 40%. BUY/SELL BIAS memerlukan konfirmasi 1h dan 4h; selain itu WAIT. Ini aturan teknikal transparan, bukan model AI yang dapat memprediksi harga.")
    st.caption("Pembaruan data: " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
except requests.RequestException as e:
    st.error("Koneksi ke Gate.io gagal. Coba refresh beberapa saat lagi.")
    st.code(str(e))
except Exception as e:
    st.error("Gagal memproses data.")
    st.code(f"{type(e).__name__}: {e}")
