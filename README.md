# Gate AI Trading Intelligence V3

Dashboard analisis data publik Gate.io, pemindaian hingga 100 pair USDT berdasarkan volume quote, serta analisis multi-timeframe 15m/1h/4h.

## Fitur
- Market scanner pair USDT.
- EMA20/EMA50, RSI14, MACD, volume relatif, ATR14.
- Konfirmasi lintas timeframe dan bias BUY / SELL / WAIT.
- Grafik candlestick dan rincian candle.
- Hanya membaca API publik; tidak membutuhkan API key dan tidak mengeksekusi order.

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

Unggah isi folder ini ke repository GitHub terpisah dari V2, lalu deploy melalui Streamlit Community Cloud dengan main file `app.py`.

Catatan: skor merupakan aturan teknikal transparan, bukan prediksi AI. Gunakan untuk edukasi/simulasi; bukan nasihat keuangan.
