"""
ALBIRUNI TRADING INTELLIGENCE - BACKEND ENGINE (PROTOTYPE v1.0)
Spesifikasi:
- Instrumen: ALL (Fokus XAUUSD & BTCUSD + Korelasi DXY)
- Gaya Trading: Scalping (Timeframe M5 & M15)
- Otomatisasi: Manual Execution (Decision Support System)
- Anggaran: $0 (Zero-Budget Stack: FastAPI, yfinance, Binance API, RSS, Groq Free Tier)

Cara Menjalankan:
1. Install dependencies:
   pip install fastapi uvicorn requests pandas numpy yfinance feedparser groq pydantic
2. Set API Key Groq (Gratis di console.groq.com):
   export GROQ_API_KEY="gsk_your_api_key_here"
3. Jalankan server:
   uvicorn albiruni_backend:app --reload --port 8000
4. Akses dokumentasi interaktif di: http://localhost:8000/docs
"""

import os
import json
import time
import logging
from datetime import datetime, timezone
from typing import List, Optional, Literal
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import feedparser
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from groq import Groq

# ==============================================================================
# 1. KONFIGURASI & INISIALISASI
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] ALBIRUNI-ENGINE: %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ALBIRUNI TRADING INTELLIGENCE API",
    description="AI-Powered Scalping Decision Support System for XAUUSD & BTCUSD",
    version="1.0.0"
)

# Mengizinkan akses dari Frontend (Next.js / HTML Dashboard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inisialisasi Groq Client (Menggunakan Free Tier LPU untuk kecepatan < 1 detik)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None


# ==============================================================================
# 2. DATA MODELS (PYDANTIC SCHEMAS UNTUK ANTI-HALUSINASI AI)
# ==============================================================================
class TradeSetup(BaseModel):
    pair: str = Field(..., description="Instrumen trading, misal XAUUSD atau BTCUSD")
    timestamp_utc: str = Field(..., description="Waktu analisa dalam UTC")
    market_session: str = Field(..., description="Sesi pasar saat ini (Asia, London, NY, Overlap)")
    action: Literal["BUY_NOW", "SELL_NOW", "BUY_LIMIT", "SELL_LIMIT", "WAIT", "DANGER_NEWS"]
    confidence_score: int = Field(..., ge=0, le=100, description="Skor keyakinan AI 0-100")
    entry_zone: List[float] = Field(..., description="Rentang harga masuk [min, max]")
    stop_loss: float = Field(..., description="Level Stop Loss ketat untuk scalping")
    take_profit_1: float = Field(..., description="Target Profit 1 (RR ~1:1.5)")
    take_profit_2: float = Field(..., description="Target Profit 2 (RR ~1:2.5)")
    risk_reward_ratio: str = Field(..., description="Rasio Risk to Reward, misal 1:1.8")
    technical_bias: Literal["BULLISH", "BEARISH", "RANGING"]
    news_sentiment: Literal["POSITIVE", "NEGATIVE", "NEUTRAL", "HIGH_IMPACT_WARNING"]
    reasoning: str = Field(..., description="Penjelasan ringkas, tajam, dan objektif untuk trader")
    invalidation_condition: str = Field(..., description="Kondisi candle yang membatalkan setup ini")


# ==============================================================================
# 3. MODUL PENGAMBILAN DATA MARKET (ZERO-BUDGET DATA INGESTION)
# ==============================================================================
class MarketDataFetcher:
    """Mengambil data OHLCV real-time tanpa biaya berlangganan API."""

    @staticmethod
    def get_current_session() -> str:
        """Menentukan sesi pasar Forex/Gold aktif berdasarkan jam UTC."""
        hour = datetime.now(timezone.utc).hour
        if 0 <= hour < 7:
            return "Asian Session (Tokyo/Sydney)"
        elif 7 <= hour < 12:
            return "London Session"
        elif 12 <= hour < 16:
            return "London / New York Overlap (High Volatility)"
        elif 16 <= hour < 21:
            return "New York Session"
        else:
            return "Late NY / Rollover (Low Liquidity)"

    @staticmethod
    def fetch_btcusd_ohlcv(interval: str = "5m", limit: int = 100) -> pd.DataFrame:
        """Mengambil data candlestick BTCUSDT langsung dari Binance Public API."""
        url = f"https://api.binance.com/api/v3/klines?symbol=BTCUSDT&interval={interval}&limit={limit}"
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            data = response.json()
            df = pd.DataFrame(data, columns=[
                "timestamp", "open", "high", "low", "close", "volume",
                "close_time", "quote_asset_volume", "trades", "taker_base", "taker_quote", "ignore"
            ])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            for col in ["open", "high", "low", "close", "volume"]:
                df[col] = df[col].astype(float)
            return df[["timestamp", "open", "high", "low", "close", "volume"]]
        except Exception as e:
            logger.error(f"Gagal mengambil data BTCUSD dari Binance: {e}")
            raise HTTPException(status_code=502, detail="Gagal terhubung ke feed data BTCUSD.")

    @staticmethod
    def fetch_yfinance_ohlcv(ticker: str, interval: str = "5m", period: str = "2d") -> pd.DataFrame:
        """Mengambil data XAUUSD (GC=F) atau DXY (DX-Y.NYB) via Yahoo Finance."""
        try:
            data = yf.download(tickers=ticker, period=period, interval=interval, progress=False)
            if data.empty:
                raise ValueError(f"Data kosong untuk ticker {ticker}")
            
            # Menangani format MultiIndex pada versi terbaru yfinance
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
                
            df = data.reset_index()
            df.columns = [c.lower() for c in df.columns]
            time_col = "datetime" if "datetime" in df.columns else "date"
            df = df.rename(columns={time_col: "timestamp"})
            return df[["timestamp", "open", "high", "low", "close", "volume"]].tail(100)
        except Exception as e:
            logger.error(f"Gagal mengambil data {ticker} dari Yahoo Finance: {e}")
            raise HTTPException(status_code=502, detail=f"Gagal terhubung ke feed data {ticker}.")


# ==============================================================================
# 4. AGENT 1: QUANT & PRICE ACTION ANALYST (TECHNICAL ENGINE)
# ==============================================================================
class TechnicalAnalystAgent:
    """Menghitung indikator scalping & mendeteksi struktur Smart Money Concepts (SMC)."""

    @staticmethod
    def analyze(df: pd.DataFrame, symbol: str) -> dict:
        df = df.copy()
        
        # 1. Moving Averages (Momentum Scalping)
        df["ema_9"] = df["close"].ewm(span=9, adjust=False).mean()
        df["ema_21"] = df["close"].ewm(span=21, adjust=False).mean()
        df["ema_50"] = df["close"].ewm(span=50, adjust=False).mean()

        # 2. RSI 14 (Overbought / Oversold)
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df["rsi_14"] = 100 - (100 / (1 + rs))

        # 3. ATR 14 (Mengukur volatilitas untuk Stop Loss presisi)
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift())
        low_close = np.abs(df["low"] - df["close"].shift())
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = np.max(ranges, axis=1)
        df["atr_14"] = true_range.rolling(14).mean()

        # 4. Deteksi Swing High & Swing Low (20 candle terakhir)
        recent_20 = df.tail(20)
        swing_high = round(float(recent_20["high"].max()), 2)
        swing_low = round(float(recent_20["low"].min()), 2)

        # 5. Deteksi Fair Value Gap (FVG) sederhana pada 3 candle terakhir
        fvg_status = "None"
        if len(df) >= 4:
            c1, c3 = df.iloc[-4], df.iloc[-2]
            if c3["low"] > c1["high"]:
                fvg_status = f"Bullish FVG ({round(c1['high'], 2)} - {round(c3['low'], 2)})"
            elif c3["high"] < c1["low"]:
                fvg_status = f"Bearish FVG ({round(c3['high'], 2)} - {round(c1['low'], 2)})"

        latest = df.iloc[-1]
        prev = df.iloc[-2]

        # Menentukan tren jangka pendek
        trend = "RANGING"
        if latest["ema_9"] > latest["ema_21"] > latest["ema_50"]:
            trend = "STRONG_BULLISH"
        elif latest["ema_9"] < latest["ema_21"] < latest["ema_50"]:
            trend = "STRONG_BEARISH"
        elif latest["ema_9"] > latest["ema_21"]:
            trend = "WEAK_BULLISH"
        elif latest["ema_9"] < latest["ema_21"]:
            trend = "WEAK_BEARISH"

        return {
            "symbol": symbol,
            "current_price": round(float(latest["close"]), 2),
            "prev_close": round(float(prev["close"]), 2),
            "ema_9": round(float(latest["ema_9"]), 2),
            "ema_21": round(float(latest["ema_21"]), 2),
            "ema_50": round(float(latest["ema_50"]), 2),
            "rsi_14": round(float(latest["rsi_14"]), 2),
            "atr_14": round(float(latest["atr_14"]), 2),
            "short_term_trend": trend,
            "swing_high_20": swing_high,
            "swing_low_20": swing_low,
            "detected_fvg": fvg_status,
            "last_5_candles": df.tail(5)[["open", "high", "low", "close"]].round(2).to_dict(orient="records")
        }


# ==============================================================================
# 5. AGENT 2: MACRO & NEWS SENTINEL (RSS AGGREGATOR)
# ==============================================================================
class NewsSentinelAgent:
    """Mengumpulkan berita finansial real-time dari RSS Feed gratis."""

    RSS_FEEDS = {
        "XAUUSD": [
            "https://www.fxstreet.com/rss/news",
            "https://www.forexlive.com/feed/news"
        ],
        "BTCUSD": [
            "https://www.coindesk.com/arc/outboundfeeds/rss/",
            "https://cointelegraph.com/rss"
        ]
    }

    @classmethod
    def fetch_latest_headlines(cls, symbol: str, max_items: int = 6) -> List[str]:
        """Mengambil judul berita terbaru sesuai instrumen yang dianalisa."""
        category = "BTCUSD" if "BTC" in symbol.upper() else "XAUUSD"
        urls = cls.RSS_FEEDS.get(category, cls.RSS_FEEDS["XAUUSD"])
        headlines = []

        for url in urls:
            try:
                feed = feedparser.parse(url)
                for entry in feed.entries[:max_items // 2]:
                    published = entry.get("published", "Recent")
                    headlines.append(f"[{published}] {entry.title}")
            except Exception as e:
                logger.warning(f"Gagal membaca RSS {url}: {e}")

        if not headlines:
            headlines.append("Tidak ada berita mendadak yang terdeteksi dari feed RSS saat ini.")
        return headlines


# ==============================================================================
# 6. AGENT 3: ALBIRUNI CHIEF STRATEGIST (AI ORCHESTRATOR)
# ==============================================================================
class AlbiruniChiefStrategist:
    """Menggabungkan data teknikal, korelasi aset, dan berita menggunakan Groq LLM."""

    @staticmethod
    def generate_scalping_plan(
        symbol: str,
        timeframe: str,
        tech_data: dict,
        dxy_data: Optional[dict],
        headlines: List[str],
        session: str
    ) -> dict:
        if not groq_client:
            # Fallback Mock Response jika API Key belum dipasang (untuk testing UI)
            logger.warning("GROQ_API_KEY tidak ditemukan. Mengembalikan simulasi respons.")
            price = tech_data["current_price"]
            atr = tech_data["atr_14"]
            return {
                "pair": symbol,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "market_session": session,
                "action": "BUY_LIMIT" if "BULLISH" in tech_data["short_term_trend"] else "SELL_LIMIT",
                "confidence_score": 78,
                "entry_zone": [round(price - (0.2 * atr), 2), price],
                "stop_loss": round(price - (1.5 * atr), 2),
                "take_profit_1": round(price + (2.0 * atr), 2),
                "take_profit_2": round(price + (3.5 * atr), 2),
                "risk_reward_ratio": "1:1.8",
                "technical_bias": "BULLISH" if "BULLISH" in tech_data["short_term_trend"] else "BEARISH",
                "news_sentiment": "NEUTRAL",
                "reasoning": "[SIMULASI - PASANG GROQ_API_KEY] Struktur EMA mendukung momentum jangka pendek dengan volatilitas ATR terkendali.",
                "invalidation_condition": f"Candle {timeframe} ditutup menembus level Swing terdekat."
            }

        system_prompt = """
        Anda adalah ALBIRUNI CHIEF STRATEGIST, seorang Senior Quantitative Scalper & Risk Manager kelas institusional.
        Tugas Anda adalah menganalisa data teknikal mikro, korelasi makro (DXY), dan berita terkini untuk memberikan rencana trading SCALPING yang sangat presisi untuk eksekusi MANUAL.

        ATURAN KETAT SCALPING:
        1. Jangan pernah memaksakan entry jika pasar sedang RANGING sempit atau RSI ekstrem tanpa konfirmasi struktur. Gunakan action 'WAIT'.
        2. Periksa berita terbaru. Jika ada berita High-Impact (seperti FOMC, CPI, NFP, Powell, atau hack bursa kripto besar) yang baru saja rilis atau akan rilis dalam hitungan menit, set action ke 'DANGER_NEWS'.
        3. Untuk XAUUSD, perhatikan korelasi negatif dengan DXY (Jika DXY naik kuat, XAUUSD cenderung turun, dan sebaliknya).
        4. Stop Loss harus realistis berdasarkan ATR (sekitar 1.2x - 1.8x ATR) dan berada di balik Swing High/Low terdekat.
        5. Minimal Risk-to-Reward untuk Take Profit 1 adalah 1:1.5.
        6. Output WAJIB berupa JSON valid yang mengikuti skema yang diminta tanpa teks tambahan di luar JSON.
        """

        user_payload = {
            "target_instrument": symbol,
            "timeframe": timeframe,
            "current_session": session,
            "technical_analysis": tech_data,
            "dxy_correlation_context": dxy_data if dxy_data else "Not Applicable",
            "latest_financial_news": headlines,
            "required_json_schema": TradeSetup.model_json_schema()
        }

        try:
            start_time = time.time()
            chat_completion = groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload)}
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.15,  # Rendah agar analitis, konsisten, dan tidak berhalusinasi
                response_format={"type": "json_object"}
            )
            elapsed = round(time.time() - start_time, 2)
            logger.info(f"Analisa AI selesai dalam {elapsed} detik untuk {symbol}")

            raw_json = chat_completion.choices[0].message.content
            parsed_result = json.loads(raw_json)
            
            # Validasi menggunakan Pydantic agar struktur terjamin 100%
            validated_setup = TradeSetup(**parsed_result)
            return validated_setup.model_dump()

        except Exception as e:
            logger.error(f"Error pada Groq AI Inference: {e}")
            raise HTTPException(status_code=500, detail=f"Gagal memproses analisa AI: {str(e)}")


# ==============================================================================
# 7. API ENDPOINTS (FASTAPI ROUTES)
# ==============================================================================
@app.get("/")
def health_check():
    return {
        "system": "ALBIRUNI TRADING INTELLIGENCE",
        "status": "ONLINE",
        "mode": "Manual Scalping Co-Pilot",
        "budget_tier": "$0 (Zero-Budget Architecture)",
        "groq_api_configured": bool(GROQ_API_KEY)
    }


@app.get("/api/v1/analyze/{symbol}", response_model=TradeSetup)
def analyze_market(
    symbol: str,
    timeframe: str = Query("5m", enum=["1m", "5m", "15m"], description="Timeframe Scalping")
):
    """
    Endpoint utama untuk memicu analisa Multi-Agent secara on-demand.
    Contoh penggunaan: GET /api/v1/analyze/XAUUSD?timeframe=5m atau /api/v1/analyze/BTCUSD?timeframe=5m
    """
    clean_symbol = symbol.upper().strip()
    fetcher = MarketDataFetcher()
    session = fetcher.get_current_session()

    # 1. Ambil Data Harga & Indikator Teknikal
    dxy_analysis = None
    if "BTC" in clean_symbol:
        df_main = fetcher.fetch_btcusd_ohlcv(interval=timeframe)
        tech_analysis = TechnicalAnalystAgent.analyze(df_main, "BTCUSD")
    elif "XAU" in clean_symbol or "GOLD" in clean_symbol:
        # GC=F adalah ticker Gold Futures di Yahoo Finance (sangat akurat untuk spot XAUUSD)
        df_main = fetcher.fetch_yfinance_ohlcv(ticker="GC=F", interval=timeframe)
        tech_analysis = TechnicalAnalystAgent.analyze(df_main, "XAUUSD")
        
        # Ambil korelasi DXY (US Dollar Index) khusus untuk analisa XAUUSD
        try:
            df_dxy = fetcher.fetch_yfinance_ohlcv(ticker="DX-Y.NYB", interval=timeframe)
            dxy_analysis = TechnicalAnalystAgent.analyze(df_dxy, "DXY")
        except Exception:
            logger.warning("Melewati data korelasi DXY karena gangguan feed sementara.")
    else:
        raise HTTPException(
            status_code=400,
            detail="Instrumen belum didukung di prototipe ini. Gunakan 'XAUUSD' atau 'BTCUSD'."
        )

    # 2. Ambil Berita Finansial Terkini
    headlines = NewsSentinelAgent.fetch_latest_headlines(clean_symbol)

    # 3. Sintesis Keputusan oleh AI Chief Strategist
    trade_plan = AlbiruniChiefStrategist.generate_scalping_plan(
        symbol="BTCUSD" if "BTC" in clean_symbol else "XAUUSD",
        timeframe=timeframe,
        tech_data=tech_analysis,
        dxy_data=dxy_analysis,
        headlines=headlines,
        session=session
    )

    return trade_plan


@app.get("/api/v1/calculate-lot")
def calculate_scalping_lot(
    account_balance: float = Query(..., gt=0, description="Saldo akun dalam USD"),
    risk_percent: float = Query(1.0, gt=0, le=10, description="Persentase risiko per trade (misal 1.0%)"),
    entry_price: float = Query(..., gt=0),
    stop_loss: float = Query(..., gt=0),
    symbol: str = Query("XAUUSD")
):
    """
    Kalkulator manajemen risiko instan untuk membantu eksekusi manual scalping.
    """
    risk_amount_usd = account_balance * (risk_percent / 100.0)
    sl_distance = abs(entry_price - stop_loss)

    if sl_distance == 0:
        raise HTTPException(status_code=400, detail="Entry price dan Stop Loss tidak boleh sama.")

    # Standar kontrak: 1 Lot XAUUSD = 100 oz; 1 Lot BTCUSD = 1 BTC
    contract_size = 100.0 if "XAU" in symbol.upper() else 1.0
    recommended_lot = risk_amount_usd / (sl_distance * contract_size)

    return {
        "symbol": symbol.upper(),
        "account_balance": account_balance,
        "risk_amount_usd": round(risk_amount_usd, 2),
        "sl_distance_points": round(sl_distance, 2),
        "recommended_lot_size": max(0.01, round(recommended_lot, 2)),
        "note": "Selalu periksa spread broker Anda sebelum membuka posisi scalping."
    }