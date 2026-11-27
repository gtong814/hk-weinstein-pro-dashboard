import json
import os
import time
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf
import akshare as ak

HKT = timezone(timedelta(hours=8))

# 備援核心港股通名單（僅在官方列表介面臨時異常時啟用）
FALLBACK_STOCKS = [
    ("00700", "騰訊控股"), ("09988", "阿里巴巴-W"), ("03690", "美團-W"),
    ("01810", "小米集團-W"), ("00981", "中芯國際"), ("01211", "比亞迪股份"),
    ("00883", "中國海洋石油"), ("00941", "中國移動"), ("00388", "香港交易所"),
    ("00005", "匯豐控股"), ("02318", "中國平安"), ("09618", "京東集團-SW"),
    ("09888", "百度集團-SW"), ("01024", "快手-W"), ("02015", "理想汽車-W"),
]


def safe_float(val, digits=2):
    if val is None or pd.isna(val) or np.isinf(val):
        return None
    return round(float(val), digits)


def to_yf_ticker(code: str) -> str:
    """將 5 位港股代碼（如 00700）轉為 yfinance 格式（0700.HK）"""
    return f"{int(str(code).strip()):04d}.HK"


def fetch_ggt_universe():
    """抓取官方全量港股通名單"""
    try:
        df = ak.stock_hk_ggt_components_em()
        code_col = "代码" if "代码" in df.columns else df.columns[1]
        name_col = "名称" if "名称" in df.columns else df.columns[2]
        records = []
        for _, row in df.iterrows():
            code = str(row[code_col]).strip().zfill(5)
            name = str(row[name_col]).strip()
            if code.isdigit():
                records.append((code, name))
        if len(records) > 100:
            print(f"成功獲取全量港股通名單：{len(records)} 隻")
            return records
    except Exception as e:
        print(f"全量名單抓取異常，改用備援名單：{e}")
    return FALLBACK_STOCKS


def fetch_southbound_flow():
    """抓取北水（南向資金）近期持股變動"""
    flow_map = {}
    try:
        df = ak.stock_hsgt_stock_statistics_em(symbol="南向持股")
        # 尋找代碼與持股變動相關欄位
        code_col = next((c for c in df.columns if "代码" in c), None)
        chg_col = next((c for c in df.columns if "增持" in c or "变动" in c or "净买" in c), None)
        if code_col and chg_col:
            for _, row in df.iterrows():
                code = str(row[code_col]).strip().zfill(5)
                val = pd.to_numeric(row[chg_col], errors="coerce")
                if pd.notna(val):
                    if val > 0:
                        flow_map[code] = {"status": "增持", "value": float(val)}
                    elif val < 0:
                        flow_map[code] = {"status": "淨流出", "value": float(val)}
                    else:
                        flow_map[code] = {"status": "持平", "value": 0.0}
        print(f"成功獲取北水動向：{len(flow_map)} 隻")
    except Exception as e:
        print(f"北水數據抓取跳過（將標記為未提供）：{e}")
    return flow_map


def batch_download_yf(tickers, chunk_size=40):
    """分批下載 yfinance 日線數據以避開 429 限速"""
    all_data = {}
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            df = yf.download(
                tickers=chunk,
                period="15mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if df.empty:
                continue
            if len(chunk) == 1:
                t = chunk[0]
                sub = df.droplevel(0, axis=1) if isinstance(df.columns, pd.MultiIndex) else df
                all_data[t] = sub.dropna(subset=["Close"])
            else:
                for t in chunk:
                    if t in df.columns.get_level_values(0):
                        sub = df[t].dropna(subset=["Close"])
                        if len(sub) >= 60:
                            all_data[t] = sub
        except Exception as e:
            print(f"批次 {i} 下載失敗：{e}")
        time.sleep(1.5)
    return all_data


def analyze_single_stock(code, name, df, bench_close, flow_info):
    """計算現代版 Stan Weinstein 四階段指標"""
    if df is None or len(df) < 210:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    curr_close = close.iloc[-1]
    prev_close = close.iloc[-2]
    ma50 = close.rolling(50).mean()
    ma200 = close.rolling(200).mean()

    curr_ma50 = ma50.iloc[-1]
    curr_ma200 = ma200.iloc[-1]
    ma200_20ago = ma200.iloc[-21]

    if pd.isna(curr_ma200) or pd.isna(ma200_20ago) or curr_ma200 == 0:
        return None

    # 1. 200D 斜率（20個交易日變動率 %）
    slope_200d = (curr_ma200 / ma200_20ago - 1) * 100

    # 2. 乖離率（%）
    bias_50d = (curr_close / curr_ma50 - 1) * 100
    bias_200d = (curr_close / curr_ma200 - 1) * 100

    # 3. 20D 量比（排除當日）
    avg_vol_20 = vol.iloc[-21:-1].mean()
    vol_ratio = (vol.iloc[-1] / avg_vol_20) if avg_vol_20 and avg_vol_20 > 0 else 1.0

    # 4. 相對強度 RS（對比 2800.HK，計算 Mansfield 風格 60D 超額表現 %）
    aligned = pd.concat([close.rename("s"), bench_close.rename("b")], axis=1).dropna()
    if len(aligned) >= 65:
        rs_line = aligned["s"] / aligned["b"]
        rs_ma50 = rs_line.rolling(50).mean()
        rs_score = (rs_line.iloc[-1] / rs_ma50.iloc[-1] - 1) * 100
    else:
        rs_score = 0.0
    rs_leading = rs_score > 0

    # 5. 早期向上跳空未補（近 5 個交易日出現缺口且至今低點未回補）
    unfilled_gap = False
    for k in range(-5, 0):
        gap_prev_high = high.iloc[k - 1]
        gap_day_low = low.iloc[k]
        subsequent_min_low = low.iloc[k:].min()
        if gap_day_low > gap_prev_high * 1.005 and subsequent_min_low > gap_prev_high:
            unfilled_gap = True
            break

    # 6. 四階段判定邏輯
    was_below_ma200 = (close.iloc[-15:-1] < ma200.iloc[-15:-1]).any()
    broke_ma50 = curr_close < curr_ma50 and prev_close >= ma50.iloc[-2]
    upper_shadow_ratio = (high.iloc[-1] - curr_close) / max(high.iloc[-1] - low.iloc[-1], 1e-6)
    climax_distribution = vol_ratio > 3.5 and (curr_close < prev_close or upper_shadow_ratio > 0.55)

    if curr_close > curr_ma200 and slope_200d >= -0.3 and curr_close > curr_ma50:
        if (was_below_ma200 or (0 <= bias_50d <= 8.5)) and vol_ratio >= 1.2:
            stage = "Stage 2A"
        else:
            stage = "Stage 2"
    elif curr_close > curr_ma200 and (curr_close < curr_ma50 or broke_ma50):
        stage = "Stage 2B"
    elif curr_close < curr_ma200 and slope_200d < -0.2:
        if prev_close >= ma200.iloc[-2] or bias_200d > -6:
            stage = "Stage 4A"
        else:
            stage = "Stage 4"
    elif abs(bias_200d) <= 5 and abs(slope_200d) <= 0.5:
        stage = "Stage 1" if curr_close >= curr_ma50 else "Stage 3"
    else:
        stage = "Stage 3" if curr_close < curr_ma50 else "Stage 1"

    # 7. 北水狀態
    north_status = flow_info.get("status", "中性")

    # 8. 三大現代版核心濾網
    golden_resonance = (slope_200d >= 0) and rs_leading
    golden_launch = (2.0 <= bias_50d <= 8.0) and (1.5 <= vol_ratio <= 3.5)
    pass_fake_filter = (
        (vol_ratio >= 1.2)
        and (not climax_distribution)
        and (north_status != "淨流出")
    )

    # 9. 實戰操作與風控建議
    if stage == "Stage 2A" and golden_resonance and golden_launch and pass_fake_filter:
        advice = "共振起漲甜蜜點：可分批試倉，以 50D 均線作初始防守"
    elif stage in ("Stage 2A", "Stage 2") and climax_distribution:
        advice = "異常爆量滯漲：防範主力借勢派發，忌追高"
    elif stage in ("Stage 2A", "Stage 2") and bias_50d > 15:
        advice = "中期乖離過大：持倉者推高止盈，空倉者等待回踩 50D"
    elif stage == "Stage 2B":
        advice = "跌破 50D 轉弱：觸發 2B 分級止盈／減倉觀察"
    elif stage in ("Stage 4A", "Stage 4"):
        advice = "處於空頭趨勢：嚴禁抄底，保持觀望"
    elif stage == "Stage 1":
        advice = "築底整理階段：納入觀察池，靜待放量突破 200D"
    else:
        advice = "高位震盪派發風險：收緊移動止損"

    return {
        "code": code,
        "yf_ticker": to_yf_ticker(code),
        "name": name,
        "north_status": north_status,
        "close": safe_float(curr_close),
        "chg_pct": safe_float((curr_close / prev_close - 1) * 100),
        "stage": stage,
        "slope_200d": safe_float(slope_200d),
        "rs_score": safe_float(rs_score),
        "rs_leading": bool(rs_leading),
        "bias_50d": safe_float(bias_50d),
        "bias_200d": safe_float(bias_200d),
        "vol_ratio": safe_float(vol_ratio),
        "unfilled_gap": bool(unfilled_gap),
        "golden_resonance": bool(golden_resonance),
        "golden_launch": bool(golden_launch),
        "pass_fake_filter": bool(pass_fake_filter),
        "advice": advice,
    }


def build_macro_summary(df_2800, df_3033):
    """計算 2800.HK 大盤基準與 3033.HK 科技相對強度"""
    def calc_bench(df):
        c = df["Close"]
        ma50 = c.rolling(50).mean().iloc[-1]
        ma200 = c.rolling(200).mean().iloc[-1]
        slope = (ma200 / c.rolling(200).mean().iloc[-21] - 1) * 100
        curr = c.iloc[-1]
        chg = (curr / c.iloc[-2] - 1) * 100
        if curr > ma200 and curr > ma50 and slope >= 0:
            regime = "Stage 2 多頭順風（適合積極出擊）"
        elif curr > ma200:
            regime = "高檔震盪整理（精選個股、嚴控乖離）"
        else:
            regime = "Stage 4 弱勢防禦（控制總倉位）"
        return {
            "close": safe_float(curr),
            "chg_pct": safe_float(chg),
            "bias_50d": safe_float((curr / ma50 - 1) * 100),
            "bias_200d": safe_float((curr / ma200 - 1) * 100),
            "slope_200d": safe_float(slope),
            "regime": regime,
        }

    m2800 = calc_bench(df_2800)
    m3033 = calc_bench(df_3033)

    aligned = pd.concat([df_3033["Close"].rename("t"), df_2800["Close"].rename("b")], axis=1).dropna()
    rs_line = aligned["t"] / aligned["b"]
    tech_rs = (rs_line.iloc[-1] / rs_line.rolling(50).mean().iloc[-1] - 1) * 100
    m3033["rs_vs_2800"] = safe_float(tech_rs)
    m3033["style_note"] = "科技風格領漲（優先關注成長／AI 賽道）" if tech_rs > 0 else "價值防禦佔優（留意高息／中特估）"

    return {"2800.HK": m2800, "3033.HK": m3033}


def main():
    universe = fetch_ggt_universe()
    flow_map = fetch_southbound_flow()

    bench_tickers = ["2800.HK", "3033.HK"]
    stock_tickers = [to_yf_ticker(code) for code, _ in universe]
    all_tickers = list(dict.fromkeys(bench_tickers + stock_tickers))

    print(f"開始下載 {len(all_tickers)} 隻標的歷史行情...")
    price_map = batch_download_yf(all_tickers, chunk_size=40)

    df_2800 = price_map.get("2800.HK")
    df_3033 = price_map.get("3033.HK")
    if df_2800 is None or df_3033 is None:
        raise RuntimeError("基準 ETF (2800.HK / 3033.HK) 數據獲取失敗，終止更新。")

    macro = build_macro_summary(df_2800, df_3033)
    bench_close = df_2800["Close"]

    results = []
    for code, name in universe:
        yf_t = to_yf_ticker(code)
        item = analyze_single_stock(code, name, price_map.get(yf_t), bench_close, flow_map.get(code, {}))
        if item:
            results.append(item)

    # 計算全量市場廣度
    total = max(len(results), 1)
    bull_count = sum(1 for r in results if r["stage"] in ("Stage 2A", "Stage 2"))
    warn_count = sum(1 for r in results if r["stage"] in ("Stage 2B", "Stage 3"))
    bear_count = sum(1 for r in results if r["stage"] in ("Stage 4A", "Stage 4"))
    base_count = total - bull_count - warn_count - bear_count

    payload = {
        "updated_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M HKT"),
        "data_source": "港交所/深交所港股通名單 + Yahoo Finance + 南向持股",
        "universe_count": len(results),
        "macro": macro,
        "breadth": {
            "bull_pct": round(bull_count / total * 100, 1),
            "base_pct": round(base_count / total * 100, 1),
            "warn_pct": round(warn_count / total * 100, 1),
            "bear_pct": round(bear_count / total * 100, 1),
            "bull_count": bull_count,
            "total": len(results),
        },
        "stocks": results,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/dashboard_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"掃描完成，共寫入 {len(results)} 隻有效標的至 data/dashboard_data.json")


if __name__ == "__main__":
    main()
