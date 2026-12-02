CACHE_UNIVERSE_PATH = "data/ggt_universe.csv"

def fetch_ggt_universe():
    """抓取官方全量港股通名單，失敗時優先讀取本地快取 CSV"""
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
            print(f"成功獲取全量港股通名單：{len(records)} 隻，已更新本地快取")
            os.makedirs("data", exist_ok=True)
            pd.DataFrame(records, columns=["code", "name"]).to_csv(
                CACHE_UNIVERSE_PATH, index=False, encoding="utf-8-sig"
            )
            return records
    except Exception as e:
        print(f"全量名單抓取異常：{e}")

    # 優先讀取 repo 內的本地快取名單
    if os.path.exists(CACHE_UNIVERSE_PATH):
        cached = pd.read_csv(CACHE_UNIVERSE_PATH, dtype=str)
        records = list(zip(cached["code"].str.zfill(5), cached["name"]))
        if len(records) > 100:
            print(f"改用本地快取港股通名單：{len(records)} 隻")
            return records

    print("警告：無本地快取，被迫使用 15 隻備援名單")
    return FALLBACK_STOCKS
