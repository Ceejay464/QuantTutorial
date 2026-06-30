import pandas as pd
import numpy as np

'''
————
🌪 波动率因子
————
🔹 vol_20 → 20日标准差
🔹 atr_ratio → 平均真实波幅/价格
🔹 bb_pos → 布林带位置（0=下轨，1=上轨）
🔹 gk_vol_20 → 高效波动率估计
💡GK波动率比普通波动率更准！
'''

def vol_20(df_etf, window=20):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]
        ret = close.pct_change()

        vol = ret.rolling(window).std()

        result[etf_name] = vol

    return result

def atr_ratio(df_etf, window=14):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data["最高价"]
        low = etf_data["最低价"]
        close = etf_data["收盘价"]

        prev_close = close.shift(1)

        tr = pd.concat([
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)

        atr = tr.rolling(window).mean()

        ratio = atr / close

        result[etf_name] = ratio

    return result

def bb_pos(df_etf, window=20, n_std=2):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ma = close.rolling(window).mean()
        std = close.rolling(window).std()

        upper = ma + n_std * std
        lower = ma - n_std * std

        pos = (close - lower) / (upper - lower)

        result[etf_name] = pos

    return result

def gk_vol_20(df_etf, window=20):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        o = etf_data["开盘价"]
        h = etf_data["最高价"]
        l = etf_data["最低价"]
        c = etf_data["收盘价"]

        # Garman-Klass 方差项
        term1 = 0.5 * (np.log(h / l)) ** 2
        term2 = (2 * np.log(2) - 1) * (np.log(c / o)) ** 2

        gk_var = term1 - term2

        # 20日均值 + 开方 = 波动率
        gk_vol = gk_var.rolling(window).mean() ** 0.5

        result[etf_name] = gk_vol

    return result