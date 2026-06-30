import pandas as pd
import numpy as np

'''
————
🚀 动量与趋势指标
————
🔹 rsi_14 → 相对强弱指标
🔹 macd & macd_hist → 双线离差指标
🔹 cci → 商品通道指标
🔹 adx → 趋势强度（不分方向！）
🔹 ppo & ppo_hist → 百分比震荡指标
💡ADX看趋势强弱，RSI看超买超卖
'''

# mrsi_14 → 相对强弱指标
def rsi(df_etf, win_length=14):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]
        delta = close.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(win_length).mean()
        avg_loss = loss.rolling(win_length).mean()

        rs = avg_gain / avg_loss
        factor = 100 - 100 / (1 + rs)

        result[etf_name] = factor

    return result

# macd → 双线离差指标
def macd_dif(df_etf):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()

        dif = ema12 - ema26

        result[etf_name] = dif

    return result

# macd_hist → 双线离差指标
def macd_hist(df_etf):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()

        dif = ema12 - ema26

        dea = dif.ewm(span=9, adjust=False).mean()

        hist = dif - dea

        result[etf_name] = hist

    return result

# cci → 商品通道指标
def cci(df_etf, win_length=20):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data["最高价"]
        low = etf_data["最低价"]
        close = etf_data["收盘价"]

        tp = (high + low + close) / 3  # Typical Price

        sma = tp.rolling(win_length).mean()

        mad = (tp - sma).abs().rolling(win_length).mean()

        cci_value = (tp - sma) / (0.015 * mad)

        result[etf_name] = cci_value

    return result

# ppo → 百分比震荡指标
def ppo(df_etf):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()

        ppo_value = (ema12 - ema26) / ema26 * 100

        result[etf_name] = ppo_value

    return result

# ppo_hist → 百分比震荡指标
def ppo_hist(df_etf):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()

        ppo = (ema12 - ema26) / ema26 * 100
        signal = ppo.ewm(span=9, adjust=False).mean()

        hist = ppo - signal

        result[etf_name] = hist

    return result

# adx → 趋势强度（不分方向！）
def adx(df_etf, window=14):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data["最高价"]
        low = etf_data["最低价"]
        close = etf_data["收盘价"]

        # 1. True Range (TR)
        prev_close = close.shift(1)

        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        atr = tr.rolling(window).mean()

        # 2. Directional Movement
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        plus_dm = pd.Series(plus_dm, index=high.index)
        minus_dm = pd.Series(minus_dm, index=high.index)

        plus_di = 100 * (plus_dm.rolling(window).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window).mean() / atr)

        # 3. ADX
        dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
        adx_value = dx.rolling(window).mean()

        result[etf_name] = adx_value

    return result

