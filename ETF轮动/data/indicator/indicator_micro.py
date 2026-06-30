import pandas as pd
import numpy as np

'''
————
⏰ 日内与微观结构
————
🔹 ret_overnight → 隔夜收益（开盘/前收盘）
🔹 ret_intraday → 日内收益（收盘/开盘）
🔹 shadow_up → 上影线长度（高位抛压）
🔹 shadow_down → 下影线长度（低位支撑）
'''
def ret_overnight(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        open_price = etf_data["开盘价"]
        close_prev = etf_data["收盘价"].shift(1)

        ratio = open_price / close_prev - 1

        result[etf_name] = ratio

    return result

def ret_intraday(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        open_price = etf_data["开盘价"]
        close_price = etf_data["收盘价"]

        ratio = close_price / open_price - 1

        result[etf_name] = ratio

    return result

def shadow_up(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data["最高价"]
        close = etf_data["收盘价"]
        open_price = etf_data["开盘价"]

        # 上影线 = 高 - max(开, 收)
        shadow = high - np.maximum(open_price, close)

        result[etf_name] = shadow

    return result

def shadow_down(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        low = etf_data["最低价"]
        close = etf_data["收盘价"]
        open_price = etf_data["开盘价"]

        # 下影线 = min(开, 收) - 低
        shadow = np.minimum(open_price, close) - low

        result[etf_name] = shadow

    return result