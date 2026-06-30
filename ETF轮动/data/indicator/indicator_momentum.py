import pandas as pd
import numpy as np

'''
————
📈 收益率因子（动量与反转）
————
🔹 ret_1d → 1日收益率
🔹 ret_5d → 5日收益率（适合周度调仓）
🔹 ret_20d → 1月收益率（中期趋势）
🔹 ret_60d → 3月收益率（长期季度动量）
💡适合捕捉不同周期的价格动能
'''

def ret_1d(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ret = close / close.shift(1) - 1

        result[etf_name] = ret

    return result

def ret_5d(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ret = close / close.shift(5) - 1

        result[etf_name] = ret

    return result

def ret_20d(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ret = close / close.shift(20) - 1

        result[etf_name] = ret

    return result

def ret_60d(df_etf):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ret = close / close.shift(60) - 1

        result[etf_name] = ret

        result[etf_name] = ret

    return result