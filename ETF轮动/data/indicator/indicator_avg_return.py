import pandas as pd
import numpy as np

'''————
🔄 均值回归因子
————
🔹 dist_ma10/20/60 → 价格偏离均线程度
🔹 zscore_60 → 60日标准分
📐公式：(Close - Mean₆₀) / Std₆₀
💡帮你判断价格是否“跑太远该回归了”
'''

# dist_ma10/20/60 → 价格偏离均线程度
def dist_ma(df_etf, window=20):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]
        ma = close.rolling(window).mean()

        factor = close / ma - 1

        result[etf_name] = factor

    return result

# zscore_60 → 60日标准分
def zscore_rolling(df_etf, window=60):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]

        ma = close.rolling(window).mean()
        std = close.rolling(window).std()

        factor = (close - ma) / std

        result[etf_name] = factor

    return result
