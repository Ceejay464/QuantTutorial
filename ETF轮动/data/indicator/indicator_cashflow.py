import pandas as pd
'''
————
💰 成交量与资金流
————
🔹 vol_ratio → 成交量比20日均值
🔹 mfi → 资金流量指标（带成交量的RSI）
💡成交量是价格的验证信号！
'''

def vol_ratio(df_etf, window=20):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        volume = etf_data["成交笔数"]

        vol_ma = volume.rolling(window).mean()

        ratio = volume / vol_ma

        result[etf_name] = ratio

    return result

def mfi_factor(df_etf, window=14, high_col="最高价", low_col="最低价", close_col="收盘价", volume_col="成交量"):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data[high_col]
        low = etf_data[low_col]
        close = etf_data[close_col]
        volume = etf_data[volume_col]

        # 1. Typical Price
        tp = (high + low + close) / 3

        # 2. Money Flow
        mf = tp * volume

        # 3. direction
        direction = tp.diff()

        pos_mf = mf.where(direction > 0, 0.0)
        neg_mf = mf.where(direction < 0, 0.0)

        # 4. rolling sum
        pmf = pos_mf.rolling(window).sum()
        nmf = neg_mf.rolling(window).sum()

        # 5. MFI
        mfr = pmf / nmf.replace(0, np.nan)
        mfi = 100 - (100 / (1 + mfr))

        result[etf_name] = mfi

    return result