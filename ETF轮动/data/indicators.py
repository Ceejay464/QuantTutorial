import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression



# 收益率
def momentum_close(df_etf, win_length=20):
    # 动量 (P_t - P_(t-win_length)) / win_length
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["收盘价"]
        factor = close.pct_change(win_length)
        result[etf_name] = factor

    return result

def momentum_open(df_etf, win_length=20):
    # 动量 (P_t - P_(t-win_length)) / win_length
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        close = etf_data["开盘价"]
        factor = close.pct_change(win_length)
        result[etf_name] = factor

    return result

def momentum_avg(df_etf, win_length=20):
    # 动量 (P_t - P_(t-win_length)) / win_length
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        avg_price = (etf_data["最高价"] + etf_data["最低价"] + etf_data["收盘价"]) / 3
        factor = avg_price.pct_change(win_length)
        result[etf_name] = factor

    return result

# 涨跌幅
def pct_change(df_etf):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        if "涨跌幅" in etf_data.columns:
            result[etf_name] = etf_data["涨跌幅"]
        else:
            result[etf_name] = pd.NA
            print(f"注意，{etf_name}有涨跌幅缺失值，无法完全查询")

    return result

# rsrs indicator
def rsrs(df_etf, win_length=18):

    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data["最高价"]
        low = etf_data["最低价"]

        beta_list = []

        for i in range(len(etf_data)):

            if i < win_length - 1:
                beta_list.append(np.nan)
                continue

            y = high.iloc[i - win_length + 1 : i + 1].values
            x = low.iloc[i - win_length + 1 : i + 1].values

            if np.all(x == 0):
                beta_list.append(np.nan)
                continue

            x_mean = x.mean()
            y_mean = y.mean()

            numerator = np.sum((x - x_mean) * (y - y_mean))
            denominator = np.sum((x - x_mean) ** 2)

            beta = numerator / denominator if denominator != 0 else np.nan

            beta_list.append(beta)

        result[etf_name] = pd.Series(beta_list, index=etf_data.index)

    return result

def rsrs_std(df_etf, rsrs_window=18, norm_window=252):
    result = pd.DataFrame()

    for etf_name, etf_data in df_etf.items():

        high = etf_data["最高价"]
        low = etf_data["最低价"]

        beta_list = []

        # 1. 先计算 RSRS beta
        for i in range(len(etf_data)):

            if i < rsrs_window - 1:
                beta_list.append(np.nan)
                continue

            y = high.iloc[i - rsrs_window + 1 : i + 1].values
            x = low.iloc[i - rsrs_window + 1 : i + 1].values

            if np.all(x == 0):
                beta_list.append(np.nan)
                continue

            x_mean = x.mean()
            y_mean = y.mean()

            numerator = np.sum((x - x_mean) * (y - y_mean))
            denominator = np.sum((x - x_mean) ** 2)

            beta = numerator / denominator if denominator != 0 else np.nan

            beta_list.append(beta)

        beta_series = pd.Series(beta_list, index=etf_data.index)

        # 2. 标准化（rolling z-score）
        mean = beta_series.rolling(norm_window).mean()
        std = beta_series.rolling(norm_window).std()

        rsrs_std_factor = (beta_series - mean) / std

        result[etf_name] = rsrs_std_factor

    return result

# 趋势拟合 + 拟合程度
def trend_score(df_etf, window=25):

    result = pd.DataFrame()

    x = np.arange(window).reshape(-1, 1)

    for name, df in df_etf.items():

        df = df.sort_index()

        close = df["收盘价"].astype(float).values
        index = df.index

        scores = np.full(len(close), np.nan)

        for i in range(window - 1, len(close)):

            y = close[i - window + 1 : i + 1]

            # ===== 1. 基础清洗 =====
            if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                continue

            if y[0] <= 0:
                continue

            # ===== 2. log normalize =====
            y = np.log(y / y[0])

            if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                continue

            # ===== 3. regression =====
            lr = LinearRegression()

            try:
                lr.fit(x, y)
            except:
                continue

            slope = lr.coef_[0]
            r2 = lr.score(x, y)

            # ===== 4. factor score =====
            scores[i] = (np.exp(slope * 252) - 1) * r2

        result[name] = pd.Series(scores, index=index)

    return result.sort_index()

def trend_score_avg_price(df_etf, window=25):

    result = pd.DataFrame()

    x = np.arange(window).reshape(-1, 1)

    for name, df in df_etf.items():

        df = df.sort_index()

        # ✔ 关键改动：典型价格 (Typical Price)
        tp = (df["最高价"] + df["最低价"] + df["收盘价"]) / 3
        tp = tp.values

        index = df.index

        scores = np.full(len(tp), np.nan)

        for i in range(window - 1, len(tp)):

            y = tp[i - window + 1 : i + 1]

            if y[0] == 0:
                continue

            # ✔ 保持你原来的逻辑：log relative path
            y = np.log(y / y[0])

            lr = LinearRegression()
            lr.fit(x, y)

            slope = lr.coef_[0]
            r2 = lr.score(x, y)

            scores[i] = (np.exp(slope * 252) - 1) * r2

        result[name] = pd.Series(scores, index=index)

    return result.sort_index()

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

def trend_score_riskoff(df_etf, window=25, vol_window=20):

    result = pd.DataFrame()

    x = np.arange(window).reshape(-1, 1)

    for name, df in df_etf.items():

        df = df.sort_index()

        close = df["收盘价"].astype(float).values
        volume = df["成交额"].astype(float).values
        index = df.index

        scores = np.full(len(close), np.nan)

        for i in range(window - 1, len(close)):

            # =====================================================
            # 0. 基础清洗
            # =====================================================
            if np.any(np.isnan(close[i-window+1:i+1])) or np.any(np.isinf(close[i-window+1:i+1])):
                continue

            # =====================================================
            # 1. trend regression
            # =====================================================
            y = close[i - window + 1 : i + 1]

            if y[0] <= 0:
                continue

            y_log = np.log(y / y[0])

            if np.any(np.isnan(y_log)) or np.any(np.isinf(y_log)):
                continue

            lr = LinearRegression()

            try:
                lr.fit(x, y_log)
            except:
                continue

            slope = lr.coef_[0]
            r2 = lr.score(x, y_log)

            trend = (np.exp(slope * 252) - 1) * r2

            # =====================================================
            # 2. volatility (20d return std)
            # =====================================================
            if i >= vol_window:
                price_window = close[i - vol_window + 1 : i + 1]

                if np.any(price_window <= 0):
                    vol = 1e-6
                else:
                    ret = np.diff(np.log(price_window))
                    vol = np.std(ret)

                if np.isnan(vol) or np.isinf(vol) or vol == 0:
                    vol = 1e-6
            else:
                vol = 1e-6

            # =====================================================
            # 3. turnover CV (成交额稳定性)
            # =====================================================
            if i >= vol_window:
                vol_window_data = volume[i - vol_window + 1 : i + 1]

                mean_vol = np.mean(vol_window_data)
                std_vol = np.std(vol_window_data)

                turnover_cv = std_vol / (mean_vol + 1e-6)

                if np.isnan(turnover_cv) or np.isinf(turnover_cv):
                    turnover_cv = 1.0
            else:
                turnover_cv = 1.0

            # =====================================================
            # 4. final factor
            # =====================================================
            score = trend * (1 / (1 + vol)) * (1 / (1 + turnover_cv))

            if np.isnan(score) or np.isinf(score):
                continue

            scores[i] = score

        result[name] = pd.Series(scores, index=index)

    return result.sort_index()

def sharpe_momentum(df_etf, ret_window=60, vol_window=20):

    result = pd.DataFrame()

    for name, df in df_etf.items():

        df = df.sort_index()

        close = df["收盘价"]

        # 60日收益率
        ret = close / close.shift(ret_window) - 1

        # 对数收益率
        log_ret = np.log(close / close.shift(1))

        # 20日波动率
        vol = log_ret.rolling(vol_window).std() * np.sqrt(252)

        # 风险调整动量
        factor = ret / vol

        result[name] = factor

    return result.sort_index()

