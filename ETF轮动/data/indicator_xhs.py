import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


def trend_score_xhs(df_etf, window=120):

    result = pd.DataFrame()

    x = np.arange(60).reshape(-1, 1)

    for name, df in df_etf.items():

        df = df.sort_index()

        close = df["收盘价"].astype(float).values
        index = df.index

        scores = np.full(len(close), np.nan)

        for i in range(window - 1, len(close)):

            # =========================
            # 1. multi-period returns
            # =========================
            if i < 120:
                continue

            r20 = close[i] / close[i - 20] - 1
            r60 = close[i] / close[i - 60] - 1
            r120 = close[i] / close[i - 120] - 1

            # =========================
            # 2. regression slope + R2
            # =========================
            y = np.log(close[i - 60:i] / close[i - 60])

            if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                continue

            lr = LinearRegression()
            lr.fit(x, y)

            slope = lr.coef_[0]
            r2 = lr.score(x, y)

            # =========================
            # 3. final factor
            # =========================
            scores[i] = (
                0.25 * r20 +
                0.35 * r60 +
                0.20 * r120 +
                0.15 * slope * r2
            )

        result[name] = pd.Series(scores, index=index)

    return result.sort_index()


def final_factor_xhs(df_etf, window=160):

    result = pd.DataFrame()

    for name, df in df_etf.items():

        df = df.sort_index()
        close = df["收盘价"].astype(float).values
        index = df.index

        scores = np.full(len(close), np.nan)

        for i in range(window, len(close)):

            window_close = close[:i+1]

            # =========================
            # 1. Score（直接复用你已有 trend_score 逻辑）
            # =========================
            # 如果你已经有 trend_score_xhs，这里建议“预计算再传入”
            # 这里为了独立性，直接重算
            r20 = close[i] / close[i - 20] - 1
            r60 = close[i] / close[i - 60] - 1
            r120 = close[i] / close[i - 120] - 1

            # regression
            if i < 60:
                continue

            x = np.arange(60).reshape(-1, 1)
            y = np.log(close[i-60:i] / close[i-60])

            if np.any(np.isnan(y)) or np.any(np.isinf(y)):
                continue

            lr = LinearRegression().fit(x, y)
            slope = lr.coef_[0]
            r2 = lr.score(x, y)

            score = (
                0.25 * r20 +
                0.35 * r60 +
                0.20 * r120 +
                0.15 * slope * r2
            )

            # =========================
            # 2. Trend bonus（你定义：正向加成）
            # =========================
            trend_bonus = max(score, 0)

            # =========================
            # 3. Vol160
            # =========================
            ret160 = np.diff(np.log(window_close[-160:]))

            if np.any(np.isnan(ret160)) or np.any(np.isinf(ret160)):
                continue

            vol160 = np.std(ret160)

            # =========================
            # 4. MDD60
            # =========================
            w60 = window_close[-60:]
            cummax = np.maximum.accumulate(w60)
            dd = w60 / cummax - 1
            mdd60 = np.min(dd)

            # =========================
            # 5. Final Factor
            # =========================
            final = (
                score
                + trend_bonus
                - 0.20 * vol160
                - 0.35 * abs(mdd60)
            )

            scores[i] = final

        result[name] = pd.Series(scores, index=index)

    return result.sort_index()