import pandas as pd

'''
load ETF data
df_etf ->
df_etf["创业板ETF易方达"]
df_etf["红利ETF华泰柏瑞"]
df_etf["纳指ETF国泰"]
df_etf["黄金ETF华安"]

index: date
columns: 
成交笔数, 成交额，成交量，换手率，均价，
涨跌, 涨跌幅，
最低价, 收盘价, 均价, 开盘价, 最高价 
'''
FILE_PATH_ETF = "data/datas/ETF日频数据/etf_panel.pkl"

def load_etf_data(file_path):
    return pd.read_pickle(file_path)