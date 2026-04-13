import streamlit as st
import pandas as pd
import numpy as np
import akshare as ak
from datetime import datetime, timedelta
import os

# 禁用代理设置
os.environ['NO_PROXY'] = '*'
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

st.set_page_config(page_title="A股信号分析（非东财版）", layout="wide")
st.title("📈 A股量化信号分析器（新浪/腾讯数据源）")

# 侧边栏
symbol_input = st.sidebar.text_input("股票/ETF代码", "000001").strip()
days = st.sidebar.slider("分析周期(天)", 30, 200, 100)

def get_stock_code(symbol):
    """将纯数字代码转换为带交易所前缀的格式（新浪接口要求）"""
    if symbol.startswith('6'):
        return f"sh{symbol}"  # 上证
    elif symbol.startswith(('0', '3', '159')):
        return f"sz{symbol}"  # 深证、创业板、深市ETF
    elif symbol.startswith('510'):
        return f"sh{symbol}"  # 沪市ETF
    else:
        return f"sz{symbol}"  # 默认深市

def fetch_real_data(symbol, days, is_etf=False):
    """
    使用非东方财富接口获取真实数据
    - 股票：优先新浪 (stock_zh_a_daily)，备用腾讯 (stock_zh_a_hist_tx)
    - ETF：使用新浪基金接口 (fund_etf_hist_sina) —— 必须带 sz/sh 前缀
    """
    try:
        if is_etf:
            # ========== ETF 数据（新浪源）==========
            # ⚠️ 关键：ETF 代码必须加前缀！深市ETF是 sz159949
            etf_code_with_prefix = get_stock_code(symbol)
            
            # 新浪ETF接口不支持 start_date/end_date，先取全部数据
            df = ak.fund_etf_hist_sina(symbol=etf_code_with_prefix)
            
            if df.empty:
                st.error(f"新浪财经未找到 ETF {etf_code_with_prefix} 的数据")
                return None
            
            # 列名标准化（新浪ETF接口返回的是英文列名）
            df = df.rename(columns={
                'date': 'date',
                'open': 'open',
                'close': 'close',
                'high': 'high',
                'low': 'low',
                'volume': 'volume'
            })
            
            # 数据清洗
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')
            
            # 只保留最近N天（用 Pandas 切分）
            df = df.tail(days)
            df.set_index('date', inplace=True)
            
        else:
            # ========== 股票数据（优先新浪，失败则用腾讯）==========
            stock_code = get_stock_code(symbol)
            try:
                # 尝试新浪接口
                df = ak.stock_zh_a_daily(symbol=stock_code, adjust="qfq")
            except Exception as e:
                st.warning(f"新浪接口失败 ({e})，尝试腾讯接口...")
                # 备用：腾讯接口
                df = ak.stock_zh_a_hist_tx(symbol=stock_code, adjust="qfq")
            
            if df.empty:
                st.error(f"未找到股票 {symbol} 的数据")
                return None
            
            # 列名标准化（腾讯/新浪股票接口返回的是中文列名）
            df = df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume'
            })
            
            # 数据清洗
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date').tail(days)
            df.set_index('date', inplace=True)
        
        # 类型转换
        for col in ['open', 'high', 'low', 'close', 'volume']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        st.sidebar.success("✅ 数据获取成功（新浪/腾讯源）")
        return df
        
    except Exception as e:
        st.error(f"❌ 数据获取失败（所有备用接口均不可用）: {e}")
        return None

# 技术指标计算函数
def calculate_indicators(df):
    close = df['close']
    df['ma5'] = close.rolling(5, min_periods=1).mean()
    df['ma20'] = close.rolling(20, min_periods=1).mean()
    
    # RSI
    delta = close.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(14, min_periods=1).mean()
    avg_loss = loss.rolling(14, min_periods=1).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan).fillna(0.001))
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    
    return df

# 信号生成函数
def generate_signal(df):
    if len(df) < 2:
        return "数据不足", {}
    
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    
    # 趋势评分
    trend_score = 1 if latest['close'] > latest['ma5'] > latest['ma20'] else -1
    
    # RSI评分
    if latest['rsi'] > 70:
        rsi_score = -1
    elif latest['rsi'] < 30:
        rsi_score = 1
    else:
        rsi_score = 0
    
    # MACD评分
    if (latest['macd'] > latest['macd_signal'] and prev['macd'] <= prev['macd_signal']):
        macd_score = 1
    elif (latest['macd'] < latest['macd_signal'] and prev['macd'] >= prev['macd_signal']):
        macd_score = -1
    else:
        macd_score = 0
    
    total_score = trend_score * 0.5 + rsi_score * 0.3 + macd_score * 0.2
    
    if total_score >= 0.5:
        signal = "🟢 建议：买入/加仓"
    elif total_score <= -0.5:
        signal = "🔴 建议：卖出/减仓"
    else:
        signal = "🟡 建议：持有/观望"
    
    details = {
        "最新价": f"{latest['close']:.3f}",
        "MA5": f"{latest['ma5']:.3f}",
        "MA20": f"{latest['ma20']:.3f}",
        "RSI": f"{latest['rsi']:.1f}",
        "综合评分": f"{total_score:.2f}",
        "数据源": "新浪/腾讯财经"
    }
    
    return signal, details

# 主程序
if st.sidebar.button("开始分析", type="primary"):
    is_etf = symbol_input.startswith('159') or symbol_input.startswith('510')
    df_raw = fetch_real_data(symbol_input, days, is_etf)
    
    if df_raw is not None:
        df = calculate_indicators(df_raw)
        signal, details = generate_signal(df)
        
        st.subheader(f"分析结果：{symbol_input}（{details['数据源']}）")
        st.success(signal)
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("最新价", details["最新价"])
        col2.metric("MA5", details["MA5"])
        col3.metric("MA20", details["MA20"])
        col4.metric("RSI", details["RSI"])
        
        st.subheader("📉 价格走势")
        st.line_chart(df['close'])
        
        with st.expander("查看原始数据"):
            st.dataframe(df.tail(10))
    else:
        st.error("无法获取真实数据，请检查代码或网络。")

st.sidebar.info("💡 数据源：新浪财经 / 腾讯财经（已绕过东方财富）")