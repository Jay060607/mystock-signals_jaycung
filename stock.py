import os
# 禁用代理设置
os.environ['NO_PROXY'] = '*'
os.environ['http_proxy'] = ''
os.environ['https_proxy'] = ''

import akshare as ak
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ==================== 配置区域 ====================
ETF_CODE = "159949"        # 创业板50ETF华安
LOOKBACK_DAYS = 100        # 分析的数据天数
# =================================================

def get_etf_data(symbol, days=100):
    """获取ETF历史数据并格式化"""
    end_date = datetime.now().strftime("%Y%m%d")
    start_date = (datetime.now() - timedelta(days=days*2)).strftime("%Y%m%d")  # 多取一些数据用于计算指标
    
    df = ak.stock_zh_a_hist(
        symbol=symbol,
        period="daily",
        start_date=start_date,
        end_date=end_date,
        adjust="qfq"
    )
    
    if df.empty:
        raise ValueError(f"未获取到 {symbol} 的数据，请检查代码或网络")
    
    # 标准化列名（转为小写，方便处理）
    df['日期'] = pd.to_datetime(df['日期'])
    df.set_index('日期', inplace=True)
    df.rename(columns={
        '开盘': 'open', '收盘': 'close', '最高': 'high',
        '最低': 'low', '成交量': 'volume', '涨跌幅': 'pct_chg'
    }, inplace=True)
    
    # 只保留最近N天
    df = df.iloc[-days:]
    return df[['open', 'high', 'low', 'close', 'volume', 'pct_chg']]

def calculate_indicators(df):
    """计算技术指标（MA, RSI, MACD）"""
    df = df.copy()
    close = df['close']
    
    # 1. 移动平均线 (MA)
    df['ma5'] = close.rolling(window=5).mean()
    df['ma20'] = close.rolling(window=20).mean()
    
    # 2. RSI (相对强弱指数)
    delta = close.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    
    # 3. MACD (指数平滑异同移动平均线)
    exp1 = close.ewm(span=12, adjust=False).mean()
    exp2 = close.ewm(span=26, adjust=False).mean()
    df['macd'] = exp1 - exp2
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    
    return df.dropna()

def generate_signal(df):
    """基于指标生成交易信号"""
    if df.empty:
        return "数据不足", {}
    
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    
    # 信号逻辑容器
    signals = []
    details = {
        "代码": ETF_CODE,
        "名称": "创业板50ETF华安",
        "最新价": f"{latest['close']:.3f}",
        "涨跌幅": f"{latest['pct_chg']:.2f}%",
        "MA5": f"{latest['ma5']:.3f}",
        "MA20": f"{latest['ma20']:.3f}",
        "RSI": f"{latest['rsi']:.1f}",
    }
    
    # 规则1: 均线趋势 (权重较高)
    if latest['close'] > latest['ma5'] > latest['ma20']:
        signals.append("均线多头排列")
        trend_score = 1
    elif latest['close'] < latest['ma5'] < latest['ma20']:
        signals.append("均线空头排列")
        trend_score = -1
    else:
        signals.append("均线震荡")
        trend_score = 0
    
    # 规则2: RSI 超买超卖
    if latest['rsi'] > 70:
        signals.append("RSI超买(风险)")
        rsi_score = -1
    elif latest['rsi'] < 30:
        signals.append("RSI超卖(机会)")
        rsi_score = 1
    else:
        rsi_score = 0
    
    # 规则3: MACD 金叉死叉
    if (latest['macd'] > latest['macd_signal'] and 
        prev['macd'] <= prev['macd_signal']):
        signals.append("MACD金叉")
        macd_score = 1
    elif (latest['macd'] < latest['macd_signal'] and 
          prev['macd'] >= prev['macd_signal']):
        signals.append("MACD死叉")
        macd_score = -1
    else:
        macd_score = 0
    
    # 综合决策 (简单加权)
    total_score = trend_score * 0.5 + rsi_score * 0.3 + macd_score * 0.2
    
    # 输出最终建议
    if total_score >= 0.5:
        signal = "🟢 建议：买入/加仓"
    elif total_score <= -0.5:
        signal = "🔴 建议：卖出/减仓"
    else:
        signal = "🟡 建议：持有/观望"
    
    details["信号详情"] = " | ".join(signals)
    details["综合评分"] = f"{total_score:.2f}"
    
    return signal, details

def main():
    print("=" * 50)
    print("📈 创业板50ETF (159949) 量化信号分析")
    print("=" * 50)
    
    try:
        # 1. 获取数据
        df_raw = get_etf_data(ETF_CODE, LOOKBACK_DAYS)
        print(f"✅ 数据获取成功，共 {len(df_raw)} 个交易日")
        
        # 2. 计算指标
        df = calculate_indicators(df_raw)
        if df.empty:
            print("❌ 数据不足，无法计算技术指标")
            return
        
        # 3. 生成信号
        signal, details = generate_signal(df)
        
        # 4. 打印结果
        print(f"\n📊 分析标的: {details['名称']} ({details['代码']})")
        print(f"💰 最新价格: {details['最新价']} ({details['涨跌幅']})")
        print(f"📏 技术指标: MA5={details['MA5']}, MA20={details['MA20']}, RSI={details['RSI']}")
        print(f"💡 信号解析: {details['信号详情']}")
        print(f"🎯 综合评分: {details['综合评分']}")
        print(f"\n{signal}")
        print("=" * 50)
        
    except Exception as e:
        print(f"❌ 程序执行出错: {e}")

if __name__ == "__main__":
    main()