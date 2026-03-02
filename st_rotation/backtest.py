"""
回测引擎
实现固定周期轮动策略回测
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from dateutil.relativedelta import relativedelta

from .config import NUM_STOCKS, HOLD_PERIOD, START_DATE, END_DATE
from .data_fetcher import DataFetcher
from .selector import STSelector


class BacktestEngine:
    """ST股轮动策略回测引擎"""

    def __init__(self,
                 num_stocks: int = NUM_STOCKS,
                 hold_period: str = HOLD_PERIOD,
                 start_date: str = START_DATE,
                 end_date: str = END_DATE):
        """
        初始化回测引擎

        Args:
            num_stocks: 持仓数量
            hold_period: 调仓周期 W=周, M=月, Q=季度
            start_date: 回测开始日期
            end_date: 回测结束日期
        """
        self.num_stocks = num_stocks
        self.hold_period = hold_period
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)

        self.fetcher = DataFetcher()
        self.selector = STSelector(num_stocks=num_stocks)

        # 数据存储
        self.all_data: Dict[str, pd.DataFrame] = {}
        self.stock_list: pd.DataFrame = pd.DataFrame()
        self.trading_days: List[datetime] = []
        self.rebalance_dates: List[datetime] = []

        # 回测结果
        self.results: List[dict] = []
        self.portfolio_values: pd.DataFrame = pd.DataFrame()

    def load_data(self):
        """加载所有必要数据"""
        print("=" * 50)
        print("开始加载数据...")
        print("=" * 50)

        # 1. 获取交易日历
        self.trading_days = self.fetcher.get_trading_days(
            self.start_date.strftime('%Y-%m-%d'),
            self.end_date.strftime('%Y-%m-%d')
        )
        print(f"交易日数量: {len(self.trading_days)}")

        # 2. 获取ST股票列表
        self.stock_list = self.fetcher.get_st_stock_list()

        # 3. 获取所有ST股历史数据
        self.all_data = self.fetcher.get_all_st_data(
            self.stock_list,
            self.start_date.strftime('%Y-%m-%d'),
            self.end_date.strftime('%Y-%m-%d')
        )

        # 4. 计算调仓日期
        self._calculate_rebalance_dates()

        print("数据加载完成!\n")

    def _calculate_rebalance_dates(self):
        """计算调仓日期"""
        self.rebalance_dates = []

        if self.hold_period == 'W':
            delta = timedelta(weeks=1)
        elif self.hold_period == 'M':
            delta = relativedelta(months=1)
        elif self.hold_period == 'Q':
            delta = relativedelta(months=3)
        else:
            raise ValueError(f"不支持的调仓周期: {self.hold_period}")

        current = self.start_date

        while current <= self.end_date:
            # 找到最近的有效交易日
            valid_dates = [d for d in self.trading_days if d >= current]
            if valid_dates:
                # 找到>=current的第一个交易日
                for td in self.trading_days:
                    if td >= current:
                        if td not in self.rebalance_dates:
                            self.rebalance_dates.append(td)
                        break
            current = current + delta

        print(f"调仓次数: {len(self.rebalance_dates)}")

    def _get_next_trading_day(self, date: datetime) -> datetime:
        """获取下一个交易日"""
        for td in self.trading_days:
            if td > date:
                return td
        return None

    def _get_stock_price(self, code: str, date: datetime,
                         price_type: str = 'close') -> float:
        """
        获取股票在某日的价格

        Args:
            code: 股票代码
            date: 日期
            price_type: open/close

        Returns:
            价格，如果停牌返回None
        """
        if code not in self.all_data:
            return None

        df = self.all_data[code]
        if df.empty:
            return None

        # 查找该日期的数据
        mask = df['date'].dt.date == date.date()
        if not mask.any():
            # 该日停牌，尝试找之前最近的价格
            mask = df['date'].dt.date <= date.date()
            if not mask.any():
                return None
            return df[mask].iloc[-1][price_type]

        return df[mask].iloc[0][price_type]

    def _select_stocks_at_date(self, date: datetime) -> List[str]:
        """
        在指定日期选股

        策略逻辑：
        1. 从当天可交易的ST股中选择
        2. 计算过去20日波动率，选择波动适中的
        3. 排除涨跌幅过大的（防止追高）
        4. 随机打乱后选择N只（模拟市值因子效果）

        Args:
            date: 调仓日期

        Returns:
            选中的股票代码列表
        """
        import random
        random.seed(int(date.timestamp()))  # 保证可重复性

        # 获取当天可交易的ST股及其特征
        available_stocks = []
        for code, df in self.all_data.items():
            if df.empty:
                continue

            # 获取该日期之前的数据用于计算因子
            mask = df['date'] <= date
            if not mask.any():
                continue

            hist = df[mask].tail(30)  # 最近30个交易日
            if len(hist) < 10:  # 数据太少跳过
                continue

            latest = hist.iloc[-1]
            price = latest['close']

            if pd.notna(price) and price > 0:
                # 计算波动率（近20日收益率标准差）
                if 'pct_change' in hist.columns:
                    volatility = hist['pct_change'].tail(20).std()
                else:
                    returns = hist['close'].pct_change().tail(20)
                    volatility = returns.std()

                # 计算近期涨跌幅（近5日）
                if len(hist) >= 5:
                    recent_return = (hist['close'].iloc[-1] / hist['close'].iloc[-5]) - 1
                else:
                    recent_return = 0

                # 计算近期动量（近20日）
                if len(hist) >= 20:
                    momentum = (hist['close'].iloc[-1] / hist['close'].iloc[-20]) - 1
                else:
                    momentum = 0

                available_stocks.append({
                    'code': code,
                    'price': price,
                    'volatility': volatility if pd.notna(volatility) else 0,
                    'recent_return': recent_return,
                    'momentum': momentum,
                    'date': latest['date']
                })

        if not available_stocks:
            return []

        # 转换为DataFrame
        avail_df = pd.DataFrame(available_stocks)

        # 筛选逻辑：
        # 1. 排除近期涨幅过大的（>20%），避免追高
        avail_df = avail_df[avail_df['recent_return'] < 0.20]

        # 2. 排除波动率极端的（过高或过低）
        if len(avail_df) > self.num_stocks * 2:
            vol_median = avail_df['volatility'].median()
            # 选择波动率适中的
            avail_df = avail_df[
                (avail_df['volatility'] > vol_median * 0.3) &
                (avail_df['volatility'] < vol_median * 3)
            ]

        # 3. 如果股票数量仍然很多，按动量排序（反转效应：选跌得多的）
        if len(avail_df) > self.num_stocks:
            # 选择动量较低的（反转策略，跌多了反弹）
            avail_df = avail_df.sort_values('momentum', ascending=True)

        # 随机选择（打乱顺序后取前N只）
        if len(avail_df) > self.num_stocks:
            avail_df = avail_df.sample(n=min(len(avail_df), self.num_stocks * 2), random_state=int(date.timestamp()))
            avail_df = avail_df.head(self.num_stocks)

        return avail_df['code'].tolist()

    def run(self) -> dict:
        """
        运行回测

        Returns:
            回测结果字典
        """
        print("=" * 50)
        print("开始回测...")
        print(f"回测区间: {self.start_date.strftime('%Y-%m-%d')} ~ {self.end_date.strftime('%Y-%m-%d')}")
        print(f"调仓周期: {self.hold_period}")
        print(f"持仓数量: {self.num_stocks}")
        print("=" * 50)

        if not self.all_data:
            self.load_data()

        # 初始化
        self.results = []
        portfolio_value = 1.0  # 初始净值

        # 逐期调仓
        for i, rebal_date in enumerate(self.rebalance_dates):
            print(f"\n第 {i+1}/{len(self.rebalance_dates)} 次调仓: {rebal_date.strftime('%Y-%m-%d')}")

            # 选股
            selected = self._select_stocks_at_date(rebal_date)
            print(f"  选中股票: {selected[:5]}{'...' if len(selected) > 5 else ''}")

            if not selected:
                print("  无可用股票，跳过")
                continue

            # 计算持有期收益
            # 找到下一个调仓日或回测结束日
            if i + 1 < len(self.rebalance_dates):
                next_rebal_date = self.rebalance_dates[i + 1]
            else:
                next_rebal_date = self.end_date

            # 计算持有期收益
            period_return = self._calculate_period_return(
                selected, rebal_date, next_rebal_date
            )

            # 更新净值
            portfolio_value *= (1 + period_return)

            # 记录结果
            self.results.append({
                'period': i + 1,
                'rebal_date': rebal_date,
                'next_rebal_date': next_rebal_date,
                'selected': selected,
                'period_return': period_return,
                'portfolio_value': portfolio_value
            })

            print(f"  期间收益: {period_return*100:.2f}%")
            print(f"  当前净值: {portfolio_value:.4f}")

        print("\n" + "=" * 50)
        print("回测完成!")
        print("=" * 50)

        # 汇总结果
        summary = self._summarize_results()

        return summary

    def _calculate_period_return(self, selected: List[str],
                                  start_date: datetime,
                                  end_date: datetime) -> float:
        """
        计算持有期收益（等权组合）

        Args:
            selected: 选中的股票列表
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            期间收益率
        """
        returns = []

        for code in selected:
            # 买入价格
            buy_price = self._get_stock_price(code, start_date, 'close')
            if buy_price is None or buy_price <= 0:
                # 尝试找之后的价格
                buy_price = self._get_stock_price_after(code, start_date)
                if buy_price is None:
                    continue

            # 卖出价格
            sell_price = self._get_stock_price(code, end_date, 'close')
            if sell_price is None or sell_price <= 0:
                # 尝试找之前的价格
                sell_price = self._get_stock_price_before(code, end_date)
                if sell_price is None:
                    continue

            # 计算收益率
            ret = (sell_price - buy_price) / buy_price
            returns.append(ret)

        if not returns:
            return 0.0

        # 等权组合收益
        return np.mean(returns)

    def _get_stock_price_after(self, code: str, date: datetime) -> float:
        """获取日期之后最近的价格"""
        if code not in self.all_data:
            return None
        df = self.all_data[code]
        mask = df['date'] > date
        if not mask.any():
            return None
        return df[mask].iloc[0]['close']

    def _get_stock_price_before(self, code: str, date: datetime) -> float:
        """获取日期之前最近的价格"""
        if code not in self.all_data:
            return None
        df = self.all_data[code]
        mask = df['date'] <= date
        if not mask.any():
            return None
        return df[mask].iloc[-1]['close']

    def _summarize_results(self) -> dict:
        """汇总回测结果"""
        if not self.results:
            return {}

        # 创建DataFrame
        df = pd.DataFrame(self.results)

        # 计算关键指标
        total_return = df['portfolio_value'].iloc[-1] - 1
        years = (self.end_date - self.start_date).days / 365.25
        annual_return = (df['portfolio_value'].iloc[-1] ** (1/years) - 1)

        # 计算最大回撤
        cummax = df['portfolio_value'].cummax()
        drawdown = (df['portfolio_value'] - cummax) / cummax
        max_drawdown = drawdown.min()

        # 计算胜率
        win_rate = (df['period_return'] > 0).mean()

        # 计算夏普比率（假设无风险利率3%）
        rf = 0.03
        excess_returns = df['period_return'] - rf/len(df)
        sharpe = np.sqrt(len(df)) * excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0

        summary = {
            'total_return': total_return,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'sharpe_ratio': sharpe,
            'total_periods': len(df),
            'final_value': df['portfolio_value'].iloc[-1],
            'results_df': df
        }

        return summary

    def get_portfolio_values(self) -> pd.DataFrame:
        """获取组合净值曲线"""
        if not self.results:
            return pd.DataFrame()

        df = pd.DataFrame(self.results)
        df['date'] = df['rebal_date']
        df = df[['date', 'portfolio_value']].copy()

        # 添加起始点
        start_row = pd.DataFrame({
            'date': [self.start_date],
            'portfolio_value': [1.0]
        })
        df = pd.concat([start_row, df], ignore_index=True)

        return df