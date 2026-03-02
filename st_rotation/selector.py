"""
ST股筛选模块
基于基本面指标筛选ST股
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime

from .config import NUM_STOCKS, MIN_MARKET_CAP, MAX_MARKET_CAP


class STSelector:
    """ST股筛选器"""

    def __init__(self, num_stocks: int = NUM_STOCKS,
                 min_cap: float = MIN_MARKET_CAP,
                 max_cap: float = MAX_MARKET_CAP):
        self.num_stocks = num_stocks
        self.min_cap = min_cap
        self.max_cap = max_cap

    def filter_by_market_cap(self, stock_list: pd.DataFrame) -> pd.DataFrame:
        """
        按市值筛选

        Args:
            stock_list: ST股票列表

        Returns:
            筛选后的股票列表
        """
        # 确保有市值列
        cap_col = None
        for col in ['market_cap', '总市值', '市值']:
            if col in stock_list.columns:
                cap_col = col
                break

        if cap_col is None:
            print("警告: 未找到市值列，跳过市值筛选")
            return stock_list

        df = stock_list.copy()

        # 市值筛选
        df = df[(df[cap_col] >= self.min_cap) & (df[cap_col] <= self.max_cap)]

        return df

    def exclude_high_risk(self, stock_list: pd.DataFrame) -> pd.DataFrame:
        """
        排除高风险股票
        - 退市整理期
        - 连续多年亏损（需要财务数据，简化处理）
        """
        df = stock_list.copy()

        # 排除名称中包含特定关键词的股票
        exclude_keywords = ['退', '摘']
        name_col = 'name' if 'name' in df.columns else '名称'

        for kw in exclude_keywords:
            mask = ~df[name_col].str.contains(kw, na=False)
            df = df[mask]

        return df

    def select_by_market_cap(self, stock_list: pd.DataFrame,
                             all_data: Dict[str, pd.DataFrame],
                             date: datetime = None) -> List[str]:
        """
        按市值从小到大排序，选择最小的N只

        Args:
            stock_list: 当前ST股票列表
            all_data: 所有股票历史数据
            date: 选股日期（用于历史选股）

        Returns:
            选中的股票代码列表
        """
        df = stock_list.copy()

        # 市值筛选
        df = self.filter_by_market_cap(df)

        # 排除高风险
        df = self.exclude_high_risk(df)

        # 排序
        cap_col = None
        for col in ['market_cap', '总市值', '市值']:
            if col in df.columns:
                cap_col = col
                break

        if cap_col:
            df = df.sort_values(cap_col, ascending=True)

        # 取前N只
        code_col = 'code' if 'code' in df.columns else '代码'
        selected = df.head(self.num_stocks)[code_col].tolist()

        return selected

    def select_stocks_at_date(self, stock_list: pd.DataFrame,
                              all_data: Dict[str, pd.DataFrame],
                              date: datetime,
                              method: str = 'market_cap') -> List[str]:
        """
        在指定日期选股

        Args:
            stock_list: ST股票列表（当前）
            all_data: 历史数据
            date: 选股日期
            method: 选股方法

        Returns:
            选中的股票代码列表
        """
        if method == 'market_cap':
            # 按市值选股
            return self.select_by_market_cap(stock_list, all_data, date)
        else:
            raise ValueError(f"未知的选股方法: {method}")

    def get_available_stocks_at_date(self, all_data: Dict[str, pd.DataFrame],
                                     date: datetime) -> List[str]:
        """
        获取指定日期可交易的ST股票

        Args:
            all_data: 历史数据
            date: 日期

        Returns:
            当天有交易数据的股票代码列表
        """
        available = []
        for code, df in all_data.items():
            if df.empty:
                continue
            # 检查该日期是否有数据
            date_data = df[df['date'].dt.date == date.date()]
            if not date_data.empty:
                available.append(code)

        return available

    def calculate_dynamic_stocks(self, all_data: Dict[str, pd.DataFrame],
                                  date: datetime) -> pd.DataFrame:
        """
        动态计算股票市值（使用历史数据估算）

        Args:
            all_data: 历史数据
            date: 日期

        Returns:
            当日股票市值DataFrame
        """
        records = []

        for code, df in all_data.items():
            if df.empty:
                continue

            # 找到最接近该日期的数据
            date_data = df[df['date'] <= date]
            if date_data.empty:
                continue

            latest = date_data.iloc[-1]

            # 估算市值（收盘价 * 流通股本，这里简化处理）
            # 实际应该用当日收盘价 * 总股本
            records.append({
                'code': code,
                'price': latest['close'],
                'date': latest['date']
            })

        return pd.DataFrame(records)