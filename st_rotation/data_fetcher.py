"""
数据获取模块
使用akshare获取ST股列表和历史行情
"""

import os
import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

try:
    import akshare as ak
except ImportError:
    raise ImportError("请安装akshare: pip install akshare")

from .config import CACHE_DIR


class DataFetcher:
    """ST股数据获取器"""

    def __init__(self, cache_dir: str = None):
        self.cache_dir = Path(cache_dir or CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_st_stock_list(self, use_cache: bool = True) -> pd.DataFrame:
        """
        获取当前ST股票列表

        Returns:
            DataFrame with columns: 代码, 名称, 市值等
        """
        cache_file = self.cache_dir / 'st_stock_list.csv'

        # 检查缓存（优先使用缓存，避免频繁请求）
        if use_cache and cache_file.exists():
            try:
                df = pd.read_csv(cache_file, dtype={'代码': str, 'code': str})
                print(f"使用缓存的ST股票列表 ({len(df)} 只)")
                return df
            except Exception:
                pass

        print("正在获取ST股票列表...")
        for attempt in range(3):
            try:
                time.sleep(1)  # 避免请求过快
                # 使用akshare获取ST股票
                df = ak.stock_zh_a_st_em()
                # 重命名列
                df = df.rename(columns={
                    '代码': 'code',
                    '名称': 'name',
                    '最新价': 'price',
                    '涨跌幅': 'pct_change',
                    '总市值': 'market_cap',
                    '流通市值': 'float_cap'
                })

                # 保存缓存
                df.to_csv(cache_file, index=False, encoding='utf-8-sig')
                print(f"获取到 {len(df)} 只ST股票")
                return df
            except Exception as e:
                print(f"获取ST股票列表失败 (尝试 {attempt+1}/3): {e}")
                if attempt < 2:
                    time.sleep(3)
                elif cache_file.exists():
                    print("使用缓存数据")
                    return pd.read_csv(cache_file, dtype={'代码': str, 'code': str})
                else:
                    raise

    def get_st_history(self, stock_code: str, start_date: str, end_date: str,
                       use_cache: bool = True) -> pd.DataFrame:
        """
        获取单只ST股历史行情

        Args:
            stock_code: 股票代码（如 '000001'）
            start_date: 开始日期 'YYYY-MM-DD'
            end_date: 结束日期 'YYYY-MM-DD'

        Returns:
            DataFrame with columns: date, open, high, low, close, volume等
        """
        cache_file = self.cache_dir / f'{stock_code}.parquet'

        # 检查缓存
        if use_cache and cache_file.exists():
            try:
                df = pd.read_parquet(cache_file)
                df['date'] = pd.to_datetime(df['date'])
                # 检查是否需要更新
                if df['date'].max().strftime('%Y-%m-%d') >= end_date:
                    return df[(df['date'] >= start_date) & (df['date'] <= end_date)]
            except Exception:
                pass

        print(f"正在获取 {stock_code} 历史数据...")
        try:
            # 使用akshare获取历史数据
            df = ak.stock_zh_a_hist(symbol=stock_code, period="daily",
                                     start_date=start_date.replace('-', ''),
                                     end_date=end_date.replace('-', ''),
                                     adjust="qfq")  # 前复权

            if df.empty:
                print(f"  {stock_code} 无数据")
                return pd.DataFrame()

            # 重命名列
            df = df.rename(columns={
                '日期': 'date',
                '开盘': 'open',
                '收盘': 'close',
                '最高': 'high',
                '最低': 'low',
                '成交量': 'volume',
                '成交额': 'amount',
                '振幅': 'amplitude',
                '涨跌幅': 'pct_change',
                '涨跌额': 'change',
                '换手率': 'turnover'
            })

            df['date'] = pd.to_datetime(df['date'])
            df['code'] = stock_code

            # 保存缓存
            df.to_parquet(cache_file, index=False)

            return df
        except Exception as e:
            print(f"  获取 {stock_code} 历史数据失败: {e}")
            return pd.DataFrame()

    def get_all_st_data(self, stock_list: pd.DataFrame, start_date: str,
                        end_date: str, use_cache: bool = True) -> dict:
        """
        批量获取所有ST股历史数据

        Args:
            stock_list: ST股票列表DataFrame
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            dict: {stock_code: DataFrame}
        """
        all_data = {}
        codes = stock_list['code'].tolist() if 'code' in stock_list.columns else stock_list['代码'].tolist()
        total = len(codes)

        print(f"开始获取 {total} 只ST股票的历史数据...")

        for i, code in enumerate(codes, 1):
            df = self.get_st_history(code, start_date, end_date, use_cache)
            if not df.empty:
                all_data[code] = df

            # 进度显示
            if i % 10 == 0 or i == total:
                print(f"  进度: {i}/{total} ({len(all_data)} 有效)")

            # 避免请求过快
            time.sleep(0.1)

        print(f"成功获取 {len(all_data)} 只股票的数据")
        return all_data

    def get_benchmark_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取基准指数数据（沪深300）

        Returns:
            DataFrame with columns: date, close
        """
        cache_file = self.cache_dir / 'benchmark_300.parquet'

        # 检查缓存
        if cache_file.exists():
            try:
                df = pd.read_parquet(cache_file)
                df['date'] = pd.to_datetime(df['date'])
                if df['date'].max().strftime('%Y-%m-%d') >= end_date:
                    return df[(df['date'] >= start_date) & (df['date'] <= end_date)]
            except Exception:
                pass

        print("正在获取沪深300指数数据...")
        try:
            df = ak.stock_zh_index_daily(symbol="sh000300")
            df = df.rename(columns={'date': 'date', 'close': 'close'})
            df['date'] = pd.to_datetime(df['date'])

            # 保存缓存
            df.to_parquet(cache_file, index=False)

            return df[(df['date'] >= start_date) & (df['date'] <= end_date)]
        except Exception as e:
            print(f"获取基准数据失败: {e}")
            return pd.DataFrame()

    def get_trading_days(self, start_date: str, end_date: str) -> list:
        """
        获取交易日列表
        """
        try:
            df = ak.tool_trade_date_hist_sina()
            df['trade_date'] = pd.to_datetime(df['trade_date'])
            mask = (df['trade_date'] >= start_date) & (df['trade_date'] <= end_date)
            return df[mask]['trade_date'].tolist()
        except Exception as e:
            print(f"获取交易日历失败: {e}")
            # 返回工作日作为备选
            dates = pd.date_range(start_date, end_date, freq='B')
            return dates.tolist()