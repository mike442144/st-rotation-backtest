"""
回测分析模块
计算各项指标并生成可视化报告
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Optional
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("警告: matplotlib未安装，将跳过图表生成")


class BacktestAnalyzer:
    """回测结果分析器"""

    def __init__(self, output_dir: str = 'output'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, results: dict,
                benchmark_data: pd.DataFrame = None) -> dict:
        """
        分析回测结果

        Args:
            results: 回测引擎返回的结果字典
            benchmark_data: 基准指数数据

        Returns:
            分析结果字典
        """
        if not results:
            print("无回测结果")
            return {}

        analysis = {
            'summary': self._generate_summary(results),
            'yearly_returns': self._calculate_yearly_returns(results),
            'monthly_returns': self._calculate_monthly_returns(results),
        }

        if benchmark_data is not None and not benchmark_data.empty:
            analysis['benchmark_comparison'] = self._compare_with_benchmark(
                results, benchmark_data
            )

        return analysis

    def _generate_summary(self, results: dict) -> dict:
        """生成汇总统计"""
        return {
            '总收益率': f"{results['total_return']*100:.2f}%",
            '年化收益率': f"{results['annual_return']*100:.2f}%",
            '最大回撤': f"{results['max_drawdown']*100:.2f}%",
            '胜率': f"{results['win_rate']*100:.2f}%",
            '夏普比率': f"{results['sharpe_ratio']:.2f}",
            '调仓次数': results['total_periods'],
            '最终净值': f"{results['final_value']:.4f}"
        }

    def _calculate_yearly_returns(self, results: dict) -> pd.DataFrame:
        """计算分年度收益"""
        if 'results_df' not in results:
            return pd.DataFrame()

        df = results['results_df'].copy()
        df['year'] = pd.to_datetime(df['rebal_date']).dt.year

        yearly = df.groupby('year').agg({
            'period_return': ['sum', 'count', 'mean']
        }).round(4)
        yearly.columns = ['年度收益', '调仓次数', '平均期间收益']
        yearly['年度收益'] = (yearly['年度收益'] * 100).round(2).astype(str) + '%'

        return yearly

    def _calculate_monthly_returns(self, results: dict) -> pd.DataFrame:
        """计算月度收益"""
        if 'results_df' not in results:
            return pd.DataFrame()

        df = results['results_df'].copy()
        df['year_month'] = pd.to_datetime(df['rebal_date']).dt.to_period('M')

        monthly = df.groupby('year_month').agg({
            'period_return': 'sum'
        }).round(4)
        monthly.columns = ['月收益']

        return monthly

    def _compare_with_benchmark(self, results: dict,
                                 benchmark_data: pd.DataFrame) -> dict:
        """与基准对比"""
        if 'results_df' not in results or benchmark_data.empty:
            return {}

        df = results['results_df'].copy()
        df['date'] = pd.to_datetime(df['rebal_date'])

        # 计算基准收益
        start_date = df['date'].min()
        end_date = df['date'].max()

        bench = benchmark_data.copy()
        bench = bench[(bench['date'] >= start_date) & (bench['date'] <= end_date)]

        if bench.empty:
            return {}

        bench_return = (bench['close'].iloc[-1] / bench['close'].iloc[0]) - 1
        years = (end_date - start_date).days / 365.25
        bench_annual = (bench['close'].iloc[-1] / bench['close'].iloc[0]) ** (1/years) - 1

        return {
            '基准总收益': f"{bench_return*100:.2f}%",
            '基准年化收益': f"{bench_annual*100:.2f}%",
            '超额收益': f"{(results['total_return'] - bench_return)*100:.2f}%"
        }

    def print_report(self, analysis: dict):
        """打印分析报告"""
        print("\n" + "=" * 60)
        print("                    回测分析报告")
        print("=" * 60)

        if not analysis:
            print("无回测数据")
            return

        # 汇总统计
        if 'summary' in analysis:
            print("\n【策略表现】")
            for key, value in analysis['summary'].items():
                print(f"  {key}: {value}")

        # 分年度收益
        if 'yearly_returns' in analysis and not analysis['yearly_returns'].empty:
            print("\n【分年度收益】")
            print(analysis['yearly_returns'].to_string())

        # 基准对比
        if 'benchmark_comparison' in analysis:
            print("\n【基准对比】")
            for key, value in analysis['benchmark_comparison'].items():
                print(f"  {key}: {value}")

        print("\n" + "=" * 60)

    def plot_results(self, results: dict, benchmark_data: pd.DataFrame = None,
                     filename: str = 'backtest_result.png'):
        """
        绘制回测结果图表

        Args:
            results: 回测结果
            benchmark_data: 基准数据
            filename: 保存文件名
        """
        if not HAS_MATPLOTLIB:
            print("matplotlib未安装，跳过图表生成")
            return

        if 'results_df' not in results:
            print("无数据可绘图")
            return

        df = results['results_df'].copy()
        df['date'] = pd.to_datetime(df['rebal_date'])

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 净值曲线
        ax1 = axes[0, 0]
        portfolio_values = [1.0] + df['portfolio_value'].tolist()
        dates = [df['date'].min() - pd.Timedelta(days=1)] + df['date'].tolist()

        ax1.plot(dates, portfolio_values, 'b-', linewidth=2, label='策略净值')
        ax1.set_title('策略净值曲线', fontsize=12)
        ax1.set_xlabel('日期')
        ax1.set_ylabel('净值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

        # 2. 期间收益率分布
        ax2 = axes[0, 1]
        returns = df['period_return'].values * 100
        ax2.hist(returns, bins=20, color='steelblue', edgecolor='white', alpha=0.7)
        ax2.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax2.set_title('期间收益率分布', fontsize=12)
        ax2.set_xlabel('收益率 (%)')
        ax2.set_ylabel('频次')
        ax2.grid(True, alpha=0.3)

        # 3. 累计收益与回撤
        ax3 = axes[1, 0]
        cummax = pd.Series(portfolio_values).cummax()
        drawdown = (pd.Series(portfolio_values) - cummax) / cummax * 100

        ax3.fill_between(range(len(drawdown)), drawdown, 0,
                         color='red', alpha=0.3, label='回撤')
        ax3.set_title('策略回撤', fontsize=12)
        ax3.set_xlabel('调仓期数')
        ax3.set_ylabel('回撤 (%)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. 年度收益对比
        ax4 = axes[1, 1]
        df['year'] = df['date'].dt.year
        yearly = df.groupby('year')['period_return'].sum() * 100
        colors = ['green' if x > 0 else 'red' for x in yearly.values]

        bars = ax4.bar(yearly.index.astype(str), yearly.values, color=colors, alpha=0.7)
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax4.set_title('年度收益', fontsize=12)
        ax4.set_xlabel('年份')
        ax4.set_ylabel('收益率 (%)')
        ax4.grid(True, alpha=0.3)

        # 在柱子上添加数值标签
        for bar, val in zip(bars, yearly.values):
            height = bar.get_height()
            ax4.annotate(f'{val:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3 if height > 0 else -10),
                        textcoords="offset points",
                        ha='center', va='bottom' if height > 0 else 'top')

        plt.tight_layout()

        # 保存图片
        save_path = self.output_dir / filename
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n图表已保存至: {save_path}")

        plt.close()

    def export_results(self, results: dict, filename: str = 'backtest_results.csv'):
        """导出详细结果到CSV"""
        if 'results_df' not in results:
            return

        df = results['results_df'].copy()
        df['rebal_date'] = df['rebal_date'].dt.strftime('%Y-%m-%d')
        df['next_rebal_date'] = df['next_rebal_date'].dt.strftime('%Y-%m-%d')
        df['selected'] = df['selected'].apply(lambda x: ','.join(str(s) for s in x))
        df['period_return'] = (df['period_return'] * 100).round(2).astype(str) + '%'
        df['portfolio_value'] = df['portfolio_value'].round(4)

        save_path = self.output_dir / filename
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"详细结果已导出至: {save_path}")