"""
A股ST股轮动策略回测系统 - 主程序

使用方法:
    python main.py                          # 默认月度调仓，5年回测
    python main.py --period W               # 周度调仓
    python main.py --period M --years 3     # 月度调仓，3年回测
    python main.py --stocks 30              # 持仓30只
"""

import argparse
from datetime import datetime, timedelta
import pandas as pd

from st_rotation import (
    DataFetcher,
    STSelector,
    BacktestEngine,
    BacktestAnalyzer,
    NUM_STOCKS,
    HOLD_PERIOD,
    START_DATE,
    END_DATE
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='A股ST股轮动策略回测')

    parser.add_argument(
        '--period', '-p',
        type=str,
        default='M',
        choices=['W', 'M', 'Q'],
        help='调仓周期: W=周, M=月(默认), Q=季度'
    )

    parser.add_argument(
        '--years', '-y',
        type=int,
        default=5,
        help='回测年数，默认5年'
    )

    parser.add_argument(
        '--stocks', '-n',
        type=int,
        default=25,
        help='持仓数量，默认25只'
    )

    parser.add_argument(
        '--start',
        type=str,
        default=None,
        help='开始日期 YYYY-MM-DD'
    )

    parser.add_argument(
        '--end',
        type=str,
        default=None,
        help='结束日期 YYYY-MM-DD'
    )

    parser.add_argument(
        '--no-benchmark',
        action='store_true',
        help='不与基准对比'
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 计算日期范围
    end_date = args.end if args.end else datetime.now().strftime('%Y-%m-%d')
    if args.start:
        start_date = args.start
    else:
        start_date = (datetime.now() - timedelta(days=args.years * 365)).strftime('%Y-%m-%d')

    # 打印配置
    print("\n" + "=" * 60)
    print("              A股ST股轮动策略回测系统")
    print("=" * 60)
    print(f"回测区间: {start_date} ~ {end_date}")
    period_names = {'W': '周', 'M': '月', 'Q': '季度'}
    print(f"调仓周期: {args.period} ({period_names[args.period]})")
    print(f"持仓数量: {args.stocks} 只")
    print(f"基准对比: {'否' if args.no_benchmark else '是'}")
    print("=" * 60 + "\n")

    # 初始化组件
    engine = BacktestEngine(
        num_stocks=args.stocks,
        hold_period=args.period,
        start_date=start_date,
        end_date=end_date
    )

    analyzer = BacktestAnalyzer(output_dir='output')

    # 加载数据
    engine.load_data()

    # 运行回测
    results = engine.run()

    # 获取基准数据
    benchmark_data = None
    if not args.no_benchmark:
        print("\n正在获取基准数据...")
        try:
            fetcher = DataFetcher()
            benchmark_data = fetcher.get_benchmark_data(start_date, end_date)
            print(f"获取到 {len(benchmark_data)} 条基准数据")
        except Exception as e:
            print(f"获取基准数据失败: {e}")
            benchmark_data = None

    # 分析结果
    analysis = analyzer.analyze(results, benchmark_data)

    # 打印报告
    analyzer.print_report(analysis)

    # 绘制图表
    analyzer.plot_results(results, benchmark_data)

    # 导出详细结果
    analyzer.export_results(results)

    print("\n回测完成!")
    print(f"结果保存在 output/ 目录")

    return results


if __name__ == '__main__':
    main()