# 策略参数
NUM_STOCKS = 25              # 持仓数量
HOLD_PERIOD = 'M'            # 调仓周期：W=周, M=月, Q=季度
START_DATE = '2020-01-01'    # 回测开始日期
END_DATE = '2024-12-31'      # 回测结束日期

# 选股参数
MIN_MARKET_CAP = 5e8         # 最小市值（元）
MAX_MARKET_CAP = 50e8        # 最大市值（元）

# 数据缓存
CACHE_DIR = 'data/cache'

# 基准指数
BENCHMARK = 'sh000300'       # 沪深300作为基准