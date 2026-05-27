 # stock-sina-scorer
 
 目标：批量获取沪深A股近一年日线数据（新浪数据源），计算指标并打分输出（hgt/sgt 两个市场），并提供简单回测能力。
 
 ## 1. 安装
 
 进入项目目录后：
 
 ```bash
 pip install -e . --break-system-packages
 ```
 
 ## 2. 快速开始
 
 ### 2.1 批量拉取 + 打分 + 输出
 
 ```bash
 stock-sina score-all \
   --datalen 260 \
   --concurrency 8 \
   --max-rps 3 \
   --out-dir ./outputs
 ```
 
 输出：
 - `outputs/hgt_scores.csv`：沪市（sh）全部股票
 - `outputs/sgt_scores.csv`：深市（sz）全部股票
 
 CSV 字段包含：股票名称、代码、最新价、总分、以及每个指标的单项分。
 
 ### 2.2 单股回测示例
 
 ```bash
 stock-sina backtest \
   --symbol sh600519 \
   --threshold 40 \
   --hold-days 10
 ```
 
 ## 3. 数据与限流策略说明
 
 - 数据源：新浪“Market_Center.getHQNodeData”（股票列表）与 “CN_MarketData.getKLineData”（日线K线）。
 - 反限流：工程内置
   - 并发上限（`--concurrency`）
   - 全局速率限制（`--max-rps`，每秒请求数）
   - 失败重试（指数退避 + 抖动），对 403/418/429/5xx 更保守
   - User-Agent 轮换
 - 缓存：默认将每个股票的日线数据缓存为 `parquet`（`--cache-dir` 可改），重复运行会优先读取缓存，降低请求压力。
 
 ## 4. 指标定义（默认实现）
 
 指标按你给的权重打分（满足条件即得分，否则 0）：
 
 - 金叉（15）：MA5 当日上穿 MA20（昨日 MA5<=MA20 且 今日 MA5>MA20）
 - 多头排列（10）：Close > MA5 > MA20 > MA60
 - RSI 超卖反弹（15）：RSI14 昨日 <30 且 今日 >=30
 - MACD 柱转正（10）：Hist 昨日<=0 且 今日>0
 - MACD 底背离（20）：近 120 日内出现“更低低点，但 MACD 更高低点”（使用两次最低点近似识别，参数可调整）
 - 放量突破（10）：当日成交量 > 2 * 20日均量
 - 60 日新高（10）：收盘价创近 60 交易日新高（含当日）
 - 波动率突破（10）：ATR14 先收缩后放大（最近 20 日 ATR 最小值在近 10 日内出现且今日 ATR > 1.5 * 该最小值）
 
 如需更严格/更贴合你的研究口径，可在 `src/stock_sina_scorer/scoring.py` 中调整阈值与窗口参数。
