"""
全局配置文件

定义所有超参数、路径、模型配置等。
集中管理配置，便于调优和实验管理。
"""

import os
from pathlib import Path

# ==================== 路径配置 ====================
# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
DATA_INPUT_DIR = PROJECT_ROOT / 'data_input'
SRC_DIR = PROJECT_ROOT / 'src'
RESULTS_DIR = PROJECT_ROOT / 'results'
MODELS_DIR = RESULTS_DIR / 'models'
FIGURES_DIR = RESULTS_DIR / 'figures'
LOGS_DIR = RESULTS_DIR / 'logs'

# 创建必要的目录
for dir_path in [RESULTS_DIR, MODELS_DIR, FIGURES_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# 数据文件路径
HISTORICAL_DATA_PATH = DATA_INPUT_DIR / 'rslt_v1_input_data.csv'

# ==================== 数据配置 ====================
# 时间范围
TRAIN_START_DATE = '2025-01-08'  # 跳过前7天（需要lag特征）
TRAIN_END_DATE = '2025-12-31'
VAL_START_DATE = '2026-01-01'
VAL_END_DATE = '2026-03-17'
PRED_DATE = '2026-03-18'

# 预测目标日期
TARGET_DATE = '2026-03-18'

# 节点配置
N_NODES = 30  # IEEE30节点系统
N_BUSES = 30
N_GENERATORS = 6
N_BRANCHES = 41

# 是否使用单节点模式（简化版）
SINGLE_NODE_MODE = True  # True: 单节点预测, False: 多节点预测
TARGET_NODE = 0  # 单节点模式下的目标节点（0-29）

# ==================== 特征工程配置 ====================
# 滞后特征配置
PRICE_LAGS = [24, 168]  # 前1日、前7日
LOAD_LAGS = [24]
RENEWABLE_LAGS = [24]

# 时间特征
USE_HOUR_ENCODING = True  # 是否使用小时的sin/cos编码
USE_DOW_ENCODING = True   # 是否使用星期的sin/cos编码
USE_MONTH_ENCODING = False  # 是否使用月份编码（可选）

# 特征维度（根据上述配置自动计算）
N_PRICE_FEATURES = len(PRICE_LAGS)  # 2
N_LOAD_FEATURES = 1 + len(LOAD_LAGS)  # 2 (forecast + lag)
N_RENEWABLE_FEATURES = 1 + len(RENEWABLE_LAGS)  # 2 (forecast + lag)
N_TIME_FEATURES = 4 if (USE_HOUR_ENCODING and USE_DOW_ENCODING) else 0  # 4 (hour_sin/cos + dow_sin/cos)

# 总特征维度
N_FEATURES = (N_PRICE_FEATURES + N_LOAD_FEATURES +
              N_RENEWABLE_FEATURES + N_TIME_FEATURES)  # 默认: 2+2+2+4=10

# 数据归一化
NORMALIZE_FEATURES = True
NORMALIZE_LABELS = True

# ==================== 模型配置 ====================
# 时间序列配置
SEQ_LENGTH = 24  # 序列长度（24小时）
PRED_HORIZON = 24  # 预测时域（24小时）

# DBLSTM架构（基于论文Table I的最优配置）
HIDDEN_SIZE = 20  # 每个方向的隐藏单元数
NUM_LAYERS = 2    # LSTM层数
DROPOUT = 0.1     # Dropout率
BIDIRECTIONAL = True  # 是否双向

# 分位数回归配置
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]  # 7个分位数
N_QUANTILES = len(QUANTILES)

# 模型输出维度
OUTPUT_SIZE = N_QUANTILES  # 7

# ==================== 训练配置 ====================
# 基本训练参数
BATCH_SIZE = 16
LEARNING_RATE = 0.001
NUM_EPOCHS = 100
WEIGHT_DECAY = 1e-5  # L2正则化

# 优化器配置
OPTIMIZER = 'adam'  # 'adam', 'sgd', 'adamw'
SCHEDULER = 'reduce_on_plateau'  # 学习率调度器

# Early Stopping
EARLY_STOPPING = True
PATIENCE = 10  # 容忍验证损失不下降的epoch数
MIN_DELTA = 1e-4  # 最小改进量

# 梯度裁剪
GRADIENT_CLIP = 5.0  # 梯度裁剪阈值

# 设备配置
# 延迟导入PyTorch，避免启动时DLL错误
try:
    import torch
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    USE_GPU = torch.cuda.is_available()
    TORCH_AVAILABLE = True
except Exception as e:
    print(f"警告: PyTorch加载失败 ({e})")
    print("将使用CPU模式，部分功能可能受限")
    DEVICE = 'cpu'
    USE_GPU = False
    TORCH_AVAILABLE = False

# 随机种子（确保可复现）
RANDOM_SEED = 42

# 是否使用混合精度训练（加速）
USE_AMP = False  # Automatic Mixed Precision

# ==================== 评估配置 ====================
# 评估指标
EVAL_METRICS = [
    'rmse',           # 均方根误差
    'mae',            # 平均绝对误差
    'mape',           # 平均绝对百分比误差
    'pinball_loss',   # 分位数损失
    'coverage',       # 覆盖率
    'piaw',           # 预测区间平均宽度
    'winkler_score'   # Winkler分数
]

# 置信区间配置
CONFIDENCE_LEVELS = [0.90, 0.95]  # 90%和95%置信区间

# ==================== 可视化配置 ====================
# 图形尺寸
FIGURE_SIZE = (14, 6)
DPI = 300

# 颜色配置
COLOR_MEDIAN = 'blue'
COLOR_INTERVALS = ['lightblue', 'skyblue', 'cornflowerblue']
COLOR_TRUE = 'red'

# 是否保存图形
SAVE_FIGURES = True
FIGURE_FORMAT = 'png'  # 'png', 'pdf', 'svg'

# ==================== 日志配置 ====================
# 日志级别
LOG_LEVEL = 'INFO'  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'

# 是否保存训练日志
SAVE_TRAIN_LOG = True
LOG_INTERVAL = 10  # 每10个epoch记录一次

# 是否使用TensorBoard
USE_TENSORBOARD = False
TENSORBOARD_DIR = LOGS_DIR / 'tensorboard'

# ==================== 实验配置 ====================
# 实验名称（用于保存结果）
EXPERIMENT_NAME = 'DBLSTM_Quantile_IEEE30'

# 是否使用时间戳（避免覆盖）
USE_TIMESTAMP = True

# ==================== IEEE30特定配置 ====================
# 节点空间特征（如果使用多节点模式）
USE_SPATIAL_FEATURES = False  # 是否使用节点空间特征
SPATIAL_FEATURE_DIM = 5  # 空间特征维度

# 节点类型（可选，用于后续分析）
NODE_TYPES = {
    'slack': [0],  # 平衡节点
    'pv': [1, 4, 5, 7, 10, 12],  # PV节点（发电机节点）
    'pq': list(range(2, 30))  # PQ节点（负荷节点）
}

# ==================== 辅助函数 ====================
def get_model_save_path(epoch=None, is_best=False):
    """获取模型保存路径"""
    if is_best:
        return MODELS_DIR / f'{EXPERIMENT_NAME}_best.pth'
    elif epoch is not None:
        return MODELS_DIR / f'{EXPERIMENT_NAME}_epoch_{epoch}.pth'
    else:
        return MODELS_DIR / f'{EXPERIMENT_NAME}_latest.pth'


def get_scaler_save_path():
    """获取标准化器保存路径"""
    return MODELS_DIR / f'{EXPERIMENT_NAME}_scalers.pkl'


def get_results_save_path(result_type='predictions'):
    """获取结果保存路径"""
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S') if USE_TIMESTAMP else ''
    filename = f'{EXPERIMENT_NAME}_{result_type}_{timestamp}.csv'
    return RESULTS_DIR / filename


def print_config():
    """打印当前配置"""
    print("=" * 70)
    print(" " * 20 + "配置信息")
    print("=" * 70)

    print("\n【数据配置】")
    print(f"  训练集: {TRAIN_START_DATE} ~ {TRAIN_END_DATE}")
    print(f"  验证集: {VAL_START_DATE} ~ {VAL_END_DATE}")
    print(f"  预测日期: {TARGET_DATE}")
    print(f"  单节点模式: {SINGLE_NODE_MODE}")

    print("\n【特征配置】")
    print(f"  特征维度: {N_FEATURES}")
    print(f"  序列长度: {SEQ_LENGTH}")
    print(f"  价格滞后: {PRICE_LAGS}")
    print(f"  负荷滞后: {LOAD_LAGS}")

    print("\n【模型配置】")
    print(f"  隐藏层大小: {HIDDEN_SIZE}")
    print(f"  LSTM层数: {NUM_LAYERS}")
    print(f"  Dropout: {DROPOUT}")
    print(f"  双向: {BIDIRECTIONAL}")
    print(f"  分位数: {QUANTILES}")

    print("\n【训练配置】")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  学习率: {LEARNING_RATE}")
    print(f"  最大Epochs: {NUM_EPOCHS}")
    print(f"  Early stopping: {EARLY_STOPPING} (patience={PATIENCE})")
    print(f"  设备: {DEVICE}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    print_config()
