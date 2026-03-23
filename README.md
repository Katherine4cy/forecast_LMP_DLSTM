# DLMP概率预测系统 - IEEE30节点电网

基于Deep Bidirectional LSTM的配电网节点电价（DLMP）概率预测系统，复现论文方法。

**论文**：Capturing Spatio-Temporal Dependencies in the Probabilistic Forecasting of Distribution Locational Marginal Prices

## 📁 项目结构

```
ref_code3/
├── data_input/               # 数据输入模块
│   ├── input_data.py        # 历史数据生成器
│   ├── ieee30_env.py        # IEEE30节点环境
│   └── historical_data.csv  # 生成的历史数据
├── src/                      # 源代码
│   ├── config.py            # 全局配置
│   ├── data_processing.py   # 数据处理
│   ├── feature_engineering.py  # 特征工程
│   ├── model.py             # DBLSTM模型定义
│   ├── train.py             # 训练模块
│   ├── predict.py           # 预测模块
│   ├── evaluation.py        # 评估模块
│   ├── visualization.py     # 可视化模块
│   └── main.py              # 主程序
├── results/                  # 结果输出（自动创建）
│   ├── models/              # 保存的模型
│   ├── figures/             # 生成的图形
│   └── logs/                # 日志文件
└── README.md                # 本文件
```

## 🚀 快速开始

### 1. 环境准备

```bash
# 安装依赖
pip install -r requirements.txt

# 或手动安装
pip install torch numpy pandas matplotlib scikit-learn tqdm
```

### 2. 生成历史数据

```bash
python data_input/input_data.py
```

这将生成2025-01-01到2026-03-17的逐小时电力系统数据，包括：
- 电价（LMP）
- 负荷
- 风电出力
- 光伏出力

### 3. 运行完整流程

```bash
cd src
python main.py --mode full
```

完整流程包括：
1. ✅ 数据加载与处理
2. ✅ 特征工程
3. ✅ 模型训练
4. ✅ 验证集评估
5. ✅ 预测2026-03-18电价
6. ✅ 结果可视化

### 4. 查看结果

训练完成后，结果保存在`results/`目录：
- **模型权重**: `results/models/DBLSTM_Quantile_IEEE30_best.pth`
- **预测结果**: `results/predictions_2026-03-18.csv`
- **可视化图形**: `results/figures/`

## 📊 核心功能

### 模型配置（基于论文最优参数）

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | DBLSTM | Deep Bidirectional LSTM |
| 隐藏层大小 | 20 | 每个方向20个神经元 |
| 层数 | 2 | 2层LSTM |
| Dropout | 0.1 | 防止过拟合 |
| 分位数 | 7个 | [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95] |
| 损失函数 | Pinball Loss | 分位数回归损失 |

### 特征工程（10维特征）

1. **价格滞后特征** (2维)
   - 前1日同小时电价
   - 前7日同小时电价

2. **负荷特征** (2维)
   - 负荷预测值
   - 前1日同小时负荷

3. **可再生能源特征** (2维)
   - 风光预测值
   - 前1日同小时风光出力

4. **时间编码** (4维)
   - 小时sin/cos编码
   - 星期sin/cos编码

### 评估指标

- **点预测**: RMSE, MAE, MAPE
- **概率预测**: Pinball Loss, Coverage, PIAW, Winkler Score

## 🔧 高级用法

### 仅训练模型

```bash
python main.py --mode train
```

### 仅预测（使用已训练模型）

```bash
python main.py --mode predict
```

### 跳过训练（使用已有模型）

```bash
python main.py --mode full --skip-training
```

### 修改配置

编辑`src/config.py`文件，修改超参数：

```python
# 模型配置
HIDDEN_SIZE = 20      # 隐藏层大小
NUM_LAYERS = 2        # LSTM层数
DROPOUT = 0.1         # Dropout率

# 训练配置
BATCH_SIZE = 16       # 批大小
LEARNING_RATE = 0.001 # 学习率
NUM_EPOCHS = 100      # 最大epoch数
```

### 测试单个模块

```bash
# 测试数据处理
python src/data_processing.py

# 测试特征工程
python src/feature_engineering.py

# 测试模型定义
python src/model.py

# 测试训练模块
python src/train.py
```

## 📈 预期输出

### 1. 训练过程

```
==================================================
                     开始训练
==================================================

Epoch [10/100] (耗时: 2.3min)
  训练损失: 1.2345
  验证损失: 1.3456
  验证损失改进! 新的最佳损失: 1.3456

...

训练完成! 总耗时: 15.2 分钟
最佳验证损失: 0.8765
==================================================
```

### 2. 评估结果

```
==================================================
                     评估结果
==================================================

【点预测指标】（使用中位数）
  RMSE:  3.4567 $/MWh
  MAE:   2.7890 $/MWh
  MAPE:  5.23 %

【Pinball Loss】
  q_05: 0.4567
  q_10: 0.4123
  ...
  平均:  0.4234

【分位数覆盖率】（理想值=分位数值）
  q_05: 0.052 (期望: 0.05, 误差: 0.002) ✓
  q_10: 0.098 (期望: 0.10, 误差: 0.002) ✓
  ...
```

### 3. 预测结果

24小时电价预测，包含7个分位数：

| 时间 | q_05 | q_25 | q_50 (中位数) | q_75 | q_95 | 区间宽度 |
|------|------|------|--------------|------|------|---------|
| 00:00 | 42.1 | 45.2 | 47.3 | 49.8 | 54.3 | 12.2 |
| 01:00 | 41.2 | 44.6 | 46.9 | 49.5 | 54.1 | 12.9 |
| ... | ... | ... | ... | ... | ... | ... |

### 4. 可视化图形

- **训练曲线**: `training_curves.png`
- **预测结果**: `quantile_forecast.png` （带不确定性区间）
- **区间宽度**: `interval_width.png`
- **覆盖率诊断**: `coverage_reliability.png`

## 🎯 论文复现对照

| 论文要素 | 本实现 | 位置 |
|---------|--------|------|
| 模型架构 | DBLSTM (2层, 20神经元) | `src/model.py` |
| 损失函数 | Pinball Loss | `src/model.py::PinballLoss` |
| 特征工程 | 10维特征（价格lag+负荷+风光+时间） | `src/feature_engineering.py` |
| 数据组织 | 按天组织 (n_days, 24, 10) | `src/feature_engineering.py::create_samples` |
| 评估指标 | RMSE/MAE/Coverage/PIAW/Winkler | `src/evaluation.py` |
| 案例网络 | IEEE30替代论文的57节点 | `data_input/ieee30_env.py` |

## 🐛 常见问题

### Q1: 找不到数据文件

**错误**: `FileNotFoundError: historical_data.csv`

**解决**: 先运行数据生成器
```bash
python data_input/input_data.py
```

### Q2: CUDA Out of Memory

**解决**: 减小batch size
```python
# 在 config.py 中修改
BATCH_SIZE = 8  # 从16改为8
```

### Q3: 训练很慢

**解决**:
- 使用GPU（自动检测）
- 减少epochs: `NUM_EPOCHS = 50`
- 减少数据量（修改日期范围）

### Q4: 预测结果不合理

**检查**:
1. 数据是否正确归一化
2. 分位数是否单调递增
3. 模型是否收敛（查看训练曲线）

## 📝 论文引用

```bibtex
@article{dlmp_forecasting_2023,
  title={Capturing Spatio-Temporal Dependencies in the Probabilistic Forecasting of Distribution Locational Marginal Prices},
  author={...},
  journal={IEEE Transactions on Power Systems},
  year={2023}
}
```

## 👨‍💻 开发说明

### 代码风格
- 遵循PEP 8规范
- 函数添加详细docstring
- 模块化设计，职责清晰

### 扩展建议
1. **多节点扩展**: 修改`config.py`中的`SINGLE_NODE_MODE = False`
2. **添加空间特征**: 使用IEEE30的拓扑信息
3. **超参数调优**: 使用网格搜索或贝叶斯优化
4. **模型集成**: 训练多个模型并集成预测

## 📧 联系与支持

如有问题，请查看：
- 代码注释（详细说明）
- `ocr_result.md`（论文解读）

---

**祝复现顺利！🚀**
# forecast_LMP_DLSTM
