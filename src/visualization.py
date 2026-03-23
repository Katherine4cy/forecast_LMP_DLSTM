"""
可视化模块

提供各种可视化功能，包括：
- 训练曲线
- 预测结果（带不确定性区间）
- 分位数分布
- 评估指标可视化
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

import config


def plot_training_curves(train_losses, val_losses, save_path=None):
    """
    绘制训练和验证损失曲线

    Args:
        train_losses: 训练损失列表
        val_losses: 验证损失列表
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=config.FIGURE_SIZE)

    epochs = range(1, len(train_losses) + 1)

    plt.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Pinball Loss', fontsize=12)
    plt.title('Training and Validation Loss Curves', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=config.DPI, bbox_inches='tight')
        print(f"Training curves saved: {save_path}")

    plt.show()


def plot_quantile_forecast(y_pred, y_true=None, timestamps=None,
                           quantiles=config.QUANTILES, save_path=None):
    """
    绘制分位数预测结果（带不确定性区间）

    Args:
        y_pred: 预测结果 (24, n_quantiles)
        y_true: 真实值 (24,)，可选
        timestamps: 时间戳，可选
        quantiles: 分位数列表
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=config.FIGURE_SIZE)

    # 生成时间轴
    if timestamps is None:
        hours = np.arange(24)
        xlabel = 'Hour'
    else:
        hours = np.arange(len(timestamps))
        xlabel = 'Time'

    # 找到分位数索引
    try:
        q05_idx = quantiles.index(0.05)
        q10_idx = quantiles.index(0.10)
        q25_idx = quantiles.index(0.25)
        q50_idx = quantiles.index(0.50)
        q75_idx = quantiles.index(0.75)
        q90_idx = quantiles.index(0.90)
        q95_idx = quantiles.index(0.95)
    except ValueError:
        # 如果找不到精确的分位数，使用近似的
        q05_idx = 0
        q10_idx = 1
        q25_idx = 2
        q50_idx = len(quantiles) // 2
        q75_idx = -3
        q90_idx = -2
        q95_idx = -1

    # 绘制不确定性区间（从外到内）
    plt.fill_between(hours, y_pred[:, q05_idx], y_pred[:, q95_idx],
                     alpha=0.15, color='blue', label='5%-95% Prediction Interval')

    plt.fill_between(hours, y_pred[:, q10_idx], y_pred[:, q90_idx],
                     alpha=0.25, color='blue', label='10%-90% Prediction Interval')

    plt.fill_between(hours, y_pred[:, q25_idx], y_pred[:, q75_idx],
                     alpha=0.35, color='blue', label='25%-75% Prediction Interval')

    # 绘制中位数预测（主线）
    plt.plot(hours, y_pred[:, q50_idx], 'b-', linewidth=2.5,
             label='Median Forecast (q=0.50)', zorder=5)

    # 绘制真实值（如果提供）
    if y_true is not None:
        plt.plot(hours, y_true, 'r--', linewidth=2,
                 label='Actual Price', marker='o', markersize=4, zorder=6)

    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel('Electricity Price ($/MWh)', fontsize=12)
    plt.title('Hourly DLMP Probabilistic Forecast', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)

    # 设置x轴刻度
    if timestamps is not None:
        # 显示部分时间标签，避免拥挤
        tick_indices = np.arange(0, 24, 3)
        tick_labels = [f"{h}:00" for h in tick_indices]
        plt.xticks(tick_indices, tick_labels)
    else:
        plt.xticks(range(0, 24, 3))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=config.DPI, bbox_inches='tight')
        print(f"Forecast plot saved: {save_path}")

    plt.show()


def plot_interval_width(y_pred, quantiles=config.QUANTILES, save_path=None):
    """
    绘制预测区间宽度随时间的变化

    Args:
        y_pred: 预测结果 (24, n_quantiles)
        quantiles: 分位数列表
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=config.FIGURE_SIZE)

    hours = np.arange(24)

    # 计算不同置信水平的区间宽度
    try:
        width_90 = y_pred[:, quantiles.index(0.95)] - y_pred[:, quantiles.index(0.05)]
        width_80 = y_pred[:, quantiles.index(0.90)] - y_pred[:, quantiles.index(0.10)]
        width_50 = y_pred[:, quantiles.index(0.75)] - y_pred[:, quantiles.index(0.25)]

        plt.plot(hours, width_90, 'r-', label='90% PI', linewidth=2, marker='o')
        plt.plot(hours, width_80, 'orange', label='80% PI', linewidth=2, marker='s')
        plt.plot(hours, width_50, 'g-', label='50% PI', linewidth=2, marker='^')
    except ValueError:
        print("警告：找不到标准分位数，跳过区间宽度绘制")
        return

    plt.xlabel('Hour', fontsize=12)
    plt.ylabel('Interval Width ($/MWh)', fontsize=12)
    plt.title('Prediction Uncertainty Over Time', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xticks(range(0, 24, 3))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=config.DPI, bbox_inches='tight')
        print(f"Interval width plot saved: {save_path}")

    plt.show()


def plot_coverage_reliability(coverage_results, quantiles=config.QUANTILES, save_path=None):
    """
    绘制分位数覆盖率（Reliability Diagram）

    Args:
        coverage_results: 覆盖率结果字典
        quantiles: 分位数列表
        save_path: 保存路径（可选）
    """
    plt.figure(figsize=(10, 8))

    # 提取实际覆盖率
    actual_coverage = []
    for q in quantiles:
        q_name = f'q_{int(q*100):02d}'
        if q_name in coverage_results:
            actual_coverage.append(coverage_results[q_name])

    # 期望覆盖率 = 分位数值
    expected_coverage = quantiles

    # 绘制对角线（理想情况）
    plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration')

    # 绘制实际覆盖率
    plt.plot(expected_coverage, actual_coverage, 'bo-', linewidth=2,
             markersize=8, label='Actual Coverage')

    # 添加误差带
    plt.fill_between([0, 1], [-0.05, 0.95], [0.05, 1.05],
                     alpha=0.2, color='green', label='±5% Tolerance Band')

    plt.xlabel('Expected Coverage (Quantile Level)', fontsize=12)
    plt.ylabel('Actual Coverage (Empirical Frequency)', fontsize=12)
    plt.title('Quantile Coverage Reliability Diagram', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().set_aspect('equal', adjustable='box')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=config.DPI, bbox_inches='tight')
        print(f"Coverage plot saved: {save_path}")

    plt.show()


def plot_all_results(y_pred, y_true=None, history=None, coverage_results=None,
                     save_dir=None):
    """
    绘制所有结果图

    Args:
        y_pred: 预测结果 (24, n_quantiles)
        y_true: 真实值（可选）
        history: 训练历史（可选）
        coverage_results: 覆盖率结果（可选）
        save_dir: 保存目录（可选）
    """
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 训练曲线
    if history is not None:
        plot_training_curves(
            history['train_losses'],
            history['val_losses'],
            save_path=save_dir / 'training_curves.png' if save_dir else None
        )

    # 2. 预测结果
    plot_quantile_forecast(
        y_pred,
        y_true=y_true,
        save_path=save_dir / 'quantile_forecast.png' if save_dir else None
    )

    # 3. 区间宽度
    plot_interval_width(
        y_pred,
        save_path=save_dir / 'interval_width.png' if save_dir else None
    )

    # 4. 覆盖率诊断
    if coverage_results is not None:
        plot_coverage_reliability(
            coverage_results,
            save_path=save_dir / 'coverage_reliability.png' if save_dir else None
        )


def main():
    """测试可视化模块"""
    print("=" * 70)
    print(" " * 25 + "可视化模块测试")
    print("=" * 70)

    # 生成测试数据
    n_quantiles = len(config.QUANTILES)
    np.random.seed(42)

    # 模拟预测结果
    base = np.random.uniform(45, 55, size=24)
    y_pred = np.zeros((24, n_quantiles))
    for i, q in enumerate(config.QUANTILES):
        y_pred[:, i] = base + (q - 0.5) * 15

    # 模拟真实值
    y_true = base + np.random.normal(0, 2, size=24)

    # 模拟训练历史
    history = {
        'train_losses': np.exp(-np.linspace(0, 3, 50)) + np.random.normal(0, 0.01, 50),
        'val_losses': np.exp(-np.linspace(0, 2.5, 50)) + np.random.normal(0, 0.02, 50)
    }

    # 模拟覆盖率
    coverage_results = {
        f'q_{int(q*100):02d}': q + np.random.normal(0, 0.02)
        for q in config.QUANTILES
    }

    # 绘制所有结果
    plot_all_results(
        y_pred,
        y_true=y_true,
        history=history,
        coverage_results=coverage_results,
        save_dir=config.FIGURES_DIR
    )

    print("\n可视化模块测试完成！")


if __name__ == "__main__":
    main()
