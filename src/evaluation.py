"""
评估模块

实现各种评估指标，包括：
- 点预测指标（RMSE, MAE, MAPE）
- 分位数预测指标（Pinball Loss, Coverage, PIAW, Winkler Score）
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

import config


def calculate_rmse(y_true, y_pred):
    """
    计算均方根误差

    Args:
        y_true: 真实值
        y_pred: 预测值

    Returns:
        float: RMSE
    """
    return np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))


def calculate_mae(y_true, y_pred):
    """
    计算平均绝对误差

    Args:
        y_true: 真实值
        y_pred: 预测值

    Returns:
        float: MAE
    """
    return mean_absolute_error(y_true.flatten(), y_pred.flatten())


def calculate_mape(y_true, y_pred):
    """
    计算平均绝对百分比误差

    Args:
        y_true: 真实值
        y_pred: 预测值

    Returns:
        float: MAPE (%)
    """
    # 避免除以零
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return mape


def calculate_pinball_loss(y_true, y_pred_quantiles, quantiles=config.QUANTILES):
    """
    计算Pinball Loss（分位数损失）

    Args:
        y_true: 真实值 (n_samples, 24)
        y_pred_quantiles: 预测分位数 (n_samples, 24, n_quantiles)
        quantiles: 分位数列表

    Returns:
        dict: 每个分位数的pinball loss和平均loss
    """
    n_samples, n_hours, n_quantiles = y_pred_quantiles.shape

    # 扩展y_true
    y_true_expanded = np.repeat(y_true[:, :, np.newaxis], n_quantiles, axis=2)

    # 计算误差
    errors = y_true_expanded - y_pred_quantiles

    # 计算每个分位数的loss
    pinball_losses = {}
    for i, q in enumerate(quantiles):
        loss_q = np.maximum(q * errors[:, :, i], (q - 1) * errors[:, :, i])
        pinball_losses[f'q_{int(q*100):02d}'] = loss_q.mean()

    # 平均loss
    pinball_losses['average'] = np.mean(list(pinball_losses.values()))

    return pinball_losses


def calculate_coverage(y_true, y_pred_quantiles, quantiles=config.QUANTILES):
    """
    计算分位数覆盖率（Reliability）

    理想情况下，q=0.05的预测应有5%的真实值低于它（95%高于它）

    Args:
        y_true: 真实值 (n_samples, 24)
        y_pred_quantiles: 预测分位数 (n_samples, 24, n_quantiles)
        quantiles: 分位数列表

    Returns:
        dict: 每个分位数的经验覆盖率
    """
    coverage = {}

    for i, q in enumerate(quantiles):
        empirical_coverage = np.mean(y_true <= y_pred_quantiles[:, :, i])
        coverage[f'q_{int(q*100):02d}'] = empirical_coverage
        coverage[f'q_{int(q*100):02d}_error'] = abs(empirical_coverage - q)

    return coverage


def calculate_piaw(y_pred_quantiles, quantiles=config.QUANTILES, alpha=0.10):
    """
    计算预测区间平均宽度（Prediction Interval Average Width）

    Args:
        y_pred_quantiles: 预测分位数 (n_samples, 24, n_quantiles)
        quantiles: 分位数列表
        alpha: 显著性水平（0.10对应90%置信区间）

    Returns:
        float: PIAW
    """
    lower_q = alpha / 2
    upper_q = 1 - alpha / 2

    # 找到对应的分位数索引
    try:
        lower_idx = quantiles.index(lower_q)
        upper_idx = quantiles.index(upper_q)
    except ValueError:
        # 如果找不到精确的分位数，使用最接近的
        lower_idx = np.argmin(np.abs(np.array(quantiles) - lower_q))
        upper_idx = np.argmin(np.abs(np.array(quantiles) - upper_q))

    # 计算区间宽度
    interval_widths = y_pred_quantiles[:, :, upper_idx] - y_pred_quantiles[:, :, lower_idx]
    piaw = interval_widths.mean()

    return piaw


def calculate_winkler_score(y_true, y_pred_quantiles, quantiles=config.QUANTILES, alpha=0.10):
    """
    计算Winkler Score

    同时考虑区间宽度和覆盖失败的惩罚

    Args:
        y_true: 真实值 (n_samples, 24)
        y_pred_quantiles: 预测分位数 (n_samples, 24, n_quantiles)
        quantiles: 分位数列表
        alpha: 显著性水平

    Returns:
        float: Winkler Score
    """
    lower_q = alpha / 2
    upper_q = 1 - alpha / 2

    try:
        lower_idx = quantiles.index(lower_q)
        upper_idx = quantiles.index(upper_q)
    except ValueError:
        lower_idx = np.argmin(np.abs(np.array(quantiles) - lower_q))
        upper_idx = np.argmin(np.abs(np.array(quantiles) - upper_q))

    L = y_pred_quantiles[:, :, lower_idx]  # 下界
    U = y_pred_quantiles[:, :, upper_idx]  # 上界

    # 计算Winkler Score
    scores = np.zeros_like(y_true)

    # 真实值在区间内
    in_interval = (L <= y_true) & (y_true <= U)
    scores[in_interval] = U[in_interval] - L[in_interval]

    # 真实值低于下界
    below_lower = y_true < L
    scores[below_lower] = (U[below_lower] - L[below_lower]) + (2 / alpha) * (L[below_lower] - y_true[below_lower])

    # 真实值高于上界
    above_upper = y_true > U
    scores[above_upper] = (U[above_upper] - L[above_upper]) + (2 / alpha) * (y_true[above_upper] - U[above_upper])

    return scores.mean()


def evaluate_all(y_true, y_pred_quantiles, quantiles=config.QUANTILES):
    """
    计算所有评估指标

    Args:
        y_true: 真实值 (n_samples, 24)
        y_pred_quantiles: 预测分位数 (n_samples, 24, n_quantiles)
        quantiles: 分位数列表

    Returns:
        dict: 所有评估指标
    """
    # 使用中位数作为点预测
    median_idx = quantiles.index(0.50) if 0.50 in quantiles else len(quantiles) // 2
    y_pred_median = y_pred_quantiles[:, :, median_idx]

    results = {}

    # 点预测指标
    results['rmse'] = calculate_rmse(y_true, y_pred_median)
    results['mae'] = calculate_mae(y_true, y_pred_median)
    results['mape'] = calculate_mape(y_true, y_pred_median)

    # 分位数预测指标
    results['pinball_loss'] = calculate_pinball_loss(y_true, y_pred_quantiles, quantiles)
    results['coverage'] = calculate_coverage(y_true, y_pred_quantiles, quantiles)
    results['piaw_90'] = calculate_piaw(y_pred_quantiles, quantiles, alpha=0.10)
    results['piaw_95'] = calculate_piaw(y_pred_quantiles, quantiles, alpha=0.05)
    results['winkler_90'] = calculate_winkler_score(y_true, y_pred_quantiles, quantiles, alpha=0.10)
    results['winkler_95'] = calculate_winkler_score(y_true, y_pred_quantiles, quantiles, alpha=0.05)

    return results


def print_evaluation_results(results):
    """
    打印评估结果

    Args:
        results: 评估结果字典
    """
    print("\n" + "=" * 70)
    print(" " * 25 + "评估结果")
    print("=" * 70)

    # 点预测指标
    print("\n【点预测指标】（使用中位数）")
    print(f"  RMSE:  {results['rmse']:.4f} $/MWh")
    print(f"  MAE:   {results['mae']:.4f} $/MWh")
    print(f"  MAPE:  {results['mape']:.2f} %")

    # Pinball Loss
    print("\n【Pinball Loss】")
    pb_loss = results['pinball_loss']
    for q_name, loss in pb_loss.items():
        if q_name != 'average':
            print(f"  {q_name}: {loss:.4f}")
    print(f"  平均:  {pb_loss['average']:.4f}")

    # Coverage
    print("\n【分位数覆盖率】（理想值=分位数值）")
    coverage = results['coverage']
    for i, q_name in enumerate([k for k in coverage.keys() if 'error' not in k]):
        expected = float(q_name.split('_')[1]) / 100
        actual = coverage[q_name]
        error = coverage[f'{q_name}_error']
        status = "OK" if error < 0.05 else "X"
        print(f"  {q_name}: {actual:.3f} (期望: {expected:.2f}, 误差: {error:.3f}) {status}")

    # 区间宽度
    print("\n【预测区间平均宽度】")
    print(f"  90% PI: {results['piaw_90']:.4f} $/MWh")
    print(f"  95% PI: {results['piaw_95']:.4f} $/MWh")

    # Winkler Score
    print("\n【Winkler Score】（越小越好）")
    print(f"  90% PI: {results['winkler_90']:.4f}")
    print(f"  95% PI: {results['winkler_95']:.4f}")

    print("\n" + "=" * 70)


def main():
    """测试评估模块"""
    print("=" * 70)
    print(" " * 25 + "评估模块测试")
    print("=" * 70)

    # 生成测试数据
    n_samples = 10
    n_hours = 24
    n_quantiles = len(config.QUANTILES)

    np.random.seed(42)
    y_true = np.random.uniform(40, 60, size=(n_samples, n_hours))
    y_pred_quantiles = np.zeros((n_samples, n_hours, n_quantiles))

    # 生成递增的分位数预测
    for i in range(n_quantiles):
        base = y_true + np.random.normal(0, 5, size=(n_samples, n_hours))
        y_pred_quantiles[:, :, i] = base + (i - n_quantiles//2) * 2

    # 评估
    results = evaluate_all(y_true, y_pred_quantiles, config.QUANTILES)

    # 打印结果
    print_evaluation_results(results)

    print("\n评估模块测试完成！")


if __name__ == "__main__":
    main()
