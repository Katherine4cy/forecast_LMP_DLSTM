"""
数据处理模块

负责数据加载、清洗、样本构造和数据集划分。
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
from pathlib import Path

import config


class DataProcessor:
    """数据处理器

    提供数据加载、清洗、样本构造等功能。
    """

    def __init__(self):
        """初始化数据处理器"""
        self.data = None
        self.train_data = None
        self.val_data = None
        self.pred_data = None

    def load_data(self, filepath=None):
        """
        加载历史数据

        Args:
            filepath: 数据文件路径，默认使用config中的路径

        Returns:
            pd.DataFrame: 加载的数据
        """
        if filepath is None:
            filepath = config.HISTORICAL_DATA_PATH

        print(f"正在加载数据: {filepath}")

        try:
            self.data = pd.read_csv(filepath)
            self.data['timestamp'] = pd.to_datetime(self.data['timestamp'])

            print(f"数据加载成功！")
            print(f"  数据形状: {self.data.shape}")
            print(f"  时间范围: {self.data['timestamp'].min()} ~ {self.data['timestamp'].max()}")
            print(f"  列名: {list(self.data.columns)}")

            return self.data

        except FileNotFoundError:
            print(f"错误：找不到数据文件 {filepath}")
            print("请先运行 data_input/input_data.py 生成历史数据")
            raise
        except Exception as e:
            print(f"加载数据时出错: {e}")
            raise

    def check_data_quality(self):
        """
        检查数据质量

        Returns:
            dict: 数据质量报告
        """
        if self.data is None:
            raise ValueError("请先加载数据")

        report = {
            'shape': self.data.shape,
            'missing_values': self.data.isnull().sum().to_dict(),
            'duplicates': self.data.duplicated().sum(),
            'negative_values': {}
        }

        # 检查负值（电价、负荷、风光应该非负）
        for col in ['price', 'load', 'wind', 'solar', 'renewable']:
            if col in self.data.columns:
                negative_count = (self.data[col] < 0).sum()
                report['negative_values'][col] = negative_count

        print("\n数据质量检查报告：")
        print("=" * 60)
        print(f"数据形状: {report['shape']}")
        print(f"\n缺失值统计:")
        for col, count in report['missing_values'].items():
            if count > 0:
                print(f"  {col}: {count}")

        print(f"\n重复行数: {report['duplicates']}")

        print(f"\n负值统计:")
        for col, count in report['negative_values'].items():
            if count > 0:
                print(f"  {col}: {count} (异常！)")

        print("=" * 60)

        return report

    def split_data(self):
        """
        划分训练集、验证集和预测集

        Returns:
            tuple: (train_df, val_df, pred_df)
        """
        if self.data is None:
            raise ValueError("请先加载数据")

        # 训练集
        train_mask = (
            (self.data['timestamp'] >= config.TRAIN_START_DATE) &
            (self.data['timestamp'] <= config.TRAIN_END_DATE + ' 23:00:00')
        )
        self.train_data = self.data[train_mask].reset_index(drop=True)

        # 验证集
        val_mask = (
            (self.data['timestamp'] >= config.VAL_START_DATE) &
            (self.data['timestamp'] <= config.VAL_END_DATE + ' 23:00:00')
        )
        self.val_data = self.data[val_mask].reset_index(drop=True)

        # 预测集（2026-03-18的24小时）
        pred_mask = (
            (self.data['timestamp'] >= config.TARGET_DATE) &
            (self.data['timestamp'] <= config.TARGET_DATE + ' 23:00:00')
        )
        self.pred_data = self.data[pred_mask].reset_index(drop=True)

        print("\n数据划分完成：")
        print("=" * 60)
        print(f"训练集: {len(self.train_data)} 小时 ({len(self.train_data)//24} 天)")
        print(f"  时间范围: {self.train_data['timestamp'].min()} ~ {self.train_data['timestamp'].max()}")

        print(f"\n验证集: {len(self.val_data)} 小时 ({len(self.val_data)//24} 天)")
        print(f"  时间范围: {self.val_data['timestamp'].min()} ~ {self.val_data['timestamp'].max()}")

        print(f"\n预测集: {len(self.pred_data)} 小时")
        if len(self.pred_data) > 0:
            print(f"  时间范围: {self.pred_data['timestamp'].min()} ~ {self.pred_data['timestamp'].max()}")
        else:
            print(f"  警告：预测日期 {config.TARGET_DATE} 不在数据范围内！")

        print("=" * 60)

        return self.train_data, self.val_data, self.pred_data

    def get_data_for_date_range(self, start_date, end_date):
        """
        获取指定日期范围的数据（包含前7天用于构造lag特征）

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            pd.DataFrame: 指定范围的数据
        """
        if self.data is None:
            raise ValueError("请先加载数据")

        # 往前推7天以获取lag特征
        start_with_lag = pd.to_datetime(start_date) - timedelta(days=7)

        mask = (
            (self.data['timestamp'] >= start_with_lag) &
            (self.data['timestamp'] <= end_date + ' 23:00:00')
        )

        return self.data[mask].reset_index(drop=True)

    def save_processed_data(self, train_df, val_df, pred_df=None, save_dir=None):
        """
        保存处理后的数据

        Args:
            train_df: 训练集
            val_df: 验证集
            pred_df: 预测集（可选）
            save_dir: 保存目录
        """
        if save_dir is None:
            save_dir = config.RESULTS_DIR

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 保存训练集
        train_path = save_dir / 'train_data.csv'
        train_df.to_csv(train_path, index=False)
        print(f"训练集已保存: {train_path}")

        # 保存验证集
        val_path = save_dir / 'val_data.csv'
        val_df.to_csv(val_path, index=False)
        print(f"验证集已保存: {val_path}")

        # 保存预测集
        if pred_df is not None and len(pred_df) > 0:
            pred_path = save_dir / 'pred_data.csv'
            pred_df.to_csv(pred_path, index=False)
            print(f"预测集已保存: {pred_path}")

    def get_statistics(self, df=None):
        """
        获取数据统计信息

        Args:
            df: 数据DataFrame，默认使用全部数据

        Returns:
            dict: 统计信息
        """
        if df is None:
            df = self.data

        if df is None:
            raise ValueError("没有可用数据")

        stats = {}
        for col in ['price', 'load', 'wind', 'solar', 'renewable']:
            if col in df.columns:
                stats[col] = {
                    'mean': df[col].mean(),
                    'std': df[col].std(),
                    'min': df[col].min(),
                    'max': df[col].max(),
                    'q25': df[col].quantile(0.25),
                    'q50': df[col].quantile(0.50),
                    'q75': df[col].quantile(0.75)
                }

        return stats


def main():
    """测试数据处理模块"""
    print("=" * 70)
    print(" " * 20 + "数据处理模块测试")
    print("=" * 70)

    # 创建数据处理器
    processor = DataProcessor()

    # 加载数据
    data = processor.load_data()

    # 检查数据质量
    quality_report = processor.check_data_quality()

    # 划分数据
    train_df, val_df, pred_df = processor.split_data()

    # 获取统计信息
    stats = processor.get_statistics(train_df)
    print("\n训练集统计信息:")
    for col, stat in stats.items():
        print(f"\n{col}:")
        print(f"  均值: {stat['mean']:.2f}, 标准差: {stat['std']:.2f}")
        print(f"  范围: [{stat['min']:.2f}, {stat['max']:.2f}]")

    # 保存处理后的数据
    processor.save_processed_data(train_df, val_df, pred_df)

    print("\n" + "=" * 70)
    print("数据处理测试完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
