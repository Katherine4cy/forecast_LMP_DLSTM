"""
特征工程模块

负责构造模型所需的所有特征，包括：
- 滞后特征（价格、负荷、可再生能源）
- 时间编码特征（小时、星期）
- 样本构造（按天组织）
- 数据归一化
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle
from datetime import timedelta

import config


class FeatureEngineer:
    """特征工程器

    将原始时间序列数据转换为模型可用的特征矩阵。
    """

    def __init__(self):
        """初始化特征工程器"""
        self.scaler_X = StandardScaler() if config.NORMALIZE_FEATURES else None
        self.scaler_y = StandardScaler() if config.NORMALIZE_LABELS else None
        self.feature_names = []

    def create_lag_features(self, df, column, lags):
        """
        创建滞后特征

        Args:
            df: 数据DataFrame
            column: 列名
            lags: 滞后步数列表，如[24, 168]

        Returns:
            pd.DataFrame: 包含滞后特征的DataFrame
        """
        lag_features = {}

        for lag in lags:
            lag_col_name = f'{column}_lag_{lag}'
            lag_features[lag_col_name] = df[column].shift(lag)

        return pd.DataFrame(lag_features)

    def create_time_features(self, timestamps):
        """
        创建时间编码特征

        Args:
            timestamps: 时间戳Series

        Returns:
            pd.DataFrame: 时间特征DataFrame
        """
        time_features = {}

        # 小时编码（0-23）
        if config.USE_HOUR_ENCODING:
            hours = timestamps.dt.hour
            time_features['hour_sin'] = np.sin(2 * np.pi * hours / 24)
            time_features['hour_cos'] = np.cos(2 * np.pi * hours / 24)

        # 星期编码（0-6）
        if config.USE_DOW_ENCODING:
            dow = timestamps.dt.dayofweek
            time_features['dow_sin'] = np.sin(2 * np.pi * dow / 7)
            time_features['dow_cos'] = np.cos(2 * np.pi * dow / 7)

        # 月份编码（可选）
        if config.USE_MONTH_ENCODING:
            months = timestamps.dt.month
            time_features['month_sin'] = np.sin(2 * np.pi * months / 12)
            time_features['month_cos'] = np.cos(2 * np.pi * months / 12)

        return pd.DataFrame(time_features)

    def construct_features(self, df):
        """
        构造所有特征

        Args:
            df: 原始数据DataFrame

        Returns:
            pd.DataFrame: 包含所有特征的DataFrame
        """
        print("正在构造特征...")

        features_list = []
        self.feature_names = []

        # 1. 价格滞后特征
        price_lags = self.create_lag_features(df, 'price', config.PRICE_LAGS)
        features_list.append(price_lags)
        self.feature_names.extend(price_lags.columns.tolist())

        # 2. 负荷特征（预测值 + 滞后）
        # 预测值（对于训练/验证集，使用真实值代替）
        load_forecast = df['load'].copy()
        features_list.append(pd.DataFrame({'load_forecast': load_forecast}))
        self.feature_names.append('load_forecast')

        # 负荷滞后
        load_lags = self.create_lag_features(df, 'load', config.LOAD_LAGS)
        features_list.append(load_lags)
        self.feature_names.extend(load_lags.columns.tolist())

        # 3. 可再生能源特征（预测值 + 滞后）
        renewable_forecast = df['renewable'].copy()
        features_list.append(pd.DataFrame({'renewable_forecast': renewable_forecast}))
        self.feature_names.append('renewable_forecast')

        # 可再生能源滞后
        renewable_lags = self.create_lag_features(df, 'renewable', config.RENEWABLE_LAGS)
        features_list.append(renewable_lags)
        self.feature_names.extend(renewable_lags.columns.tolist())

        # 4. 时间特征
        time_features = self.create_time_features(df['timestamp'])
        features_list.append(time_features)
        self.feature_names.extend(time_features.columns.tolist())

        # 合并所有特征
        features_df = pd.concat(features_list, axis=1)

        print(f"特征构造完成！")
        print(f"  特征维度: {features_df.shape[1]}")
        print(f"  特征列表: {self.feature_names}")

        return features_df

    def create_samples(self, df, features_df, is_training=True):
        """
        创建训练/预测样本（按天组织）

        Args:
            df: 原始数据DataFrame
            features_df: 特征DataFrame
            is_training: 是否为训练模式

        Returns:
            tuple: (X, y) 或 (X, None)
                X: (n_days, 24, n_features)
                y: (n_days, 24) 或 None
        """
        # 找到第一个没有缺失值的完整日期（lag特征需要足够的历史）
        max_lag = max(config.PRICE_LAGS)
        valid_start_idx = max_lag

        # 从有效起始点开始
        valid_features = features_df.iloc[valid_start_idx:].reset_index(drop=True)
        valid_df = df.iloc[valid_start_idx:].reset_index(drop=True)

        # 检查是否仍有NaN
        if valid_features.isnull().any().any():
            print("警告：特征中仍存在缺失值，使用前向填充处理")
            valid_features = valid_features.fillna(method='ffill').fillna(method='bfill')

        # 按天组织样本
        n_hours = len(valid_features)
        n_days = n_hours // 24

        if n_hours % 24 != 0:
            print(f"警告：数据小时数({n_hours})不是24的整数倍，截断最后{n_hours % 24}小时")
            n_hours = n_days * 24
            valid_features = valid_features.iloc[:n_hours]
            valid_df = valid_df.iloc[:n_hours]

        # 重塑为 (n_days, 24, n_features)
        X = valid_features.values.reshape(n_days, 24, -1)

        # 标签（如果是训练模式）
        y = None
        if is_training:
            y = valid_df['price'].values.reshape(n_days, 24)

        print(f"\n样本构造完成：")
        print(f"  样本数量: {n_days} 天")
        print(f"  X形状: {X.shape}")
        if y is not None:
            print(f"  y形状: {y.shape}")

        return X, y

    def normalize_data(self, X_train, y_train, X_val=None, y_val=None, X_test=None):
        """
        归一化数据（Z-score标准化）

        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            X_test: 测试特征（可选）

        Returns:
            tuple: 归一化后的数据
        """
        print("\n正在归一化数据...")

        # 归一化特征
        if config.NORMALIZE_FEATURES:
            # 重塑为2D进行标准化
            X_train_2d = X_train.reshape(-1, X_train.shape[-1])
            self.scaler_X.fit(X_train_2d)

            X_train = self.scaler_X.transform(X_train_2d).reshape(X_train.shape)

            if X_val is not None:
                X_val_2d = X_val.reshape(-1, X_val.shape[-1])
                X_val = self.scaler_X.transform(X_val_2d).reshape(X_val.shape)

            if X_test is not None:
                X_test_2d = X_test.reshape(-1, X_test.shape[-1])
                X_test = self.scaler_X.transform(X_test_2d).reshape(X_test.shape)

            print("  特征归一化完成")

        # 归一化标签
        if config.NORMALIZE_LABELS and y_train is not None:
            y_train_2d = y_train.reshape(-1, 1)
            self.scaler_y.fit(y_train_2d)

            y_train = self.scaler_y.transform(y_train_2d).reshape(y_train.shape)

            if y_val is not None:
                y_val_2d = y_val.reshape(-1, 1)
                y_val = self.scaler_y.transform(y_val_2d).reshape(y_val.shape)

            print("  标签归一化完成")

        return X_train, y_train, X_val, y_val, X_test

    def inverse_transform_labels(self, y_scaled):
        """
        反归一化标签

        Args:
            y_scaled: 归一化后的标签

        Returns:
            np.ndarray: 原始尺度的标签
        """
        if not config.NORMALIZE_LABELS or self.scaler_y is None:
            return y_scaled

        original_shape = y_scaled.shape
        y_2d = y_scaled.reshape(-1, 1)
        y_original = self.scaler_y.inverse_transform(y_2d)

        return y_original.reshape(original_shape)

    def save_scalers(self, filepath=None):
        """
        保存标准化器

        Args:
            filepath: 保存路径
        """
        if filepath is None:
            filepath = config.get_scaler_save_path()

        scalers = {
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'feature_names': self.feature_names
        }

        with open(filepath, 'wb') as f:
            pickle.dump(scalers, f)

        print(f"\n标准化器已保存: {filepath}")

    def load_scalers(self, filepath=None):
        """
        加载标准化器

        Args:
            filepath: 加载路径
        """
        if filepath is None:
            filepath = config.get_scaler_save_path()

        with open(filepath, 'rb') as f:
            scalers = pickle.load(f)

        self.scaler_X = scalers['scaler_X']
        self.scaler_y = scalers['scaler_y']
        self.feature_names = scalers['feature_names']

        print(f"标准化器已加载: {filepath}")

    def process_prediction_data(self, df, load_forecast, renewable_forecast):
        """
        处理预测数据（2026-03-18）

        Args:
            df: 包含历史数据的DataFrame（需要用于构造lag特征）
            load_forecast: 24小时负荷预测
            renewable_forecast: 24小时可再生能源预测

        Returns:
            np.ndarray: 预测样本 (1, 24, n_features)
        """
        # 确保预测日期在数据中
        pred_date = pd.to_datetime(config.TARGET_DATE)
        pred_mask = df['timestamp'].dt.date == pred_date.date()

        if not pred_mask.any():
            raise ValueError(f"预测日期 {config.TARGET_DATE} 不在数据范围内")

        # 创建预测日的临时DataFrame
        pred_df = df[pred_mask].copy()

        # 替换为预测值
        pred_df['load'] = load_forecast
        pred_df['renewable'] = renewable_forecast

        # 将预测日数据附加到历史数据后面
        extended_df = pd.concat([df[~pred_mask], pred_df], ignore_index=True)
        extended_df = extended_df.sort_values('timestamp').reset_index(drop=True)

        # 构造特征
        features_df = self.construct_features(extended_df)

        # 提取预测日的特征
        pred_features = features_df[pred_mask].values

        # 重塑为 (1, 24, n_features)
        X_pred = pred_features.reshape(1, 24, -1)

        # 归一化
        if config.NORMALIZE_FEATURES and self.scaler_X is not None:
            X_pred_2d = X_pred.reshape(-1, X_pred.shape[-1])
            X_pred = self.scaler_X.transform(X_pred_2d).reshape(X_pred.shape)

        return X_pred


def main():
    """测试特征工程模块"""
    print("=" * 70)
    print(" " * 20 + "特征工程模块测试")
    print("=" * 70)

    # 导入数据处理器
    from data_processing import DataProcessor

    # 加载数据
    processor = DataProcessor()
    processor.load_data()
    train_df, val_df, pred_df = processor.split_data()

    # 创建特征工程器
    engineer = FeatureEngineer()

    # 构造训练集特征
    print("\n处理训练集...")
    train_features = engineer.construct_features(train_df)
    X_train, y_train = engineer.create_samples(train_df, train_features, is_training=True)

    # 构造验证集特征
    print("\n处理验证集...")
    val_features = engineer.construct_features(val_df)
    X_val, y_val = engineer.create_samples(val_df, val_features, is_training=True)

    # 归一化
    X_train, y_train, X_val, y_val, _ = engineer.normalize_data(
        X_train, y_train, X_val, y_val
    )

    # 保存标准化器
    engineer.save_scalers()

    print("\n" + "=" * 70)
    print("特征工程测试完成！")
    print(f"训练集: X{X_train.shape}, y{y_train.shape}")
    print(f"验证集: X{X_val.shape}, y{y_val.shape}")
    print("=" * 70)


if __name__ == "__main__":
    main()
