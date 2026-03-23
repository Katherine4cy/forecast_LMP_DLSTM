"""
历史数据生成模块

生成2025-01-01到2026-03-18的逐小时电力系统数据，包括：
- 电价 (LMP): 带有日周期、周周期、季节性和随机波动
- 负荷 (Load): 带有明显的日内峰谷和季节性变化
- 风电出力 (Wind): 随机波动较大，夜间较高
- 光伏出力 (Solar): 白天有明显的单峰分布

数据特征基于真实电力系统的统计规律生成。
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os


class PowerSystemDataGenerator:
    """电力系统数据生成器

    生成符合真实分布特征的历史数据，用于DLMP预测模型训练。
    """

    def __init__(self, start_date='2025-01-01', end_date='2026-03-18', seed=42):
        """
        初始化数据生成器

        Args:
            start_date: 开始日期
            end_date: 结束日期
            seed: 随机种子
        """
        self.start_date = pd.to_datetime(start_date)
        self.end_date = pd.to_datetime(end_date)
        self.seed = seed
        np.random.seed(seed)

        # 生成时间序列
        self.timestamps = pd.date_range(
            start=self.start_date,
            end=self.end_date + timedelta(hours=23),  # 包含最后一天的24小时
            freq='h'
        )
        self.n_hours = len(self.timestamps)

        print(f"数据生成器初始化完成")
        print(f"时间范围: {self.start_date} ~ {self.end_date}")
        print(f"总小时数: {self.n_hours}")

    def generate_price(self):
        """
        生成电价数据 ($/MWh)

        电价特征：
        - 基准价格: 40-60 $/MWh
        - 日内峰谷: 早高峰(7-9h)和晚高峰(18-21h)价格较高
        - 周周期: 工作日价格高于周末
        - 季节性: 夏季(制冷)和冬季(供暖)价格较高
        - 随机波动: 约10-20%的波动
        """
        price = np.zeros(self.n_hours)

        for i, ts in enumerate(self.timestamps):
            hour = ts.hour
            day_of_week = ts.dayofweek  # 0=Monday, 6=Sunday
            month = ts.month
            day_of_year = ts.dayofyear

            # 1. 基准价格
            base_price = 48.0

            # 2. 日内模式（双峰：早高峰+晚高峰）
            if 7 <= hour <= 9:  # 早高峰
                daily_factor = 1.25
            elif 18 <= hour <= 21:  # 晚高峰
                daily_factor = 1.35
            elif 0 <= hour <= 5:  # 深夜低谷
                daily_factor = 0.70
            elif 12 <= hour <= 14:  # 午间次峰
                daily_factor = 1.10
            else:
                daily_factor = 1.0

            # 3. 周周期（工作日vs周末）
            if day_of_week < 5:  # 工作日
                weekly_factor = 1.08
            else:  # 周末
                weekly_factor = 0.92

            # 4. 季节性（夏季和冬季电价高）
            # 使用余弦函数模拟季节性，夏季(6-8月)和冬季(12-2月)价格较高
            season_factor = 1.0 + 0.15 * np.cos(2 * np.pi * (month - 1) / 12)

            # 5. 长期趋势（模拟轻微的价格上涨）
            trend_factor = 1.0 + 0.0001 * day_of_year

            # 6. 随机波动（正态分布）
            noise = np.random.normal(1.0, 0.08)  # 8%的随机波动

            # 综合所有因素
            price[i] = base_price * daily_factor * weekly_factor * season_factor * trend_factor * noise

            # 添加偶发性的价格峰值（模拟供需紧张时刻）
            if np.random.random() < 0.02:  # 2%的概率出现峰值
                price[i] *= np.random.uniform(1.3, 1.8)

        # 确保价格非负且在合理范围内
        price = np.clip(price, 15, 150)

        return price

    def generate_load(self):
        """
        生成负荷数据 (MW)

        负荷特征：
        - 基准负荷: 800-1200 MW
        - 日内峰谷: 明显的早晚双峰
        - 周周期: 工作日负荷高于周末
        - 季节性: 夏季和冬季负荷较高
        """
        load = np.zeros(self.n_hours)

        for i, ts in enumerate(self.timestamps):
            hour = ts.hour
            day_of_week = ts.dayofweek
            month = ts.month

            # 1. 基准负荷
            base_load = 1000.0

            # 2. 日内模式（早晚双峰）
            # 使用高斯混合模型模拟双峰
            morning_peak = 0.15 * np.exp(-((hour - 8) ** 2) / (2 * 1.5 ** 2))
            evening_peak = 0.20 * np.exp(-((hour - 19) ** 2) / (2 * 2.0 ** 2))
            night_valley = -0.25 if 0 <= hour <= 5 else 0
            daily_factor = 1.0 + morning_peak + evening_peak + night_valley

            # 3. 周周期
            if day_of_week < 5:  # 工作日
                weekly_factor = 1.12
            else:  # 周末
                weekly_factor = 0.88

            # 4. 季节性（夏季制冷+冬季供暖）
            if month in [6, 7, 8]:  # 夏季
                season_factor = 1.25
            elif month in [12, 1, 2]:  # 冬季
                season_factor = 1.20
            elif month in [4, 5, 9, 10]:  # 春秋
                season_factor = 0.95
            else:
                season_factor = 1.0

            # 5. 随机波动
            noise = np.random.normal(1.0, 0.05)  # 5%波动

            load[i] = base_load * daily_factor * weekly_factor * season_factor * noise

        # 确保负荷在合理范围内
        load = np.clip(load, 400, 2000)

        return load

    def generate_wind(self):
        """
        生成风电出力 (MW)

        风电特征：
        - 平均出力: 100-200 MW（约占负荷的10-15%）
        - 随机性强: 波动较大
        - 夜间出力通常较高（风速大）
        - 季节性: 冬春季风力较强
        """
        wind = np.zeros(self.n_hours)

        for i, ts in enumerate(self.timestamps):
            hour = ts.hour
            month = ts.month

            # 1. 基准出力
            base_wind = 150.0

            # 2. 日内模式（夜间风力较强）
            if 0 <= hour <= 6:
                daily_factor = 1.3
            elif 12 <= hour <= 16:
                daily_factor = 0.8
            else:
                daily_factor = 1.0

            # 3. 季节性（冬春季风力强）
            if month in [12, 1, 2, 3]:  # 冬春
                season_factor = 1.35
            elif month in [6, 7, 8]:  # 夏季
                season_factor = 0.70
            else:
                season_factor = 1.0

            # 4. 强随机性（风力的波动性很大）
            noise = np.random.lognormal(0, 0.5)  # 对数正态分布模拟风力随机性

            wind[i] = base_wind * daily_factor * season_factor * noise

            # 添加风力骤变（模拟风力突然增强或减弱）
            if i > 0 and np.random.random() < 0.05:  # 5%概率发生突变
                wind[i] = wind[i-1] * np.random.uniform(0.3, 2.0)

        # 风电出力不能超过装机容量（假设300MW）
        wind = np.clip(wind, 0, 300)

        return wind

    def generate_solar(self):
        """
        生成光伏出力 (MW)

        光伏特征：
        - 仅白天有出力（日出到日落）
        - 中午前后达到峰值
        - 晚上和夜间为0
        - 季节性: 夏季出力高，冬季出力低
        - 受天气影响大（云层遮挡）
        """
        solar = np.zeros(self.n_hours)

        for i, ts in enumerate(self.timestamps):
            hour = ts.hour
            month = ts.month
            day_of_year = ts.dayofyear

            # 1. 基准出力
            base_solar = 180.0

            # 2. 日内模式（高斯分布，中午12点为峰值）
            if 6 <= hour <= 18:  # 白天有太阳
                # 高斯分布，峰值在12点
                daily_factor = np.exp(-((hour - 12) ** 2) / (2 * 3.5 ** 2))
            else:  # 夜间无光照
                daily_factor = 0

            # 3. 季节性（日照时长和强度）
            # 使用余弦函数模拟，夏季最高，冬季最低
            season_factor = 0.7 + 0.4 * np.cos(2 * np.pi * (day_of_year - 172) / 365)  # 夏至日为峰值

            # 4. 天气因素（云层遮挡）
            # 模拟晴天、多云、阴天
            weather_random = np.random.random()
            if weather_random < 0.6:  # 60%晴天
                weather_factor = np.random.uniform(0.9, 1.0)
            elif weather_random < 0.85:  # 25%多云
                weather_factor = np.random.uniform(0.5, 0.8)
            else:  # 15%阴天
                weather_factor = np.random.uniform(0.1, 0.4)

            solar[i] = base_solar * daily_factor * season_factor * weather_factor

        # 光伏出力不能超过装机容量（假设250MW）
        solar = np.clip(solar, 0, 250)

        return solar

    def generate_temperature(self):
        """
        生成温度数据 (°C)

        温度特征：
        - 基准温度: 15-25°C
        - 日内波动: 白天温度高，夜间温度低
        - 季节性: 夏季高温，冬季低温
        - 随机波动: 天气变化
        """
        temperature = np.zeros(self.n_hours)

        for i, ts in enumerate(self.timestamps):
            hour = ts.hour
            month = ts.month
            day_of_year = ts.dayofyear

            # 1. 基准温度
            base_temp = 18.0

            # 2. 日内波动（下午2点最热，凌晨5点最冷）
            daily_variation = 6.0 * np.sin(2 * np.pi * (hour - 5) / 24)

            # 3. 季节性（余弦函数，夏季最热，冬季最冷）
            # 7月21日（day 202）为最热，1月21日为最冷
            seasonal_variation = 12.0 * np.cos(2 * np.pi * (day_of_year - 202) / 365)

            # 4. 随机天气波动
            weather_noise = np.random.normal(0, 2.0)

            temperature[i] = base_temp + daily_variation + seasonal_variation + weather_noise

        # 确保温度在合理范围内
        temperature = np.clip(temperature, -5, 40)

        return temperature

    def generate_all_data(self):
        """
        生成所有数据并返回DataFrame

        Returns:
            pd.DataFrame: 包含所有生成数据的DataFrame
        """
        print("\n开始生成数据...")

        # 生成各类数据
        price = self.generate_price()
        load = self.generate_load()
        wind = self.generate_wind()
        solar = self.generate_solar()
        temperature = self.generate_temperature()

        # 计算总可再生能源出力
        renewable = wind + solar

        # 创建DataFrame
        df = pd.DataFrame({
            'timestamp': self.timestamps,
            'date': self.timestamps.date,
            'hour': self.timestamps.hour,
            'day_of_week': self.timestamps.dayofweek,
            'month': self.timestamps.month,
            'price': price,
            'load': load,
            'wind': wind,
            'solar': solar,
            'renewable': renewable,
            'temperature': temperature
        })

        # 添加数据质量检查
        print("\n数据生成完成！统计信息：")
        print("=" * 60)
        print(f"{'指标':<15} {'最小值':>10} {'最大值':>10} {'平均值':>10} {'标准差':>10}")
        print("=" * 60)

        for col in ['price', 'load', 'wind', 'solar', 'renewable', 'temperature']:
            print(f"{col:<15} {df[col].min():>10.2f} {df[col].max():>10.2f} "
                  f"{df[col].mean():>10.2f} {df[col].std():>10.2f}")

        print("=" * 60)

        return df

    def save_data(self, df, filename='historical_data.csv'):
        """
        保存数据到CSV文件

        Args:
            df: 数据DataFrame
            filename: 保存的文件名
        """
        # 确保data_input目录存在
        save_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(save_dir, filename)

        # 保存数据
        df.to_csv(filepath, index=False)
        print(f"\n数据已保存到: {filepath}")
        print(f"文件大小: {os.path.getsize(filepath) / 1024:.2f} KB")

        return filepath


def main():
    """主函数：生成并保存历史数据"""

    print("=" * 70)
    print(" " * 15 + "电力系统历史数据生成器")
    print("=" * 70)

    # 创建数据生成器
    generator = PowerSystemDataGenerator(
        start_date='2025-01-01',
        end_date='2026-03-18',
        seed=42
    )

    # 生成数据
    df = generator.generate_all_data()

    # 保存数据
    filepath = generator.save_data(df, filename='rslt_v1_input_data.csv')

    # 显示前几行数据
    print("\n数据预览（前5行）：")
    print(df.head())

    print("\n数据预览（最后5行）：")
    print(df.tail())

    print("\n" + "=" * 70)
    print("数据生成完成！可以开始训练模型了")
    print("=" * 70)

    return df


if __name__ == "__main__":
    df = main()
