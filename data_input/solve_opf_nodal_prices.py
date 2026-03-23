"""
节点电价求解模块 - Lossless Network with Congestion Price Conservation

基于经济模型计算IEEE 30节点系统的节点边际电价(LMP)

关键假设：
1. **无损耗网络**：网络传输无损耗，损耗价格分量 = 0
2. **阻塞价格守恒**：∑(P_i × λ_congestion_i) = 0
   其中 P_i = 节点净注入功率（发电为正，负荷为负）

LMP理论：
LMP = 能量价格 + 阻塞价格 + 损耗价格
    = 能量价格 + 阻塞价格 + 0  (无损耗网络)

计算方法：
1. 能量价格：所有节点统一的系统边际成本
2. 阻塞价格：基于节点位置和功率注入的阻塞影子价格，满足加权守恒
3. 损耗价格：0（无损耗网络假设）
"""

import numpy as np
import pandas as pd
from datetime import datetime
import os
from tqdm import tqdm


class NodalLMPCalculator:
    """节点电价计算器 - 无损耗网络"""

    def __init__(self):
        """初始化计算器"""
        self.n_bus = 30

        # IEEE 30节点标准负荷分布（p.u.，总和=1）
        self.load_distribution = self._get_load_distribution()

        # IEEE 30发电机分布（6台发电机在节点1,2,5,8,11,13）
        self.gen_buses = [0, 1, 4, 7, 10, 12]  # 0-indexed: bus 1,2,5,8,11,13

        # 发电机容量分配比例（基于IEEE 30标准容量）
        # Bus 1,2,5,8,11,13的容量为：80,80,50,55,30,40 MW
        total_gen_capacity = 80 + 80 + 50 + 55 + 30 + 40
        self.gen_distribution = np.zeros(30)
        self.gen_distribution[0] = 80 / total_gen_capacity   # Bus 1: 24.0%
        self.gen_distribution[1] = 80 / total_gen_capacity   # Bus 2: 24.0%
        self.gen_distribution[4] = 50 / total_gen_capacity   # Bus 5: 15.0%
        self.gen_distribution[7] = 55 / total_gen_capacity   # Bus 8: 16.4%
        self.gen_distribution[10] = 30 / total_gen_capacity  # Bus 11: 9.0%
        self.gen_distribution[12] = 40 / total_gen_capacity  # Bus 13: 12.0%

        # 节点阻塞易发性基础因子（基于拓扑和容量）
        self.congestion_base_factors = self._get_congestion_base_factors()

        # 发电成本参数
        self.gen_cost_base = 40.0  # 基础发电成本 $/MWh
        self.gen_cost_wind = 15.0   # 风电成本 $/MWh
        self.gen_cost_solar = 10.0  # 光伏成本 $/MWh

        print("节点电价计算器初始化完成（无损耗网络）")
        print(f"节点数: {self.n_bus}")
        print(f"发电节点: {[i+1 for i in self.gen_buses]}")

    def _get_load_distribution(self):
        """IEEE 30节点标准负荷分布（归一化权重）"""
        # 基于IEEE 30 bus test case的标准负荷分布
        loads = np.zeros(30)
        load_data = {
            2: 21.7, 3: 2.4, 4: 7.6, 5: 94.2, 7: 22.8, 8: 30.0,
            10: 5.8, 14: 6.2, 15: 8.2, 16: 3.5, 17: 9.0, 18: 3.2,
            19: 9.5, 20: 2.2, 21: 17.5, 23: 3.2, 24: 8.7, 26: 3.5,
            28: 2.0, 29: 2.4, 30: 10.6
        }
        for bus, load_mw in load_data.items():
            loads[bus-1] = load_mw  # 转换为0-indexed

        # 归一化（总和=1）
        total_load = loads.sum()
        if total_load > 0:
            loads = loads / total_load

        return loads

    def _get_congestion_base_factors(self):
        """节点阻塞易发性基础因子"""
        # 基于网络拓扑和负荷分布设计
        # 远端高负荷节点更容易发生阻塞
        factors = np.zeros(30)

        # 发电节点通常阻塞因子为负（发电过剩，输不出去）
        factors[0] = -0.8   # Bus 1
        factors[1] = -0.6   # Bus 2
        factors[4] = -0.4   # Bus 5
        factors[7] = -0.5   # Bus 8
        factors[10] = -0.3  # Bus 11
        factors[12] = -0.4  # Bus 13

        # 负荷节点阻塞因子为正（负荷需求，送不进来）
        # 根据负荷大小和网络位置设置
        factors[2] = 0.2    # Bus 3 (轻负荷)
        factors[3] = 0.3    # Bus 4 (中等负荷)
        factors[6] = 0.5    # Bus 7 (中等负荷)
        factors[9] = 0.3    # Bus 10
        factors[13] = 0.4   # Bus 14
        factors[14] = 0.6   # Bus 15
        factors[19] = 0.7   # Bus 20 (远端)
        factors[22] = 0.5   # Bus 23
        factors[23] = 0.6   # Bus 24
        factors[29] = 0.8   # Bus 30 (最远端，高阻塞易发性)

        # 其他节点设置较小的正因子
        for i in range(30):
            if factors[i] == 0:
                factors[i] = 0.2 * self.load_distribution[i]

        return factors

    def calculate_nodal_lmp(self, total_load, wind_power, solar_power, temperature, hour):
        """
        计算单个时刻的节点LMP（无损耗网络）

        Args:
            total_load: 系统总负荷 (MW)
            wind_power: 风电出力 (MW)
            solar_power: 光伏出力 (MW)
            temperature: 温度 (°C)
            hour: 小时 (0-23)

        Returns:
            dict: 包含各节点LMP及其分量的字典
        """
        # ========== 第1步：计算系统统一能量价格 ==========
        base_energy_price = self.gen_cost_base

        # 可再生能源比例影响（可再生能源越多，价格越低）
        renewable_total = wind_power + solar_power
        renewable_ratio = renewable_total / max(total_load, 1)
        renewable_discount = renewable_ratio * 20.0

        # 负荷水平影响（负荷越高，价格越高）
        load_factor = total_load / 1200.0  # 归一化
        if load_factor > 0.9:  # 高负荷
            load_premium = (load_factor - 0.9) * 100
        elif load_factor > 0.7:  # 中负荷
            load_premium = (load_factor - 0.7) * 50
        else:  # 低负荷
            load_premium = 0

        # 温度影响（极端温度增加负荷和价格）
        temp_deviation = abs(temperature - 20)
        temp_premium = temp_deviation * 0.8

        # 时段影响（峰谷时段）
        time_premium = 0
        if 7 <= hour <= 9:  # 早高峰
            time_premium = 12
        elif 18 <= hour <= 21:  # 晚高峰
            time_premium = 15
        elif 0 <= hour <= 5:  # 深夜谷时
            time_premium = -8
        elif 12 <= hour <= 14:  # 午间次峰
            time_premium = 5

        # 系统统一能量价格（所有节点相同）
        system_energy_price = (base_energy_price - renewable_discount +
                              load_premium + temp_premium + time_premium)
        system_energy_price = max(15, system_energy_price)  # 最低价格15

        # ========== 第2步：计算各节点净注入功率 P_i ==========
        # P_i = 发电_i - 负荷_i
        # 发电为正，负荷为负

        # 计算总发电（假设发电=负荷，电力平衡）
        total_generation = total_load

        # 分配发电到各发电节点
        node_generation = total_generation * self.gen_distribution

        # 分配负荷到各负荷节点
        node_load = total_load * self.load_distribution

        # 净注入功率
        net_injection = node_generation - node_load  # P_i

        # ========== 第3步：计算阻塞价格（满足守恒条件）==========
        # 参考阻塞价格：基于阻塞易发性因子和负荷水平
        lambda_ref = self.congestion_base_factors * load_factor * 12.0

        # 计算加权和：S = ∑(P_i × λ_ref_i)
        weighted_sum = np.sum(net_injection * lambda_ref)

        # 调整阻塞价格，使加权和=0
        # 使用最小二乘法调整：λ_i = λ_ref_i - adjustment_i
        # 其中 adjustment_i = (S / ∑P_i^2) × P_i
        sum_p_squared = np.sum(net_injection ** 2)
        if sum_p_squared > 1e-6:  # 避免除零
            adjustment = (weighted_sum / sum_p_squared) * net_injection
            congestion_prices = lambda_ref - adjustment
        else:
            congestion_prices = lambda_ref

        # 验证守恒（调试用）
        final_weighted_sum = np.sum(net_injection * congestion_prices)

        # ========== 第4步：组装各分量 ==========
        # 能量价格（所有节点统一）
        energy_prices = np.full(self.n_bus, system_energy_price)

        # 损耗价格（无损耗网络：全部为0）
        loss_prices = np.zeros(self.n_bus)

        # 节点LMP = 能量价格 + 阻塞价格 + 损耗价格
        lmp_nodes = energy_prices + congestion_prices + loss_prices

        # 确保LMP在合理范围内
        lmp_nodes = np.clip(lmp_nodes, 10, 200)

        # 同时确保分量在合理范围内
        energy_prices = np.clip(energy_prices, 10, 150)
        congestion_prices = np.clip(congestion_prices, -30, 30)  # 允许负值

        return {
            'success': True,
            'lmp': lmp_nodes,
            'energy_price': energy_prices,
            'congestion_price': congestion_prices,
            'loss_price': loss_prices,
            'net_injection': net_injection,
            'weighted_congestion_sum': final_weighted_sum,  # 验证值（应该≈0）
            'avg_lmp': np.mean(lmp_nodes),
            'max_lmp': np.max(lmp_nodes),
            'min_lmp': np.min(lmp_nodes),
            'system_energy_price': system_energy_price
        }

    def calculate_historical_lmp(self, input_data_file='rslt_v1_input_data.csv'):
        """计算历史时段的节点电价"""
        print("\n" + "="*70)
        print(" "*10 + "节点电价历史数据计算（无损耗网络）")
        print("="*70)

        # 读取输入数据
        print(f"\n正在读取输入数据: {input_data_file}")
        df = pd.read_csv(input_data_file)
        print(f"数据加载完成！共 {len(df)} 条记录")

        # 初始化结果存储
        n_hours = len(df)
        results = {
            'timestamp': df['timestamp'].values,
            'hour': df['hour'].values,
            'day_of_week': df['day_of_week'].values,
            'month': df['month'].values,
        }

        # 为每个节点创建LMP及其分量列
        for bus_id in range(self.n_bus):
            results[f'energy_price_bus_{bus_id+1}'] = np.zeros(n_hours)
            results[f'congestion_price_bus_{bus_id+1}'] = np.zeros(n_hours)
            results[f'loss_price_bus_{bus_id+1}'] = np.zeros(n_hours)
            results[f'lmp_bus_{bus_id+1}'] = np.zeros(n_hours)

        # 添加统计信息列
        results['avg_lmp'] = np.zeros(n_hours)
        results['max_lmp'] = np.zeros(n_hours)
        results['min_lmp'] = np.zeros(n_hours)
        results['system_energy_price'] = np.zeros(n_hours)
        results['weighted_congestion_sum'] = np.zeros(n_hours)  # 验证阻塞价格守恒

        # 逐小时计算LMP
        print("\n开始计算节点电价...")

        for i in tqdm(range(n_hours), desc="计算进度"):
            row = df.iloc[i]

            # 计算当前时刻的LMP
            result = self.calculate_nodal_lmp(
                total_load=row['load'],
                wind_power=row['wind'],
                solar_power=row['solar'],
                temperature=row['temperature'],
                hour=int(row['hour'])
            )

            # 保存节点LMP及其分量
            for bus_id in range(self.n_bus):
                results[f'energy_price_bus_{bus_id+1}'][i] = result['energy_price'][bus_id]
                results[f'congestion_price_bus_{bus_id+1}'][i] = result['congestion_price'][bus_id]
                results[f'loss_price_bus_{bus_id+1}'][i] = result['loss_price'][bus_id]
                results[f'lmp_bus_{bus_id+1}'][i] = result['lmp'][bus_id]

            # 保存统计信息
            results['avg_lmp'][i] = result['avg_lmp']
            results['max_lmp'][i] = result['max_lmp']
            results['min_lmp'][i] = result['min_lmp']
            results['system_energy_price'][i] = result['system_energy_price']
            results['weighted_congestion_sum'][i] = result['weighted_congestion_sum']

        print(f"\n计算完成！")

        # 转换为DataFrame
        result_df = pd.DataFrame(results)

        # ========== 验证阻塞价格守恒定律 ==========
        print("\n" + "="*70)
        print("阻塞价格守恒验证")
        print("="*70)
        print("理论：加权阻塞价格之和 ∑(P_i × λ_congestion_i) = 0")
        print(f"      其中 P_i = 节点净注入功率（发电-负荷）")
        print("")

        weighted_sum_stats = result_df['weighted_congestion_sum'].describe()
        print(f"加权阻塞价格之和统计：")
        print(f"  最小值: {weighted_sum_stats['min']:>12.6f} $/MWh")
        print(f"  最大值: {weighted_sum_stats['max']:>12.6f} $/MWh")
        print(f"  平均值: {weighted_sum_stats['mean']:>12.6f} $/MWh")
        print(f"  标准差: {weighted_sum_stats['std']:>12.6f} $/MWh")

        if abs(weighted_sum_stats['mean']) < 1e-3:
            print("\n守恒验证：通过（平均值≈0）")
        else:
            print(f"\n守恒验证：警告（平均值={weighted_sum_stats['mean']:.6f}，应接近0）")

        print("="*70)

        # ========== 打印统计信息 ==========
        print("\n节点电价统计信息:")
        print("="*70)
        print(f"{'指标':<20} {'最小值':>12} {'最大值':>12} {'平均值':>12} {'标准差':>12}")
        print("="*70)

        # 关键节点统计
        key_buses = [1, 2, 5, 8, 11, 13, 20, 30]
        for bus_id in key_buses:
            col_name = f'lmp_bus_{bus_id}'
            print(f"{col_name:<20} {result_df[col_name].min():>12.2f} "
                  f"{result_df[col_name].max():>12.2f} "
                  f"{result_df[col_name].mean():>12.2f} "
                  f"{result_df[col_name].std():>12.2f}")

        print("="*70)
        print(f"{'系统平均LMP':<20} {result_df['avg_lmp'].min():>12.2f} "
              f"{result_df['avg_lmp'].max():>12.2f} "
              f"{result_df['avg_lmp'].mean():>12.2f} "
              f"{result_df['avg_lmp'].std():>12.2f}")
        print("="*70)

        # 节点间价格差异统计
        lmp_std_across_nodes = []
        for i in range(n_hours):
            node_lmps = [result_df.iloc[i][f'lmp_bus_{j+1}'] for j in range(self.n_bus)]
            lmp_std_across_nodes.append(np.std(node_lmps))

        print(f"\n节点间价格差异 (标准差): ")
        print(f"  最小: {min(lmp_std_across_nodes):.2f} $/MWh")
        print(f"  最大: {max(lmp_std_across_nodes):.2f} $/MWh")
        print(f"  平均: {np.mean(lmp_std_across_nodes):.2f} $/MWh")

        # ========== LMP分量统计 ==========
        print(f"\n【发电节点LMP分量统计】")
        print("="*70)
        for bus_id in [1, 2, 5, 8, 11, 13]:  # 发电节点
            print(f"\nBus {bus_id} (发电节点):")
            print(f"  能量价格: {result_df[f'energy_price_bus_{bus_id}'].mean():>8.2f} $/MWh")
            print(f"  阻塞价格: {result_df[f'congestion_price_bus_{bus_id}'].mean():>8.2f} $/MWh (应为负)")
            print(f"  损耗价格: {result_df[f'loss_price_bus_{bus_id}'].mean():>8.2f} $/MWh (无损耗=0)")
            print(f"  总LMP:    {result_df[f'lmp_bus_{bus_id}'].mean():>8.2f} $/MWh")

        print(f"\n【负荷节点LMP分量统计（示例）】")
        print("="*70)
        for bus_id in [7, 20, 30]:  # 负荷节点示例
            print(f"\nBus {bus_id} (负荷节点):")
            print(f"  能量价格: {result_df[f'energy_price_bus_{bus_id}'].mean():>8.2f} $/MWh")
            print(f"  阻塞价格: {result_df[f'congestion_price_bus_{bus_id}'].mean():>8.2f} $/MWh (应为正)")
            print(f"  损耗价格: {result_df[f'loss_price_bus_{bus_id}'].mean():>8.2f} $/MWh (无损耗=0)")
            print(f"  总LMP:    {result_df[f'lmp_bus_{bus_id}'].mean():>8.2f} $/MWh")

        print("="*70)

        return result_df

    def save_results(self, result_df, output_file='rslt_v1_nodal_lmp.csv'):
        """保存节点电价结果"""
        save_dir = os.path.dirname(os.path.abspath(__file__))
        filepath = os.path.join(save_dir, output_file)

        result_df.to_csv(filepath, index=False)
        file_size_kb = os.path.getsize(filepath) / 1024

        print(f"\n节点电价数据已保存到: {filepath}")
        print(f"文件大小: {file_size_kb:.2f} KB")
        print(f"数据维度: {result_df.shape}")

        return filepath


def main():
    """主函数"""
    print("\n" + "="*70)
    print(" "*8 + "IEEE 30节点系统 - 节点电价历史数据生成")
    print(" "*15 + "（无损耗网络模型）")
    print("="*70)

    print("\n模型设定:")
    print("  1. 无损耗网络假设：损耗价格 = 0")
    print("  2. LMP = 能量价格 + 阻塞价格")
    print("  3. 阻塞价格守恒：∑(P_i × λ_congestion_i) = 0")
    print("")
    print("  输出数据包含:")
    print("    - energy_price_bus_X: 统一能量价格（所有节点相同）")
    print("    - congestion_price_bus_X: 阻塞价格（发电节点为负，负荷节点为正）")
    print("    - loss_price_bus_X: 损耗价格（无损耗网络=0）")
    print("    - lmp_bus_X: 节点总LMP（能量价格+阻塞价格）")
    print("")
    print("  考虑因素:")
    print("    - 负荷水平、可再生能源比例、温度、时段")
    print("    - 节点净注入功率、阻塞易发性因子")
    print("    - 阻塞价格满足加权守恒定律")

    # 创建计算器
    calculator = NodalLMPCalculator()

    # 计算历史节点电价
    result_df = calculator.calculate_historical_lmp('rslt_v1_input_data.csv')

    # 保存结果
    filepath = calculator.save_results(result_df, 'rslt_v1_nodal_lmp.csv')

    # 显示数据预览
    print("\n数据预览（前5行，前8列）：")
    print(result_df.iloc[:5, :8])

    print("\n数据预览（后5行，前8列）：")
    print(result_df.iloc[-5:, :8])

    print("\n" + "="*70)
    print("节点电价计算完成！")
    print("="*70)

    return result_df


if __name__ == "__main__":
    df = main()
