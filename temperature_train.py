import pandas as pd
import numpy as np
import glob
import os
from joblib import dump, load
from sklearn.ensemble import RandomForestRegressor

class LabTemperatureModel:
    def __init__(self):
        # 颜色体系与温度区间
        self.color_systems = {
            'blue': (5, 10),
            'pink': (10, 15),
            'yellow': (15, 25),
            'turquoise': (25, 33)
        }
        self.temp_lab_mapping = {}  # 温度→代表性Lab值映射
        self.system_profiles = {}   # 颜色体系的统计特征
        self.feature_names = [      # 11维特征名称（与app.py对齐）
            'L_mean', 'L_median', 'L_std',
            'a_mean', 'a_median', 'a_std',
            'b_mean', 'b_median', 'b_std',
            'warm_pixel_ratio', 'saturation'
        ]

    def load_data(self, data_dir):
        """加载所有文件的像素级Lab数据（提取11维特征所需的原始数据）"""
        print("加载像素级Lab数据...")
        all_pixels = []
        
        for system, (temp_min, temp_max) in self.color_systems.items():
            for temp in range(temp_min, temp_max + 1):
                # 处理重叠温度的特殊命名
                if temp in [10, 15, 25]:  # 边界温度
                    patterns = [
                        (f"{temp}C_*.txt", f"{system}_front"),
                        (f"{temp}C-_*.txt", f"{system}_back")
                    ]
                else:
                    patterns = [(f"{temp}C_*.txt", system)]
                
                # 解析每个文件的所有像素
                for pattern, color_tag in patterns:
                    for file_path in glob.glob(os.path.join(data_dir, pattern)):
                        try:
                            with open(file_path, 'r') as f:
                                # 存储当前文件的所有像素（用于计算11维特征）
                                pixels = []
                                for line in f:
                                    if line.startswith('Lab: '):
                                        lab_str = line.replace('Lab: ', '').strip()
                                        L, a, b = map(float, lab_str.split(','))
                                        pixels.append([L, a, b])
                                
                                # 计算当前文件的11维特征
                                if pixels:
                                    lab_array = np.array(pixels)
                                    # 11维特征计算（与app.py对齐）
                                    l_mean = np.mean(lab_array[:, 0])
                                    l_median = np.median(lab_array[:, 0])
                                    l_std = np.std(lab_array[:, 0])
                                    
                                    a_mean = np.mean(lab_array[:, 1])
                                    a_median = np.median(lab_array[:, 1])
                                    a_std = np.std(lab_array[:, 1])
                                    
                                    b_mean = np.mean(lab_array[:, 2])
                                    b_median = np.median(lab_array[:, 2])
                                    b_std = np.std(lab_array[:, 2])
                                    
                                    warm_pixel_ratio = np.mean(lab_array[:, 2] > 0)
                                    saturation = np.mean(np.sqrt(lab_array[:, 1]**2 + lab_array[:, 2]**2))
                                    
                                    # 记录温度、颜色体系、特征
                                    all_pixels.append([
                                        temp, color_tag,
                                        l_mean, l_median, l_std,
                                        a_mean, a_median, a_std,
                                        b_mean, b_median, b_std,
                                        warm_pixel_ratio, saturation,
                                        os.path.basename(file_path)
                                    ])
                        except Exception as e:
                            print(f"处理 {file_path} 失败: {e}")
        
        # 转换为DataFrame
        self.pixel_data = pd.DataFrame(
            all_pixels,
            columns=[
                'temperature', 'color_tag',
                'L_mean', 'L_median', 'L_std',
                'a_mean', 'a_median', 'a_std',
                'b_mean', 'b_median', 'b_std',
                'warm_pixel_ratio', 'saturation',
                'filename'
            ]
        )
        print(f"成功加载 {len(self.pixel_data)} 个文件的11维特征")
        return self.pixel_data

    def build_representative_features(self):
        """计算每个温度的代表性11维特征（可选，可用于模型验证）"""
        print("计算每个温度的代表性11维特征...")
        grouped = self.pixel_data.groupby(['temperature', 'color_tag']).agg({
            'L_mean': ['mean', 'std'],
            'L_median': ['mean', 'std'],
            'L_std': ['mean', 'std'],
            'a_mean': ['mean', 'std'],
            'a_median': ['mean', 'std'],
            'a_std': ['mean', 'std'],
            'b_mean': ['mean', 'std'],
            'b_median': ['mean', 'std'],
            'b_std': ['mean', 'std'],
            'warm_pixel_ratio': ['mean', 'std'],
            'saturation': ['mean', 'std'],
            'filename': 'nunique'
        }).reset_index()
        
        # 整理列名（示例，可简化）
        grouped.columns = [
            'temperature', 'color_tag',
            'L_mean_mean', 'L_mean_std',
            'L_median_mean', 'L_median_std',
            'L_std_mean', 'L_std_std',
            'a_mean_mean', 'a_mean_std',
            'a_median_mean', 'a_median_std',
            'a_std_mean', 'a_std_std',
            'b_mean_mean', 'b_mean_std',
            'b_median_mean', 'b_median_std',
            'b_std_mean', 'b_std_std',
            'warm_pixel_ratio_mean', 'warm_pixel_ratio_std',
            'saturation_mean', 'saturation_std',
            'file_count'
        ]
        self.representative_features = grouped
        return grouped

    def train_temperature_model(self):
        """训练温度预测模型（使用11维特征）"""
        print("训练温度预测模型（11维特征）...")
        
        # 构建训练数据集（11维特征）
        X = []  # 特征
        y = []  # 目标温度
        
        # 直接使用每个文件的11维特征（更贴近预测逻辑）
        for _, row in self.pixel_data.iterrows():
            features = [
                row['L_mean'], row['L_median'], row['L_std'],
                row['a_mean'], row['a_median'], row['a_std'],
                row['b_mean'], row['b_median'], row['b_std'],
                row['warm_pixel_ratio'], row['saturation']
            ]
            X.append(features)
            y.append(row['temperature'])
        
        # 训练随机森林回归模型
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X, y)
        
        # 评估模型
        train_score = self.model.score(X, y)
        print(f"模型训练完成，训练集R²分数: {train_score:.4f}")

    def save_model(self, path):
        """保存模型（兼容app.py的格式）"""
        # 先计算system_profiles（与app.py预测逻辑对齐）
        # 按颜色体系统计11维特征的分布
        self.system_profiles = {}
        for system in self.color_systems.keys():
            system_data = self.pixel_data[self.pixel_data['color_tag'].str.contains(system)]
            if len(system_data) == 0:
                print(f"警告：颜色体系 {system} 没有匹配的数据！")
                continue
                
            self.system_profiles[system] = {
                'L_mean': system_data['L_mean'].mean(),
                'L_median': system_data['L_median'].mean(),
                'L_std': system_data['L_std'].mean(),
                'a_mean': system_data['a_mean'].mean(),
                'a_median': system_data['a_median'].mean(),
                'a_std': system_data['a_std'].mean(),
                'b_mean': system_data['b_mean'].mean(),
                'b_median': system_data['b_median'].mean(),
                'b_std': system_data['b_std'].mean(),
                'warm_pixel_ratio': system_data['warm_pixel_ratio'].mean(),
                'saturation': system_data['saturation'].mean(),
                'pixel_count': len(system_data)
            }
        
        # 再创建model_data（此时system_profiles已更新）
        model_data = {
            'model': self.model,
            'color_systems': self.color_systems,
            'system_profiles': self.system_profiles,
            'feature_names': self.feature_names
        }
        
        dump(model_data, path)
        print(f"模型已保存到: {path}（包含11维特征的system_profiles）")


if __name__ == "__main__":
    # 配置路径
    data_dir = r"C:\Users\lenovo\Desktop\新建文件夹 (5)\lab"  # Lab文件目录
    model_path = r"C:\Users\lenovo\Desktop\新建文件夹 (5)\py\temperature_model.joblib"  # 模型保存路径

    # 生成模型（11维特征版）
    model_builder = LabTemperatureModel()
    model_builder.load_data(data_dir)           # 加载11维特征数据
    
    # 数据验证
    if len(model_builder.pixel_data) == 0:
        raise ValueError("未加载到任何数据！请检查数据路径和文件格式")
    
    # 检查每个颜色体系是否有数据
    print("\n颜色体系数据统计：")
    for system in model_builder.color_systems.keys():
        system_data = model_builder.pixel_data[
            model_builder.pixel_data['color_tag'].str.contains(system)
        ]
        print(f" - {system}: {len(system_data)} 个样本")
    
    model_builder.train_temperature_model()     # 训练11维特征模型
    model_builder.save_model(model_path)        # 保存兼容模型
    
    # 验证保存的模型
    print("\n验证保存的模型文件:")
    try:
        loaded_data = load(model_path)
        print(" - 模型文件加载成功")
        print(" - 包含的键:", list(loaded_data.keys()))
        
        # 检查model
        if 'model' in loaded_data:
            print(" - 模型类型:", type(loaded_data['model']))
            if hasattr(loaded_data['model'], 'n_features_in_'):
                print(" - 模型期望特征数:", loaded_data['model'].n_features_in_)
        
        # 检查system_profiles
        if 'system_profiles' in loaded_data:
            print(" - 颜色体系配置:")
            for system, profile in loaded_data['system_profiles'].items():
                print(f"   * {system}: {profile['pixel_count']} 个样本")
        
    except Exception as e:
        print(f"验证失败: {e}")
    
    print(f"\n模型已保存到 {model_path}，现在可以运行 app.py 启动网页应用")