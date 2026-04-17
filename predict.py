from joblib import load
import pandas as pd

def single_predict_lab(input_file, model_path="temperature_model.joblib", output_file="single_prediction.csv", default_system=None):
    """
    逐个预测TXT文件中的每个Lab值对应的温度，支持指定颜色体系
    :param input_file: 包含多行Lab值的TXT文件路径
    :param model_path: 训练好的模型路径
    :param output_file: 预测结果保存路径
    :param default_system: 默认颜色体系（如果文件中未指定）
    """
    # 加载模型和标准化参数
    try:
        model_data = load(model_path)
        model = model_data['model']
        l_min, l_max = model_data['l_min'], model_data['l_max']
        a_min, a_max = model_data['a_min'], model_data['a_max']
        b_min, b_max = model_data['b_min'], model_data['b_max']
        systems = model_data['systems']  # 获取训练时的所有颜色体系
    except FileNotFoundError:
        raise Exception(f"模型文件未找到，请检查路径：{model_path}")

    # 读取所有Lab值并逐个预测
    predictions = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue  # 跳过空行
            
            # 解析行格式：支持两种格式
            # 格式1: Lab: L,a,b,体系名
            # 格式2: Lab: L,a,b （使用default_system）
            parts = line.replace('Lab: ', '').split(',')
            if len(parts) >= 3:
                try:
                    # 提取L, a, b数值
                    l = float(parts[0].strip())
                    a = float(parts[1].strip())
                    b = float(parts[2].strip())
                    
                    # 提取或使用默认颜色体系
                    if len(parts) >= 4:
                        color_system = parts[3].strip()
                        if not color_system:
                            color_system = default_system
                    else:
                        color_system = default_system
                    
                    if not color_system:
                        raise ValueError("未指定颜色体系且无默认值")
                    
                    if color_system not in systems:
                        print(f"警告：颜色体系 '{color_system}' 在训练集中不存在，使用最接近的体系")
                        # 找到最接近的体系（简化处理，实际可能需要更复杂的匹配逻辑）
                        color_system = min(systems, key=lambda x: abs(float(x[:-1]) - float(color_system[:-1])))
                        print(f"       → 已自动映射到 '{color_system}'")
                    
                    # 标准化单个Lab值
                    l_norm = (l - l_min) / (l_max - l_min)
                    a_norm = (a - a_min) / (a_max - a_min)
                    b_norm = (b - b_min) / (b_max - b_min)
                    
                    # 生成特征向量（包含Lab值和颜色体系的one-hot编码）
                    features = [l_norm, a_norm, b_norm]
                    for system in systems:
                        features.append(1 if system == color_system else 0)
                    
                    # 预测温度
                    temperature = model.predict([features])[0]
                    predicted_temp = round(temperature, 2)
                    
                    predictions.append({
                        'line': line_num,
                        'lab': (l, a, b),
                        'predicted_temp': predicted_temp,
                        'color_system': color_system
                    })
                except ValueError as e:
                    print(f"警告：第{line_num}行解析错误，已跳过：{line} ({str(e)})")
            else:
                print(f"警告：第{line_num}行格式错误，已跳过：{line}")

    if not predictions:
        raise Exception("未找到有效Lab值，请检查文件格式")

    # 按颜色体系分组计算平均温度
    system_groups = pd.DataFrame(predictions).groupby('color_system')
    system_stats = []
    for system, group in system_groups:
        system_avg = round(group['predicted_temp'].mean(), 2)
        system_stats.append({
            'color_system': system,
            'count': len(group),
            'avg_temp': system_avg
        })
    
    # 计算整组Lab值的总平均温度
    overall_avg = round(sum(p['predicted_temp'] for p in predictions) / len(predictions), 2)

    # 输出结果
    print(f"\n===== 共预测 {len(predictions)} 个Lab值 =====")
    for p in predictions[:10]:  # 只显示前10条
        print(f"行号{p['line']}: Lab=({p['lab'][0]:.2f}, {p['lab'][1]:.2f}, {p['lab'][2]:.2f}), 体系={p['color_system']} → 温度={p['predicted_temp']}℃")
    if len(predictions) > 10:
        print(f"... 共 {len(predictions)} 条记录，完整结果已保存至文件")
    
    print("\n===== 按颜色体系统计 =====")
    for stat in system_stats:
        print(f"体系 '{stat['color_system']}': {stat['count']}个样本，平均温度={stat['avg_temp']}℃")
    
    print(f"\n• 整组总平均温度: {overall_avg}℃")

    # 保存结果到CSV文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("行号,L,a,b,颜色体系,预测温度(℃)\n")
        for p in predictions:
            f.write(f"{p['line']},{p['lab'][0]},{p['lab'][1]},{p['lab'][2]},{p['color_system']},{p['predicted_temp']}\n")
        f.write("\n")  # 空行分隔
        f.write("颜色体系,样本数,平均温度(℃)\n")
        for stat in system_stats:
            f.write(f"{stat['color_system']},{stat['count']},{stat['avg_temp']}\n")
        f.write(f"总计,{len(predictions)},{overall_avg}\n")
    
    print(f"• 完整结果已保存至: {output_file}")


if __name__ == "__main__":
    # 【需要手动修改】
    input_file = "E:/大创/py/py/unknown2.txt"  # 输入Lab值文件
    model_path = "E:/大创/py/py/temperature_model.joblib"  # 训练好的模型
    output_file = "E:/大创/py/py/unknown2.csv"  # 结果保存路径
    default_system = "25C"  # 默认颜色体系（如果文件中未指定）

    # 执行预测
    single_predict_lab(input_file, model_path, output_file, default_system)
