from PIL import Image
import numpy as np
from skimage import color
from joblib import load
import pandas as pd

def get_pixel_lab(image_path):
    try:
        img = Image.open(image_path)
        img_rgb = img.convert('RGB')
        
        # 将 PIL 图像转换为 numpy 数组
        img_np = np.array(img_rgb).astype(np.float64) / 255.0
        
        # 转换为 Lab 颜色空间
        img_lab = color.rgb2lab(img_np)
        
        width, height = img.size
        pixels = []
        for y in range(height):
            for x in range(width):
                # 获取 Lab 值
                l, a, b = img_lab[y, x]
                pixels.append((l, a, b))
        return pixels
    except Exception as e:
        print(f"获取像素 Lab 值时出错: {e}")
        return []

def predict_temperature(pixels, model_path="temperature_model.joblib", output_file="prediction.csv", default_system=None):
    """
    预测每个 Lab 值对应的温度，适配多体系模型，需补充颜色体系逻辑
    :param pixels: 包含多个 Lab 值的列表
    :param model_path: 训练好的模型路径
    :param output_file: 预测结果保存路径
    :param default_system: 默认颜色体系，若模型含多体系需指定
    """
    # 加载模型和关键参数
    try:
        model_data = load(model_path)
        model = model_data['model']
        l_min, l_max = model_data['l_min'], model_data['l_max']
        a_min, a_max = model_data['a_min'], model_data['a_max']
        b_min, b_max = model_data['b_min'], model_data['b_max']
        systems = model_data.get('systems', [])  # 取出训练时的颜色体系列表
    except FileNotFoundError:
        raise Exception(f"模型文件未找到，请检查路径：{model_path}")
    
    # 若模型含多体系，需补充颜色体系逻辑（这里假设需外部传入或有默认体系）
    # 若训练时用了颜色体系 one - hot 编码，预测也得构造对应特征
    if systems and not default_system:
        raise ValueError("模型含多颜色体系信息，但未指定 default_system，请补充默认颜色体系！")
    
    predictions = []
    for line_num, (l, a, b) in enumerate(pixels, 1):
        # 标准化 Lab 值
        l_norm = (l - l_min) / (l_max - l_min)
        a_norm = (a - a_min) / (a_max - a_min)
        b_norm = (b - b_min) / (b_max - b_min)
        
        # 构造特征：若有颜色体系，需拼接 one - hot 编码
        if systems:
            features = [l_norm, a_norm, b_norm]
            # 生成颜色体系 one - hot 编码
            for sys in systems:
                features.append(1 if sys == default_system else 0)
        else:
            features = [l_norm, a_norm, b_norm]  # 兼容单体系模型
        
        # 预测温度
        temperature = model.predict([features])[0]
        predicted_temp = round(temperature, 2)
        
        predictions.append({
            'line': line_num,
            'lab': (l, a, b),
            'predicted_temp': predicted_temp,
            'color_system': default_system  # 记录使用的颜色体系
        })

    if not predictions:
        raise Exception("未找到有效 Lab 值，请检查文件格式")

    # 统计：按颜色体系（若有）和整体平均
    if systems:
        df = pd.DataFrame(predictions)
        system_avg = df.groupby('color_system')['predicted_temp'].mean().round(2)
        overall_avg = df['predicted_temp'].mean().round(2)
    else:
        overall_avg = round(sum(p['predicted_temp'] for p in predictions) / len(predictions), 2)
        system_avg = None

    # 输出结果
    print(f"\n===== 共预测 {len(predictions)} 个 Lab 值 =====")
    for p in predictions[:10]:
        print(f"行号{p['line']}: Lab=({p['lab'][0]:.2f}, {p['lab'][1]:.2f}, {p['lab'][2]:.2f}) → 温度={p['predicted_temp']}℃ （体系：{p.get('color_system', '无')}）")
    if len(predictions) > 10:
        print(f"... 共 {len(predictions)} 条记录，完整结果已保存至文件")
    
    if systems:
        print(f"\n• 各颜色体系平均温度：")
        for sys, avg in system_avg.items():
            print(f"  体系 {sys}：{avg:.2f}℃")
        print(f"• 整组总平均温度: {overall_avg}℃")
    else:
        print(f"\n• 整组平均温度: {overall_avg}℃")

    # 保存结果到文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("行号,L,a,b,预测温度(℃),颜色体系\n")
        for p in predictions:
            f.write(f"{p['line']},{p['lab'][0]},{p['lab'][1]},{p['lab'][2]},{p['predicted_temp']},{p.get('color_system', '')}\n")
        if systems:
            f.write("\n颜色体系,平均温度(℃)\n")
            for sys, avg in system_avg.items():
                f.write(f"{sys},{avg}\n")
            f.write(f"总平均,{overall_avg}\n")
        else:
            f.write(f"平均温度,{overall_avg}\n")
    print(f"• 完整结果已保存至: {output_file}")

if __name__ == "__main__":
    # 【需要手动修改】
    image_path = r"C:\Users\lenovo\Desktop\新建文件夹 (5)\图像\33C.jpg"  # 图片路径
    model_path = "C:/Users/lenovo/Desktop/新建文件夹 (5)/temperature_model4.joblib"  # 训练好的模型
    output_file = "C:/Users/lenovo/Desktop/新建文件夹 (5)/predict/prediction.csv"  # 结果保存路径
    default_system = "33C"  # 需与模型训练时的颜色体系匹配，若多体系需指定对应体系

    # 获取像素 Lab 值
    pixels = get_pixel_lab(image_path)
    
    if pixels:
        # 执行预测，传入默认颜色体系（模型含多体系时必须指定）
        predict_temperature(pixels, model_path, output_file, default_system)
    else:
        print("未获取到像素数据，请检查图片路径是否正确")