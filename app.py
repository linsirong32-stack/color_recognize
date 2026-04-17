import os
import numpy as np
import logging
from flask import Flask, request, render_template, jsonify
from PIL import Image
from skimage import color
from joblib import load

# 初始化 Flask 应用
app = Flask(__name__)

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(pathname)s:%(lineno)d - %(message)s',
    handlers=[
        logging.FileHandler('app.log'),
        logging.StreamHandler()
    ]
)

# 加载模型
MODEL_PATH = 'temperature_model.joblib'
model_data = None
model = None
system_profiles = None

try:
    model_data = load(MODEL_PATH)
    required_keys = ['model', 'system_profiles']
    if not all(key in model_data for key in required_keys):
        raise ValueError(f"模型文件缺少必要键：{required_keys}")
    
    model = model_data['model']
    system_profiles = model_data['system_profiles']
    
    if hasattr(model, 'n_features_in_'):
        logging.info(f"模型加载成功，期望特征数量：{model.n_features_in_}")
    else:
        logging.info("模型加载成功（无法获取特征数量）")
        
except Exception as e:
    logging.critical(f"模型加载失败: {str(e)}")

# 颜色体系配置
SYSTEM_DISPLAY = {
    'blue': '蓝色系',
    'pink': '粉色系',
    'yellow': '黄色系',
    'turquoise': '孔雀绿系'
}

SYSTEM_COLORS = {
    'blue': '#3B82F6',
    'pink': '#EC4899',
    'yellow': '#EAB308',
    'turquoise': '#14B8A6'
}

def image_to_lab_features(image):
    """提取11维Lab特征"""
    try:
        img_rgb = image.resize((200, 200)).convert('RGB')
        img_rgb = np.array(img_rgb).astype(np.float64) / 255.0
        img_lab = color.rgb2lab(img_rgb)
        
        l_channel = img_lab[:, :, 0]
        a_channel = img_lab[:, :, 1]
        b_channel = img_lab[:, :, 2]
        
        l_stats = [np.mean(l_channel), np.median(l_channel), np.std(l_channel)]
        a_stats = [np.mean(a_channel), np.median(a_channel), np.std(a_channel)]
        b_stats = [np.mean(b_channel), np.median(b_channel), np.std(b_channel)]
        
        warm_pixel_ratio = np.mean(b_channel > 0)
        saturation = np.mean(np.sqrt(a_channel**2 + b_channel**2))
        
        features = l_stats + a_stats + b_stats + [warm_pixel_ratio, saturation]
        logging.debug(f"提取特征: {features}")
        return features
    except Exception as e:
        logging.error(f"图片处理失败: {str(e)}")
        return None

def predict_color_system(lab_features):
    """预测颜色体系"""
    if not system_profiles:
        logging.error("缺少颜色体系配置，无法预测")
        return 'blue'
    
    l_mean, a_mean, b_mean = lab_features[0], lab_features[3], lab_features[6]
    best_system = 'blue'
    min_distance = float('inf')
    
    for system, profile in system_profiles.items():
        required_keys = ['L_mean', 'L_std', 'a_mean', 'a_std', 'b_mean', 'b_std']
        if not all(key in profile for key in required_keys):
            logging.warning(f"颜色体系 {system} 配置不完整，跳过")
            continue
            
        distance = np.sqrt(
            ((l_mean - profile['L_mean']) / profile['L_std'])**2 +
            ((a_mean - profile['a_mean']) / profile['a_std'])**2 +
            ((b_mean - profile['b_mean']) / profile['b_std'])**2
        )
        
        if distance < min_distance:
            min_distance = distance
            best_system = system
    
    logging.debug(f"颜色体系预测: {best_system}")
    return best_system

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # 检查模型是否可用
            if not model or not system_profiles:
                return jsonify({"error": "模型未加载，请检查模型文件"}), 500
                
            # 处理上传文件
            file = request.files.get('image')
            if not file or file.filename == '':
                return jsonify({"error": "请上传有效图片"}), 400
                
            # 解析图片
            try:
                img = Image.open(file.stream)
            except Exception as e:
                logging.error(f"图片解析失败: {str(e)}")
                return jsonify({"error": "图片格式错误，请上传JPG/PNG格式图片"}), 400
                
            # 提取特征
            lab_features = image_to_lab_features(img)
            if not lab_features:
                return jsonify({"error": "无法提取图片特征"}), 500
                
            # 检查特征维度
            if hasattr(model, 'n_features_in_') and len(lab_features) != model.n_features_in_:
                error_msg = f"特征数量不匹配（模型期望{model.n_features_in_}维，实际{len(lab_features)}维）"
                logging.error(error_msg)
                return jsonify({"error": "模型版本不兼容，请联系管理员"}), 500
                
            # 预测颜色体系
            color_system = predict_color_system(lab_features)
            
            # 预测温度
            try:
                input_features = [lab_features]
                temperature = model.predict(input_features)[0]
                temperature = float(temperature)
                logging.info(f"温度预测结果: {temperature}℃")
            except Exception as e:
                logging.error(f"温度预测失败: {str(e)}", exc_info=True)
                return jsonify({"error": "温度预测失败，请重试"}), 500
                
            # 返回结果（移除置信度字段）
            return jsonify({
                "temperature": round(temperature, 1),
                "color_system": SYSTEM_DISPLAY.get(color_system, '未知'),
                "system_color": SYSTEM_COLORS.get(color_system, "#3B82F6")
            })
            
        except Exception as e:
            logging.critical(f"处理请求时发生未知错误: {str(e)}", exc_info=True)
            return jsonify({"error": "服务器内部错误，请稍后重试"}), 500
    
    # GET请求返回页面
    logging.info("返回温度预测页面")
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """处理图像预测请求"""
    try:
        # 检查模型是否可用
        if not model or not system_profiles:
            return jsonify({"error": "模型未加载，请检查模型文件"}), 500
            
        # 处理上传文件
        file = request.files.get('image')
        if not file or file.filename == '':
            return jsonify({"error": "请上传有效图片"}), 400
            
        # 解析图片
        try:
            img = Image.open(file.stream)
        except Exception as e:
            logging.error(f"图片解析失败: {str(e)}")
            return jsonify({"error": "图片格式错误，请上传JPG/PNG格式图片"}), 400
            
        # 提取特征
        lab_features = image_to_lab_features(img)
        if not lab_features:
            return jsonify({"error": "无法提取图片特征"}), 500
            
        # 检查特征维度
        if hasattr(model, 'n_features_in_') and len(lab_features) != model.n_features_in_:
            error_msg = f"特征数量不匹配（模型期望{model.n_features_in_}维，实际{len(lab_features)}维）"
            logging.error(error_msg)
            return jsonify({"error": "模型版本不兼容，请联系管理员"}), 500
            
        # 预测颜色体系
        color_system = predict_color_system(lab_features)
        
        # 预测温度
        try:
            input_features = [lab_features]
            temperature = model.predict(input_features)[0]
            temperature = float(temperature)
            logging.info(f"温度预测结果: {temperature}℃")
        except Exception as e:
            logging.error(f"温度预测失败: {str(e)}", exc_info=True)
            return jsonify({"error": "温度预测失败，请重试"}), 500
            
        # 返回结果
        return jsonify({
            "temperature": round(temperature, 1),
            "color_system": SYSTEM_DISPLAY.get(color_system, '未知'),
            "system_color": SYSTEM_COLORS.get(color_system, "#3B82F6")
        })
        
    except Exception as e:
        logging.critical(f"处理预测请求时发生未知错误: {str(e)}", exc_info=True)
        return jsonify({"error": "服务器内部错误，请稍后重试"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    status = {
        "status": "OK",
        "model_loaded": model is not None and system_profiles is not None,
        "timestamp": str(pd.Timestamp.now())
    }
    return jsonify(status)

if __name__ == '__main__':
    # 启动前检查模型
    if not model or not system_profiles:
        logging.critical("模型未正确加载，启动失败！")
    else:
        logging.info("应用启动成功，等待请求...")
        app.run(debug=True, threaded=True, host='0.0.0.0', port=5000)
    # 后续逻辑...