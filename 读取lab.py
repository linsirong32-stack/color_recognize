from PIL import Image
import numpy as np
from skimage import color
import os

def get_pixel_lab(image_path):
    """提取单张图片的所有像素Lab值"""
    try:
        img = Image.open(image_path)
        img_rgb = img.convert('RGB')  # 确保图片为RGB模式
        
        # 将PIL图像转换为numpy数组并归一化到[0,1]范围
        img_np = np.array(img_rgb).astype(np.float64) / 255.0
        
        # 转换为Lab颜色空间（skimage的color.rgb2lab会自动处理归一化）
        img_lab = color.rgb2lab(img_np)
        
        width, height = img.size
        pixels = []
        for y in range(height):
            for x in range(width):
                # 获取Lab通道值（L:亮度, a:红绿, b:黄蓝）
                l, a, b = img_lab[y, x]
                pixels.append((l, a, b))
        
        print(f"成功提取 {os.path.basename(image_path)} 的Lab值，共 {len(pixels)} 个像素")
        return pixels
    except Exception as e:
        print(f"处理 {image_path} 时出错: {e}")
        return []

def batch_process_images_from_folder(input_folder, output_dir=None):
    """
    处理指定文件夹中的所有图片
    :param input_folder: 存放图片的文件夹路径
    :param output_dir: 输出文件夹路径，默认为图片所在目录
    """
    # 定义支持的图片扩展名（可根据需要添加更多格式）
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff')
    
    # 遍历文件夹中的所有文件
    for filename in os.listdir(input_folder):
        # 检查文件是否为图片（通过扩展名判断）
        if filename.lower().endswith(image_extensions):
            img_path = os.path.join(input_folder, filename)
            
            # 提取图片文件名（不含扩展名）作为TXT文件名
            img_name = os.path.splitext(filename)[0]
            
            # 生成输出文件名（格式：原图片名.txt）
            txt_filename = f"{img_name}_7.txt"
            
            # 确定输出路径
            if output_dir and os.path.exists(output_dir):
                txt_path = os.path.join(output_dir, txt_filename)
            else:
                txt_path = os.path.join(os.path.dirname(img_path), txt_filename)
            
            # 提取Lab值并保存
            pixels = get_pixel_lab(img_path)
            if pixels:
                with open(txt_path, 'w', encoding='utf-8') as f:
                    for l, a, b in pixels:
                        # 保留2位小数
                        f.write(f"Lab: {l:.2f}, {a:.2f}, {b:.2f}\n")
                print(f"Lab值已保存至: {txt_path}\n")
            else:
                print(f"跳过 {img_name}，未提取到有效像素数据\n")
        else:
            # 非图片文件跳过处理
            print(f"跳过非图片文件: {filename}")

if __name__ == "__main__":
    # ------------ 配置区域 ------------
    # 1. 定义需要处理的图片文件夹路径
    input_folder = r"C:\Users\lenovo\Desktop\新建文件夹 (5)\图像7"  # 存放图片的文件夹
    
    # 2. 定义输出文件夹路径（可选，None则保存到图片同目录）
    output_directory = r"C:\Users\lenovo\Desktop\新建文件夹 (5)\lab"  # 输出结果的文件夹
    
    # 确保输出文件夹存在
    if output_directory and not os.path.exists(output_directory):
        os.makedirs(output_directory)
        print(f"创建输出文件夹: {output_directory}")
    # ------------ 配置结束 ------------
    
    # 执行批量处理
    batch_process_images_from_folder(input_folder, output_directory)
    print("批量处理完成！")