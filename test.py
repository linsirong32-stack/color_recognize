import joblib

# 加载joblib文件（注意Windows路径中的反斜杠需要转义或使用原始字符串）
file_path = r"E:/大创/py/py/temperature_model.joblib"
data = joblib.load(file_path)

# 查看内容类型
print("数据类型：", type(data))

# 打印内容（根据数据类型选择合适的查看方式）
print("文件内容：")
if isinstance(data, (list, tuple, dict, set)):
    # 对于容器类型，直接打印
    print(data)
elif hasattr(data, "__dict__"):
    # 对于模型等对象，查看其属性（如机器学习模型的参数）
    print(data.__dict__)  # 或查看特定属性，如模型的系数、参数等
else:
    # 其他类型（如numpy数组、 pandas数据框等）
    print(data)