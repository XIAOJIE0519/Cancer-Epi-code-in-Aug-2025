import os
import pandas as pd
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 创建结果文件夹
os.makedirs('预测结果', exist_ok=True)

# 文件列表
files = [
    '20-24 years.csv']

# 修改文件路径为 C:\Users\Lenovo\Desktop\raw
file_path = r'C:\Users\Lenovo\Desktop\raw'

for file in files:
    # 读取数据
    data = pd.read_csv(os.path.join(file_path, file))
    
    # 使用全部数据训练 (1980-2021)
    train = data['value']

    # 使用auto_arima自动选择最优参数
    model = auto_arima(train, seasonal=False, trace=True, error_action='ignore', suppress_warnings=True)

    # 预测2022-2050年数据
    forecast = model.predict(n_periods=29)
    
    # 创建结果DataFrame
    result = pd.DataFrame({
        'year': range(2022, 2051),
        'predicted': forecast
    })
    
    # 保存结果
    result.to_csv(f'预测结果/result_{file}', index=False)