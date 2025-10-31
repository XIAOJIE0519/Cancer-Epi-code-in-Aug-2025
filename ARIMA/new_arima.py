import os
import pandas as pd
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 创建结果文件夹
os.makedirs('年龄结果', exist_ok=True)

# 文件列表
files = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

# 修改文件路径为 C:\Users\Lenovo\Desktop\raw
file_path = r'C:\Users\Lenovo\Desktop\raw'

for file in files:
    # 读取数据
    data = pd.read_csv(os.path.join(file_path, file))

    # 训练数据 (1980-2013)
    train = data.iloc[:34]['value']

    # 使用auto_arima自动选择最优参数
    model = auto_arima(train, seasonal=False, trace=True, error_action='ignore', suppress_warnings=True)

    # 预测2013-2021年数据
    forecast = model.predict(n_periods=8)

    # 创建结果DataFrame，只包含预测年份和对应实际值
    result = pd.DataFrame({
        'year': range(2014, 2022),  # 只取2014-2021年
        'actual': data['value'].iloc[34:],  # 只取2014-2021年实际值
        'predicted': forecast  # 预测值
    })

    # 检查是否有缺失值，并处理
    if result.isnull().values.any():
        result = result.dropna()  # 删除包含NaN的行

    # 计算评估指标
    rmse = mean_squared_error(result['actual'], result['predicted'], squared=False)
    mae = mean_absolute_error(result['actual'], result['predicted'])
    mape = (abs(result['actual'] - result['predicted']) / result['actual']).mean() * 100
    r2 = r2_score(result['actual'], result['predicted'])

    print(f"评估指标 - {file}:")
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")
    print(f"MAPE: {mape}")
    print(f"R²: {r2}")

    # 保存结果
    result.to_csv(f'年龄结果/result_{file}', index=False)
