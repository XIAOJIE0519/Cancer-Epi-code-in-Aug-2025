import os
import pandas as pd
import numpy as np  # 导入numpy
from statsmodels.tsa.api import VAR

# 创建结果文件夹
if not os.path.exists('预测结果'):
    os.makedirs('预测结果')

# 定义文件列表
files = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

# 处理每个文件
for file in files:
    # 读取数据
    data = pd.read_csv(f'C:/Users/Lenovo/Desktop/raw/{file}')

    # 准备数据：将1980-2021作为训练集
    train_data = data[(data['year'] >= 1980) & (data['year'] <= 2021)]

    # 创建VAR模型
    model = VAR(train_data[['year', 'value']])

    try:
        # 自动选择最佳滞后阶数，限制滞后阶数上限为3
        results = model.fit(maxlags=3, ic='aic')  # 自动选择滞后阶数，最大滞后阶数设置为5
    except Exception as e:
        print(f"模型训练出错：{e}")
        continue

    # 获取滞后阶数
    lag_order = results.k_ar

    # 获取最后lag_order个样本作为输入
    forecast_input = train_data.values[-lag_order:]

    # 进行预测，预测2022-2050年
    forecast = results.forecast(y=forecast_input, steps=29)  # 预测29个时间步（2022-2050）

    # 提取预测结果
    predicted = forecast[:, 1]

    # 生成年份列表（2022-2050）
    years = list(range(2022, 2051))

    # 保存结果，只输出year和predicted
    result_df = pd.DataFrame({
        'year': years,
        'predicted': predicted
    })
    result_df.to_csv(f'预测结果/result_{file}', index=False, float_format='%.8f')
