import pandas as pd
from prophet import Prophet
import os

# 创建结果文件夹
if not os.path.exists('年龄结果'):
    os.makedirs('年龄结果')

# 定义文件列表
files = [
        '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
        '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
        '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
        '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
    ]

# 读取数据并进行训练
for file in files:
    # 读取数据
    df = pd.read_csv(f'C:/Users/Lenovo/Desktop/raw/{file}')

    # 准备Prophet所需格式
    df = df.rename(columns={'year': 'ds', 'value': 'y'})

    # 划分训练集和测试集
    train = df[df['ds'] <= 2013]
    test_data = df[df['ds'] > 2013]  # 2014-2021年作为测试集

    # 初始化Prophet模型，调整参数以避免过拟合
    model = Prophet(
        yearly_seasonality=True,  # 启用年季节性，因为我们有较长的时间序列
        weekly_seasonality=False,  # 禁用周季节性，样本较小，周季节性不重要
        daily_seasonality=False,  # 禁用日季节性，样本过小不需要
        changepoint_prior_scale=0.01,  # 降低趋势的灵活度，避免过拟合
        seasonality_prior_scale=10.0,  # 适当增大季节性先验的强度，以避免过度拟合季节性
        holidays_prior_scale=0.1  # 若没有节假日数据，避免节假日效应的过度拟合
    )

    # 训练模型
    model.fit(train)

    # 预测未来的值（2014-2021年）
    future = pd.DataFrame({'ds': range(2014, 2022)})
    forecast = model.predict(future)

    # 获取预测结果
    predictions = forecast['yhat'].values  # 预测的值

    # 构建结果数据框
    result_df = pd.DataFrame({
        'year': test_data['ds'].values,
        'actual': test_data['y'].values,
        'predicted': predictions
    })

    # 保存结果
    output_folder = '年龄结果'
    output_path = os.path.join(output_folder, f"result_{file}")
    result_df.to_csv(output_path, index=False, float_format='%.8f')
