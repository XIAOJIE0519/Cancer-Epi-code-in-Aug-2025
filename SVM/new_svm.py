import os
import pandas as pd
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# 创建结果文件夹
if not os.path.exists('年龄结果'):
    os.makedirs('年龄结果')

# 文件列表
files = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

# 自动调参的SVM模型
def train_svr(X_train, y_train):
    svr = SVR(kernel='rbf')

    # 设置参数范围进行GridSearchCV
    parameters = {
        'C': [10, 100, 1000],  # 增大C值范围
        'gamma': [0.001, 0.01, 0.1],  # 减小gamma值
        'epsilon': [0.01, 0.05, 0.1]
    }

    grid_search = GridSearchCV(svr, parameters, cv=5, scoring='neg_mean_squared_error')
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_

# 处理每个文件
for file in files:
    # 读取数据
    data = pd.read_csv(f'C:/Users/Lenovo/Desktop/raw/{file}')

    # 检查数据的年份和实际值
    print(f"文件：{file}, 数据概览：")
    print(data.head())  # 检查前几行数据，确保年份和实际值没有问题

    # 不使用偏移量，直接使用原始年份
    train_data = data.iloc[:34]  # 1980-2013年的数据
    test_data = data.iloc[34:]   # 2014-2021年的数据

    # 使用原始年份作为特征
    X_train = train_data[['year']].values  # 保持二维结构
    y_train = train_data['value'].values

    X_test = test_data[['year']].values
    y_test = test_data['value'].values

    # 训练模型
    svr_model = train_svr(X_train, y_train)

    # 预测
    y_pred = svr_model.predict(X_test)

    # 检查预测值和实际值，确保每个年份有不同的预测
    print(f"{file} - 预测值检查:")
    print(f"实际值: {y_test}")
    print(f"预测值: {y_pred}")

    # 计算评估指标
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    r2 = r2_score(y_test, y_pred)

    # 输出评估指标（仅显示）
    print(f"{file} 评估指标:")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MAPE: {mape:.4f}")
    print(f"R²: {r2:.4f}")

    # 保存结果
    result = pd.DataFrame({
        'year': test_data['year'],
        'actual_value': y_test,
        'predicted_value': y_pred
    })
    result.to_csv(f'年龄结果/result_{file}', index=False)
