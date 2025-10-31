import os
import pandas as pd
from sklearn.svm import SVR
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

# 创建结果文件夹
if not os.path.exists('预测结果'):
    os.makedirs('预测结果')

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
        'C': [1, 10, 100, 1000],
        'gamma': [0.001, 0.01, 0.1, 1],
        'epsilon': [0.01, 0.1, 0.2]
    }

    grid_search = GridSearchCV(svr, parameters, cv=5)
    grid_search.fit(X_train, y_train)

    # 返回最优模型
    return grid_search.best_estimator_

# 处理每个文件
for file in files:
    # 读取数据
    data = pd.read_csv(f'C:/Users/Lenovo/Desktop/raw/{file}')

    # 准备训练数据 (1980-2021)
    train_data = data.iloc[:42]  # 前42行是1980-2021年数据
    X_train = train_data['year'].values.reshape(-1, 1)
    y_train = train_data['value'].values

    # 训练模型
    svr_model = train_svr(X_train, y_train)

    # 预测2022-2050年
    years_to_predict = np.arange(2022, 2051).reshape(-1, 1)
    y_pred = svr_model.predict(years_to_predict)

    # 计算评估指标（这里没有真实值，所以不计算RMSE、MAE等）
    # 保存结果
    result = pd.DataFrame({
        'year': years_to_predict.flatten(),
        'predicted': y_pred
    })
    result.to_csv(f'预测结果/result_{file}', index=False)

    # 输出评估指标（这里没有实际的测试集，所以不输出评估指标）
    print(f"{file} finished")
