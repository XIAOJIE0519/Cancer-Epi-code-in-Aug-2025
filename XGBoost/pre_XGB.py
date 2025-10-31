import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV

# 创建结果文件夹
os.makedirs('预测结果', exist_ok=True)

# 定义文件列表
files = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

# 创建数据集函数
def create_dataset(data, look_back=5):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:(i + look_back), 0])
        y.append(data[i + look_back, 0])
    return np.array(X), np.array(y)

# 主程序循环处理每个文件
for file in files:
    # 读取数据
    df = pd.read_csv(f'C:/Users/Lenovo/Desktop/raw/{file}')
    data = df['value'].values.reshape(-1, 1)

    # 数据归一化
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # 划分训练集和测试集
    train_data = scaled_data[:42]  # 1980-2021
    test_data = scaled_data[42:]   # 用于预测2022-2050年

    # 创建训练数据
    X_train, y_train = create_dataset(train_data, look_back=5)

    # 确保X_train是二维的
    X_train = X_train.reshape(X_train.shape[0], -1)

    # 设置XGBoost模型的参数
    params = {
        'objective': 'reg:squarederror',  # 回归任务
        'eval_metric': 'rmse',  # 评估指标
        'max_depth': 3,  # 最大深度
        'eta': 0.1,  # 学习率
        'subsample': 0.8,  # 样本采样比例
        'colsample_bytree': 0.8,  # 特征采样比例
        'alpha': 0.1,  # L1正则化
        'lambda': 1  # L2正则化
    }

    # 使用GridSearchCV进行参数调优（以防止过拟合）
    param_grid = {
        'max_depth': [3, 5],
        'eta': [0.05, 0.2],
        'subsample': [0.7, 0.9],
        'colsample_bytree': [0.7, 0.9],
        'alpha': [0.1, 0.3],
        'lambda': [1, 2]
    }

    # 创建GridSearchCV对象
    grid_search = GridSearchCV(estimator=xgb.XGBRegressor(objective='reg:squarederror'),
                               param_grid=param_grid, cv=3, scoring='neg_mean_squared_error', verbose=1)

    # 训练XGBoost模型
    grid_search.fit(X_train, y_train)

    # 打印最佳参数
    print(f'最佳参数: {grid_search.best_params_}')

    # 使用最佳参数训练最终模型
    best_model = grid_search.best_estimator_

    # 使用训练好的模型进行预测，预测2022-2050年
    # 创建一个新的输入序列
    all_data = np.concatenate((train_data, test_data), axis=0)  # 使用所有数据
    last_sequence = all_data[-5:].reshape(1, -1)  # 使用最后五年的数据作为起始点

    predictions = []

    for i in range(2022, 2051):
        pred = best_model.predict(last_sequence)
        predictions.append(pred[0])  # 取预测的第一个值

        # 将预测结果添加到last_sequence中，更新数据用于下次预测
        pred_reshaped = np.array([[pred[0]]])  # 重新调整pred的形状为二维
        last_sequence = np.append(last_sequence[:, 1:], pred_reshaped, axis=1)  # 更新数据用于下次预测

    # 反归一化
    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

    # 输出结果（年份和预测值）
    years = list(range(2022, 2051))
    result_df = pd.DataFrame({
        'year': years,
        'predicted': predictions.flatten()
    })

    # 保存预测结果
    result_df.to_csv(f'预测结果/result_{file}', index=False)
    print(f"文件 {file} 预测完成，并保存结果。")
