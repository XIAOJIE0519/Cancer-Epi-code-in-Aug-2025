import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV

# 创建结果文件夹
os.makedirs('年龄结果', exist_ok=True)

# 定义文件列表
files = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

# 创建数据集函数
def create_dataset(data, look_back=5):  # 修改look_back为5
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
    train_data = scaled_data[:34]  # 1980-2013
    test_data = scaled_data[29:]   # 修改：全部作为测试集，确保有足够的测试数据

    # 创建训练数据
    X_train, y_train = create_dataset(train_data, look_back=5)  # 修改look_back为5
    X_test, y_test = create_dataset(test_data, look_back=5)

    # 输出调试信息，检查数据的形状
    print(f"训练集特征形状: {X_train.shape}, 测试集特征形状: {X_test.shape}")

    if X_test.shape[0] == 0:  # 检查测试集数据是否为空
        print(f"警告：测试集为空，无法继续执行: {file}")
        continue  # 跳过当前文件的处理

    # 确保X_train和X_test是二维的
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    # XGBoost要求数据格式为DMatrix
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)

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
    grid_search = GridSearchCV(estimator=xgb.XGBRegressor(objective='reg:squarederror'), param_grid=param_grid, cv=3, scoring='neg_mean_squared_error', verbose=1)

    # 训练XGBoost模型
    grid_search.fit(X_train, y_train)

    # 打印最佳参数
    print(f'最佳参数: {grid_search.best_params_}')

    # 使用最佳参数训练最终模型
    best_model = grid_search.best_estimator_

    # 进行预测
    predictions = best_model.predict(X_test)

    # 反归一化
    predictions = scaler.inverse_transform(predictions.reshape(-1, 1))

    # 计算评估指标
    actual = df['value'][34:].values
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    mae = mean_absolute_error(actual, predictions)
    mape = np.mean(np.abs((actual - predictions) / actual)) * 100
    r2 = r2_score(actual, predictions)

    # 打印评估指标（RMSE、MAE、MAPE、R²）
    print(f"文件: {file}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"MAPE: {mape:.4f}%")
    print(f"R²: {r2:.4f}")

    # 保存结果
    result_df = pd.DataFrame({
        'year': df['year'][34:].values,
        'actual': df['value'][34:].values,
        'predicted': predictions.flatten()
    })
    result_df.to_csv(f'年龄结果/result_{file}', index=False)
