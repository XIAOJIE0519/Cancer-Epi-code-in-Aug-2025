import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 创建结果文件夹
if not os.path.exists('年龄结果'):
    os.makedirs('年龄结果')

files = [
        '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
        '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
        '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
        '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
    ]  # 保持原文件列表不变

def create_dataset(data, time_step=1):
    X, Y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), 0])
        Y.append(data[i + time_step, 0])
    return np.array(X), np.array(Y)

for file in files:
    # 读取数据并添加年份列
    df = pd.read_csv(f'C:/Users/Lenovo/Desktop/raw/{file}')
    df['year'] = range(1980, 1980 + len(df))  # 假设数据从1980年开始

    # 提取实际值
    actual_values = df['value'].values
    data = actual_values.reshape(-1, 1)

    # 使用1980-2013年的数据作为训练集
    train_size = 34  # 1980-2013年
    val_size = 8     # 2014-2021年（验证集）
    test_actual = actual_values[train_size:train_size + val_size]  # 2014-2021年

    # 数据标准化
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # 创建训练数据
    time_step = 5
    X_train, y_train = create_dataset(scaled_data[:train_size], time_step)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

    # 模型构建与训练
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(time_step, 1), kernel_regularizer=l2(0.01)))  # L2正则化
    model.add(Dropout(0.2))  # 添加Dropout层，随机丢弃20%的神经元
    model.add(LSTM(50, return_sequences=False, kernel_regularizer=l2(0.01)))  # 第二个LSTM层，L2正则化
    model.add(Dropout(0.2))  # 添加Dropout层，防止过拟合
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')

    # 使用较少的训练轮数（避免过拟合）
    model.fit(X_train, y_train, epochs=50, batch_size=1, verbose=0)  # 训练轮数减少至50

    # 预测逻辑
    test_input = scaled_data[train_size - time_step:train_size]
    predictions = []
    for _ in range(len(test_actual)):  # 预测未来的每一年
        test_input = test_input.reshape((1, time_step, 1))
        pred = model.predict(test_input, verbose=0)
        predictions.append(pred[0][0])
        test_input = np.append(test_input[0][1:], pred)

    # 反标准化预测值
    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

    # 计算评估指标
    rmse = np.sqrt(mean_squared_error(test_actual, predictions))
    mae = mean_absolute_error(test_actual, predictions)
    mape = np.mean(np.abs((test_actual - predictions) / test_actual)) * 100
    r2 = r2_score(test_actual, predictions)

    # 输出评估指标
    print(f"文件: {file}")
    print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.4f}%, R²: {r2:.4f}")

    # 构建结果DataFrame并保存
    result_df = pd.DataFrame({
        'year': df['year'][train_size:train_size + val_size].values,  # 2014-2021
        'actual': test_actual,
        'predicted': predictions.flatten()
    })

    # 保存结果（保持文件名规则）
    result_df.to_csv(f'年龄结果/result_{file}', index=False)
