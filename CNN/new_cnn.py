import os
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import StandardScaler


# 创建CNN模型
def create_cnn_model(input_shape):
    model = Sequential([
        Conv1D(filters=64, kernel_size=3, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(50, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


# 处理单个文件
def process_file(file_path):
    # 读取数据
    df = pd.read_csv(file_path)
    values = df['value'].values

    # 数据标准化
    scaler = StandardScaler()
    values = scaler.fit_transform(values.reshape(-1, 1)).flatten()

    # 创建时间序列窗口
    def create_dataset(data, look_back=5):  # 将窗口大小改为5年
        X, y = [], []
        for i in range(len(data) - look_back):  # 需要减去窗口期
            X.append(data[i:i + look_back])
            y.append(data[i + look_back])
        return np.array(X), np.array(y)

    # 使用34年数据训练
    X_train, y_train = create_dataset(values[:34])  # 使用5年的窗口大小训练

    # 使用2011-2021年数据测试，减去窗口期
    X_test, y_test = create_dataset(values[29:])  # 使用5年的窗口大小测试

    # 调整数据形状以适应CNN
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

    # 训练模型：使用EarlyStopping防止过拟合
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model = create_cnn_model((X_train.shape[1], 1))
    model.fit(X_train, y_train, epochs=100, batch_size=16, validation_data=(X_test, y_test), callbacks=[early_stopping],
              verbose=0)

    # 预测
    predictions = model.predict(X_test)

    # 反标准化预测值
    predictions = scaler.inverse_transform(predictions)
    y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

    # 修正年份范围，确保输出2014-2021年所有数据
    result_df = pd.DataFrame({
        'year': range(2014, 2022),  # 确保包括2014-2021年
        'actual': y_test.flatten(),
        'predicted': predictions.flatten()
    })
    return result_df


# 主程序
if __name__ == '__main__':
    # 创建结果文件夹
    os.makedirs('年龄结果', exist_ok=True)

    # 文件列表
    files = [
        '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
        '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
        '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
        '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
    ]

    # 修改文件路径为新路径
    for file in files:
        file_path = os.path.join('C:\\Users\\Lenovo\\Desktop\\raw', file)
        result = process_file(file_path)
        output_path = os.path.join('年龄结果', f'result_{file}')
        result.to_csv(output_path, index=False)
        print(f'{file} finished and saved at {output_path}')
