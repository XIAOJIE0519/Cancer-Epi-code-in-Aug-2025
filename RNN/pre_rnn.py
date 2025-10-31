import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping

# 定义文件路径
input_folder = 'C:/Users/Lenovo/Desktop/raw/'
output_folder = '预测结果'
file_names = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

# 创建输出文件夹
if not os.path.exists(output_folder):
    os.makedirs(output_folder)


# 定义RNN模型
def create_rnn_model():
    model = Sequential()
    model.add(SimpleRNN(25, input_shape=(5, 1), activation='relu'))  # 使用窗口期为5
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model


# 处理单个文件
def process_file(file_name):
    # 读取数据
    df = pd.read_csv(os.path.join(input_folder, file_name))
    values = df['value'].values.reshape(-1, 1)

    # 数据归一化
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(values)

    # 准备训练数据（1980-2021年作为训练集）
    train_data = scaled_data[:42]  # 1980-2021年数据
    X_train, y_train = [], []
    for i in range(len(train_data) - 5):  # 使用窗口期为5
        X_train.append(train_data[i:i + 5])  # 每次提取5个数据点作为一个样本
        y_train.append(train_data[i + 5])   # 预测对应的第6个数据点
    X_train, y_train = np.array(X_train), np.array(y_train)

    # 训练模型
    model = create_rnn_model()
    early_stopping = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)  # 使用早停防止过拟合
    model.fit(X_train, y_train, epochs=100, verbose=0, callbacks=[early_stopping])

    # 预测2022-2050年数据
    predictions = []
    last_value = train_data[-5:]  # 使用最后5个数据点来预测
    for _ in range(29):  # 预测2022-2050年
        next_value = model.predict(last_value.reshape(1, 5, 1))  # 形状应为(1, 5, 1)
        predictions.append(next_value[0][0])
        last_value = np.append(last_value[1:], next_value, axis=0)  # 更新序列，去掉第一个时间步

    # 反归一化
    predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

    # 保存结果
    result_df = pd.DataFrame({
        'year': range(2022, 2051),
        'predicted': predictions.flatten()
    })
    result_df.to_csv(os.path.join(output_folder, f'result_{file_name}'), index=False)


# 处理所有文件
for file_name in file_names:
    process_file(file_name)
    print(f'{file_name} finished')
