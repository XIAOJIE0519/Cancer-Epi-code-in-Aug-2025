import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from math import sqrt


class GreyModel:
    def __init__(self):
        self.a = None
        self.b = None
        self.x0 = None  # 原始数据
        self.x1 = None  # 累加序列

    def fit(self, data):
        self.x0 = data
        # 累加生成序列
        self.x1 = np.cumsum(data)
        # 构造矩阵B和Y
        B = np.array([-0.5 * (self.x1[i - 1] + self.x1[i]) for i in range(1, len(self.x1))])
        B = np.column_stack((B, np.ones(len(B))))
        Y = self.x0[1:]
        # 计算参数
        params = np.linalg.inv(B.T @ B) @ B.T @ Y
        self.a, self.b = params

    def predict(self, n):
        # 预测累加序列
        x1_pred = [self.x1[0]]
        for k in range(1, len(self.x0) + n):
            x1_k = (self.x0[0] - self.b / self.a) * np.exp(-self.a * (k)) + self.b / self.a
            x1_pred.append(x1_k)

        # 累减还原原始序列预测值
        x0_pred = np.diff(x1_pred)
        return x0_pred[-n:]  # 返回未来n个预测值


def calculate_metrics(true_values, predicted_values):
    """计算评估指标并返回"""
    rmse = sqrt(mean_squared_error(true_values, predicted_values))
    mae = mean_absolute_error(true_values, predicted_values)
    mape = np.mean(np.abs((true_values - predicted_values) / true_values)) * 100
    r2 = r2_score(true_values, predicted_values)
    return rmse, mae, mape, r2


def process_file(file_path):
    """处理单个文件，进行模型训练和预测"""
    df = pd.read_csv(file_path)
    values = df['value'].values

    # 划分训练集和测试集
    train_data = values[:34]  # 1980-2013
    test_data = values[34:]  # 2014-2021

    # 训练模型
    model = GreyModel()
    model.fit(train_data)

    # 预测
    predictions = model.predict(len(test_data))

    # 计算评估指标
    rmse, mae, mape, r2 = calculate_metrics(test_data, predictions)

    # 显示评估指标
    print(f"File: {os.path.basename(file_path)}")
    print(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, MAPE: {mape:.4f}%, R²: {r2:.4f}")

    return df, test_data, predictions


def process_files():
    """处理多个文件"""
    input_folder = "C:\\Users\\Lenovo\\Desktop\\raw"  # 修改路径
    output_folder = "年龄结果"
    os.makedirs(output_folder, exist_ok=True)

    file_names = [
        '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
        '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
        '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
        '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
    ]

    for file_name in file_names:
        file_path = os.path.join(input_folder, file_name)
        df, test_data, predictions = process_file(file_path)

        # 保存结果
        result_df = pd.DataFrame({
            'year': df['year'][34:],
            'actual': test_data,
            'predicted': predictions
        })
        output_path = os.path.join(output_folder, f"result_{file_name}")
        result_df.to_csv(output_path, index=False)


if __name__ == "__main__":
    process_files()
