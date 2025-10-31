import os
import numpy as np
import pandas as pd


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


def process_file(file_path):
    """处理单个文件，进行模型训练和预测"""
    df = pd.read_csv(file_path)
    values = df['value'].values

    # 使用1980-2021年的数据作为训练集
    train_data = values[:42]  # 假设前42年是训练数据（1980-2021）

    # 训练模型
    model = GreyModel()
    model.fit(train_data)

    # 预测2022-2050年的数据（29年的预测）
    future_years = 29  # 从2022到2050年，包含29个年份
    predictions = model.predict(future_years)

    # 只输出预测结果（2022-2050年的预测）
    return predictions


def process_files():
    """处理多个文件"""
    input_folder = "C:\\Users\\Lenovo\\Desktop\\raw"  # 修改路径
    output_folder = "预测结果"
    os.makedirs(output_folder, exist_ok=True)

    file_names = [
        '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
        '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
        '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
        '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
    ]

    for file_name in file_names:
        file_path = os.path.join(input_folder, file_name)
        predictions = process_file(file_path)

        # 创建DataFrame并保存预测结果
        result_df = pd.DataFrame({
            'year': list(range(2022, 2051)),  # 2022到2050年
            'predicted': predictions  # 对应的预测值
        })

        # 保存到指定路径
        output_path = os.path.join(output_folder, f"result_{file_name}")
        result_df.to_csv(output_path, index=False)
        print(f"预测结果已保存到: {output_path}")


if __name__ == "__main__":
    process_files()
