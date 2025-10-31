import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler


# 定义位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.register_buffer('pe', self._create_pe(d_model, max_len))

    def _create_pe(self, d_model, max_len):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x):
        return x + self.pe[:x.size(1), :]  # 调整位置编码维度


# 定义Transformer模型
class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_size=1, d_model=32, nhead=2, num_layers=2):
        super().__init__()
        self.encoder = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            batch_first=True,  # 关键修改
            dropout=0.1
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.decoder = nn.Linear(d_model, 1)

    def forward(self, src):
        # src形状: [batch_size, seq_len, features]
        src = self.encoder(src)
        src = self.pos_encoder(src)
        output = self.transformer_encoder(src)
        output = self.decoder(output[:, -1, :])  # 取最后一个时间步
        return output


# 定义数据集
class WindowDataset(Dataset):
    def __init__(self, data, window_size=5):  # 修改窗口大小为5
        self.data = data
        self.window_size = window_size

    def __len__(self):
        return len(self.data) - self.window_size

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.window_size]
        y = self.data[idx + self.window_size]
        return torch.FloatTensor(x).unsqueeze(-1), torch.FloatTensor([y])  # 添加特征维度


# 训练函数
def train_model(model, train_loader, criterion, optimizer, patience=5):
    best_loss = float('inf')
    no_improve = 0

    for epoch in range(100):
        model.train()
        total_loss = 0
        for inputs, targets in train_loader:
            # inputs形状: [batch_size, seq_len, features]
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            no_improve = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'Early stopping at epoch {epoch}')
                break
    model.load_state_dict(torch.load('best_model.pth'))
    return model


# 递归预测函数
def recursive_predict(model, initial_data, steps=8):
    model.eval()
    predictions = []
    current_window = initial_data.copy()

    with torch.no_grad():
        for _ in range(steps):
            # 转换为 [1, seq_len, 1]
            inputs = torch.FloatTensor(current_window).unsqueeze(0).unsqueeze(-1)
            pred = model(inputs).item()
            predictions.append(pred)
            current_window = current_window[1:] + [pred]
    return predictions


# 文件处理函数
def process_file(file_path, output_folder):
    # 读取数据
    df = pd.read_csv(file_path)

    # 准备训练数据（1980-2013）
    train_data = df[(df['year'] >= 1980) & (df['year'] <= 2013)]['value'].values

    # 数据归一化
    scaler = MinMaxScaler()
    train_normalized = scaler.fit_transform(train_data.reshape(-1, 1)).flatten()

    # 创建数据集
    dataset = WindowDataset(train_normalized, window_size=5)  # 使用窗口期为5
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True)

    # 初始化模型
    model = TimeSeriesTransformer()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 训练模型
    model = train_model(model, train_loader, criterion, optimizer)

    # 递归预测（使用最后5年数据作为初始窗口）
    initial_window = train_normalized[-5:].tolist()
    pred_normalized = recursive_predict(model, initial_window, steps=8)

    # 反归一化预测结果
    predictions = scaler.inverse_transform(np.array(pred_normalized).reshape(-1, 1)).flatten()

    # 创建结果DataFrame
    result_df = df.copy()
    result_df['predicted'] = np.nan

    # 填入预测结果（2014-2021）
    pred_years = range(2014, 2022)
    result_df.loc[result_df['year'].isin(pred_years), 'predicted'] = predictions

    # 输出2014-2022的结果
    result_2014_2022 = result_df[result_df['year'].isin(pred_years)][['year', 'value', 'predicted']]

    # 保存结果
    output_filename = f'result_{os.path.basename(file_path)}'
    output_path = os.path.join(output_folder, output_filename)
    result_2014_2022.to_csv(output_path, index=False, float_format='%.8f')


# 主程序
if __name__ == "__main__":
    # 创建输出文件夹
    output_folder = '年龄结果'
    os.makedirs(output_folder, exist_ok=True)

    # 定义文件列表
    file_names = [
    '20-24 years.csv', '25-29 years.csv', '30-34 years.csv', '35-39 years.csv',
    '40-44 years.csv', '45-49 years.csv', '50-54 years.csv', '55-59 years.csv',
    '60-64 years.csv', '65-69 years.csv', '70-74 years.csv', '75-79 years.csv',
    '80-84 years.csv', '85-89 years.csv', '90-94 years.csv', '95+ years.csv'
]

    # 处理所有文件
    raw_data_folder = r'C:\Users\Lenovo\Desktop\raw'  # 修改为新的文件夹路径
    for file_name in file_names:
        file_path = os.path.join(raw_data_folder, file_name)
        if os.path.exists(file_path):
            print(f'Processing {file_name}...')
            process_file(file_path, output_folder)
        else:
            print(f'Warning: File {file_path} not found!')

    print('All files processed successfully!')
