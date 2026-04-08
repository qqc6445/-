
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import xarray as xr
import pandas as pd
import os
from glob import glob
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
import gc
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import math
import json
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")

class MemoryEfficientIonosphereDataset(Dataset):
    """内存高效电离层数据集类 - 使用内存映射"""
    
    def __init__(self, ionosphere_data, physics_data, seq_length=3, pred_length=1, step=1):
        """
        Args:
            ionosphere_data: 内存映射数组
            physics_data: 物理数据数组
            seq_length: 输入序列长度
            pred_length: 预测长度
            step: 采样步长（避免重叠）
        """
        assert len(ionosphere_data) == len(physics_data), "电离层数据和物理数据长度不匹配"
        
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.step = step
        self.total_length = seq_length + pred_length
        
        # 存储数据
        self.ionosphere_data = ionosphere_data  # memmap
        self.physics_data = physics_data        # (T, F)
        
        # 检查数据长度是否足够
        if len(ionosphere_data) < self.total_length:
            raise ValueError(f"数据长度不足: 需要至少{self.total_length}个时间步，但只有{len(ionosphere_data)}个")
        
        # 生成样本索引（避免重叠）
        self.indices = np.arange(0, len(ionosphere_data) - self.total_length + 1, step)
        
        print(f"数据集创建完成:")
        print(f"  总样本数: {len(self.indices)}")
        print(f"  电离层数据形状: {ionosphere_data.shape}")
        print(f"  物理数据形状: {physics_data.shape}")
        print(f"  数据是否内存映射: {isinstance(ionosphere_data, np.memmap)}")
        print(f"  时间窗口: 输入{seq_length}步 → 预测{pred_length}步")
        
        # 验证前几个样本
        print(f"  样本索引示例: {self.indices[:5]}...")
        
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        start_idx = self.indices[idx]
        
        # 1. 获取电离层输入序列 (seq_length个时间步)
        ionosphere_seq = self.ionosphere_data[start_idx:start_idx + self.seq_length].copy()
        
        # 2. 获取对应的物理特征序列（与输入序列时间对齐）
        physics_seq = self.physics_data[start_idx:start_idx + self.seq_length].copy()
        
        # 3. 获取目标（未来pred_length个时间步）
        target_start = start_idx + self.seq_length
        target_end = target_start + self.pred_length
        target = self.ionosphere_data[target_start:target_end].copy()
        
        # 4. 如果pred_length=1，去掉时间维度
        if self.pred_length == 1:
            target = target.squeeze(0)
        
        # 5. 转换为tensor（确保类型正确）
        ionosphere_seq = torch.FloatTensor(ionosphere_seq.astype(np.float32))
        physics_seq = torch.FloatTensor(physics_seq.astype(np.float32))
        target = torch.FloatTensor(target.astype(np.float32))
        
        return ionosphere_seq, physics_seq, target

# ============================ 可靠的缓存管理 ============================
class DataCacheManager:
    """缓存管理器，确保数据可靠"""
    
    def __init__(self, cache_dir='./data_cache'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def get_cache_info_path(self, cache_name):
        """获取缓存信息文件路径"""
        return os.path.join(self.cache_dir, f"{cache_name}_info.json")
    
    def is_cache_valid(self, cache_name, expected_shape):
        """检查缓存是否有效"""
        info_path = self.get_cache_info_path(cache_name)
        data_path = os.path.join(self.cache_dir, f"{cache_name}.dat")
        
        if not os.path.exists(info_path) or not os.path.exists(data_path):
            return False
        
        try:
            with open(info_path, 'r') as f:
                cache_info = json.load(f)
            
            # 检查形状是否匹配
            if tuple(cache_info['shape']) != expected_shape:
                print(f"缓存形状不匹配: 期望{expected_shape}, 实际{cache_info['shape']}")
                return False
            
            # 检查文件大小
            expected_size = 9392682240  
            actual_size = os.path.getsize(data_path)
            
            if actual_size != expected_size:
                print(f"文件大小不匹配: 期望{expected_size}, 实际{actual_size}")
                return False
            
            return True
            
        except Exception as e:
            print(f"检查缓存时出错: {e}")
            return False
    
    def save_cache_info(self, cache_name, shape, mean=None, std=None):
        """保存缓存信息"""
        info = {
            'shape': list(shape),
            'created_at': datetime.now().isoformat(),
            'mean': float(mean) if mean is not None else None,
            'std': float(std) if std is not None else None
        }
        
        info_path = self.get_cache_info_path(cache_name)
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
    
    def load_cache_info(self, cache_name):
        """加载缓存信息"""
        info_path = self.get_cache_info_path(cache_name)
        with open(info_path, 'r') as f:
            return json.load(f)

# ============================ 模型定义（保持不变） ============================

class PhysicsAwareEncoder(nn.Module):
    """物理感知编码器 - 专门学习空间指数的影响"""
    
    def __init__(self, input_channels, physics_feature_dim, hidden_dim=64):
        super().__init__()
        
        # 电离层特征提取分支
        self.ionosphere_encoder = nn.Sequential(
            nn.Conv3d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1))  # 全局平均池化
        )
        
        # 物理特征编码分支
        self.physics_encoder = nn.Sequential(
            nn.Linear(physics_feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        
        # 物理-电离层交互模块
        self.interaction_network = nn.Sequential(
            nn.Linear(32 + 32, hidden_dim),  # 32 + 32来自两个编码器
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        self.hidden_dim = hidden_dim
    
    def forward(self, ionosphere_seq, physics_seq):
        """
        Args:
            ionosphere_seq: (B, T, H, L, W)
            physics_seq: (B, T, F)
        Returns:
            编码后的特征: (B, hidden_dim)
        """
        batch_size, timesteps = ionosphere_seq.shape[:2]
        
        # 1. 处理每个时间步的电离层数据
        ionosphere_features = []
        for t in range(timesteps):
            x_t = ionosphere_seq[:, t:t+1, :, :, :]  # (B, 1, H, L, W)
            feat = self.ionosphere_encoder(x_t)  # (B, 32, 1, 1, 1)
            feat = feat.view(batch_size, -1)  # (B, 32)
            ionosphere_features.append(feat)
        
        # 平均所有时间步的电离层特征
        ionosphere_feat = torch.stack(ionosphere_features, dim=1).mean(dim=1)  # (B, 32)
        
        # 2. 处理每个时间步的物理特征
        physics_features = []
        for t in range(timesteps):
            phys_t = physics_seq[:, t, :]  # (B, F)
            feat = self.physics_encoder(phys_t)  # (B, 32)
            physics_features.append(feat)
        
        # 平均所有时间步的物理特征
        physics_feat = torch.stack(physics_features, dim=1).mean(dim=1)  # (B, 32)
        
        # 3. 特征交互
        combined = torch.cat([ionosphere_feat, physics_feat], dim=1)  # (B, 64)
        encoded = self.interaction_network(combined)  # (B, hidden_dim)
        
        return encoded

class TemporalPhysicsLSTM(nn.Module):
    """时间物理LSTM - 学习时间演变模式"""
    
    def __init__(self, input_dim, hidden_dim=128, num_layers=2):
        super().__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # 物理状态更新门
        self.physics_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        
        self.hidden_dim = hidden_dim
    
    def forward(self, encoded_features):
        """
        Args:
            encoded_features: (B, T, D) 编码后的特征序列
        Returns:
            时间演化特征: (B, hidden_dim)
        """
        # LSTM处理时间序列
        lstm_out, (hidden, cell) = self.lstm(encoded_features)  # lstm_out: (B, T, hidden_dim)
        
        # 使用最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # (B, hidden_dim)
        
        # 物理门控机制
        physics_weight = self.physics_gate(last_output)
        gated_output = last_output * physics_weight
        
        return gated_output

class IonosphereReconstructor(nn.Module):
    """电离层重构模型 - 整合所有模块"""
    
    def __init__(self, nalt=51, nlat=73, nlon=72, physics_feature_dim=20, seq_length=3):
        super().__init__()
        
        print(f"电离层重构模型初始化:")
        print(f"  空间网格: {nalt}x{nlat}x{nlon}")
        print(f"  物理特征维度: {physics_feature_dim}")
        print(f"  序列长度: {seq_length}")
        
        # 模块1: 物理感知编码器
        self.physics_encoder = PhysicsAwareEncoder(
            input_channels=1,
            physics_feature_dim=physics_feature_dim,
            hidden_dim=64
        )
        
        # 模拟LSTM输入（编码器输出的时间展开）
        self.temporal_encoder = TemporalPhysicsLSTM(
            input_dim=64,  # PhysicsAwareEncoder的输出维度
            hidden_dim=128,
            num_layers=2
        )
        
        # 重构解码器
        self.reconstructor = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, nalt * nlat * nlon)
        )
        
        # 物理约束层（可选）
        self.physics_constraint = nn.Linear(physics_feature_dim, nalt * nlat * nlon)
        
        self.nalt = nalt
        self.nlat = nlat
        self.nlon = nlon
    
    def forward(self, ionosphere_seq, physics_seq):
        batch_size, timesteps = ionosphere_seq.shape[:2]
        
        # 1. 为每个时间步编码特征
        time_features = []
        for t in range(timesteps):
            # 提取单个时间步
            ionosphere_t = ionosphere_seq[:, t:t+1, :, :, :]  # (B, 1, H, L, W)
            physics_t = physics_seq[:, t:t+1, :]  # (B, 1, F)
            
            # 编码该时间步
            encoded_t = self.physics_encoder(ionosphere_t, physics_t)  # (B, 64)
            time_features.append(encoded_t)
        
        # 堆叠时间特征 (B, T, 64)
        time_features = torch.stack(time_features, dim=1)
        
        # 2. 时间演化学习
        temporal_features = self.temporal_encoder(time_features)  # (B, 128)
        
        # 3. 重构电离层
        reconstruction = self.reconstructor(temporal_features)  # (B, nalt*nlat*nlon)
        reconstruction = reconstruction.view(batch_size, self.nalt, self.nlat, self.nlon)
        
        # 4. 添加物理约束（使用最后一个时间步的物理特征）
        last_physics = physics_seq[:, -1, :]  # (B, F)
        physics_constraint = self.physics_constraint(last_physics)  # (B, nalt*nlat*nlon)
        physics_constraint = physics_constraint.view(batch_size, self.nalt, self.nlat, self.nlon)
        
        # 将物理约束作为偏置项
        final_reconstruction = reconstruction + 0.1 * physics_constraint
        
        return final_reconstruction

def load_real_data_memory_efficient():
    """加载真实的电离层数据和空间环境指数（内存优化版）"""
    print("\n" + "="*60)
    print("开始加载数据（内存优化版）")
    print("="*60)
    
    cache_manager = DataCacheManager()
    
    try:
        # 1. 加载空间环境指数
        print("1. 加载空间环境指数...")
        excel_path = r"D:\ai+DA\daima\001-365\2020_001-2020_365.xlsx"
        df = pd.read_excel(excel_path, header=None, engine='openpyxl')
        
        # 提取空间环境参数
        physics_data = {}
        if df.shape[1] >= 11:
            physics_data = {
                'BX': df[3].values,
                'BY': df[4].values,
                'BZ': df[5].values,
                'SW_speed': df[6].values,
                'Dst': df[7].values,
                'ap': df[8].values,
                'f107': df[9].values,
                'AE': df[10].values
            }
        
        # 创建时间索引
        start_time = datetime(2020, 1, 1)
        times = [start_time + timedelta(hours=i) for i in range(len(df))]
        physics_df = pd.DataFrame(physics_data, index=times)
        
        # 2. 特征工程
        print("2. 特征工程...")
        features = physics_df.copy()
        
        # 时间特征
        features['hour_sin'] = np.sin(2 * np.pi * physics_df.index.hour / 24)
        features['hour_cos'] = np.cos(2 * np.pi * physics_df.index.hour / 24)
        features['day_sin'] = np.sin(2 * np.pi * physics_df.index.dayofyear / 365)
        features['day_cos'] = np.cos(2 * np.pi * physics_df.index.dayofyear / 365)
        
        # 组合特征
        features['B_total'] = np.sqrt(features['BX']**2 + features['BY']**2 + features['BZ']**2)
        features['vBs'] = features['SW_speed'] * features['BZ'].clip(upper=0)
        
        # 滞后特征
        for col in ['BX', 'BY', 'BZ', 'Dst', 'f107', 'AE']:
            features[f'{col}_lag1'] = features[col].shift(1)
            features[f'{col}_lag2'] = features[col].shift(2)
        
        # 滚动统计
        for col in ['Dst', 'ap', 'AE']:
            features[f'{col}_mean3'] = features[col].rolling(window=3, min_periods=1).mean()
            features[f'{col}_std3'] = features[col].rolling(window=3, min_periods=1).std()
        
        # 填充缺失值
        features = features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        
        # 归一化
        scaler = StandardScaler()
        physics_array = scaler.fit_transform(features.values)
        
        print(f"  物理特征数量: {physics_array.shape[1]}")
        print(f"  特征列: {list(features.columns[:10])}...")
        
        # 3. 加载电离层数据
        print("3. 加载电离层数据...")
        ionosphere_folder = r"D:\ai+DA\daima\001-365"
        nc_files = sorted(glob(os.path.join(ionosphere_folder, "*.nc")))
        
        if not nc_files:
            raise FileNotFoundError(f"在 {ionosphere_folder} 中未找到NC文件")
        
        print(f"  找到 {len(nc_files)} 个NC文件")
        
        # 检查第一个文件获取形状信息
        sample_file = nc_files[0]
        with xr.open_dataset(sample_file) as sample_ds:
            if 'Ne' in sample_ds:
                sample_shape = sample_ds['Ne'].shape  # (51, 73, 72)
                print(f"  单样本形状: {sample_shape}")
            else:
                raise ValueError("NC文件中没有'Ne'变量")
        
        # 确定总形状
        total_time_steps = len(nc_files)
        full_shape = (total_time_steps,) + sample_shape
        print(f"  总数据形状: {full_shape}")
        
        # 4. 检查原始数据缓存
        print("4. 检查/创建原始数据缓存...")
        raw_cache_name = "ionosphere_raw"
        raw_cache_path = os.path.join(cache_manager.cache_dir, f"{raw_cache_name}.dat")
        
        if cache_manager.is_cache_valid(raw_cache_name, full_shape):
            print(f"  使用已缓存的原始数据: {raw_cache_path}")
            ionosphere_raw = np.memmap(raw_cache_path, dtype=np.float32, mode='r', shape=full_shape)
        else:
            print(f"  创建新的原始数据缓存...")
            
            # 删除旧缓存文件
            if os.path.exists(raw_cache_path):
                os.remove(raw_cache_path)
            
            # 创建内存映射文件
            ionosphere_raw = np.memmap(raw_cache_path, dtype=np.float32, mode='w+', shape=full_shape)
            
            # 分块加载数据
            print(f"  分块加载数据（每块10个文件）...")
            chunk_size = 10  # 小批量加载，避免内存占用
            
            for chunk_start in range(0, len(nc_files), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(nc_files))
                chunk_files = nc_files[chunk_start:chunk_end]
                
                chunk_data = []
                for file_path in chunk_files:
                    try:
                        with xr.open_dataset(file_path) as ds:
                            if 'Ne' in ds:
                                ne_data = ds['Ne'].values.astype(np.float32)
                                # 处理可能的NaN
                                ne_data = np.nan_to_num(ne_data, nan=0.0)
                                chunk_data.append(ne_data)
                            else:
                                print(f"  警告: {os.path.basename(file_path)} 中没有'Ne'变量")
                                chunk_data.append(np.zeros(sample_shape, dtype=np.float32))
                    except Exception as e:
                        print(f"  警告: 无法读取文件 {os.path.basename(file_path)}: {e}")
                        chunk_data.append(np.zeros(sample_shape, dtype=np.float32))
                
                # 保存到内存映射
                if chunk_data:
                    chunk_array = np.array(chunk_data)
                    ionosphere_raw[chunk_start:chunk_end] = chunk_array
                
                # 进度显示
                if (chunk_start // chunk_size) % 10 == 0:
                    print(f"    已加载 {chunk_end}/{len(nc_files)} 个文件")
                
                # 清理内存
                del chunk_data, chunk_array
                gc.collect()
            
            # 保存缓存信息
            cache_manager.save_cache_info(raw_cache_name, full_shape)
            ionosphere_raw.flush()
            print("  原始数据缓存完成")
        
        # 5. 计算归一化统计量
        print("5. 计算归一化统计量...")
        stats_cache_name = "ionosphere_stats"
        stats_info_path = cache_manager.get_cache_info_path(stats_cache_name)
        
        if os.path.exists(stats_info_path):
            stats_info = cache_manager.load_cache_info(stats_cache_name)
            mean_val = stats_info.get('mean', 0)
            std_val = stats_info.get('std', 1)
            print(f"  使用缓存的统计量: mean={mean_val:.4e}, std={std_val:.4e}")
        else:
            print(f"  计算新的统计量（分块计算）...")
            
            # 分块计算均值和标准差
            chunk_size = 50  # 小批量计算
            total_sum = 0
            total_sq_sum = 0
            total_count = 0
            
            for i in range(0, total_time_steps, chunk_size):
                chunk_end = min(i + chunk_size, total_time_steps)
                chunk = ionosphere_raw[i:chunk_end].copy()
                
                # 对数变换（log1p）
                chunk = np.clip(chunk, 0, 1e6)  # 限制范围
                chunk_log = np.log1p(chunk)  # log(1+x)
                
                chunk_flat = chunk_log.flatten()
                total_sum += np.sum(chunk_flat)
                total_sq_sum += np.sum(chunk_flat**2)
                total_count += len(chunk_flat)
                
                del chunk, chunk_log, chunk_flat
                gc.collect()
            
            mean_val = total_sum / total_count
            std_val = np.sqrt(total_sq_sum / total_count - mean_val**2)
            
            # 保存统计量
            cache_manager.save_cache_info(stats_cache_name, full_shape, mean_val, std_val)
            print(f"  计算完成: mean={mean_val:.4e}, std={std_val:.4e}")
        
        # 6. 创建归一化数据缓存
        print("6. 创建归一化数据缓存...")
        norm_cache_name = "ionosphere_normalized"
        norm_cache_path = os.path.join(cache_manager.cache_dir, f"{norm_cache_name}.dat")
        
        if cache_manager.is_cache_valid(norm_cache_name, full_shape):
            print(f"  使用已缓存的归一化数据")
            ionosphere_norm = np.memmap(norm_cache_path, dtype=np.float32, mode='r', shape=full_shape)
        else:
            print(f"  创建新的归一化缓存...")
            
            # 删除旧缓存文件
            if os.path.exists(norm_cache_path):
                os.remove(norm_cache_path)
            
            # 创建内存映射文件
            ionosphere_norm = np.memmap(norm_cache_path, dtype=np.float32, mode='w+', shape=full_shape)
            
            # 分块归一化
            chunk_size = 20  # 小批量处理
            
            for i in range(0, total_time_steps, chunk_size):
                chunk_end = min(i + chunk_size, total_time_steps)
                
                # 读取原始数据块
                chunk = ionosphere_raw[i:chunk_end].copy()
                
                # 处理异常值
                chunk = np.nan_to_num(chunk, nan=0.0, posinf=1e6, neginf=-1e6)
                chunk = np.clip(chunk, 0, 1e6)
                
                # 对数变换和归一化
                chunk_log = np.log1p(chunk)
                chunk_norm = (chunk_log - mean_val) / (std_val + 1e-8)  # 防止除零
                
                # 保存到内存映射
                ionosphere_norm[i:chunk_end] = chunk_norm
                
                # 进度显示
                if (i // chunk_size) % 5 == 0:
                    print(f"    已归一化 {chunk_end}/{total_time_steps} 个时间步")
                
                del chunk, chunk_log, chunk_norm
                gc.collect()
            
            # 保存缓存信息
            cache_manager.save_cache_info(norm_cache_name, full_shape)
            ionosphere_norm.flush()
            print("  归一化缓存完成")
        
        # 7. 数据对齐
        print("7. 数据对齐...")
        min_length = min(len(ionosphere_norm), len(physics_array))
        ionosphere_norm = ionosphere_norm[:min_length]
        physics_array = physics_array[:min_length]
        
        print(f"  对齐后数据长度: {min_length}")
        print(f"  电离层数据形状: {ionosphere_norm.shape}")
        print(f"  物理数据形状: {physics_array.shape}")
        
        # 8. 数据验证
        print("8. 数据验证...")
        
        # 检查数据范围
        sample_idx = 0
        ionosphere_sample = ionosphere_norm[sample_idx]
        physics_sample = physics_array[sample_idx]
        
        print(f"  电离层数据范围: [{ionosphere_sample.min():.4f}, {ionosphere_sample.max():.4f}]")
        print(f"  电离层数据均值: {ionosphere_sample.mean():.4f}")
        print(f"  物理数据范围: [{physics_sample.min():.4f}, {physics_sample.max():.4f}]")
        
        # 检查是否全为0
        if np.all(ionosphere_sample == 0):
            raise ValueError("电离层数据全为0！缓存可能有问题")
        
        # 检查是否有NaN
        if np.isnan(ionosphere_sample).any():
            raise ValueError("电离层数据包含NaN！")
        
        if np.isnan(physics_sample).any():
            raise ValueError("物理数据包含NaN！")
        
        print("✅ 数据加载完成！")
        print(f"   总内存占用: ~{(ionosphere_norm.nbytes + physics_array.nbytes) / 1024**2:.1f} MB")
        print(f"   缓存位置: {cache_manager.cache_dir}")
        
        return ionosphere_norm, physics_array, features.columns.tolist()
        
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        raise

def train_model(continue_training=False, checkpoint_path=None, additional_epochs=50):
    """训练模型主函数 - 支持继续训练"""
    print("\n" + "="*60)
    if continue_training:
        print("继续训练电离层重构模型")
    else:
        print("开始训练电离层重构模型")
    print("="*60)
    
    # 清理内存
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    try:
        # 1. 加载数据
        print("加载数据...")
        ionosphere_data, physics_data, feature_names = load_real_data_memory_efficient()
                
        # 2. 创建数据集
        seq_length = 3
        dataset = MemoryEfficientIonosphereDataset(ionosphere_data, physics_data, seq_length=seq_length)
        
        # 划分训练集和验证集
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset, [train_size, val_size]
        )
        
        print(f"\n数据集划分:")
        print(f"  训练集: {train_size} 个样本")
        print(f"  验证集: {val_size} 个样本")
        
        # 3. 创建数据加载器
        batch_size = 4
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # 4. 创建模型
        physics_feature_dim = physics_data.shape[1]
        model = IonosphereReconstructor(
            nalt=51,
            nlat=73,
            nlon=72,
            physics_feature_dim=physics_feature_dim,
            seq_length=seq_length
        )
        
        # 5. 更好的模型初始化
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)
        
        model.apply(init_weights)
        model = model.to(device)
        
        # 6. 更保守的优化器设置
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        
        # 7. 训练参数初始化
        start_epoch = 0
        train_losses = []
        val_losses = []
        best_val_loss = float('inf')
        patience = 500
        patience_counter = 0
        
        # 8. 梯度裁剪参数
        max_grad_norm = 1.0
        
        # 9. 加载检查点（如果需要）
        if continue_training:
            checkpoint_path = checkpoint_path or 'best_ionosphere_model.pth'
            
            if os.path.exists(checkpoint_path):
                print(f"\n加载检查点: {checkpoint_path}")
                
                try:
                    checkpoint = torch.load(checkpoint_path, map_location=device)
                    
                    # 加载模型状态
                    model.load_state_dict(checkpoint['model_state_dict'])
                    
                    # 加载优化器状态
                    if 'optimizer_state_dict' in checkpoint:
                        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    
                    # 恢复训练历史
                    if 'train_losses' in checkpoint:
                        train_losses = checkpoint['train_losses']
                    if 'val_losses' in checkpoint:
                        val_losses = checkpoint['val_losses']
                    
                    # 恢复最佳损失和轮次
                    if 'best_val_loss' in checkpoint:
                        best_val_loss = checkpoint['best_val_loss']
                        print(f"  检查点中的最佳损失: {best_val_loss:.6f}")
                    if 'epoch' in checkpoint:
                        start_epoch = checkpoint['epoch']
                    
                    print(f"  成功加载检查点:")
                    print(f"    起始轮次: {start_epoch}")
                    print(f"    训练损失历史长度: {len(train_losses)}")
                    print(f"    检查点最佳验证损失: {best_val_loss:.6f}")
                    
                    # 如果检查点损失异常，重置为随机初始化
                    if best_val_loss > 1000:
                        print("⚠️  检查点损失异常，重新初始化模型...")
                        model.apply(init_weights)
                        start_epoch = 0
                        train_losses = []
                        val_losses = []
                        best_val_loss = float('inf')
                    
                except Exception as e:
                    print(f"❌ 加载检查点失败: {e}")
                    print("⚠️  将开始新的训练")
                    start_epoch = 0
                    train_losses = []
                    val_losses = []
                    best_val_loss = float('inf')
            else:
                print(f"❌ 检查点文件不存在: {checkpoint_path}")
                print("⚠️  将开始新的训练")
        
        # 10. 设置总训练轮次
        if continue_training:
            num_epochs = start_epoch + additional_epochs
            print(f"\n继续训练: 从第 {start_epoch} 轮开始，共训练 {num_epochs} 轮")
        else:
            num_epochs = 10
            print(f"\n开始新训练，共 {num_epochs} 轮...")
        
        print(f"优化器: AdamW, 学习率: {optimizer.param_groups[0]['lr']:.2e}")
        print(f"梯度裁剪: {max_grad_norm}")
        print("注意: 前5轮不会保存模型")
        
        # 11. 训练循环
        for epoch in range(start_epoch, num_epochs):
            current_epoch = epoch + 1
            
            # 训练阶段
            model.train()
            epoch_train_loss = 0
            
            for ionosphere_seq, physics_seq, targets in train_loader:
                ionosphere_seq = ionosphere_seq.to(device)
                physics_seq = physics_seq.to(device)
                targets = targets.to(device)
                
                # 前向传播
                predictions = model(ionosphere_seq, physics_seq)
                
                # 计算损失
                loss = F.mse_loss(predictions, targets)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                
                optimizer.step()
                
                epoch_train_loss += loss.item()
            
            avg_train_loss = epoch_train_loss / len(train_loader)
            train_losses.append(avg_train_loss)
            
            # 验证阶段
            model.eval()
            epoch_val_loss = 0
            
            with torch.no_grad():
                for ionosphere_seq, physics_seq, targets in val_loader:
                    ionosphere_seq = ionosphere_seq.to(device)
                    physics_seq = physics_seq.to(device)
                    targets = targets.to(device)
                    
                    predictions = model(ionosphere_seq, physics_seq)
                    loss = F.mse_loss(predictions, targets)
                    
                    epoch_val_loss += loss.item()
            
            avg_val_loss = epoch_val_loss / len(val_loader)
            val_losses.append(avg_val_loss)
            
            # 学习率调整
            scheduler.step()
            
            # 打印进度
            if (current_epoch) % 5 == 0 or current_epoch == 1:
                print(f"Epoch [{current_epoch:03d}/{num_epochs}] - "
                      f"训练损失: {avg_train_loss:.6f}, "
                      f"验证损失: {avg_val_loss:.6f}, "
                      f"LR: {optimizer.param_groups[0]['lr']:.2e}")
                
                # 检查梯度是否正常
                total_norm = 0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                if current_epoch % 10 == 0:  # 每10轮打印一次梯度
                    print(f"     梯度范数: {total_norm:.4f}")
            
            # 模型保存策略
            if current_epoch >= 5:
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    
                    # 保存最佳模型
                    checkpoint_data = {
                        'epoch': current_epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'train_losses': train_losses,
                        'val_losses': val_losses,
                        'best_val_loss': best_val_loss,
                        'feature_names': feature_names,
                        'physics_feature_dim': physics_feature_dim,
                        'seq_length': seq_length,
                        'save_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    }
                    
                    torch.save(checkpoint_data, 'best_ionosphere_model.pth')
                    
                    print(f"  ✅ 保存最佳模型 (验证损失: {best_val_loss:.6f})")
                    
                    # 每25轮额外保存一个检查点
                    if current_epoch % 25 == 0:
                        backup_path = f"checkpoint_epoch_{current_epoch}.pth"
                        torch.save(checkpoint_data, backup_path)
                        print(f"  📁 保存检查点: {backup_path}")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"\n早停触发，在 {current_epoch} 轮停止训练")
                        break
            else:
                # 前25轮只跟踪最佳损失，不保存模型
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
        
        # 12. 训练完成后保存最终模型
        if current_epoch >= 5:
            final_checkpoint = {
                'epoch': current_epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_losses': train_losses,
                'val_losses': val_losses,
                'best_val_loss': best_val_loss,
                'feature_names': feature_names,
                'physics_feature_dim': physics_feature_dim,
                'seq_length': seq_length,
                'save_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'is_final': True
            }
            
            torch.save(final_checkpoint, 'final_ionosphere_model.pth')
            
            print(f"\n✅ 最终模型已保存: final_ionosphere_model.pth")
        
        # 13. 训练完成
        print(f"\n训练完成!")
        print(f"起始轮次: {start_epoch}")
        print(f"最终轮次: {current_epoch}")
        print(f"总训练轮次: {len(train_losses)}")
        print(f"最佳验证损失: {best_val_loss:.6f}")
        
        # 14. 可视化训练过程
        visualize_training_progress(train_losses, val_losses, start_epoch)
        
        # 15. 在验证集上进行预测（归一化尺度）
        print("\n在验证集上进行预测...")
        model.eval()
        
        predictions_list = []
        targets_list = []
        
        with torch.no_grad():
            for ionosphere_seq, physics_seq, targets in val_loader:
                ionosphere_seq = ionosphere_seq.to(device)
                physics_seq = physics_seq.to(device)
                targets = targets.to(device)
                
                predictions = model(ionosphere_seq, physics_seq)
                
                predictions_list.append(predictions.cpu())
                targets_list.append(targets.cpu())
        
        # 合并所有批次
        all_predictions = torch.cat(predictions_list, dim=0)
        all_targets = torch.cat(targets_list, dim=0)
        
        # 计算指标（归一化尺度）
        mae = F.l1_loss(all_predictions, all_targets).item()
        rmse = torch.sqrt(F.mse_loss(all_predictions, all_targets)).item()
        
        print(f"验证集性能（归一化尺度）:")
        print(f"  MAE: {mae:.6f}")
        print(f"  RMSE: {rmse:.6f}")
        
        # 16. 可视化一些预测结果（归一化尺度）
        visualize_predictions_normalized(all_predictions, all_targets)
        
        return model, {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'best_val_loss': best_val_loss,
            'mae_norm': mae,
            'rmse_norm': rmse,
            'feature_names': feature_names,
            'start_epoch': start_epoch,
            'final_epoch': current_epoch,
            'total_epochs': len(train_losses)
        }
        
    except Exception as e:
        print(f"❌ 训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def save_training_summary(train_losses, val_losses, best_val_loss, feature_names):
    """保存训练总结"""
    summary = {
        'training_summary': {
            'total_epochs': len(train_losses),
            'best_validation_loss': float(best_val_loss),
            'final_training_loss': float(train_losses[-1]) if train_losses else None,
            'final_validation_loss': float(val_losses[-1]) if val_losses else None,
            'save_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        },
        'data_info': {
            'feature_count': len(feature_names),
            'features_used': feature_names[:20]  # 只保存前20个特征名
        }
    }
    
    import json
    with open('training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print("✅ 训练总结已保存: training_summary.json")


def visualize_training_progress(train_losses, val_losses, start_epoch=0):
    """可视化训练过程"""
    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    epochs = range(len(train_losses))
    
    plt.plot(epochs, train_losses, 'b-', label='训练损失', linewidth=2)
    plt.plot(epochs, val_losses, 'r-', label='验证损失', linewidth=2)
    
    if start_epoch > 0:
        plt.axvline(x=start_epoch, color='green', linestyle='--', 
                   alpha=0.7, label=f'继续训练起点({start_epoch})')
    
    plt.axvline(x=25, color='gray', linestyle='--', alpha=0.5, label='开始保存模型(25)')
    
    plt.xlabel('轮次')
    plt.ylabel('损失值')
    plt.title('训练过程')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_losses, 'b-', linewidth=2)
    
    if start_epoch > 0:
        plt.axvline(x=start_epoch, color='green', linestyle='--', alpha=0.7)
    
    plt.axvline(x=25, color='gray', linestyle='--', alpha=0.5)
    plt.yscale('log')
    plt.xlabel('轮次')
    plt.ylabel('损失值 (对数)')
    plt.title('训练损失 (对数尺度)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_progress.png', dpi=150, bbox_inches='tight')
    plt.show()


def continue_training_interactive():
    """交互式继续训练"""
    print("\n" + "="*60)
    print("继续训练选项")
    print("="*60)
    
    # 检查可用的模型文件
    model_files = []
    if os.path.exists('best_ionosphere_model.pth'):
        model_files.append(('best_ionosphere_model.pth', '最佳模型'))
    if os.path.exists('final_ionosphere_model.pth'):
        model_files.append(('final_ionosphere_model.pth', '最终模型'))
    
    # 查找其他检查点
    checkpoint_files = glob('checkpoint_epoch_*.pth')
    for file in checkpoint_files:
        model_files.append((file, f'检查点 {os.path.basename(file)}'))
    
    if not model_files:
        print("❌ 未找到可用的模型文件，请先进行训练")
        return None, None
    
    print("可用的模型文件:")
    for i, (file_path, desc) in enumerate(model_files):
        try:
            checkpoint = torch.load(file_path, map_location='cpu')
            epochs = checkpoint.get('epoch', '未知')
            loss = checkpoint.get('best_val_loss', '未知')
            print(f"  {i+1}. {desc}")
            print(f"     文件: {file_path}")
            print(f"     轮次: {epochs}, 最佳损失: {loss:.6f if isinstance(loss, float) else loss}")
        except:
            print(f"  {i+1}. {desc} (文件可能损坏)")
    
    # 选择模型文件
    while True:
        try:
            choice = input(f"\n请选择要加载的模型 (1-{len(model_files)}) 或输入 'q' 退出: ").strip()
            
            if choice.lower() == 'q':
                return None, None
            
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(model_files):
                selected_file = model_files[choice_idx][0]
                break
            else:
                print(f"❌ 请输入 1 到 {len(model_files)} 之间的数字")
        except ValueError:
            print("❌ 请输入有效的数字")
    
    # 询问继续训练的轮数
    while True:
        try:
            additional_epochs = input("请输入要增加的训练轮数 (默认50): ").strip()
            if not additional_epochs:
                additional_epochs = 50
                break
            additional_epochs = int(additional_epochs)
            if additional_epochs > 0:
                break
            else:
                print("❌ 轮数必须大于0")
        except ValueError:
            print("❌ 请输入有效的数字")
    
    print(f"\n开始继续训练:")
    print(f"  加载模型: {selected_file}")
    print(f"  增加轮数: {additional_epochs}")
    
    # 开始继续训练 - 使用更新后的函数签名
    return train_model(
        continue_training=True,
        checkpoint_path=selected_file,
        additional_epochs=additional_epochs
    )

def visualize_predictions_normalized(predictions_norm, targets_norm, num_samples=5):
    """可视化归一化尺度的预测结果"""
    predictions_norm = predictions_norm.numpy()
    targets_norm = targets_norm.numpy()
    
    # 选择几个高度层进行可视化
    height_layers = [10, 25, 40]
    
    for sample_idx in range(min(num_samples, len(predictions_norm))):
        fig, axes = plt.subplots(len(height_layers), 3, figsize=(15, 10))
        
        for i, height in enumerate(height_layers):
            # 预测结果
            ax1 = axes[i, 0]
            im1 = ax1.imshow(predictions_norm[sample_idx, height], cmap='jet')
            ax1.set_title(f'预测 (高度{height})')
            ax1.set_xlabel('经度')
            ax1.set_ylabel('纬度')
            plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
            
            # 真实结果
            ax2 = axes[i, 1]
            im2 = ax2.imshow(targets_norm[sample_idx, height], cmap='jet')
            ax2.set_title(f'真实 (高度{height})')
            ax2.set_xlabel('经度')
            ax2.set_ylabel('纬度')
            plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
            
            # 绝对误差
            ax3 = axes[i, 2]
            error = predictions_norm[sample_idx, height] - targets_norm[sample_idx, height]
            vmax = max(np.abs(error.min()), error.max())
            im3 = ax3.imshow(error, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
            ax3.set_title(f'误差 (高度{height})')
            ax3.set_xlabel('经度')
            ax3.set_ylabel('纬度')
            plt.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
        
        plt.suptitle(f'归一化尺度预测 - 样本 {sample_idx}')
        plt.tight_layout()
        plt.savefig(f'prediction_norm_sample_{sample_idx}.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    print(f"\n归一化尺度预测统计:")
    print(f"  预测范围: [{predictions_norm.min():.2f}, {predictions_norm.max():.2f}]")
    print(f"  真实范围: [{targets_norm.min():.2f}, {targets_norm.max():.2f}]")


# 在 physics_informed_ionosphere_reconstruction.py 的 main() 函数中修改：
def analyze_physics_drivers():
    print('选择分析对象')
    print("1. 特征分析")
    print("2. TEC")
    while True:
        choice = input("请选择 (1-2): ").strip()
        if choice == "1":
            import ceshi
            ceshi.main()
            break
        elif choice == "2":
            import TEC
            TEC.wqc()
            break
        else:
            print("❌ 无效选择，请重新输入")
def main():
    """主函数"""
    print(f"设备: {device}")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"当前时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 训练选项
        print("训练选项:")
        print("1. 开始新训练")
        print("2. 继续训练")
        print("3. 分析物理驱动因素")  # ← 新增选项
        print("4. 退出")
        
        while True:
            choice = input("请选择 (1-4): ").strip()
            
            if choice == "1":
                print("\n开始新训练...")
                model, training_info = train_model(continue_training=False)
                break
            elif choice == "2":
                model, training_info = continue_training_interactive()
                break
            elif choice == "3":  # ← 新增的分析选项
                print("\n开始物理驱动因素分析...")
                analyze_physics_drivers()  # ← 调用新函数
                return
            elif choice == "4":
                print("\n退出程序")
                return
            else:
                print("❌ 无效选择，请重新输入")
        
        # ... 原有代码继续 ...
        
        if model is not None:

            print("训练成功完成!")

            
            # 显示训练信息
            print(f"\n训练摘要:")
            print(f"  起始轮次: {training_info.get('start_epoch', 0)}")
            print(f"  最终轮次: {training_info.get('final_epoch', 0)}")
            print(f"  总训练轮次: {training_info.get('total_epochs', 0)}")
            print(f"  最佳验证损失: {training_info.get('best_val_loss', 0):.6f}")
            print(f"  归一化尺度MAE: {training_info.get('mae_norm', 0):.6f}")
            print(f"  归一化尺度RMSE: {training_info.get('rmse_norm', 0):.6f}")
            
            feature_names = training_info.get('feature_names', [])
            if feature_names:
                print(f"\n使用的物理特征 ({len(feature_names)}个):")
                for i, name in enumerate(feature_names[:10]):
                    print(f"  {i+1}. {name}")
                if len(feature_names) > 10:
                    print(f"  ... 还有 {len(feature_names) - 10} 个特征")
            
            print(f"\n模型文件:")
            print(f"  best_ionosphere_model.pth - 最佳模型")
            print(f"  final_ionosphere_model.pth - 最终模型")
            print(f"  training_progress.png - 训练过程图")
            
            
        else:
            print("\n❌ 训练失败!")
            
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc()

def make_predictions(model, val_dataset, normalization_info, num_samples=5):
    """生成预测结果（带反归一化）"""
    model.eval()
    
    predictions_list = []
    targets_list = []
    
    # 反归一化参数
    ionosphere_mean = normalization_info['ionosphere_mean']
    ionosphere_std = normalization_info['ionosphere_std']
    
    with torch.no_grad():
        for i in range(min(num_samples, len(val_dataset))):
            ionosphere_seq, physics_seq, target = val_dataset[i]
            
            ionosphere_seq = ionosphere_seq.unsqueeze(0).to(device)
            physics_seq = physics_seq.unsqueeze(0).to(device)
            target = target.unsqueeze(0).to(device)
            
            prediction_norm = model(ionosphere_seq, physics_seq)
            
            # 反归一化
            prediction_cpu = prediction_norm.cpu().numpy()
            target_cpu = target.cpu().numpy()
            
            # 1. 反标准化
            prediction_real_log = prediction_cpu * ionosphere_std + ionosphere_mean
            target_real_log = target_cpu * ionosphere_std + ionosphere_mean
            
            # 2. 反对数变换
            prediction_real = np.expm1(prediction_real_log)
            target_real = np.expm1(target_real_log)
            
            predictions_list.append(prediction_real.squeeze())
            targets_list.append(target_real.squeeze())
    
    return np.array(predictions_list), np.array(targets_list)


if __name__ == "__main__":
    main()