"""
辅助函数
"""
import torch
import numpy as np
import random
import yaml
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


def set_seed(seed: int = 42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: Path) -> Dict[str, Any]:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        if config_path.suffix == '.yaml' or config_path.suffix == '.yml':
            return yaml.safe_load(f)
        elif config_path.suffix == '.json':
            return json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def save_config(config: Dict[str, Any], config_path: Path):
    """保存配置文件"""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        if config_path.suffix == '.yaml' or config_path.suffix == '.yml':
            yaml.dump(config, f, default_flow_style=False)
        elif config_path.suffix == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported config file format: {config_path.suffix}")


def compute_grad_norm(model: torch.nn.Module) -> float:
    """计算梯度范数"""
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def compute_param_norm(model: torch.nn.Module) -> float:
    """计算参数范数"""
    total_norm = 0.0
    for p in model.parameters():
        param_norm = p.data.norm(2)
        total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def clip_grad_norm(model: torch.nn.Module, max_norm: float = 1.0) -> float:
    """裁剪梯度"""
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)


def flatten_dict(d: Dict[str, Any], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
    """展平嵌套字典"""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def unflatten_dict(d: Dict[str, Any], sep: str = '.') -> Dict[str, Any]:
    """恢复嵌套字典"""
    result = {}
    for key, value in d.items():
        parts = key.split(sep)
        current = result
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = value
    return result


def create_experiment_name(config: Dict[str, Any], 
                         extra_info: Optional[str] = None) -> str:
    """创建实验名称"""
    import time
    
    # 提取关键信息
    algorithm = config.get('algorithm', {}).get('name', 'unknown')
    scenario = config.get('environment', {}).get('scenario_name', 'unknown')
    num_agents = config.get('environment', {}).get('num_agents', 0)
    
    # 时间戳
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # 构建名称
    name = f"{algorithm}_{scenario}_{num_agents}agents_{timestamp}"
    
    if extra_info:
        name = f"{name}_{extra_info}"
    
    return name


def check_gpu_available() -> bool:
    """检查GPU是否可用"""
    return torch.cuda.is_available()


def get_device(device_name: str = "auto") -> torch.device:
    """获取设备"""
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device_name == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Using CPU instead.")
        device_name = "cpu"
    
    return torch.device(device_name)


def print_model_info(model: torch.nn.Module):
    """打印模型信息"""
    print("=" * 80)
    print("Model Architecture")
    print("=" * 80)
    print(model)
    print("-" * 80)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Non-trainable parameters: {total_params - trainable_params:,}")
    print("=" * 80)


def compute_flops(model: torch.nn.Module, input_size: Tuple[int, ...]) -> float:
    """计算模型FLOPs（近似值）"""
    # 这是一个简化的计算，实际FLOPs可能不同
    from fvcore.nn import FlopCountAnalysis
    
    try:
        input_tensor = torch.randn(1, *input_size)
        flops = FlopCountAnalysis(model, input_tensor)
        return flops.total()
    except:
        # 如果fvcore不可用，返回估计值
        total_params = sum(p.numel() for p in model.parameters())
        return total_params * 2  # 粗略估计：每个参数2次操作


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                   epoch: int, loss: float, path: Path, 
                   extra_info: Optional[Dict[str, Any]] = None):
    """保存检查点"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    
    if extra_info:
        checkpoint.update(extra_info)
    
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to: {path}")


def load_checkpoint(path: Path, model: torch.nn.Module, 
                   optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
    """加载检查点"""
    checkpoint = torch.load(path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from: {path}")
    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Loss: {checkpoint.get('loss', 'N/A'):.4f}")
    
    return checkpoint


def normalize_obs(obs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, 
                 eps: float = 1e-8) -> torch.Tensor:
    """标准化观测"""
    return (obs - mean) / (std + eps)


def denormalize_obs(obs: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """反标准化观测"""
    return obs * std + mean


class RunningMeanStd:
    """在线计算运行均值和标准差"""
    
    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-8):
        self.mean = torch.zeros(shape, dtype=torch.float32)
        self.var = torch.ones(shape, dtype=torch.float32)
        self.count = epsilon
        
    def update(self, x: torch.Tensor):
        """更新统计量"""
        batch_mean = torch.mean(x, dim=0)
        batch_var = torch.var(x, dim=0, unbiased=False)
        batch_count = x.shape[0]
        
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        # 更新均值
        self.mean = self.mean + delta * batch_count / total_count
        
        # 更新方差
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + torch.square(delta) * self.count * batch_count / total_count
        self.var = M2 / total_count
        
        self.count = total_count
    
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """标准化输入"""
        return (x - self.mean) / torch.sqrt(self.var + 1e-8)
    
    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """反标准化输入"""
        return x * torch.sqrt(self.var + 1e-8) + self.mean