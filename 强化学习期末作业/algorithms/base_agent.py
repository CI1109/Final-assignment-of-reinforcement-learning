"""
强化学习智能体基类
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any


class BaseAgent(ABC):
    """智能体基类"""
    
    def __init__(self, obs_dim: int, action_dim: int, config: Dict):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        self.device = config.get('device', 'cpu')
        
        # 初始化网络
        self._init_networks()
        
        # 初始化优化器
        self._init_optimizers()
        
        # 训练统计
        self.total_steps = 0
        self.episode_rewards = []
        
    @abstractmethod
    def _init_networks(self):
        """初始化网络结构"""
        pass
    
    @abstractmethod
    def _init_optimizers(self):
        """初始化优化器"""
        pass
    
    @abstractmethod
    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        选择动作
        
        Args:
            obs: 观测 (num_agents, obs_dim)
            deterministic: 是否确定性选择
            
        Returns:
            actions: 动作 (num_agents, action_dim)
            log_probs: 对数概率 (num_agents,)
        """
        pass
    
    @abstractmethod
    def update(self, buffer: Any) -> Dict[str, float]:
        """更新网络参数"""
        pass
    
    @abstractmethod
    def save(self, path: str):
        """保存模型"""
        pass
    
    @abstractmethod
    def load(self, path: str):
        """加载模型"""
        pass
    
    def set_train_mode(self):
        """设置为训练模式"""
        pass
    
    def set_eval_mode(self):
        """设置为评估模式"""
        pass


class PPOBuffer:
    """PPO算法专用缓冲区"""
    
    def __init__(self, num_agents: int, obs_dim: int, action_dim: int, 
                 buffer_size: int, device: str = 'cpu'):
        self.num_agents = num_agents
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.buffer_size = buffer_size
        self.device = device
        
        # 初始化缓冲区
        self.reset()
    
    def reset(self):
        """重置缓冲区"""
        self.observations = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []
        
        self.pos = 0
    
    def add(self, obs: torch.Tensor, action: torch.Tensor, log_prob: torch.Tensor,
            reward: torch.Tensor, value: torch.Tensor, done: torch.Tensor):
        """添加一条经验"""
        self.observations.append(obs.cpu().clone())
        self.actions.append(action.cpu().clone())
        self.log_probs.append(log_prob.cpu().clone())
        self.rewards.append(reward.cpu().clone())
        self.values.append(value.cpu().clone())
        self.dones.append(done.cpu().clone())
        
        self.pos += 1
    
    def get(self) -> Dict[str, torch.Tensor]:
        """获取所有数据"""
        observations = torch.stack(self.observations).to(self.device)
        actions = torch.stack(self.actions).to(self.device)
        log_probs = torch.stack(self.log_probs).to(self.device)
        rewards = torch.stack(self.rewards).to(self.device)
        values = torch.stack(self.values).to(self.device)
        dones = torch.stack(self.dones).to(self.device)
        
        return {
            'observations': observations,
            'actions': actions,
            'log_probs': log_probs,
            'rewards': rewards,
            'values': values,
            'dones': dones
        }
    
    def is_full(self) -> bool:
        """缓冲区是否已满"""
        return self.pos >= self.buffer_size
    
    def __len__(self):
        return self.pos