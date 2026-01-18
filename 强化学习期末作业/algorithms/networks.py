"""
神经网络定义
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np


class MLPNetwork(nn.Module):
    """多层感知机"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int] = None,
                 activation: str = "relu", output_activation: str = None):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [64, 64]
        
        layers = []
        prev_dim = input_dim
        
        # 隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            elif activation == "elu":
                layers.append(nn.ELU())
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, output_dim))
        if output_activation == "tanh":
            layers.append(nn.Tanh())
        elif output_activation == "sigmoid":
            layers.append(nn.Sigmoid())
        elif output_activation == "softmax":
            layers.append(nn.Softmax(dim=-1))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class ActorNetwork(nn.Module):
    """策略网络（Actor）"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] = None,
                 log_std_init: float = -0.5, activation: str = "relu"):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [64, 64]
        
        # 特征提取层
        layers = []
        prev_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # 均值输出层
        self.mu_layer = nn.Linear(prev_dim, action_dim)
        
        # 对数标准差参数（可学习）
        self.log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Returns:
            action: 动作
            log_prob: 对数概率
        """
        features = self.feature_extractor(obs)
        mu = torch.tanh(self.mu_layer(features))  # 限制在[-1, 1]之间
        
        # 标准差
        log_std = self.log_std.clamp(-20, 2)  # 限制范围
        std = torch.exp(log_std)
        
        # 创建分布
        dist = torch.distributions.Normal(mu, std)
        
        if deterministic:
            action = mu
        else:
            action = dist.rsample()  # 重参数化采样
        
        # 限制动作范围
        action = torch.clamp(action, -1.0, 1.0)
        
        # 计算对数概率（考虑tanh变换）
        log_prob = dist.log_prob(action).sum(dim=-1)
        log_prob -= torch.log(1 - torch.tanh(action).pow(2) + 1e-6).sum(dim=-1)
        
        return action, log_prob
    
    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """评估给定状态和动作"""
        features = self.feature_extractor(obs)
        mu = torch.tanh(self.mu_layer(features))
        
        log_std = self.log_std.clamp(-20, 2)
        std = torch.exp(log_std)
        
        dist = torch.distributions.Normal(mu, std)
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        log_prob -= torch.log(1 - torch.tanh(action).pow(2) + 1e-6).sum(dim=-1)
        
        entropy = dist.entropy().sum(dim=-1)
        
        return log_prob, entropy


class CriticNetwork(nn.Module):
    """价值网络（Critic）"""
    
    def __init__(self, input_dim: int, hidden_dims: List[int] = None, activation: str = "relu"):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [64, 64]
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=1.0)
            nn.init.constant_(module.bias, 0.0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SharedActorCritic(nn.Module):
    """共享参数的Actor-Critic网络（用于CPPO）"""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] = None,
                 log_std_init: float = -0.5, activation: str = "relu"):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [128, 128]
        
        # 共享特征提取层
        layers = []
        prev_dim = obs_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "relu":
                layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.shared_layers = nn.Sequential(*layers)
        
        # Actor分支
        self.actor_mu = nn.Linear(prev_dim, action_dim)
        self.actor_log_std = nn.Parameter(torch.ones(action_dim) * log_std_init)
        
        # Critic分支
        self.critic = nn.Linear(prev_dim, 1)
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module is self.actor_mu:
                nn.init.orthogonal_(module.weight, gain=0.01)
            elif module is self.critic:
                nn.init.orthogonal_(module.weight, gain=1.0)
            else:
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            nn.init.constant_(module.bias, 0.0)
    
    def actor(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Actor前向传播"""
        features = self.shared_layers(obs)
        mu = torch.tanh(self.actor_mu(features))
        
        log_std = self.actor_log_std.clamp(-20, 2)
        std = torch.exp(log_std)
        
        dist = torch.distributions.Normal(mu, std)
        
        if deterministic:
            action = mu
        else:
            action = dist.rsample()
        
        action = torch.clamp(action, -1.0, 1.0)
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        log_prob -= torch.log(1 - torch.tanh(action).pow(2) + 1e-6).sum(dim=-1)
        
        return action, log_prob
    
    def critic_forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Critic前向传播"""
        features = self.shared_layers(obs)
        return self.critic(features)
    
    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """评估"""
        features = self.shared_layers(obs)
        
        # Actor部分
        mu = torch.tanh(self.actor_mu(features))
        log_std = self.actor_log_std.clamp(-20, 2)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        log_prob -= torch.log(1 - torch.tanh(action).pow(2) + 1e-6).sum(dim=-1)
        
        entropy = dist.entropy().sum(dim=-1)
        
        # Critic部分
        value = self.critic(features)
        
        return log_prob, entropy, value.squeeze(-1)