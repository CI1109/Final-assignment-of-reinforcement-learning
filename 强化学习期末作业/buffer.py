""""
经验回放缓冲区 - 完全修复版
"""
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional


class ExperienceBuffer:
    """修复版单智能体经验缓冲区"""
    
    def __init__(self, buffer_size: int, obs_dim: int, action_dim: int, device: str = "cpu"):
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = device
        
        # 初始化缓冲区
        self.states = torch.zeros((buffer_size, obs_dim), dtype=torch.float32)
        self.actions = torch.zeros((buffer_size, action_dim), dtype=torch.float32)
        self.rewards = torch.zeros(buffer_size, dtype=torch.float32)
        self.next_states = torch.zeros((buffer_size, obs_dim), dtype=torch.float32)
        self.dones = torch.zeros(buffer_size, dtype=torch.float32)
        self.log_probs = torch.zeros(buffer_size, dtype=torch.float32)
        self.values = torch.zeros(buffer_size, dtype=torch.float32)
        
        self.pos = 0
        self.full = False
    
    def add(self, state: torch.Tensor, action: torch.Tensor, reward: float,
            next_state: torch.Tensor, done: float, log_prob: float, value: float):
        """添加一条经验 - 修复版本"""
        idx = self.pos
        
        try:
            # 确保state是正确形状
            if isinstance(state, torch.Tensor):
                if state.dim() == 2 and state.shape[0] == 1:
                    # (1, obs_dim) -> (obs_dim,)
                    state = state.squeeze(0)
                elif state.dim() == 0:
                    # 标量 -> 向量
                    state = state.unsqueeze(0)
                
                # 检查维度
                if state.dim() != 1:
                    print(f"Warning: state has unexpected dimension {state.dim()}, shape {state.shape}")
                    state = state.reshape(-1)[:self.obs_dim]
            else:
                # 如果不是张量，转换为张量
                state = torch.tensor(state, dtype=torch.float32).flatten()
            
            # 确保action是正确形状
            if isinstance(action, torch.Tensor):
                if action.dim() == 2 and action.shape[0] == 1:
                    # (1, action_dim) -> (action_dim,)
                    action = action.squeeze(0)
                elif action.dim() == 0:
                    action = action.unsqueeze(0)
                
                if action.dim() != 1:
                    print(f"Warning: action has unexpected dimension {action.dim()}, shape {action.shape}")
                    action = action.reshape(-1)[:self.action_dim]
            else:
                action = torch.tensor(action, dtype=torch.float32).flatten()
            
            # 确保next_state是正确形状
            if isinstance(next_state, torch.Tensor):
                if next_state.dim() == 2 and next_state.shape[0] == 1:
                    next_state = next_state.squeeze(0)
                elif next_state.dim() == 0:
                    next_state = next_state.unsqueeze(0)
                
                if next_state.dim() != 1:
                    print(f"Warning: next_state has unexpected dimension {next_state.dim()}, shape {next_state.shape}")
                    next_state = next_state.reshape(-1)[:self.obs_dim]
            else:
                next_state = torch.tensor(next_state, dtype=torch.float32).flatten()
            
            # 确保长度正确
            if len(state) != self.obs_dim:
                state = state[:self.obs_dim] if len(state) > self.obs_dim else torch.cat([state, torch.zeros(self.obs_dim - len(state))])
            
            if len(action) != self.action_dim:
                action = action[:self.action_dim] if len(action) > self.action_dim else torch.cat([action, torch.zeros(self.action_dim - len(action))])
            
            if len(next_state) != self.obs_dim:
                next_state = next_state[:self.obs_dim] if len(next_state) > self.obs_dim else torch.cat([next_state, torch.zeros(self.obs_dim - len(next_state))])
            
            # 存储到缓冲区
            self.states[idx] = state
            self.actions[idx] = action
            self.rewards[idx] = float(reward)
            self.next_states[idx] = next_state
            self.dones[idx] = float(done)
            self.log_probs[idx] = float(log_prob)
            self.values[idx] = float(value)
            
            self.pos = (self.pos + 1) % self.buffer_size
            if self.pos == 0:
                self.full = True
                
        except Exception as e:
            print(f"Error adding experience to buffer: {e}")
            print(f"State shape: {state.shape if hasattr(state, 'shape') else 'No shape'}")
            print(f"Action shape: {action.shape if hasattr(action, 'shape') else 'No shape'}")
            print(f"Next state shape: {next_state.shape if hasattr(next_state, 'shape') else 'No shape'}")
            raise
    
    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """采样一批经验"""
        if self.full:
            max_idx = self.buffer_size
        else:
            max_idx = self.pos
        
        if max_idx == 0:
            return {}
        
        indices = np.random.choice(max_idx, size=min(batch_size, max_idx), replace=False)
        
        return {
            'states': self.states[indices].to(self.device),
            'actions': self.actions[indices].to(self.device),
            'rewards': self.rewards[indices].to(self.device),
            'next_states': self.next_states[indices].to(self.device),
            'dones': self.dones[indices].to(self.device),
            'log_probs': self.log_probs[indices].to(self.device),
            'values': self.values[indices].to(self.device)
        }
    
    def clear(self):
        """清空缓冲区"""
        self.pos = 0
        self.full = False
    
    def __len__(self):
        return self.buffer_size if self.full else self.pos


class MARLBuffer:
    """修复版多智能体经验缓冲区"""
    
    def __init__(self, buffer_size: int, num_agents: int, obs_dim: int, 
                 action_dim: int, device: str = "cpu"):
        self.buffer_size = buffer_size
        self.num_agents = num_agents
        self.device = device
        
        # 为每个智能体创建缓冲区
        self.buffers = [
            ExperienceBuffer(buffer_size, obs_dim, action_dim, device)
            for _ in range(num_agents)
        ]
        
        # 共享状态（集中式critic使用）
        self.shared_states = torch.zeros((buffer_size, num_agents * obs_dim), dtype=torch.float32)
        self.shared_next_states = torch.zeros((buffer_size, num_agents * obs_dim), dtype=torch.float32)
        
        self.pos = 0
        self.full = False
    
    def add(self, states: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor,
            next_states: torch.Tensor, done: float, log_probs: torch.Tensor,
            values: Optional[torch.Tensor] = None):
        """
        添加多智能体经验 - 修复版本
        
        Args:
            states: (num_agents, obs_dim)
            actions: (num_agents, action_dim)
            rewards: (num_agents,)
            next_states: (num_agents, obs_dim)
            done: 标量
            log_probs: (num_agents,)
            values: (num_agents,) 可选
        """
        idx = self.pos
        
        try:
            # 存储共享状态
            self.shared_states[idx] = states.flatten()
            self.shared_next_states[idx] = next_states.flatten()
            
            # 存储每个智能体的经验
            for i in range(self.num_agents):
                value = values[i].item() if values is not None and i < len(values) else 0.0
                self.buffers[i].add(
                    states[i], actions[i], rewards[i].item(), next_states[i], 
                    done, log_probs[i].item(), value
                )
            
            self.pos = (self.pos + 1) % self.buffer_size
            if self.pos == 0:
                self.full = True
                
        except Exception as e:
            print(f"Error adding MARL experience: {e}")
            print(f"States shape: {states.shape}")
            print(f"Actions shape: {actions.shape}")
            print(f"Rewards shape: {rewards.shape}")
            raise
    
    def sample(self, batch_size: int, agent_id: Optional[int] = None, 
               centralized: bool = False) -> Dict[str, torch.Tensor]:
        """
        采样经验
        
        Args:
            batch_size: 批次大小
            agent_id: 如果指定，只采样该智能体的经验
            centralized: 是否返回集中式状态
            
        Returns:
            经验字典
        """
        if self.full:
            max_idx = self.buffer_size
        else:
            max_idx = self.pos
        
        if max_idx == 0:
            return {}
        
        indices = np.random.choice(max_idx, size=min(batch_size, max_idx), replace=False)
        
        if agent_id is not None:
            # 采样单个智能体的经验
            buffer = self.buffers[agent_id]
            sample = buffer.sample(batch_size)
            
            if centralized and sample:
                sample['shared_states'] = self.shared_states[indices].to(self.device)
                sample['shared_next_states'] = self.shared_next_states[indices].to(self.device)
            
            return sample
        else:
            # 采样所有智能体的经验
            samples = []
            for i in range(self.num_agents):
                sample = self.buffers[i].sample(batch_size)
                samples.append(sample)
            
            return samples
    
    def clear(self):
        """清空缓冲区"""
        self.pos = 0
        self.full = False
        for buffer in self.buffers:
            buffer.clear()
    
    def __len__(self):
        if self.full:
            return self.buffer_size
        return self.pos