"""
Independent PPO (IPPO) 算法实现
每个智能体独立训练，使用自己的观测
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from .base_agent import BaseAgent, PPOBuffer
from .networks import ActorNetwork, CriticNetwork


class IPPOAgent(BaseAgent):
    """IPPO智能体"""
    
    def __init__(self, num_agents: int, obs_dim: int, action_dim: int, config: Dict):
        self.num_agents = num_agents
        super().__init__(obs_dim, action_dim, config)
        
        # 确保配置中有必要的参数
        if 'minibatch_size' not in config:
            config['minibatch_size'] = config.get('batch_size', 32)
        if 'gae_lambda' not in config:
            config['gae_lambda'] = 0.95
        if 'update_epochs' not in config:
            config['update_epochs'] = 3
        
        # 创建每个智能体的缓冲区和网络
        self.buffers = [
            PPOBuffer(1, obs_dim, action_dim, config['buffer_size'], self.device)
            for _ in range(num_agents)
        ]
        
        print(f"IPPO Agent initialized with {num_agents} agents")
        print(f"  obs_dim: {obs_dim}, action_dim: {action_dim}")
        print(f"  device: {self.device}")
    
    def _init_networks(self):
        """初始化网络"""
        # 每个智能体有自己的actor和critic
        self.actors = nn.ModuleList([
            ActorNetwork(self.obs_dim, self.action_dim).to(self.device)
            for _ in range(self.num_agents)
        ])
        
        self.critics = nn.ModuleList([
            CriticNetwork(self.obs_dim).to(self.device)
            for _ in range(self.num_agents)
        ])
        
        # 旧网络用于计算比率
        self.old_actors = nn.ModuleList([
            ActorNetwork(self.obs_dim, self.action_dim).to(self.device)
            for _ in range(self.num_agents)
        ])
        
        # 初始化旧网络参数
        for i in range(self.num_agents):
            self.old_actors[i].load_state_dict(self.actors[i].state_dict())
        
        print(f"  Networks initialized for {self.num_agents} agents")
    
    def _init_optimizers(self):
        """初始化优化器"""
        self.actor_optimizers = [
            optim.Adam(self.actors[i].parameters(), lr=self.config['actor_lr'])
            for i in range(self.num_agents)
        ]
        
        self.critic_optimizers = [
            optim.Adam(self.critics[i].parameters(), lr=self.config['critic_lr'])
            for i in range(self.num_agents)
        ]
    
    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        选择动作
        
        Args:
            obs: (num_agents, obs_dim)
            deterministic: 是否确定性选择
            
        Returns:
            actions: (num_agents, action_dim)
            log_probs: (num_agents,)
        """
        actions = []
        log_probs = []
        values = []
        
        for i in range(self.num_agents):
            with torch.no_grad():
                # Actor
                action, log_prob = self.actors[i](obs[i].unsqueeze(0), deterministic)
                action = action.squeeze(0)
                log_prob = log_prob.squeeze(0)
                
                # Critic
                value = self.critics[i](obs[i].unsqueeze(0)).squeeze()
                
                actions.append(action)
                log_probs.append(log_prob)
                values.append(value)
        
        actions = torch.stack(actions)
        log_probs = torch.stack(log_probs)
        values = torch.stack(values)
        
        return actions, log_probs, values
    
    def store_transition(self, agent_id: int, obs: torch.Tensor, action: torch.Tensor,
                         log_prob: torch.Tensor, reward: float, value: float, done: float):
        """存储转移"""
        self.buffers[agent_id].add(
            obs.unsqueeze(0), action.unsqueeze(0), log_prob.unsqueeze(0),
            torch.tensor([reward], device=self.device),
            torch.tensor([value], device=self.device),
            torch.tensor([done], device=self.device)
        )
    
    def compute_advantages(self, rewards: torch.Tensor, values: torch.Tensor, 
                          dones: torch.Tensor, gamma: float = 0.99, 
                          gae_lambda: float = 0.95) -> torch.Tensor:
        """
        计算GAE优势函数
        
        Args:
            rewards: (T,)
            values: (T,)
            dones: (T,)
            gamma: 折扣因子
            gae_lambda: GAE参数
            
        Returns:
            advantages: (T,)
        """
        T = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_advantage = 0
        
        # 反向计算
        for t in reversed(range(T)):
            if t == T - 1:
                next_value = 0
                next_non_terminal = 1.0
            else:
                next_value = values[t + 1]
                next_non_terminal = 1.0 - dones[t]
            
            # TD误差
            delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
            
            # GAE
            advantages[t] = last_advantage = delta + gamma * gae_lambda * next_non_terminal * last_advantage
        
        return advantages
    
    def update_agent(self, agent_id: int) -> Dict[str, float]:
        """更新单个智能体"""
        buffer = self.buffers[agent_id]
        
        # 检查是否有足够的数据
        minibatch_size = self.config['minibatch_size']
        if len(buffer) < minibatch_size:
            return {}
        
        # 获取数据
        data = buffer.get()
        obs = data['observations'].squeeze(1)  # (T, obs_dim)
        actions = data['actions'].squeeze(1)  # (T, action_dim)
        old_log_probs = data['log_probs'].squeeze(1)  # (T,)
        rewards = data['rewards'].squeeze(1)  # (T,)
        values = data['values'].squeeze(1)  # (T,)
        dones = data['dones'].squeeze(1)  # (T,)
        
        # 计算优势函数
        advantages = self.compute_advantages(rewards, values, dones, 
                                           self.config['gamma'], self.config['gae_lambda'])
        
        # 归一化优势
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 计算回报
        returns = advantages + values
        
        # 更新旧网络参数
        self.old_actors[agent_id].load_state_dict(self.actors[agent_id].state_dict())
        
        # PPO更新
        actor_losses = []
        critic_losses = []
        entropies = []
        
        for epoch in range(self.config['update_epochs']):
            # 随机打乱数据
            indices = torch.randperm(len(obs))
            
            for start in range(0, len(indices), minibatch_size):
                end = start + minibatch_size
                if end > len(indices):
                    end = len(indices)
                batch_indices = indices[start:end]
                
                batch_obs = obs[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # 计算新策略的对数概率和熵
                new_log_probs, entropy = self.actors[agent_id].evaluate(batch_obs, batch_actions)
                
                # 计算比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config['clip_epsilon'], 
                                  1 + self.config['clip_epsilon']) * batch_advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # 添加熵正则化
                actor_loss = actor_loss - self.config['entropy_coef'] * entropy.mean()
                
                # 更新actor
                self.actor_optimizers[agent_id].zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actors[agent_id].parameters(), 
                                             self.config['max_grad_norm'])
                self.actor_optimizers[agent_id].step()
                
                # 计算critic损失
                new_values = self.critics[agent_id](batch_obs).squeeze()
                critic_loss = nn.functional.mse_loss(new_values, batch_returns)
                
                # 更新critic
                self.critic_optimizers[agent_id].zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critics[agent_id].parameters(),
                                             self.config['max_grad_norm'])
                self.critic_optimizers[agent_id].step()
                
                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(entropy.mean().item())
        
        # 清空缓冲区
        buffer.reset()
        
        return {
            'actor_loss': np.mean(actor_losses) if actor_losses else 0,
            'critic_loss': np.mean(critic_losses) if critic_losses else 0,
            'entropy': np.mean(entropies) if entropies else 0
        }
    
    def update(self) -> Dict[str, float]:
        """更新所有智能体"""
        metrics = {}
        
        for i in range(self.num_agents):
            if len(self.buffers[i]) >= self.config['minibatch_size']:
                agent_metrics = self.update_agent(i)
                for key, value in agent_metrics.items():
                    metrics[f'agent_{i}_{key}'] = value
        
        return metrics
    
    def save(self, path: str):
        """保存模型"""
        try:
            state_dict = {
                'actors_state_dict': [actor.state_dict() for actor in self.actors],
                'critics_state_dict': [critic.state_dict() for critic in self.critics],
                'actor_optimizers_state_dict': [opt.state_dict() for opt in self.actor_optimizers],
                'critic_optimizers_state_dict': [opt.state_dict() for opt in self.critic_optimizers],
                'config': self.config
            }
            torch.save(state_dict, path)
            print(f"Model saved to {path}")
        except Exception as e:
            print(f"Error saving model: {e}")
    
    def load(self, path: str):
        """加载模型"""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            for i in range(self.num_agents):
                self.actors[i].load_state_dict(checkpoint['actors_state_dict'][i])
                self.critics[i].load_state_dict(checkpoint['critics_state_dict'][i])
                if 'actor_optimizers_state_dict' in checkpoint:
                    self.actor_optimizers[i].load_state_dict(checkpoint['actor_optimizers_state_dict'][i])
                if 'critic_optimizers_state_dict' in checkpoint:
                    self.critic_optimizers[i].load_state_dict(checkpoint['critic_optimizers_state_dict'][i])
            
            self.old_actors.load_state_dict(self.actors.state_dict())
            print(f"Model loaded from {path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def set_train_mode(self):
        """设置为训练模式"""
        for actor in self.actors:
            actor.train()
        for critic in self.critics:
            critic.train()
    
    def set_eval_mode(self):
        """设置为评估模式"""
        for actor in self.actors:
            actor.eval()
        for critic in self.critics:
            critic.eval()