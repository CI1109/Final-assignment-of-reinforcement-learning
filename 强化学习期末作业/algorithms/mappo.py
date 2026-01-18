"""
Multi-Agent PPO (MAPPO) 算法实现
集中式critic，分散式actor
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple
from .base_agent import BaseAgent, PPOBuffer
from .networks import ActorNetwork, CriticNetwork


class MAPPOAgent(BaseAgent):
    """MAPPO智能体"""
    
    def __init__(self, num_agents: int, obs_dim: int, action_dim: int, config: Dict):
        self.num_agents = num_agents
        # 在调用父类初始化前设置 critic_input_dim
        self.critic_input_dim = num_agents * obs_dim
        
        super().__init__(obs_dim, action_dim, config)
        
        # 确保配置中有必要的参数
        if 'minibatch_size' not in config:
            config['minibatch_size'] = config.get('batch_size', 32)
        if 'gae_lambda' not in config:
            config['gae_lambda'] = 0.95
        if 'update_epochs' not in config:
            config['update_epochs'] = 3
        
        # 缓冲区
        self.buffer = PPOBuffer(num_agents, obs_dim, action_dim, 
                              config['buffer_size'], self.device)
        
        print(f"MAPPO Agent initialized with {num_agents} agents")
        print(f"  obs_dim: {obs_dim}, action_dim: {action_dim}")
        print(f"  critic_input_dim: {self.critic_input_dim}")
        print(f"  device: {self.device}")
    
    def _init_networks(self):
        """初始化网络"""
        # 每个智能体有自己的actor
        self.actors = nn.ModuleList([
            ActorNetwork(self.obs_dim, self.action_dim).to(self.device)
            for _ in range(self.num_agents)
        ])
        
        # 集中式critic
        self.critic = CriticNetwork(self.critic_input_dim).to(self.device)
        
        # 旧网络
        self.old_actors = nn.ModuleList([
            ActorNetwork(self.obs_dim, self.action_dim).to(self.device)
            for _ in range(self.num_agents)
        ])
        
        # 初始化旧网络参数
        for i in range(self.num_agents):
            self.old_actors[i].load_state_dict(self.actors[i].state_dict())
        
        print(f"  Networks initialized for {self.num_agents} agents")
        print(f"  Critic input dimension: {self.critic_input_dim}")
    
    def _init_optimizers(self):
        """初始化优化器"""
        self.actor_optimizers = [
            optim.Adam(self.actors[i].parameters(), lr=self.config['actor_lr'])
            for i in range(self.num_agents)
        ]
        self.critic_optimizer = optim.Adam(self.critic.parameters(), 
                                         lr=self.config['critic_lr'])
    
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
        
        for i in range(self.num_agents):
            with torch.no_grad():
                action, log_prob = self.actors[i](obs[i].unsqueeze(0), deterministic)
                actions.append(action.squeeze(0))
                log_probs.append(log_prob.squeeze(0))
        
        actions = torch.stack(actions)
        log_probs = torch.stack(log_probs)
        
        return actions, log_probs
    
    def compute_value(self, obs: torch.Tensor) -> torch.Tensor:
        """
        计算状态价值
        
        Args:
            obs: (num_agents, obs_dim) or (batch_size, num_agents, obs_dim)
            
        Returns:
            value: 标量
        """
        if obs.dim() == 2:
            # (num_agents, obs_dim) -> (1, num_agents * obs_dim)
            obs = obs.flatten().unsqueeze(0)
        else:
            # (batch_size, num_agents, obs_dim) -> (batch_size, num_agents * obs_dim)
            obs = obs.view(obs.size(0), -1)
        
        return self.critic(obs).squeeze(-1)
    
    def store_transition(self, obs: torch.Tensor, actions: torch.Tensor, 
                        log_probs: torch.Tensor, rewards: torch.Tensor, 
                        next_obs: torch.Tensor, done: torch.Tensor):
        """存储转移"""
        # 计算价值
        with torch.no_grad():
            value = self.compute_value(obs)
        
        self.buffer.add(obs, actions, log_probs, rewards, value, done)
    
    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor, 
                   dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        计算GAE和回报
        
        Args:
            rewards: (T, num_agents)
            values: (T,)
            dones: (T,)
            
        Returns:
            advantages: (T, num_agents)
            returns: (T, num_agents)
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
            
            # TD误差（对于所有智能体）
            delta = rewards[t] + self.config['gamma'] * next_value * next_non_terminal - values[t]
            
            # GAE
            advantages[t] = last_advantage = delta + self.config['gamma'] * self.config['gae_lambda'] * next_non_terminal * last_advantage
        
        # 计算回报
        returns = advantages + values.unsqueeze(1).expand(-1, self.num_agents)
        
        return advantages, returns
    
    def update(self) -> Dict[str, float]:
        """更新网络"""
        if not self.buffer.is_full():
            return {}
        
        # 获取数据
        data = self.buffer.get()
        obs = data['observations']  # (T, num_agents, obs_dim)
        actions = data['actions']  # (T, num_agents, action_dim)
        old_log_probs = data['log_probs']  # (T, num_agents)
        rewards = data['rewards']  # (T, num_agents)
        values = data['values']  # (T,)
        dones = data['dones']  # (T,)
        
        # 计算GAE和回报
        advantages, returns = self.compute_gae(rewards, values, dones)
        
        # 归一化优势
        if advantages.std() > 0:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 更新旧网络参数
        for i in range(self.num_agents):
            self.old_actors[i].load_state_dict(self.actors[i].state_dict())
        
        # PPO更新
        actor_losses = []
        critic_losses = []
        entropies = []
        
        minibatch_size = self.config['minibatch_size']
        
        for epoch in range(self.config['update_epochs']):
            # 随机打乱数据
            T = len(obs)
            indices = torch.randperm(T)
            
            for start in range(0, T, minibatch_size):
                end = min(start + minibatch_size, T)
                batch_indices = indices[start:end]
                
                batch_obs = obs[batch_indices]  # (B, num_agents, obs_dim)
                batch_actions = actions[batch_indices]  # (B, num_agents, action_dim)
                batch_old_log_probs = old_log_probs[batch_indices]  # (B, num_agents)
                batch_advantages = advantages[batch_indices]  # (B, num_agents)
                batch_returns = returns[batch_indices]  # (B, num_agents)
                
                # 计算集中式critic的输入
                batch_critic_input = batch_obs.view(batch_obs.size(0), -1)  # (B, num_agents * obs_dim)
                
                # 更新critic
                new_values = self.critic(batch_critic_input)  # (B, 1)
                critic_loss = nn.functional.mse_loss(new_values.squeeze(), 
                                                   batch_returns.mean(dim=1))  # 使用平均回报
                
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(),
                                             self.config['max_grad_norm'])
                self.critic_optimizer.step()
                
                # 更新每个智能体的actor
                for i in range(self.num_agents):
                    # 计算新策略的对数概率和熵
                    new_log_probs, entropy = self.actors[i].evaluate(
                        batch_obs[:, i], batch_actions[:, i]
                    )
                    
                    # 计算比率
                    ratio = torch.exp(new_log_probs - batch_old_log_probs[:, i])
                    
                    # PPO裁剪目标
                    surr1 = ratio * batch_advantages[:, i]
                    surr2 = torch.clamp(ratio, 1 - self.config['clip_epsilon'],
                                      1 + self.config['clip_epsilon']) * batch_advantages[:, i]
                    
                    actor_loss = -torch.min(surr1, surr2).mean()
                    
                    # 添加熵正则化
                    actor_loss = actor_loss - self.config['entropy_coef'] * entropy.mean()
                    
                    # 更新actor
                    self.actor_optimizers[i].zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.actors[i].parameters(),
                                                 self.config['max_grad_norm'])
                    self.actor_optimizers[i].step()
                    
                    actor_losses.append(actor_loss.item())
                    entropies.append(entropy.mean().item())
                
                critic_losses.append(critic_loss.item())
        
        # 清空缓冲区
        self.buffer.reset()
        
        return {
            'actor_loss': np.mean(actor_losses) if actor_losses else 0,
            'critic_loss': np.mean(critic_losses) if critic_losses else 0,
            'entropy': np.mean(entropies) if entropies else 0
        }
    
    def save(self, path: str):
        """保存模型"""
        try:
            state_dict = {
                'actors_state_dict': [actor.state_dict() for actor in self.actors],
                'critic_state_dict': self.critic.state_dict(),
                'actor_optimizers_state_dict': [opt.state_dict() for opt in self.actor_optimizers],
                'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),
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
                if 'actor_optimizers_state_dict' in checkpoint:
                    self.actor_optimizers[i].load_state_dict(
                        checkpoint['actor_optimizers_state_dict'][i]
                    )
            
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            if 'critic_optimizer_state_dict' in checkpoint:
                self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
            
            for i in range(self.num_agents):
                self.old_actors[i].load_state_dict(self.actors[i].state_dict())
            
            print(f"Model loaded from {path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def set_train_mode(self):
        """设置为训练模式"""
        for actor in self.actors:
            actor.train()
        self.critic.train()
    
    def set_eval_mode(self):
        """设置为评估模式"""
        for actor in self.actors:
            actor.eval()
        self.critic.eval()