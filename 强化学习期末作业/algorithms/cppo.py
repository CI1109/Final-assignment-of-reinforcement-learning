"""
Centralized PPO (CPPO) 算法实现
共享网络参数的集中式训练
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple
from .base_agent import BaseAgent, PPOBuffer
from .networks import SharedActorCritic


class CPPOAgent(BaseAgent):
    """CPPO智能体"""
    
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
        
        # 共享网络
        self.shared_network = True
        
        # 缓冲区
        self.buffer = PPOBuffer(num_agents, obs_dim, action_dim,
                              config['buffer_size'], self.device)
        
        print(f"CPPO Agent initialized with {num_agents} agents")
        print(f"  obs_dim: {obs_dim}, action_dim: {action_dim}")
        print(f"  device: {self.device}")
        print(f"  Using shared network: {self.shared_network}")
    
    def _init_networks(self):
        """初始化网络"""
        # 共享的actor-critic网络
        self.actor_critic = SharedActorCritic(
            self.obs_dim, self.action_dim
        ).to(self.device)
        
        # 旧网络
        self.old_actor_critic = SharedActorCritic(
            self.obs_dim, self.action_dim
        ).to(self.device)
        
        # 初始化旧网络参数
        self.old_actor_critic.load_state_dict(self.actor_critic.state_dict())
        
        print(f"  Shared Actor-Critic network initialized")
    
    def _init_optimizers(self):
        """初始化优化器"""
        self.optimizer = optim.Adam(self.actor_critic.parameters(),
                                  lr=self.config['actor_lr'])
        print(f"  Optimizer initialized with lr={self.config['actor_lr']}")
    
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
                action, log_prob = self.actor_critic.actor(obs[i].unsqueeze(0), deterministic)
                actions.append(action.squeeze(0))
                log_probs.append(log_prob.squeeze(0))
        
        actions = torch.stack(actions)
        log_probs = torch.stack(log_probs)
        
        return actions, log_probs
    
    def compute_value(self, obs: torch.Tensor) -> torch.Tensor:
        """
        计算集中式价值
        
        Args:
            obs: (num_agents, obs_dim)
            
        Returns:
            value: 标量值
        """
        # 使用第一个智能体的观测来计算价值（简化版本）
        # 在实际实现中，可能需要将所有智能体的观测拼接起来
        with torch.no_grad():
            value = self.actor_critic.critic_forward(obs[0].unsqueeze(0))
        return value.squeeze()
    
    def store_transition(self, obs: torch.Tensor, actions: torch.Tensor,
                        log_probs: torch.Tensor, rewards: torch.Tensor,
                        next_obs: torch.Tensor, done: torch.Tensor):
        """存储转移"""
        # 计算集中式价值
        with torch.no_grad():
            value = self.compute_value(obs)
        
        self.buffer.add(obs, actions, log_probs, rewards, value, done)
    
    def compute_gae(self, rewards: torch.Tensor, values: torch.Tensor,
                   dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """计算GAE和回报"""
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
            delta = rewards[t].mean() + self.config['gamma'] * next_value * next_non_terminal - values[t]
            
            # GAE
            advantages[t] = last_advantage = delta + self.config['gamma'] * self.config['gae_lambda'] * next_non_terminal * last_advantage
        
        # 扩展优势到所有智能体
        advantages = advantages.unsqueeze(1).expand(-1, self.num_agents)
        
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
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 更新旧网络参数
        self.old_actor_critic.load_state_dict(self.actor_critic.state_dict())
        
        # PPO更新
        actor_losses = []
        critic_losses = []
        entropies = []
        
        T = len(obs)
        obs_flat = obs.view(-1, self.obs_dim)  # (T * num_agents, obs_dim)
        actions_flat = actions.view(-1, self.action_dim)  # (T * num_agents, action_dim)
        old_log_probs_flat = old_log_probs.view(-1)  # (T * num_agents,)
        advantages_flat = advantages.view(-1)  # (T * num_agents,)
        returns_flat = returns.view(-1)  # (T * num_agents,)
        
        for epoch in range(self.config['update_epochs']):
            # 随机打乱数据
            indices = torch.randperm(len(obs_flat))
            
            for start in range(0, len(indices), self.config['minibatch_size']):
                end = min(start + self.config['minibatch_size'], len(indices))
                batch_indices = indices[start:end]
                
                batch_obs = obs_flat[batch_indices]
                batch_actions = actions_flat[batch_indices]
                batch_old_log_probs = old_log_probs_flat[batch_indices]
                batch_advantages = advantages_flat[batch_indices]
                batch_returns = returns_flat[batch_indices]
                
                # 计算新策略的对数概率、熵和价值
                new_log_probs, entropy, new_values = self.actor_critic.evaluate(
                    batch_obs, batch_actions
                )
                
                # 计算比率
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                
                # PPO裁剪目标
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.config['clip_epsilon'],
                                  1 + self.config['clip_epsilon']) * batch_advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                
                # 添加熵正则化
                actor_loss = actor_loss - self.config['entropy_coef'] * entropy.mean()
                
                # Critic损失
                critic_loss = nn.functional.mse_loss(new_values, batch_returns)
                
                # 总损失
                total_loss = actor_loss + self.config.get('value_coef', 0.5) * critic_loss
                
                # 更新网络
                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor_critic.parameters(),
                                             self.config['max_grad_norm'])
                self.optimizer.step()
                
                actor_losses.append(actor_loss.item())
                critic_losses.append(critic_loss.item())
                entropies.append(entropy.mean().item())
        
        # 清空缓冲区
        self.buffer.reset()
        
        return {
            'actor_loss': np.mean(actor_losses) if actor_losses else 0,
            'critic_loss': np.mean(critic_losses) if critic_losses else 0,
            'entropy': np.mean(entropies) if entropies else 0,
            'total_loss': np.mean(actor_losses) + np.mean(critic_losses) if actor_losses and critic_losses else 0
        }
    
    def save(self, path: str):
        """保存模型"""
        try:
            state_dict = {
                'actor_critic_state_dict': self.actor_critic.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'config': self.config
            }
            torch.save(state_dict, path)
            print(f"CPPO model saved to {path}")
        except Exception as e:
            print(f"Error saving CPPO model: {e}")
    
    def load(self, path: str):
        """加载模型"""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            
            self.actor_critic.load_state_dict(checkpoint['actor_critic_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            self.old_actor_critic.load_state_dict(self.actor_critic.state_dict())
            print(f"CPPO model loaded from {path}")
        except Exception as e:
            print(f"Error loading CPPO model: {e}")
    
    def set_train_mode(self):
        """设置为训练模式"""
        self.actor_critic.train()
    
    def set_eval_mode(self):
        """设置为评估模式"""
        self.actor_critic.eval()