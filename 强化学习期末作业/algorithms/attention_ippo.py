"""
Attention-IPPO算法实现
在IPPO基础上引入注意力机制，提高多智能体协同能力
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Dict, List, Tuple, Optional
from .base_agent import BaseAgent, PPOBuffer
from .networks import ActorNetwork, CriticNetwork


class AttentionLayer(nn.Module):
    """注意力层 - 用于聚合其他智能体的信息"""
    
    def __init__(self, input_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        
        # 确保维度可被头数整除
        assert self.head_dim * num_heads == input_dim, "input_dim must be divisible by num_heads"
        
        # 查询、键、值投影
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        
        # 输出投影和层归一化
        self.output_proj = nn.Linear(input_dim, input_dim)
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(input_dim)
        
        # 前馈网络
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, input_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim * 4, input_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (batch_size, num_agents, input_dim) or (num_agents, input_dim)
            
        Returns:
            注意力加权后的特征
        """
        residual = x
        
        if x.dim() == 2:
            # (num_agents, input_dim) -> (1, num_agents, input_dim)
            x = x.unsqueeze(0)
            batch_size = 1
        else:
            batch_size = x.size(0)
        
        num_agents = x.size(1)
        
        # 线性投影
        Q = self.query(x).view(batch_size, num_agents, self.num_heads, self.head_dim)
        K = self.key(x).view(batch_size, num_agents, self.num_heads, self.head_dim)
        V = self.value(x).view(batch_size, num_agents, self.num_heads, self.head_dim)
        
        # 转置以便计算注意力
        Q = Q.transpose(1, 2)  # (batch, heads, agents, dim)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        # 计算注意力分数
        scale = torch.sqrt(torch.tensor(self.head_dim, dtype=torch.float32))
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        
        # 应用mask（可选，避免智能体关注自己）
        # mask = torch.eye(num_agents, device=x.device).bool()
        # attention_scores = attention_scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 应用注意力
        attention_output = torch.matmul(attention_weights, V)
        
        # 转置并重塑
        attention_output = attention_output.transpose(1, 2).contiguous()
        attention_output = attention_output.view(batch_size, num_agents, -1)
        
        # 残差连接和层归一化
        x = self.norm1(residual + attention_output)
        
        # 前馈网络
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        
        if batch_size == 1:
            x = x.squeeze(0)
            
        return x


class AttentionCriticNetwork(nn.Module):
    """带注意力机制的Critic网络"""
    
    def __init__(self, obs_dim: int, num_agents: int, hidden_dim: int = 128,
                 num_attention_layers: int = 2, num_heads: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_agents = num_agents
        self.hidden_dim = hidden_dim
        
        # 观测编码器
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 注意力层
        self.attention_layers = nn.ModuleList([
            AttentionLayer(hidden_dim, num_heads) 
            for _ in range(num_attention_layers)
        ])
        
        # 价值头
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module is self.value_head[-1]:  # 最后一层价值头
                nn.init.orthogonal_(module.weight, gain=0.01)
            else:
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            obs: (num_agents, obs_dim) or (batch_size, num_agents, obs_dim)
            
        Returns:
            values: (num_agents,) or (batch_size, num_agents)
        """
        # 编码观测
        encoded = self.obs_encoder(obs)
        
        # 应用注意力层
        for attention_layer in self.attention_layers:
            encoded = attention_layer(encoded)
        
        # 计算价值
        values = self.value_head(encoded)
        
        return values.squeeze(-1)


class SharedAttentionCriticNetwork(nn.Module):
    """共享的注意力Critic网络（所有智能体共享参数）"""
    
    def __init__(self, obs_dim: int, num_agents: int, hidden_dim: int = 128,
                 num_attention_layers: int = 2, num_heads: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_agents = num_agents
        
        # 观测编码器（共享）
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 注意力层（共享）
        self.attention_layers = nn.ModuleList([
            AttentionLayer(hidden_dim, num_heads)
            for _ in range(num_attention_layers)
        ])
        
        # 价值头（每个智能体独立）
        self.value_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            )
            for _ in range(num_agents)
        ])
        
        # 初始化权重
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            obs: (num_agents, obs_dim) or (batch_size, num_agents, obs_dim)
            
        Returns:
            values: (num_agents,) or (batch_size, num_agents)
        """
        if obs.dim() == 2:
            # (num_agents, obs_dim) -> (1, num_agents, obs_dim)
            obs = obs.unsqueeze(0)
            batch_size = 1
        else:
            batch_size = obs.size(0)
        
        # 编码观测
        encoded = self.obs_encoder(obs)
        
        # 应用注意力层
        for attention_layer in self.attention_layers:
            encoded = attention_layer(encoded)
        
        # 每个智能体使用自己的价值头
        values = []
        for i in range(self.num_agents):
            value = self.value_heads[i](encoded[:, i, :])  # (batch_size, 1)
            values.append(value)
        
        values = torch.stack(values, dim=1)  # (batch_size, num_agents, 1)
        values = values.squeeze(-1)  # (batch_size, num_agents)
        
        if batch_size == 1:
            values = values.squeeze(0)  # (num_agents,)
            
        return values


class AttentionIPPOAgent(BaseAgent):
    """Attention-IPPO智能体"""
    
    def __init__(self, num_agents: int, obs_dim: int, action_dim: int, config: Dict):
        self.num_agents = num_agents
        super().__init__(obs_dim, action_dim, config)
        
        # 创建每个智能体的缓冲区和网络
        self.buffers = [
            PPOBuffer(1, obs_dim, action_dim, config['buffer_size'], self.device)
            for _ in range(num_agents)
        ]
    
    def _init_networks(self):
        """初始化网络"""
        # 每个智能体有自己的actor
        self.actors = nn.ModuleList([
            ActorNetwork(self.obs_dim, self.action_dim).to(self.device)
            for _ in range(self.num_agents)
        ])
        
        # 注意力critic网络
        if self.config.get('shared_attention_critic', False):
            # 共享参数的注意力critic
            self.critic = SharedAttentionCriticNetwork(
                self.obs_dim, self.num_agents,
                hidden_dim=self.config.get('hidden_dim', 128),
                num_attention_layers=self.config.get('num_attention_layers', 2),
                num_heads=self.config.get('num_heads', 4)
            ).to(self.device)
        else:
            # 每个智能体独立的注意力critic
            self.critics = nn.ModuleList([
                AttentionCriticNetwork(
                    self.obs_dim, self.num_agents,
                    hidden_dim=self.config.get('hidden_dim', 128),
                    num_attention_layers=self.config.get('num_attention_layers', 2),
                    num_heads=self.config.get('num_heads', 4)
                ).to(self.device)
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
        
        self.shared_attention_critic = self.config.get('shared_attention_critic', False)
    
    def _init_optimizers(self):
        """初始化优化器"""
        self.actor_optimizers = [
            optim.Adam(self.actors[i].parameters(), lr=self.config['actor_lr'])
            for i in range(self.num_agents)
        ]
        
        if self.shared_attention_critic:
            self.critic_optimizer = optim.Adam(self.critic.parameters(), 
                                             lr=self.config['critic_lr'])
        else:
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
                # Actor（保持不变）
                action, log_prob = self.actors[i](obs[i].unsqueeze(0), deterministic)
                action = action.squeeze(0)
                log_prob = log_prob.squeeze(0)
                
                # Critic（使用注意力机制）
                if self.shared_attention_critic:
                    # 共享注意力critic
                    all_values = self.critic(obs)
                    # 确保返回标量
                    if all_values.dim() > 1:
                        value = all_values[i].squeeze()
                    else:
                        value = all_values[i]
                else:
                    # 独立注意力critic
                    critic_output = self.critics[i](obs)
                    # 确保返回标量
                    if critic_output.dim() > 1:
                        value = critic_output[i].squeeze()
                    else:
                        value = critic_output[i]
                
                actions.append(action)
                log_probs.append(log_prob)
                values.append(value)
        
        actions = torch.stack(actions)
        log_probs = torch.stack(log_probs)
        values = torch.stack(values)
        
        return actions, log_probs, values
    
    def compute_attention_weights(self, obs: torch.Tensor) -> torch.Tensor:
        """
        计算注意力权重（用于分析和可视化）
        
        Args:
            obs: (num_agents, obs_dim)
            
        Returns:
            attention_weights: (num_agents, num_agents)
        """
        if self.shared_attention_critic:
            # 获取共享注意力critic的注意力权重
            with torch.no_grad():
                # 编码观测
                encoded = self.critic.obs_encoder(obs.unsqueeze(0))  # (1, num_agents, hidden_dim)
                
                # 获取第一个注意力层的权重
                if len(self.critic.attention_layers) > 0:
                    attention_layer = self.critic.attention_layers[0]
                    
                    # 计算查询、键、值
                    Q = attention_layer.query(encoded)
                    K = attention_layer.key(encoded)
                    
                    # 计算注意力分数
                    scale = torch.sqrt(torch.tensor(attention_layer.head_dim, dtype=torch.float32))
                    attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
                    
                    # 应用softmax获取权重
                    attention_weights = F.softmax(attention_scores, dim=-1)
                    
                    return attention_weights.squeeze(0)  # (num_agents, num_agents)
        
        return torch.eye(self.num_agents, device=obs.device)  # 返回单位矩阵
    
    def store_transition(self, agent_id: int, obs: torch.Tensor, action: torch.Tensor,
                     log_prob: torch.Tensor, reward: float, value: float, done: float):
        """存储转移 - 修复版本"""
        try:
            # 确保输入是正确格式
            if not isinstance(obs, torch.Tensor):
                obs = torch.tensor(obs, dtype=torch.float32, device=self.device)
        
            if not isinstance(action, torch.Tensor):
                action = torch.tensor(action, dtype=torch.float32, device=self.device)
        
            # 确保obs和action是正确维度
            if obs.dim() == 0:
                obs = obs.unsqueeze(0)
            elif obs.dim() == 2 and obs.shape[0] == 1:
                obs = obs.squeeze(0)
        
            if action.dim() == 0:
                action = action.unsqueeze(0)
            elif action.dim() == 2 and action.shape[0] == 1:
                action = action.squeeze(0)
        
            # 确保log_prob是标量
            if isinstance(log_prob, torch.Tensor):
                log_prob = log_prob.item() if hasattr(log_prob, 'item') else float(log_prob)
        
            # 确保value是标量
            if isinstance(value, torch.Tensor):
                value = value.item() if hasattr(value, 'item') else float(value)
        
            # 确保reward是标量
            if isinstance(reward, torch.Tensor):
                reward = reward.item() if hasattr(reward, 'item') else float(reward)
        
            # 确保done是标量
            if isinstance(done, torch.Tensor):
                done = done.item() if hasattr(done, 'item') else float(done)
        
            self.buffers[agent_id].add(
                obs, action, reward,
                obs.clone(),  # 暂时使用相同的obs作为next_obs
                done, log_prob, value
            )
        
        except Exception as e:
            print(f"Error storing transition for agent {agent_id}: {e}")
            print(f"Obs type: {type(obs)}, shape: {obs.shape if hasattr(obs, 'shape') else 'No shape'}")
            print(f"Action type: {type(action)}, shape: {action.shape if hasattr(action, 'shape') else 'No shape'}")
            print(f"Log_prob type: {type(log_prob)}")
            print(f"Reward type: {type(reward)}")
            print(f"Value type: {type(value)}")
    
    def compute_advantages(self, rewards: torch.Tensor, values: torch.Tensor, 
                          dones: torch.Tensor, gamma: float = 0.99, 
                          gae_lambda: float = 0.95) -> torch.Tensor:
        """计算GAE优势函数"""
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
    
    def update_agent(self, agent_id: int, global_obs: Optional[torch.Tensor] = None) -> Dict[str, float]:
        """更新单个智能体"""
        buffer = self.buffers[agent_id]
        
        if len(buffer) < self.config['minibatch_size']:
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
            
            for start in range(0, len(indices), self.config['minibatch_size']):
                end = start + self.config['minibatch_size']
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
                if self.shared_attention_critic:
                    # 对于共享注意力critic，需要所有智能体的观测
                    # 这里简化处理，只使用当前智能体的观测
                    # 在实际应用中，可能需要全局观测
                    new_values = self.critic(batch_obs.unsqueeze(1)).squeeze(1)
                else:
                    new_values = self.critics[agent_id](batch_obs.unsqueeze(1)).squeeze(1)
                
                critic_loss = nn.functional.mse_loss(new_values, batch_returns)
                
                # 更新critic
                if self.shared_attention_critic:
                    self.critic_optimizer.zero_grad()
                    critic_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.critic.parameters(),
                                                 self.config['max_grad_norm'])
                    self.critic_optimizer.step()
                else:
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
            if self.buffers[i].is_full():
                agent_metrics = self.update_agent(i)
                for key, value in agent_metrics.items():
                    metrics[f'agent_{i}_{key}'] = value
        
        # 记录注意力统计
        if self.shared_attention_critic:
            with torch.no_grad():
                # 创建虚拟观测以记录注意力模式
                dummy_obs = torch.randn(self.num_agents, self.obs_dim, device=self.device)
                attention_weights = self.compute_attention_weights(dummy_obs)
                
                # 记录注意力多样性
                attention_entropy = -torch.sum(attention_weights * torch.log(attention_weights + 1e-8))
                metrics['attention_entropy'] = attention_entropy.item()
                
                # 记录注意力集中度
                max_attention = attention_weights.max(dim=1)[0].mean()
                metrics['max_attention'] = max_attention.item()
        
        return metrics
    
    def save(self, path: str):
        """保存模型"""
        if self.shared_attention_critic:
            critic_state_dict = self.critic.state_dict()
            critic_optimizer_state_dict = self.critic_optimizer.state_dict()
        else:
            critic_state_dict = [critic.state_dict() for critic in self.critics]
            critic_optimizer_state_dict = [opt.state_dict() for opt in self.critic_optimizers]
        
        state_dict = {
            'actors_state_dict': [actor.state_dict() for actor in self.actors],
            'critic_state_dict': critic_state_dict,
            'actor_optimizers_state_dict': [opt.state_dict() for opt in self.actor_optimizers],
            'critic_optimizer_state_dict': critic_optimizer_state_dict,
            'config': self.config,
            'shared_attention_critic': self.shared_attention_critic
        }
        torch.save(state_dict, path)
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        
        for i in range(self.num_agents):
            self.actors[i].load_state_dict(checkpoint['actors_state_dict'][i])
            self.actor_optimizers[i].load_state_dict(
                checkpoint['actor_optimizers_state_dict'][i]
            )
        
        self.shared_attention_critic = checkpoint.get('shared_attention_critic', False)
        
        if self.shared_attention_critic:
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        else:
            for i in range(self.num_agents):
                self.critics[i].load_state_dict(checkpoint['critic_state_dict'][i])
                self.critic_optimizers[i].load_state_dict(
                    checkpoint['critic_optimizer_state_dict'][i]
                )
        
        self.old_actors.load_state_dict(self.actors.state_dict())
    
    def set_train_mode(self):
        """设置为训练模式"""
        for actor in self.actors:
            actor.train()
        
        if self.shared_attention_critic:
            self.critic.train()
        else:
            for critic in self.critics:
                critic.train()
    
    def set_eval_mode(self):
        """设置为评估模式"""
        for actor in self.actors:
            actor.eval()
        
        if self.shared_attention_critic:
            self.critic.eval()
        else:
            for critic in self.critics:
                critic.eval()