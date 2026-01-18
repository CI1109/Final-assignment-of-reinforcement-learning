"""
VMAS环境封装，适配v1.5.2版本
"""
import torch
import numpy as np
import vmas
from typing import List, Tuple, Dict, Any
import warnings

class VMASEnvironment:
    def __init__(self, scenario_name: str = "transport", num_agents: int = 2, 
                 device: str = "cpu", **kwargs):
        """
        初始化VMAS环境
        
        Args:
            scenario_name: 场景名称 (transport, wheel, balance)
            num_agents: 智能体数量
            device: 运行设备 (cpu/cuda)
            **kwargs: 其他VMAS参数
        """
        self.scenario_name = scenario_name
        self.num_agents = num_agents
        self.device = device
        
        print(f"Initializing VMAS environment: {scenario_name} with {num_agents} agents")
        
        # 创建VMAS环境
        # 注意：VMAS 1.5.2中不需要传递max_steps参数
        self.env = vmas.make_env(
            scenario=scenario_name,
            num_envs=1,  # 使用单环境避免GPU需求
            device=device,
            continuous_actions=True,
            n_agents=num_agents
        )
        
        # 获取观测和动作空间
        self.observation_space = self.env.observation_space[0]
        self.action_space = self.env.action_space[0]
        
        # 环境信息
        self.obs_dim = self.observation_space.shape[0]
        self.action_dim = self.action_space.shape[0]
        
        print(f"Observation space: {self.observation_space}")
        print(f"Action space: {self.action_space}")
    
    def reset(self) -> torch.Tensor:
        """
        重置环境
        
        Returns:
            observations: (num_agents, obs_dim)
        """
        observations = self.env.reset()
        return torch.stack(observations).squeeze(1)  # 移除环境维度
    
    def step(self, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
        """
        执行一步动作
        
        Args:
            actions: (num_agents, action_dim)
            
        Returns:
            observations: (num_agents, obs_dim)
            rewards: (num_agents,)
            done: 标量
            info: 额外信息
        """
        # 确保动作在正确范围内
        actions = torch.clamp(actions, -1.0, 1.0)
        
        # 将动作转换为VMAS格式
        action_list = [actions[i].unsqueeze(0) for i in range(self.num_agents)]
        
        # 执行一步
        observations, rewards, dones, info = self.env.step(action_list)
        
        # 转换格式 - 修复警告
        observations = torch.stack(observations).squeeze(1)
        
        # 修复警告：使用.clone().detach()而不是torch.tensor()
        if isinstance(rewards, list):
            rewards = torch.tensor(rewards, device=self.device, dtype=torch.float32)
        else:
            rewards = rewards.clone().detach().to(self.device).float()
            
        if isinstance(dones, list):
            done = torch.tensor(dones, device=self.device).any().float()
        else:
            done = dones.clone().detach().to(self.device).any().float()
        
        return observations, rewards, done, info
    
    def render(self, mode: str = "human"):
        """渲染环境"""
        self.env.render()
    
    def close(self):
        """关闭环境"""
        # VMAS环境可能没有close方法，安全调用
        if hasattr(self.env, 'close'):
            self.env.close()
    
    def get_env_info(self) -> Dict:
        """获取环境信息"""
        return {
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim,
            'num_agents': self.num_agents,
            'scenario': self.scenario_name
        }
    
    def seed(self, seed: int):
        """设置随机种子"""
        torch.manual_seed(seed)
        np.random.seed(seed)


# 特定场景的封装
class TransportEnvironment(VMASEnvironment):
    def __init__(self, num_agents: int = 2, device: str = "cpu"):
        super().__init__("transport", num_agents, device)


class WheelEnvironment(VMASEnvironment):
    def __init__(self, num_agents: int = 2, device: str = "cpu"):
        super().__init__("wheel", num_agents, device)


class BalanceEnvironment(VMASEnvironment):
    def __init__(self, num_agents: int = 2, device: str = "cpu"):
        super().__init__("balance", num_agents, device)


# 环境工厂函数
def make_env(scenario_name: str = "transport", num_agents: int = 2, device: str = "cpu"):
    """创建环境工厂函数"""
    if scenario_name == "transport":
        return TransportEnvironment(num_agents, device)
    elif scenario_name == "wheel":
        return WheelEnvironment(num_agents, device)
    elif scenario_name == "balance":
        return BalanceEnvironment(num_agents, device)
    else:
        raise ValueError(f"Unknown scenario: {scenario_name}")