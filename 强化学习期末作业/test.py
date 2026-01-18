"""
测试脚本 - 测试训练好的模型
"""
import torch
import numpy as np
import yaml
import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
from environment import make_env
from algorithms.ippo import IPPOAgent
from algorithms.mappo import MAPPOAgent
from algorithms.cppo import CPPOAgent
from algorithms.attention_ippo import AttentionIPPOAgent


def test_agent(agent, env, num_episodes: int = 10, render: bool = False):
    """测试智能体"""
    total_rewards = []
    episode_lengths = []
    
    agent.set_eval_mode()
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        print(f"Testing episode {episode + 1}/{num_episodes}")
        
        while not done and steps < 200:
            try:
                # 尝试获取三个返回值（某些算法可能只返回两个）
                actions, log_probs, values = agent.select_action(obs, deterministic=True)
            except ValueError:
                # 如果只返回两个值
                actions, log_probs = agent.select_action(obs, deterministic=True)

            obs, rewards, done, info = env.step(actions)
            episode_reward += rewards.mean().item()
            steps += 1
            
            if render:
                env.render()
                time.sleep(0.01)  # 控制渲染速度
        
        total_rewards.append(episode_reward)
        episode_lengths.append(steps)
        
        print(f"  Reward: {episode_reward:.2f}, Steps: {steps}")
    
    agent.set_train_mode()
    
    return {
        'rewards': total_rewards,
        'lengths': episode_lengths,
        'mean_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'mean_length': np.mean(episode_lengths)
    }


def main():
    parser = argparse.ArgumentParser(description="Test trained MARL agents")
    
    # 模型参数
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to the trained model")
    parser.add_argument("--algorithm", type=str, required=True,
                       choices=["ippo", "mappo", "cppo", "attention_ippo"],
                       help="Algorithm used for training")
    
    # 测试参数
    parser.add_argument("--scenario", type=str, default="transport",
                       choices=["transport", "wheel", "balance"],
                       help="VMAS scenario")
    parser.add_argument("--num-agents", type=int, default=2,
                       help="Number of agents")
    parser.add_argument("--num-episodes", type=int, default=10,
                       help="Number of test episodes")
    parser.add_argument("--render", action="store_true",
                       help="Render the environment during testing")
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="Device to use")
    
    args = parser.parse_args()
    
    # 创建环境
    env = make_env(
        scenario_name=args.scenario,
        num_agents=args.num_agents,
        device=args.device
    )
    
    env_info = env.get_env_info()
    
    # 加载配置
    checkpoint = torch.load(args.model_path, map_location=args.device)
    config = checkpoint['config']
    
    # 创建智能体
    if args.algorithm == "ippo":
        agent = IPPOAgent(args.num_agents, env_info['obs_dim'], 
                         env_info['action_dim'], config)
    elif args.algorithm == "mappo":
        agent = MAPPOAgent(args.num_agents, env_info['obs_dim'],
                          env_info['action_dim'], config)
    elif args.algorithm == "cppo":
        agent = CPPOAgent(args.num_agents, env_info['obs_dim'],
                         env_info['action_dim'], config)
    elif args.algorithm == "attention_ippo":  # 新增
        agent = AttentionIPPOAgent(args.num_agents, env_info['obs_dim'],
                              env_info['action_dim'], config)
    
    # 加载模型
    agent.load(args.model_path)
    
    print(f"Testing {args.algorithm.upper()} on {args.scenario}")
    print(f"Model loaded from: {args.model_path}")
    print(f"Number of agents: {args.num_agents}")
    print(f"Observation dimension: {env_info['obs_dim']}")
    print(f"Action dimension: {env_info['action_dim']}")
    print("-" * 50)
    
    # 测试
    results = test_agent(agent, env, args.num_episodes, args.render)
    
    # 输出结果
    print("\n" + "=" * 50)
    print("Test Results:")
    print(f"  Mean Reward: {results['mean_reward']:.2f} ± {results['std_reward']:.2f}")
    print(f"  Mean Episode Length: {results['mean_length']:.1f}")
    print(f"  Min Reward: {np.min(results['rewards']):.2f}")
    print(f"  Max Reward: {np.max(results['rewards']):.2f}")
    print("=" * 50)
    
    # 绘制奖励曲线
    plt.figure(figsize=(10, 6))
    plt.plot(results['rewards'], 'b-', linewidth=2, label='Reward')
    plt.axhline(y=results['mean_reward'], color='r', linestyle='--', 
                label=f'Mean: {results["mean_reward"]:.2f}')
    plt.fill_between(range(len(results['rewards'])),
                     results['mean_reward'] - results['std_reward'],
                     results['mean_reward'] + results['std_reward'],
                     alpha=0.2, color='r')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'{args.algorithm.upper()} Test Performance on {args.scenario.capitalize()}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 保存图表
    result_dir = Path("results") / "test_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    plt.savefig(result_dir / f"{args.algorithm}_{args.scenario}_test_{timestamp}.png", dpi=150)
    plt.show()
    
    env.close()


if __name__ == "__main__":
    main()