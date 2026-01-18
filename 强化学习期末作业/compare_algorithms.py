"""
算法对比脚本 - 比较三种算法的性能
"""
import torch
import numpy as np
import yaml
import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from environment import make_env
from algorithms.ippo import IPPOAgent
from algorithms.mappo import MAPPOAgent
from algorithms.cppo import CPPOAgent
from algorithms.attention_ippo import AttentionIPPOAgent


def run_experiment(algorithm: str, scenario: str, num_agents: int, 
                  config: dict, num_runs: int = 3, num_episodes: int = 500):
    """运行单个实验"""
    all_rewards = []
    
    for run in range(num_runs):
        print(f"Run {run + 1}/{num_runs} for {algorithm.upper()} on {scenario}")
        
        # 创建环境
        env = make_env(scenario, num_agents, "cpu")
        env_info = env.get_env_info()
        
        # 创建智能体
        if algorithm == "ippo":
            agent = IPPOAgent(num_agents, env_info['obs_dim'], 
                            env_info['action_dim'], config['algorithm'])
        elif algorithm == "mappo":
            agent = MAPPOAgent(num_agents, env_info['obs_dim'],
                             env_info['action_dim'], config['algorithm'])
        elif algorithm == "cppo":
            agent = CPPOAgent(num_agents, env_info['obs_dim'],
                            env_info['action_dim'], config['algorithm'])
        elif algorithm == "attention_ippo":  # 新增
            agent = AttentionIPPOAgent(num_agents, env_info['obs_dim'],
                                    env_info['action_dim'], config['algorithm'])
        
        # 训练智能体
        run_rewards = []
        
        for episode in tqdm(range(num_episodes), desc=f"Training {algorithm}"):
            obs = env.reset()
            episode_reward = 0
            done = False
            steps = 0
            
            while not done and steps < 200:
                # 选择动作
                if algorithm == "ippo":
                    actions, log_probs, values = agent.select_action(obs)
                elif algorithm == "attention_ippo":
                    actions, log_probs, values = agent.select_action(obs)
                else:  # mappo, cppo
                    actions, log_probs = agent.select_action(obs)
                    values = None  # 为mappo和cppo设置默认值
                
                # 执行动作
                obs, rewards, done, _ = env.step(actions)
                episode_reward += rewards.mean().item()
                steps += 1

                 # 存储转移 - 修复逻辑
                if algorithm == "ippo":
                    # IPPO: 为每个智能体单独存储
                    for i in range(num_agents):
                        # 确保values[i]是标量
                        value = values[i].item() if hasattr(values[i], 'item') else values[i]
                        agent.store_transition(
                            i, obs[i], actions[i], log_probs[i],
                            rewards[i].item(), value, 0.0
                        )
                elif algorithm == "attention_ippo":
                    # Attention-IPPO: 为每个智能体单独存储
                    for i in range(num_agents):
                        # 确保values[i]是标量
                        value = values[i].item() if hasattr(values[i], 'item') else values[i]
                        agent.store_transition(
                            i, obs[i], actions[i], log_probs[i],
                            rewards[i].item(), value, 0.0
                        )
                elif algorithm == "mappo":
                    # MAPPO: 集中式存储
                    if values is None:
                        # 如果没有values，创建一个默认值
                        values = torch.zeros(num_agents, device=obs.device)
                    agent.store_transition(obs, actions, log_probs, rewards, obs, 0.0)
                elif algorithm == "cppo":
                    # CPPO: 集中式存储
                    if values is None:
                        # 如果没有values，创建一个默认值
                        values = torch.zeros(num_agents, device=obs.device)
                    agent.store_transition(obs, actions, log_probs, rewards, obs, 0.0)
            
            run_rewards.append(episode_reward)
            
            # 定期更新
            if episode % 20 == 0 and hasattr(agent, 'update'):
                agent.update()
        
        all_rewards.append(run_rewards)
        env.close()
    
    # 计算统计量
    mean_rewards = np.mean(all_rewards, axis=0)
    std_rewards = np.std(all_rewards, axis=0)
    
    return {
        'algorithm': algorithm,
        'scenario': scenario,
        'num_agents': num_agents,
        'rewards': all_rewards,
        'mean_rewards': mean_rewards,
        'std_rewards': std_rewards,
        'final_mean': np.mean(mean_rewards[-100:]),
        'final_std': np.mean(std_rewards[-100:])
    }


def compare_algorithms(scenario: str, num_agents: int, config_path: str = "config.yaml"):
    """比较三种算法"""
    # 加载配置
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    algorithms = ["ippo", "attention_ippo", "mappo", "cppo"]
    results = []
    
    print(f"Comparing algorithms on {scenario} with {num_agents} agents")
    print("=" * 60)
    
    for algorithm in algorithms:
        print(f"\nTraining {algorithm.upper()}...")
        result = run_experiment(
            algorithm=algorithm,
            scenario=scenario,
            num_agents=num_agents,
            config=config,
            num_runs=3,  # 3次运行取平均
            num_episodes=500
        )
        results.append(result)
        
        print(f"  Final 100-episode mean: {result['final_mean']:.2f} ± {result['final_std']:.2f}")
    
    return results


def plot_comparison(results, save_path: str = None):
    """绘制算法比较图"""
    plt.figure(figsize=(12, 8))
    
    colors = {
        'ippo': 'blue',
        'mappo': 'green',
        'cppo': 'red'
    }
    
    labels = {
        'ippo': 'IPPO',
        'mappo': 'MAPPO',
        'cppo': 'CPPO'
    }
    
    # 绘制学习曲线
    plt.subplot(2, 2, 1)
    for result in results:
        algorithm = result['algorithm']
        mean_rewards = result['mean_rewards']
        std_rewards = result['std_rewards']
        
        episodes = range(len(mean_rewards))
        
        plt.plot(episodes, mean_rewards, 
                color=colors[algorithm], 
                label=labels[algorithm],
                linewidth=2)
        
        plt.fill_between(episodes,
                        mean_rewards - std_rewards,
                        mean_rewards + std_rewards,
                        alpha=0.2, color=colors[algorithm])
    
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 绘制最终性能比较
    plt.subplot(2, 2, 2)
    algorithms = [labels[r['algorithm']] for r in results]
    final_means = [r['final_mean'] for r in results]
    final_stds = [r['final_std'] for r in results]
    
    x_pos = np.arange(len(algorithms))
    bars = plt.bar(x_pos, final_means, yerr=final_stds,
                  capsize=10, alpha=0.7,
                  color=[colors[a.lower()] for a in algorithms])
    
    plt.xlabel('Algorithm')
    plt.ylabel('Final 100-episode Mean Reward')
    plt.title('Final Performance Comparison')
    plt.xticks(x_pos, algorithms)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(final_means, final_stds)):
        plt.text(i, mean + std + 5, f'{mean:.1f}±{std:.1f}', 
                ha='center', va='bottom', fontweight='bold')
    
    # 绘制箱线图
    plt.subplot(2, 2, 3)
    all_rewards = []
    algorithm_labels = []
    
    for result in results:
        # 取最后100个episode的奖励
        for run_rewards in result['rewards']:
            last_100 = run_rewards[-100:] if len(run_rewards) >= 100 else run_rewards
            all_rewards.extend(last_100)
            algorithm_labels.extend([labels[result['algorithm']]] * len(last_100))
    
    import pandas as pd
    df = pd.DataFrame({
        'Algorithm': algorithm_labels,
        'Reward': all_rewards
    })
    
    sns.boxplot(x='Algorithm', y='Reward', data=df, 
               order=[labels['ippo'], labels['mappo'], labels['cppo']])
    plt.title('Reward Distribution (Last 100 Episodes)')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 添加场景信息
    plt.subplot(2, 2, 4)
    plt.axis('off')
    
    scenario_info = results[0]['scenario'].capitalize()
    num_agents = results[0]['num_agents']
    
    info_text = f"Scenario: {scenario_info}\n"
    info_text += f"Number of Agents: {num_agents}\n"
    info_text += f"Number of Runs: 3\n"
    info_text += f"Episodes per Run: 500\n\n"
    
    for result in results:
        info_text += f"{labels[result['algorithm']]}:\n"
        info_text += f"  Final Mean: {result['final_mean']:.2f}\n"
        info_text += f"  Final Std: {result['final_std']:.2f}\n\n"
    
    plt.text(0.1, 0.9, info_text, fontsize=10, 
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")
    
    plt.show()
    
    return plt


def main():
    parser = argparse.ArgumentParser(description="Compare MARL algorithms")
    
    parser.add_argument("--scenario", type=str, default="transport",
                       choices=["transport", "wheel", "balance"],
                       help="VMAS scenario to test")
    parser.add_argument("--num-agents", type=int, default=2,
                       help="Number of agents")
    parser.add_argument("--save-dir", type=str, default="results/comparisons",
                       help="Directory to save comparison results")
    
    args = parser.parse_args()
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 运行比较实验
    results = compare_algorithms(args.scenario, args.num_agents)
    
    # 保存结果
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_path = save_dir / f"comparison_{args.scenario}_{args.num_agents}agents_{timestamp}.npy"
    
    # 转换为可序列化格式
    serializable_results = []
    for result in results:
        serializable_results.append({
            'algorithm': result['algorithm'],
            'scenario': result['scenario'],
            'num_agents': result['num_agents'],
            'mean_rewards': result['mean_rewards'].tolist(),
            'std_rewards': result['std_rewards'].tolist(),
            'final_mean': result['final_mean'],
            'final_std': result['final_std']
        })
    
    np.save(save_path, serializable_results)
    print(f"\nResults saved to: {save_path}")
    
    # 绘制比较图
    plot_save_path = save_dir / f"comparison_plot_{args.scenario}_{args.num_agents}agents_{timestamp}.png"
    plot_comparison(results, str(plot_save_path))
    
    # 输出总结
    print("\n" + "=" * 60)
    print("Algorithm Comparison Summary")
    print("=" * 60)
    
    for result in results:
        print(f"{result['algorithm'].upper()}:")
        print(f"  Scenario: {result['scenario']}")
        print(f"  Agents: {result['num_agents']}")
        print(f"  Final 100-episode Mean Reward: {result['final_mean']:.2f} ± {result['final_std']:.2f}")
        print()


if __name__ == "__main__":
    main()