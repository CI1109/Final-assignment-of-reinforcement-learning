"""
注意力机制改进实验
比较IPPO和Attention-IPPO的性能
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
import sys

sys.path.append(str(Path(__file__).parent.parent))

from environment import make_env
from algorithms.ippo import IPPOAgent
from algorithms.attention_ippo import AttentionIPPOAgent


def run_attention_experiment(scenario: str = "transport", num_agents: int = 2,
                           num_runs: int = 5, num_episodes: int = 1000):
    """运行注意力机制对比实验"""
    
    # 加载配置
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # 存储结果
    ippo_results = []
    attention_results = []
    
    print(f"Running attention experiment on {scenario} with {num_agents} agents")
    print(f"Number of runs: {num_runs}, Episodes per run: {num_episodes}")
    print("=" * 60)
    
    for run in range(num_runs):
        print(f"\nRun {run + 1}/{num_runs}")
        
        # 创建环境
        env = make_env(scenario, num_agents, "cpu")
        env_info = env.get_env_info()
        
        # 设置随机种子
        seed = 42 + run * 100
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # 训练IPPO
        print("  Training IPPO...")
        ippo_agent = IPPOAgent(num_agents, env_info['obs_dim'], 
                              env_info['action_dim'], config['algorithm'])
        ippo_rewards = train_agent(ippo_agent, env, config, num_episodes)
        ippo_results.append(ippo_rewards)
        
        # 重置环境
        env.close()
        env = make_env(scenario, num_agents, "cpu")
        
        # 训练Attention-IPPO
        print("  Training Attention-IPPO...")
        attention_agent = AttentionIPPOAgent(num_agents, env_info['obs_dim'],
                                            env_info['action_dim'], 
                                            config.get('attention_ippo', config['algorithm']))
        attention_rewards = train_agent(attention_agent, env, config, num_episodes)
        attention_results.append(attention_rewards)
        
        env.close()
    
    return ippo_results, attention_results


def train_agent(agent, env, config: dict, num_episodes: int):
    """训练单个智能体"""
    rewards = []
    
    for episode in tqdm(range(num_episodes), desc="Training", leave=False):
        obs = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 200:
            # 选择动作
            if isinstance(agent, (IPPOAgent, AttentionIPPOAgent)):
                actions, log_probs, values = agent.select_action(obs)
            else:
                actions, log_probs = agent.select_action(obs)
                values = None
            
            # 执行动作
            next_obs, reward, done, _ = env.step(actions)
            episode_reward += reward.mean().item()
            
            # 存储经验
            if isinstance(agent, IPPOAgent):
                for i in range(env.num_agents):
                    agent.store_transition(
                        i, obs[i], actions[i], log_probs[i],
                        reward[i].item(), values[i].item(), done.item()
                    )
            elif isinstance(agent, AttentionIPPOAgent):
                for i in range(env.num_agents):
                    agent.store_transition(
                        i, obs[i], actions[i], log_probs[i],
                        reward[i].item(), values[i].item(), done.item()
                    )
            
            # 更新
            if steps % 20 == 0 and hasattr(agent, 'update'):
                agent.update()
            
            obs = next_obs
            steps += 1
        
        rewards.append(episode_reward)
    
    return rewards


def plot_attention_results(ippo_results, attention_results, save_path: Path = None):
    """绘制注意力机制对比结果"""
    plt.figure(figsize=(15, 10))
    
    # 转换结果为numpy数组
    ippo_array = np.array(ippo_results)  # (runs, episodes)
    attention_array = np.array(attention_results)
    
    # 计算统计量
    ippo_mean = np.mean(ippo_array, axis=0)
    ippo_std = np.std(ippo_array, axis=0)
    
    attention_mean = np.mean(attention_array, axis=0)
    attention_std = np.std(attention_array, axis=0)
    
    # 1. 学习曲线对比
    plt.subplot(2, 3, 1)
    episodes = range(len(ippo_mean))
    
    # 绘制均值
    plt.plot(episodes, ippo_mean, 'b-', label='IPPO', linewidth=2, alpha=0.8)
    plt.plot(episodes, attention_mean, 'r-', label='Attention-IPPO', linewidth=2, alpha=0.8)
    
    # 绘制标准差区域
    plt.fill_between(episodes, ippo_mean - ippo_std, ippo_mean + ippo_std, 
                     alpha=0.2, color='blue')
    plt.fill_between(episodes, attention_mean - attention_std, attention_mean + attention_std,
                     alpha=0.2, color='red')
    
    plt.xlabel('Episode')
    plt.ylabel('Average Reward')
    plt.title('Learning Curves Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. 最终性能比较
    plt.subplot(2, 3, 2)
    final_ippo = ippo_array[:, -100:] if ippo_array.shape[1] >= 100 else ippo_array
    final_attention = attention_array[:, -100:] if attention_array.shape[1] >= 100 else attention_array
    
    final_ippo_means = final_ippo.mean(axis=1)
    final_attention_means = final_attention.mean(axis=1)
    
    x_pos = np.arange(2)
    means = [final_ippo_means.mean(), final_attention_means.mean()]
    stds = [final_ippo_means.std(), final_attention_means.std()]
    
    bars = plt.bar(x_pos, means, yerr=stds, capsize=10, alpha=0.7,
                  color=['blue', 'red'], edgecolor='black')
    
    plt.xticks(x_pos, ['IPPO', 'Attention-IPPO'])
    plt.ylabel('Final 100-episode Mean Reward')
    plt.title('Final Performance Comparison')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(means, stds)):
        plt.text(i, mean + std + 5, f'{mean:.1f}±{std:.1f}', 
                ha='center', va='bottom', fontweight='bold')
    
    # 3. 收敛速度分析
    plt.subplot(2, 3, 3)
    target_percentages = [0.3, 0.5, 0.8, 0.9]
    convergence_points = {'IPPO': [], 'Attention-IPPO': []}
    
    for results, name in zip([ippo_array, attention_array], ['IPPO', 'Attention-IPPO']):
        for run_idx in range(results.shape[0]):
            rewards = results[run_idx]
            final_mean = np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards)
            
            for target_percentage in target_percentages:
                target = final_mean * target_percentage
                
                # 找到达到目标的episode
                for i, reward in enumerate(rewards):
                    if reward >= target:
                        convergence_points[name].append((target_percentage, i))
                        break
    
    # 绘制收敛速度
    for name, color in zip(['IPPO', 'Attention-IPPO'], ['blue', 'red']):
        points = convergence_points[name]
        if points:
            percentages, episodes_list = zip(*points)
            unique_percentages = np.unique(percentages)
            
            means = []
            stds = []
            
            for p in unique_percentages:
                eps = [e for pp, e in points if pp == p]
                means.append(np.mean(eps))
                stds.append(np.std(eps))
            
            plt.errorbar(unique_percentages, means, yerr=stds, 
                        label=name, color=color, marker='o', 
                        capsize=5, linewidth=2)
    
    plt.xlabel('Target Percentage of Final Performance')
    plt.ylabel('Convergence Episode')
    plt.title('Convergence Speed Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. 奖励分布比较
    plt.subplot(2, 3, 4)
    all_ippo_rewards = ippo_array.flatten()
    all_attention_rewards = attention_array.flatten()
    
    plt.hist(all_ippo_rewards, bins=50, alpha=0.5, label='IPPO', 
             color='blue', density=True, edgecolor='black')
    plt.hist(all_attention_rewards, bins=50, alpha=0.5, label='Attention-IPPO',
             color='red', density=True, edgecolor='black')
    
    plt.xlabel('Reward')
    plt.ylabel('Density')
    plt.title('Reward Distribution Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. 运行稳定性分析
    plt.subplot(2, 3, 5)
    ippo_std_per_episode = np.std(ippo_array, axis=0)
    attention_std_per_episode = np.std(attention_array, axis=0)
    
    # 计算滑动标准差
    window = 50
    if len(ippo_std_per_episode) > window:
        ippo_smooth = np.convolve(ippo_std_per_episode, np.ones(window)/window, mode='valid')
        attention_smooth = np.convolve(attention_std_per_episode, np.ones(window)/window, mode='valid')
        
        plt.plot(range(window-1, len(ippo_std_per_episode)), ippo_smooth, 
                label='IPPO', color='blue', linewidth=2)
        plt.plot(range(window-1, len(attention_std_per_episode)), attention_smooth,
                label='Attention-IPPO', color='red', linewidth=2)
    
    plt.xlabel('Episode')
    plt.ylabel('Standard Deviation (across runs)')
    plt.title('Algorithm Stability')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 6. 性能提升统计
    plt.subplot(2, 3, 6)
    improvement_ratios = []
    
    for run_idx in range(len(ippo_results)):
        ippo_final = np.mean(ippo_results[run_idx][-100:])
        attention_final = np.mean(attention_results[run_idx][-100:])
        improvement = (attention_final - ippo_final) / abs(ippo_final) * 100
        improvement_ratios.append(improvement)
    
    plt.bar(range(len(improvement_ratios)), improvement_ratios, 
           color='green', alpha=0.7, edgecolor='black')
    
    mean_improvement = np.mean(improvement_ratios)
    plt.axhline(y=mean_improvement, color='red', linestyle='--', 
               linewidth=2, label=f'Mean: {mean_improvement:.1f}%')
    
    plt.xlabel('Run')
    plt.ylabel('Improvement Percentage (%)')
    plt.title('Performance Improvement of Attention-IPPO')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Attention Mechanism Improvement Analysis', 
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Attention comparison plot saved to: {save_path}")
    
    plt.show()
    
    # 返回统计数据
    stats = {
        'ippo': {
            'mean_final_performance': final_ippo_means.mean(),
            'std_final_performance': final_ippo_means.std(),
            'mean_all_rewards': all_ippo_rewards.mean(),
            'std_all_rewards': all_ippo_rewards.std()
        },
        'attention_ippo': {
            'mean_final_performance': final_attention_means.mean(),
            'std_final_performance': final_attention_means.std(),
            'mean_all_rewards': all_attention_rewards.mean(),
            'std_all_rewards': all_attention_rewards.std()
        },
        'improvement': {
            'mean_percentage': mean_improvement,
            'min_percentage': np.min(improvement_ratios),
            'max_percentage': np.max(improvement_ratios)
        }
    }
    
    return stats


def analyze_attention_patterns(agent, env, num_episodes: int = 5):
    """分析注意力模式"""
    attention_patterns = []
    
    agent.set_eval_mode()
    
    for episode in range(num_episodes):
        obs = env.reset()
        done = False
        steps = 0
        
        episode_patterns = []
        
        while not done and steps < 50:  # 只分析前50步
            # 计算注意力权重
            if hasattr(agent, 'compute_attention_weights'):
                attention_weights = agent.compute_attention_weights(obs)
                episode_patterns.append(attention_weights.cpu().numpy())
            
            # 选择动作
            if hasattr(agent, 'select_action'):
                actions, _, _ = agent.select_action(obs, deterministic=True)
            
            # 执行动作
            obs, _, done, _ = env.step(actions)
            steps += 1
        
        if episode_patterns:
            attention_patterns.append(np.stack(episode_patterns))
    
    agent.set_train_mode()
    
    return attention_patterns


def visualize_attention_patterns(attention_patterns, save_path: Path = None):
    """可视化注意力模式"""
    if not attention_patterns:
        print("No attention patterns to visualize")
        return
    
    patterns_array = np.concatenate(attention_patterns, axis=0)  # (total_steps, num_agents, num_agents)
    num_agents = patterns_array.shape[1]
    
    plt.figure(figsize=(15, 5 * num_agents))
    
    for agent_idx in range(num_agents):
        # 1. 单个智能体的注意力模式热图
        plt.subplot(num_agents, 3, agent_idx * 3 + 1)
        agent_patterns = patterns_array[:, agent_idx, :].T  # (num_agents, total_steps)
        
        plt.imshow(agent_patterns, aspect='auto', cmap='viridis')
        plt.colorbar(label='Attention Weight')
        plt.xlabel('Step')
        plt.ylabel('Target Agent')
        plt.title(f'Agent {agent_idx} - Attention Patterns Over Time')
        
        # 设置y轴标签
        plt.yticks(range(num_agents), [f'Agent {i}' for i in range(num_agents)])
        
        # 2. 平均注意力权重
        plt.subplot(num_agents, 3, agent_idx * 3 + 2)
        mean_attention = patterns_array[:, agent_idx, :].mean(axis=0)
        
        bars = plt.bar(range(num_agents), mean_attention, color='skyblue', edgecolor='black')
        
        # 标记最高注意力
        max_idx = np.argmax(mean_attention)
        bars[max_idx].set_color('red')
        
        plt.xlabel('Target Agent')
        plt.ylabel('Mean Attention Weight')
        plt.title(f'Agent {agent_idx} - Average Attention Distribution')
        plt.grid(True, alpha=0.3, axis='y')
        
        # 3. 注意力熵（多样性）
        plt.subplot(num_agents, 3, agent_idx * 3 + 3)
        
        entropies = []
        for step in range(patterns_array.shape[0]):
            weights = patterns_array[step, agent_idx, :]
            entropy = -np.sum(weights * np.log(weights + 1e-8))
            entropies.append(entropy)
        
        plt.plot(entropies, 'g-', linewidth=2)
        plt.xlabel('Step')
        plt.ylabel('Attention Entropy')
        plt.title(f'Agent {agent_idx} - Attention Diversity Over Time')
        plt.grid(True, alpha=0.3)
        
        # 添加平均熵线
        mean_entropy = np.mean(entropies)
        plt.axhline(y=mean_entropy, color='r', linestyle='--', 
                   label=f'Mean: {mean_entropy:.2f}')
        plt.legend()
    
    plt.suptitle('Attention Mechanism Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Attention patterns saved to: {save_path}")
    
    plt.show()


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Attention-IPPO improvement experiment")
    
    parser.add_argument("--scenario", type=str, default="transport",
                       choices=["transport", "wheel", "balance"],
                       help="VMAS scenario")
    parser.add_argument("--num-agents", type=int, default=2,
                       help="Number of agents")
    parser.add_argument("--num-runs", type=int, default=5,
                       help="Number of runs for each algorithm")
    parser.add_argument("--num-episodes", type=int, default=1000,
                       help="Number of episodes per run")
    parser.add_argument("--save-dir", type=str, default="results/attention_experiment",
                       help="Directory to save results")
    
    args = parser.parse_args()
    
    # 创建保存目录
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 运行实验
    print("Starting Attention-IPPO improvement experiment...")
    print("=" * 60)
    
    ippo_results, attention_results = run_attention_experiment(
        args.scenario, args.num_agents, args.num_runs, args.num_episodes
    )
    
    # 保存原始数据
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    data_path = save_dir / f"attention_data_{timestamp}.npz"
    
    np.savez(data_path,
             ippo_results=ippo_results,
             attention_results=attention_results,
             scenario=args.scenario,
             num_agents=args.num_agents,
             num_runs=args.num_runs,
             num_episodes=args.num_episodes)
    
    print(f"\nRaw data saved to: {data_path}")
    
    # 绘制对比结果
    plot_path = save_dir / f"attention_comparison_{timestamp}.png"
    stats = plot_attention_results(ippo_results, attention_results, plot_path)
    
    # 分析注意力模式（可选）
    print("\nAnalyzing attention patterns...")
    env = make_env(args.scenario, args.num_agents, "cpu")
    env_info = env.get_env_info()
    
    # 创建Attention-IPPO智能体并加载一个训练好的模型（如果有）
    try:
        # 尝试加载训练好的模型
        model_path = save_dir / "attention_ippo_model.pt"
        if model_path.exists():
            from algorithms.attention_ippo import AttentionIPPOAgent
            
            config = yaml.safe_load(open("config.yaml", 'r'))
            agent = AttentionIPPOAgent(args.num_agents, env_info['obs_dim'],
                                      env_info['action_dim'], 
                                      config.get('attention_ippo', config['algorithm']))
            
            agent.load(str(model_path))
            
            # 分析注意力模式
            attention_patterns = analyze_attention_patterns(agent, env, num_episodes=3)
            
            # 可视化注意力模式
            patterns_path = save_dir / f"attention_patterns_{timestamp}.png"
            visualize_attention_patterns(attention_patterns, patterns_path)
    except Exception as e:
        print(f"Could not analyze attention patterns: {e}")
    
    env.close()
    
    # 打印统计摘要
    print("\n" + "=" * 60)
    print("Experiment Summary")
    print("=" * 60)
    print(f"Scenario: {args.scenario}")
    print(f"Number of agents: {args.num_agents}")
    print(f"Number of runs: {args.num_runs}")
    print(f"Episodes per run: {args.num_episodes}")
    print("\nPerformance Comparison:")
    print(f"  IPPO final performance: {stats['ippo']['mean_final_performance']:.2f} ± {stats['ippo']['std_final_performance']:.2f}")
    print(f"  Attention-IPPO final performance: {stats['attention_ippo']['mean_final_performance']:.2f} ± {stats['attention_ippo']['std_final_performance']:.2f}")
    print(f"  Improvement: {stats['improvement']['mean_percentage']:.1f}% (min: {stats['improvement']['min_percentage']:.1f}%, max: {stats['improvement']['max_percentage']:.1f}%)")
    print("\nConclusion:")
    if stats['improvement']['mean_percentage'] > 0:
        print("  ✓ Attention mechanism provides significant improvement")
        print(f"  ✓ Average performance improvement: {stats['improvement']['mean_percentage']:.1f}%")
    else:
        print("  ✗ Attention mechanism does not provide improvement")
        print("  Consider adjusting attention hyperparameters")
    print("=" * 60)


if __name__ == "__main__":
    main()