"""
可视化脚本 - 可视化训练结果和智能体行为
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
import json
import torch
from environment import make_env
from algorithms.ippo import IPPOAgent
from algorithms.mappo import MAPPOAgent
from algorithms.cppo import CPPOAgent


def plot_training_curves(log_dir: Path, save_path: Path = None):
    """绘制训练曲线"""
    # 假设日志是以.npy格式保存的
    reward_files = list(log_dir.glob("*rewards*.npy"))
    
    if not reward_files:
        print(f"No reward files found in {log_dir}")
        return
    
    plt.figure(figsize=(12, 8))
    
    for i, reward_file in enumerate(reward_files):
        rewards = np.load(reward_file)
        
        # 计算滑动平均
        window_size = 50
        if len(rewards) > window_size:
            smoothed = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(range(window_size-1, len(rewards)), smoothed, 
                    label=reward_file.stem, linewidth=2, alpha=0.8)
        else:
            plt.plot(rewards, label=reward_file.stem, linewidth=2, alpha=0.8)
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Training Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to: {save_path}")
    
    plt.show()


def visualize_agent_behavior(model_path: str, algorithm: str, 
                           scenario: str = "transport", num_agents: int = 2):
    """可视化智能体行为"""
    # 加载模型
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint['config']
    
    # 创建环境
    env = make_env(scenario, num_agents, "cpu")
    env_info = env.get_env_info()
    
    # 创建智能体
    if algorithm == "ippo":
        agent = IPPOAgent(num_agents, env_info['obs_dim'], 
                         env_info['action_dim'], config)
    elif algorithm == "mappo":
        agent = MAPPOAgent(num_agents, env_info['obs_dim'],
                          env_info['action_dim'], config)
    elif algorithm == "cppo":
        agent = CPPOAgent(num_agents, env_info['obs_dim'],
                         env_info['action_dim'], config)
    
    # 加载模型权重
    agent.load(model_path)
    agent.set_eval_mode()
    
    # 运行一个episode并收集数据
    obs = env.reset()
    done = False
    steps = 0
    
    positions = [[] for _ in range(num_agents)]
    actions = [[] for _ in range(num_agents)]
    rewards = [[] for _ in range(num_agents)]
    
    while not done and steps < 200:
        if algorithm == "ippo":
            action, _, _ = agent.select_action(obs, deterministic=True)
        else:
            action, _ = agent.select_action(obs, deterministic=True)
        
        next_obs, reward, done, info = env.step(action)
        
        # 提取位置信息（假设前两个维度是位置）
        for i in range(num_agents):
            positions[i].append(obs[i, :2].cpu().numpy())
            actions[i].append(action[i].cpu().numpy())
            rewards[i].append(reward[i].item())
        
        obs = next_obs
        steps += 1
        
        # 渲染
        env.render()
    
    env.close()
    
    # 绘制轨迹
    plt.figure(figsize=(15, 10))
    
    # 轨迹图
    plt.subplot(2, 3, 1)
    for i in range(num_agents):
        pos_array = np.array(positions[i])
        plt.plot(pos_array[:, 0], pos_array[:, 1], 'o-', 
                label=f'Agent {i}', linewidth=2, markersize=4)
        plt.scatter(pos_array[0, 0], pos_array[0, 1], 
                   color='green', s=100, marker='s', label='Start' if i == 0 else "")
        plt.scatter(pos_array[-1, 0], pos_array[-1, 1], 
                   color='red', s=100, marker='X', label='End' if i == 0 else "")
    
    plt.xlabel('X Position')
    plt.ylabel('Y Position')
    plt.title('Agent Trajectories')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    # 动作图
    plt.subplot(2, 3, 2)
    for i in range(num_agents):
        action_array = np.array(actions[i])
        for dim in range(action_array.shape[1]):
            plt.plot(action_array[:, dim], label=f'Agent {i}, Dim {dim}', 
                    alpha=0.7, linewidth=1.5)
    
    plt.xlabel('Step')
    plt.ylabel('Action Value')
    plt.title('Agent Actions over Time')
    plt.legend(ncol=2, fontsize='small')
    plt.grid(True, alpha=0.3)
    
    # 奖励图
    plt.subplot(2, 3, 3)
    for i in range(num_agents):
        reward_array = np.array(rewards[i])
        plt.plot(reward_array.cumsum(), label=f'Agent {i}', linewidth=2)
    
    plt.xlabel('Step')
    plt.ylabel('Cumulative Reward')
    plt.title('Cumulative Rewards')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 速度图（位置差分）
    plt.subplot(2, 3, 4)
    for i in range(num_agents):
        pos_array = np.array(positions[i])
        if len(pos_array) > 1:
            velocity = np.linalg.norm(np.diff(pos_array, axis=0), axis=1)
            plt.plot(velocity, label=f'Agent {i}', linewidth=2)
    
    plt.xlabel('Step')
    plt.ylabel('Speed')
    plt.title('Agent Speed over Time')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 动作分布
    plt.subplot(2, 3, 5)
    all_actions = np.concatenate(actions, axis=0)
    plt.hist(all_actions.flatten(), bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Action Value')
    plt.ylabel('Frequency')
    plt.title('Action Value Distribution')
    plt.grid(True, alpha=0.3)
    
    # 智能体间距离
    plt.subplot(2, 3, 6)
    if num_agents > 1:
        for i in range(num_agents):
            for j in range(i + 1, num_agents):
                pos_i = np.array(positions[i])
                pos_j = np.array(positions[j])
                distances = np.linalg.norm(pos_i - pos_j, axis=1)
                plt.plot(distances, label=f'Distance {i}-{j}', linewidth=2)
        
        plt.xlabel('Step')
        plt.ylabel('Distance')
        plt.title('Inter-Agent Distances')
        plt.legend()
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'Only one agent\nNo distance to plot', 
                ha='center', va='center', fontsize=12)
        plt.axis('off')
    
    plt.suptitle(f'{algorithm.upper()} on {scenario.capitalize()} '
                f'({num_agents} agents)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # 保存图表
    save_path = Path("results/visualizations") / f"behavior_{algorithm}_{scenario}_{num_agents}agents.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Behavior visualization saved to: {save_path}")
    
    plt.show()


def create_summary_report(results_dir: Path):
    """创建训练结果总结报告"""
    import pandas as pd
    
    # 收集所有结果文件
    result_files = list(results_dir.glob("*.npy"))
    
    if not result_files:
        print(f"No result files found in {results_dir}")
        return
    
    all_results = []
    
    for file in result_files:
        if "comparison" in file.stem:
            data = np.load(file, allow_pickle=True)
            all_results.extend(data)
    
    if not all_results:
        print("No comparison results found")
        return
    
    # 创建DataFrame
    rows = []
    for result in all_results:
        rows.append({
            'Algorithm': result['algorithm'].upper(),
            'Scenario': result['scenario'],
            'Num Agents': result['num_agents'],
            'Final Mean Reward': result['final_mean'],
            'Final Std Reward': result['final_std']
        })
    
    df = pd.DataFrame(rows)
    
    # 保存为CSV
    csv_path = results_dir / "summary_report.csv"
    df.to_csv(csv_path, index=False)
    print(f"Summary report saved to: {csv_path}")
    
    # 创建HTML报告
    html_report = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>MARL Experiment Summary</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            table { border-collapse: collapse; width: 100%; }
            th, td { border: 1px solid #ddd; padding: 12px; text-align: center; }
            th { background-color: #4CAF50; color: white; }
            tr:nth-child(even) { background-color: #f2f2f2; }
            .best { background-color: #d4edda !important; font-weight: bold; }
            h1 { color: #333; }
        </style>
    </head>
    <body>
        <h1>MARL Experiment Summary Report</h1>
        <p>Generated on: """ + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
    """
    
    # 按场景分组
    for scenario in df['Scenario'].unique():
        scenario_df = df[df['Scenario'] == scenario]
        html_report += f"<h2>Scenario: {scenario.capitalize()}</h2>"
        html_report += "<table>"
        html_report += "<tr><th>Algorithm</th><th>Num Agents</th><th>Final Mean Reward</th><th>Final Std Reward</th></tr>"
        
        for _, row in scenario_df.iterrows():
            # 标记最佳结果
            best_for_scenario = scenario_df['Final Mean Reward'].max()
            row_class = "best" if row['Final Mean Reward'] == best_for_scenario else ""
            
            html_report += f"""
            <tr class="{row_class}">
                <td>{row['Algorithm']}</td>
                <td>{row['Num Agents']}</td>
                <td>{row['Final Mean Reward']:.2f}</td>
                <td>{row['Final Std Reward']:.2f}</td>
            </tr>
            """
        
        html_report += "</table><br>"
    
    html_report += """
        <h2>Recommendations</h2>
        <ul>
            <li>Best performing algorithm for each scenario is highlighted in green</li>
            <li>Consider algorithm complexity vs. performance trade-off</li>
            <li>For simple tasks, IPPO may be sufficient</li>
            <li>For complex coordination, MAPPO or CPPO may be better</li>
        </ul>
    </body>
    </html>
    """
    
    html_path = results_dir / "summary_report.html"
    with open(html_path, 'w') as f:
        f.write(html_report)
    
    print(f"HTML report saved to: {html_path}")
    
    return df


def main():
    parser = argparse.ArgumentParser(description="Visualize MARL results")
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # 训练曲线可视化
    plot_parser = subparsers.add_parser('plot', help='Plot training curves')
    plot_parser.add_argument('--log-dir', type=str, required=True,
                           help='Directory containing training logs')
    plot_parser.add_argument('--save-path', type=str, 
                           help='Path to save the plot')
    
    # 行为可视化
    behavior_parser = subparsers.add_parser('behavior', help='Visualize agent behavior')
    behavior_parser.add_argument('--model-path', type=str, required=True,
                               help='Path to trained model')
    behavior_parser.add_argument('--algorithm', type=str, required=True,
                               choices=['ippo', 'mappo', 'cppo'],
                               help='Algorithm used')
    behavior_parser.add_argument('--scenario', type=str, default='transport',
                               choices=['transport', 'wheel', 'balance'],
                               help='VMAS scenario')
    behavior_parser.add_argument('--num-agents', type=int, default=2,
                               help='Number of agents')
    
    # 总结报告
    report_parser = subparsers.add_parser('report', help='Generate summary report')
    report_parser.add_argument('--results-dir', type=str, required=True,
                             help='Directory containing results')
    
    args = parser.parse_args()
    
    if args.command == 'plot':
        plot_training_curves(Path(args.log_dir), 
                           Path(args.save_path) if args.save_path else None)
    
    elif args.command == 'behavior':
        visualize_agent_behavior(
            args.model_path, args.algorithm,
            args.scenario, args.num_agents
        )
    
    elif args.command == 'report':
        create_summary_report(Path(args.results_dir))
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()