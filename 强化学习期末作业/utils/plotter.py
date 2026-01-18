"""
绘图工具
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd


def plot_rewards(rewards: List[float], window: int = 50, 
                title: str = "Training Rewards", save_path: Optional[Path] = None):
    """绘制奖励曲线"""
    plt.figure(figsize=(12, 6))
    
    # 原始奖励
    plt.subplot(1, 2, 1)
    plt.plot(rewards, alpha=0.3, label='Raw')
    
    # 滑动平均
    if len(rewards) > window:
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        plt.plot(range(window-1, len(rewards)), smoothed, 
                linewidth=2, label=f'Moving Avg (window={window})')
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 直方图
    plt.subplot(1, 2, 2)
    plt.hist(rewards, bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Reward')
    plt.ylabel('Frequency')
    plt.title('Reward Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def plot_comparison(results: Dict[str, List[float]], window: int = 50,
                   title: str = "Algorithm Comparison", save_path: Optional[Path] = None):
    """绘制算法比较图"""
    plt.figure(figsize=(14, 8))
    
    colors = plt.cm.Set1(np.linspace(0, 1, len(results)))
    
    # 学习曲线
    plt.subplot(2, 2, 1)
    for (name, rewards), color in zip(results.items(), colors):
        if len(rewards) > window:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            plt.plot(range(window-1, len(rewards)), smoothed, 
                    label=name, color=color, linewidth=2)
        else:
            plt.plot(rewards, label=name, color=color, linewidth=2)
    
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'{title} - Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 最终性能比较
    plt.subplot(2, 2, 2)
    names = list(results.keys())
    final_means = [np.mean(rewards[-100:]) if len(rewards) >= 100 else np.mean(rewards) 
                  for rewards in results.values()]
    final_stds = [np.std(rewards[-100:]) if len(rewards) >= 100 else np.std(rewards) 
                 for rewards in results.values()]
    
    x_pos = np.arange(len(names))
    bars = plt.bar(x_pos, final_means, yerr=final_stds,
                  capsize=10, alpha=0.7, color=colors)
    
    plt.xlabel('Algorithm')
    plt.ylabel('Final 100-episode Mean Reward')
    plt.title('Final Performance Comparison')
    plt.xticks(x_pos, names)
    plt.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (mean, std) in enumerate(zip(final_means, final_stds)):
        plt.text(i, mean + std + 0.1, f'{mean:.2f}±{std:.2f}', 
                ha='center', va='bottom', fontweight='bold')
    
    # 奖励分布比较
    plt.subplot(2, 2, 3)
    all_rewards = []
    labels = []
    
    for name, rewards in results.items():
        # 取最后100个episode
        last_100 = rewards[-100:] if len(rewards) >= 100 else rewards
        all_rewards.extend(last_100)
        labels.extend([name] * len(last_100))
    
    df = pd.DataFrame({
        'Algorithm': labels,
        'Reward': all_rewards
    })
    
    sns.violinplot(x='Algorithm', y='Reward', data=df, inner='quartile')
    plt.title('Reward Distribution (Last 100 Episodes)')
    plt.grid(True, alpha=0.3, axis='y')
    
    # 收敛速度比较
    plt.subplot(2, 2, 4)
    threshold = 0.9  # 收敛阈值（最终性能的90%）
    
    for (name, rewards), color in zip(results.items(), colors):
        if len(rewards) > 100:
            final_perf = np.mean(rewards[-100:])
            target = threshold * final_perf
            
            # 找到达到目标性能的episode
            window_mean = np.convolve(rewards, np.ones(20)/20, mode='valid')
            convergence_point = None
            for i, mean_val in enumerate(window_mean):
                if mean_val >= target:
                    convergence_point = i + 20  # 因为使用了滑动平均
                    break
            
            if convergence_point:
                plt.scatter(convergence_point, final_perf, 
                          color=color, s=100, label=f'{name} (conv. at {convergence_point})')
    
    plt.xlabel('Convergence Episode')
    plt.ylabel('Final Performance')
    plt.title('Convergence Speed')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")
    
    plt.show()
    
    # 返回统计数据
    stats = {}
    for name, rewards in results.items():
        stats[name] = {
            'final_mean': final_means[list(results.keys()).index(name)],
            'final_std': final_stds[list(results.keys()).index(name)],
            'min': np.min(rewards),
            'max': np.max(rewards),
            'median': np.median(rewards),
            'num_episodes': len(rewards)
        }
    
    return stats


def plot_learning_curves_from_files(log_dir: Path, pattern: str = "*.npy", 
                                   window: int = 50, save_path: Optional[Path] = None):
    """从文件绘制学习曲线"""
    reward_files = list(log_dir.glob(pattern))
    
    if not reward_files:
        print(f"No reward files found in {log_dir} matching pattern '{pattern}'")
        return
    
    results = {}
    
    for file in reward_files:
        try:
            rewards = np.load(file)
            name = file.stem
            results[name] = rewards
            print(f"Loaded {name}: {len(rewards)} episodes")
        except Exception as e:
            print(f"Error loading {file}: {e}")
    
    if results:
        stats = plot_comparison(results, window, 
                               f"Learning Curves from {log_dir.name}", save_path)
        
        # 打印统计摘要
        print("\n" + "=" * 60)
        print("Performance Summary")
        print("=" * 60)
        
        for name, stat in stats.items():
            print(f"\n{name}:")
            print(f"  Final 100-episode mean: {stat['final_mean']:.2f} ± {stat['final_std']:.2f}")
            print(f"  Min reward: {stat['min']:.2f}")
            print(f"  Max reward: {stat['max']:.2f}")
            print(f"  Median reward: {stat['median']:.2f}")
            print(f"  Total episodes: {stat['num_episodes']}")
        
        return stats
    else:
        print("No valid reward data found")
        return None


def create_performance_table(stats: Dict[str, Dict[str, float]], 
                           save_path: Optional[Path] = None) -> pd.DataFrame:
    """创建性能对比表格"""
    rows = []
    
    for name, stat in stats.items():
        rows.append({
            'Algorithm': name,
            'Final Mean': stat['final_mean'],
            'Final Std': stat['final_std'],
            'Min': stat['min'],
            'Max': stat['max'],
            'Median': stat['median'],
            'Episodes': stat['num_episodes']
        })
    
    df = pd.DataFrame(rows)
    
    # 按最终性能排序
    df = df.sort_values('Final Mean', ascending=False)
    
    # 添加排名
    df.insert(0, 'Rank', range(1, len(df) + 1))
    
    # 打印表格
    print("\n" + "=" * 80)
    print("Performance Comparison Table")
    print("=" * 80)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    
    if save_path:
        # 保存为CSV
        csv_path = save_path.with_suffix('.csv')
        df.to_csv(csv_path, index=False)
        print(f"\nTable saved to: {csv_path}")
        
        # 保存为Markdown
        md_path = save_path.with_suffix('.md')
        with open(md_path, 'w') as f:
            f.write("# Performance Comparison\n\n")
            f.write(df.to_markdown(index=False))
        print(f"Markdown saved to: {md_path}")
    
    return df


def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Plot training results")
    
    parser.add_argument('--log-dir', type=str, required=True,
                       help='Directory containing reward files')
    parser.add_argument('--pattern', type=str, default='*.npy',
                       help='File pattern for reward files')
    parser.add_argument('--window', type=int, default=50,
                       help='Moving average window size')
    parser.add_argument('--save-dir', type=str, default='results/plots',
                       help='Directory to save plots')
    
    args = parser.parse_args()
    
    log_dir = Path(args.log_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # 生成保存路径
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    save_path = save_dir / f"comparison_{timestamp}.png"
    
    # 绘制学习曲线
    stats = plot_learning_curves_from_files(
        log_dir, args.pattern, args.window, save_path
    )
    
    if stats:
        # 创建性能表格
        table_path = save_dir / f"performance_table_{timestamp}"
        create_performance_table(stats, table_path)


if __name__ == "__main__":
    main()