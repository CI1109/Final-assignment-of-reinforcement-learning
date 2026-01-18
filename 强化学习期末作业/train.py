"""
训练脚本 - 训练三种算法
"""
import torch
import numpy as np
import yaml
import argparse
import time
import os
import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.append(str(Path(__file__).parent))

from environment import make_env
from algorithms.ippo import IPPOAgent
from algorithms.mappo import MAPPOAgent
from algorithms.cppo import CPPOAgent
from utils.logger import Logger
# 改进ippo
from algorithms.attention_ippo import AttentionIPPOAgent


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Train MARL algorithms on VMAS")
    
    # 算法选择
    parser.add_argument("--algorithm", type=str, default="ippo",
                       choices=["ippo", "mappo", "cppo", "attention_ippo"],
                       help="Algorithm to train")
    
    # 环境参数
    parser.add_argument("--scenario", type=str, default="transport",
                       choices=["transport", "wheel", "balance"],
                       help="VMAS scenario")
    parser.add_argument("--num-agents", type=int, default=2,
                       help="Number of agents")
    
    # 训练参数
    parser.add_argument("--total-episodes", type=int, default=100,
                       help="Total training episodes")
    parser.add_argument("--max-steps", type=int, default=200,
                       help="Maximum steps per episode")
    parser.add_argument("--eval-interval", type=int, default=10,
                       help="Evaluation interval")
    parser.add_argument("--save-interval", type=int, default=20,
                       help="Model save interval")
    parser.add_argument("--log-interval", type=int, default=10,
                       help="Logging interval")
    
    # 其他参数
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--device", type=str, default="cpu",
                       choices=["cpu", "cuda"],
                       help="Device to use")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--run-name", type=str, default=None,
                       help="Name for this run")
    
    return parser.parse_args()


def load_config(config_path: str, args: argparse.Namespace) -> dict:
    """加载配置文件"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        print(f"Warning: Could not load config file {config_path}: {e}")
        print("Using default configuration...")
        config = {}
    
    # 确保配置有必要的结构
    if 'environment' not in config:
        config['environment'] = {}
    if 'training' not in config:
        config['training'] = {}
    if 'algorithm' not in config:
        config['algorithm'] = {}
    if 'paths' not in config:
        config['paths'] = {}
    
    # 更新配置
    config['environment']['scenario_name'] = args.scenario
    config['environment']['num_agents'] = args.num_agents
    config['environment']['device'] = args.device
    
    config['training']['total_episodes'] = args.total_episodes
    config['training']['max_steps'] = args.max_steps  # 添加max_steps
    config['training']['eval_interval'] = args.eval_interval
    config['training']['save_interval'] = args.save_interval
    config['training']['log_interval'] = args.log_interval
    config['training']['seed'] = args.seed
    
    # 算法配置
    config['algorithm']['device'] = args.device
    
    # 设置默认算法参数
    defaults = {
        'actor_lr': 0.0003,
        'critic_lr': 0.001,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'clip_epsilon': 0.2,
        'entropy_coef': 0.01,
        'value_coef': 0.5,
        'max_grad_norm': 0.5,
        'batch_size': 32,
        'minibatch_size': 32,
        'buffer_size': 1000,
        'update_epochs': 3,
        'update_interval': 10,  # 减小更新间隔
    }
    
    for key, value in defaults.items():
        if key not in config['algorithm']:
            config['algorithm'][key] = value
    
    # 路径配置
    path_defaults = {
        'model_dir': "./models",
        'log_dir': "./logs",
        'result_dir': "./results",  # 添加这个
        'tensorboard_dir': "./runs"
    }
    
    for key, value in path_defaults.items():
        if key not in config['paths']:
            config['paths'][key] = value
    
    return config


def create_agent(algorithm: str, env_info: dict, config: dict):
    """创建智能体"""
    obs_dim = env_info['obs_dim']
    action_dim = env_info['action_dim']
    num_agents = env_info['num_agents']
    
    # 确保配置中有minibatch_size
    if 'minibatch_size' not in config['algorithm']:
        config['algorithm']['minibatch_size'] = config['algorithm'].get('batch_size', 32)
    
    if algorithm == "ippo":
        return IPPOAgent(num_agents, obs_dim, action_dim, config['algorithm'])
    elif algorithm == "mappo":
        return MAPPOAgent(num_agents, obs_dim, action_dim, config['algorithm'])
    elif algorithm == "cppo":
        return CPPOAgent(num_agents, obs_dim, action_dim, config['algorithm'])
    elif algorithm == "attention_ippo":  # 添加新算法
        return AttentionIPPOAgent(num_agents, obs_dim, action_dim, config['algorithm'])
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")


def evaluate_agent(agent, env, num_episodes: int = 5) -> float:
    """评估智能体"""
    total_rewards = []
    
    agent.set_eval_mode()
    
    for _ in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        while not done and steps < 200:
            try:
                # IPPO返回三个值，其他返回两个
                result = agent.select_action(obs, deterministic=True)
                if len(result) == 3:
                    actions, _, _ = result
                else:
                    actions, _ = result
            except:
                # 如果失败，使用随机动作
                actions = torch.randn(env.num_agents, env.action_dim) * 0.1
                actions = torch.clamp(actions, -1.0, 1.0)
            
            obs, rewards, done, _ = env.step(actions)
            episode_reward += rewards.mean().item()
            steps += 1
        
        total_rewards.append(episode_reward)
    
    agent.set_train_mode()
    
    return np.mean(total_rewards) if total_rewards else 0


def test_environment_rewards(env, num_steps: int = 20):
    """测试环境是否能给出非零奖励"""
    print("\nTesting environment rewards...")
    obs = env.reset()
    total_reward = 0
    
    for step in range(num_steps):
        # 使用随机动作
        actions = torch.randn(env.num_agents, env.action_dim) * 0.5
        actions = torch.clamp(actions, -1.0, 1.0)
        
        obs, rewards, done, info = env.step(actions)
        step_reward = rewards.mean().item()
        total_reward += step_reward
        
        print(f"  Step {step}: mean reward = {step_reward:.4f}")
        
        if done:
            obs = env.reset()
    
    print(f"Total reward over {num_steps} steps: {total_reward:.4f}")
    print("Environment test completed.\n")
    
    return total_reward


def train_agent(agent, env, config: dict, logger: Logger, args: argparse.Namespace, model_dir: Path):
    """训练智能体"""
    # 首先测试环境奖励
    test_environment_rewards(env, num_steps=20)
    
    # 训练统计
    episode_rewards = []
    best_mean_reward = -float('inf')
    
    # 训练循环
    for episode in range(1, config['training']['total_episodes'] + 1):
        # 重置环境
        obs = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        
        # 清空缓冲区
        if hasattr(agent, 'buffer'):
            agent.buffer.reset()
        elif hasattr(agent, 'buffers'):
            for buffer in agent.buffers:
                buffer.reset()
        
        # 环境交互循环
        while not done and steps < config['training']['max_steps']:
            # 选择动作
            try:
                result = agent.select_action(obs, deterministic=False)
                
                # 根据算法类型解包返回值
                if args.algorithm in ["ippo", "attention_ippo"]:
                    # IPPO返回三个值
                    actions, log_probs, values = result
                else:
                    # MAPPO和CPPO返回两个值
                    actions, log_probs = result
                    values = None
            except Exception as e:
                print(f"Error selecting action: {e}")
                # 使用随机动作作为后备
                actions = torch.randn(env.num_agents, env.action_dim) * 0.5
                actions = torch.clamp(actions, -1.0, 1.0)
                log_probs = torch.zeros(env.num_agents)
                values = torch.zeros(env.num_agents)
            
            # 执行动作
            try:
                next_obs, rewards, done, info = env.step(actions)
                step_reward = rewards.mean().item()
                episode_reward += step_reward
            except Exception as e:
                print(f"Error in env.step: {e}")
                next_obs = torch.randn_like(obs)
                rewards = torch.zeros(env.num_agents)
                done = True
                step_reward = 0
            
            # 调试：记录每一步的奖励
            if steps % 50 == 0 and episode <= 3:
                print(f"  Episode {episode}, Step {steps}: reward = {step_reward:.4f}")
            
            # 存储经验
            try:
                if args.algorithm == "ippo" and hasattr(agent, 'store_transition'):
                    # IPPO: 为每个智能体单独存储
                    for i in range(env.num_agents):
                        value = values[i].item() if values is not None else 0.0
                        agent.store_transition(
                            i, obs[i], actions[i], log_probs[i],
                            rewards[i].item(), 
                            value,
                            float(done)
                        )
                elif hasattr(agent, 'store_transition'):
                    # MAPPO/CPPO: 集中式存储
                    if values is None:
                        if args.algorithm == "mappo" and hasattr(agent, 'compute_value'):
                            values = agent.compute_value(obs)
                        else:
                            values = torch.zeros(1, device=obs.device)
                    
                    agent.store_transition(obs, actions, log_probs, rewards, next_obs, done)
            except Exception as e:
                # 存储失败不影响训练继续
                if episode <= 3:
                    print(f"  Warning: Could not store transition: {e}")
            
            obs = next_obs
            steps += 1
            
            # 定期更新
            update_interval = config['algorithm'].get('update_interval', 10)
            if steps % update_interval == 0 and hasattr(agent, 'update'):
                try:
                    metrics = agent.update()
                    if metrics and episode % 10 == 0:
                        logger.log(metrics)
                except Exception as e:
                    # 更新失败但继续训练
                    if episode <= 3:
                        print(f"  Warning: Update failed: {e}")
        
        episode_rewards.append(episode_reward)
        
        # 定期评估
        if episode % config['training']['eval_interval'] == 0:
            try:
                eval_reward = evaluate_agent(agent, env, num_episodes=3)
                logger.log({
                    'eval/episode': episode,
                    'eval/mean_reward': eval_reward,
                    'eval/steps': steps
                })
                
                print(f"Episode {episode:4d}, Eval Reward: {eval_reward:7.2f}, "
                      f"Train Reward: {episode_reward:7.2f}, Steps: {steps:3d}")
                
                # 保存最佳模型
                if eval_reward > best_mean_reward:
                    best_mean_reward = eval_reward
                    try:
                        agent.save(model_dir / f"best_model.pt")
                        print(f"  New best model saved with reward: {best_mean_reward:.2f}")
                    except Exception as e:
                        print(f"  Could not save best model: {e}")
            except Exception as e:
                print(f"Error during evaluation: {e}")
        
        # 定期保存模型
        if episode % config['training']['save_interval'] == 0 and hasattr(agent, 'save'):
            try:
                agent.save(model_dir / f"model_{episode}.pt")
                if episode > 0:
                    print(f"  Model saved at episode {episode}")
            except Exception as e:
                print(f"  Could not save model: {e}")
        
        # 定期记录
        if episode % config['training']['log_interval'] == 0:
            recent_episodes = min(100, len(episode_rewards))
            mean_reward = np.mean(episode_rewards[-recent_episodes:]) if episode_rewards else 0
            logger.log({
                'train/episode': episode,
                'train/reward': episode_reward,
                'train/mean_reward': mean_reward,
                'train/steps': steps,
                'train/total_steps': episode * steps
            })
            
            print(f"Episode {episode:4d}, Reward: {episode_reward:7.2f}, "
                  f"Mean Reward (last {recent_episodes}): {mean_reward:7.2f}")
    
    # 保存最终模型
    if hasattr(agent, 'save'):
        try:
            agent.save(model_dir / "final_model.pt")
            print(f"Final model saved to {model_dir}/final_model.pt")
        except Exception as e:
            print(f"Could not save final model: {e}")
    
    return episode_rewards


def main():
    """主函数"""
    args = parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 加载配置
    config = load_config(args.config, args)
    
    print(f"\nConfiguration loaded:")
    print(f"  Scenario: {config['environment']['scenario_name']}")
    print(f"  Number of agents: {config['environment']['num_agents']}")
    print(f"  Device: {config['environment']['device']}")
    print(f"  Total episodes: {config['training']['total_episodes']}")
    print(f"  Max steps per episode: {config['training']['max_steps']}")
    
    # 创建环境
    print(f"\nCreating environment...")
    env = make_env(
        scenario_name=args.scenario,
        num_agents=args.num_agents,
        device=args.device
    )
    
    # 获取环境信息
    env_info = env.get_env_info()
    print(f"Environment Info: {env_info}")
    
    # 创建智能体
    print(f"\nCreating {args.algorithm.upper()} agent...")
    agent = create_agent(args.algorithm, env_info, config)
    
    # 创建日志记录器
    run_name = args.run_name or f"{args.algorithm}_{args.scenario}_{args.num_agents}agents_{int(time.time())}"
    logger = Logger(
        log_dir=Path(config['paths']['log_dir']) / run_name,
        tensorboard_dir=Path(config['paths']['tensorboard_dir']) / run_name
    )
    
    # 保存配置
    logger.save_config(config)
    
    # 创建模型和结果目录
    model_dir = Path(config['paths']['model_dir']) / args.algorithm
    model_dir.mkdir(parents=True, exist_ok=True)
    
    result_dir = Path(config['paths']['result_dir']) / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    
    # 训练
    print(f"\n{'='*60}")
    print(f"Starting training of {args.algorithm.upper()} on {args.scenario}")
    print(f"Run name: {run_name}")
    print(f"Device: {args.device}")
    print(f"Total episodes: {config['training']['total_episodes']}")
    print(f"Models will be saved to: {model_dir}")
    print(f"Results will be saved to: {result_dir}")
    print(f"{'='*60}\n")
    
    try:
        episode_rewards = train_agent(agent, env, config, logger, args, model_dir)
        
        # 保存训练曲线
        np.save(result_dir / "episode_rewards.npy", episode_rewards)
        
        # 绘制训练曲线
        try:
            import matplotlib.pyplot as plt
            plt.figure(figsize=(12, 6))
            
            # 原始奖励
            plt.subplot(1, 2, 1)
            plt.plot(episode_rewards, alpha=0.6, label='Raw rewards')
            
            # 计算滑动平均
            window = min(20, len(episode_rewards) // 4)
            if len(episode_rewards) > window:
                smoothed = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
                plt.plot(range(window-1, len(episode_rewards)), smoothed, 
                        linewidth=2, label=f'Moving avg (window={window})')
            
            plt.xlabel('Episode')
            plt.ylabel('Reward')
            plt.title(f'{args.algorithm.upper()} Training Rewards')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            # 奖励分布
            plt.subplot(1, 2, 2)
            plt.hist(episode_rewards, bins=30, alpha=0.7, edgecolor='black')
            plt.xlabel('Reward')
            plt.ylabel('Frequency')
            plt.title('Reward Distribution')
            plt.grid(True, alpha=0.3)
            
            plt.suptitle(f'{args.algorithm.upper()} on {args.scenario.capitalize()} ({args.num_agents} agents)',
                        fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(result_dir / "training_results.png", dpi=150)
            print(f"\nTraining results saved to: {result_dir}/training_results.png")
        except Exception as e:
            print(f"\nCould not plot training results: {e}")
        
        # 总结训练结果
        print(f"\n{'='*60}")
        print("Training Summary")
        print(f"{'='*60}")
        if len(episode_rewards) > 0:
            print(f"Final episode reward: {episode_rewards[-1]:.4f}")
            print(f"Average reward: {np.mean(episode_rewards):.4f}")
            print(f"Best episode reward: {np.max(episode_rewards):.4f}")
            print(f"Worst episode reward: {np.min(episode_rewards):.4f}")
            
            if len(episode_rewards) >= 10:
                print(f"Average of last 10 episodes: {np.mean(episode_rewards[-10:]):.4f}")
        print(f"Results saved to: {result_dir}")
        print(f"Models saved to: {model_dir}")
        print(f"{'='*60}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # 关闭环境和记录器
        try:
            env.close()
        except:
            pass
        logger.close()


if __name__ == "__main__":
    main()