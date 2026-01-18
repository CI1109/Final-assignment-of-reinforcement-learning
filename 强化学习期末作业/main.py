"""
主程序入口 - 提供统一的命令行接口
"""
import argparse
import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.append(str(Path(__file__).parent))

from train import main as train_main
from test import main as test_main
from compare_algorithms import main as compare_main
from visualize import main as visualize_main


def create_parser():
    """创建命令行解析器"""
    parser = argparse.ArgumentParser(
        description="MARL on VMAS - Reinforcement Learning and Game Theory Final Project",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train IPPO on transport task
  python main.py train --algorithm ippo --scenario transport --num-agents 2
  
  # Test a trained model
  python main.py test --model-path models/ippo/best_model.pt --algorithm ippo
  
  # Compare all algorithms
  python main.py compare --scenario transport --num-agents 2
  
  # Visualize training curves
  python main.py visualize plot --log-dir logs
  
  # Generate summary report
  python main.py visualize report --results-dir results/comparisons
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train命令
    train_parser = subparsers.add_parser('train', help='Train an agent')
    train_parser.add_argument('--algorithm', type=str, required=True,
                            choices=['ippo', 'mappo', 'cppo', "attention_ippo"],
                            help='Algorithm to train')
    train_parser.add_argument('--scenario', type=str, default='transport',
                            choices=['transport', 'wheel', 'balance'],
                            help='VMAS scenario')
    train_parser.add_argument('--num-agents', type=int, default=2,
                            help='Number of agents')
    train_parser.add_argument('--total-episodes', type=int, default=1000,
                            help='Total training episodes')
    train_parser.add_argument('--device', type=str, default='cpu',
                            choices=['cpu', 'cuda'],
                            help='Device to use')
    train_parser.add_argument('--config', type=str, default='config.yaml',
                            help='Path to config file')
    
    # Test命令
    test_parser = subparsers.add_parser('test', help='Test a trained agent')
    test_parser.add_argument('--model-path', type=str, required=True,
                           help='Path to trained model')
    test_parser.add_argument('--algorithm', type=str, required=True,
                           choices=['ippo', 'mappo', 'cppo', "attention_ippo"],
                           help='Algorithm used for training')
    test_parser.add_argument('--scenario', type=str, default='transport',
                           choices=['transport', 'wheel', 'balance'],
                           help='VMAS scenario')
    test_parser.add_argument('--num-agents', type=int, default=2,
                           help='Number of agents')
    test_parser.add_argument('--num-episodes', type=int, default=10,
                           help='Number of test episodes')
    test_parser.add_argument('--render', action='store_true',
                           help='Render the environment')
    
    # Compare命令
    compare_parser = subparsers.add_parser('compare', help='Compare algorithms')
    compare_parser.add_argument('--scenario', type=str, default='transport',
                              choices=['transport', 'wheel', 'balance'],
                              help='VMAS scenario')
    compare_parser.add_argument('--num-agents', type=int, default=2,
                              help='Number of agents')
    compare_parser.add_argument('--save-dir', type=str, default='results/comparisons',
                              help='Directory to save results')
    
    # Visualize命令
    visualize_parser = subparsers.add_parser('visualize', help='Visualize results')
    visualize_subparsers = visualize_parser.add_subparsers(dest='visualize_command', 
                                                         help='Visualization command')
    
    # 训练曲线可视化
    plot_parser = visualize_subparsers.add_parser('plot', help='Plot training curves')
    plot_parser.add_argument('--log-dir', type=str, required=True,
                           help='Directory containing training logs')
    plot_parser.add_argument('--save-path', type=str,
                           help='Path to save the plot')
    
    # 行为可视化
    behavior_parser = visualize_subparsers.add_parser('behavior', 
                                                    help='Visualize agent behavior')
    behavior_parser.add_argument('--model-path', type=str, required=True,
                               help='Path to trained model')
    behavior_parser.add_argument('--algorithm', type=str, required=True,
                               choices=['ippo', 'mappo', 'cppo', "attention_ippo"],
                               help='Algorithm used')
    behavior_parser.add_argument('--scenario', type=str, default='transport',
                               choices=['transport', 'wheel', 'balance'],
                               help='VMAS scenario')
    behavior_parser.add_argument('--num-agents', type=int, default=2,
                               help='Number of agents')
    
    # 报告生成
    report_parser = visualize_subparsers.add_parser('report', 
                                                  help='Generate summary report')
    report_parser.add_argument('--results-dir', type=str, required=True,
                             help='Directory containing results')
    
    return parser


def main():
    """主函数"""
    parser = create_parser()
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # 根据命令调用相应的函数
    if args.command == 'train':
        # 构建train_main需要的参数
        sys.argv = [
            'train.py',
            '--algorithm', args.algorithm,
            '--scenario', args.scenario,
            '--num-agents', str(args.num_agents),
            '--total-episodes', str(args.total_episodes),
            '--device', args.device,
            '--config', args.config
        ]
        train_main()
    
    elif args.command == 'test':
        sys.argv = [
            'test.py',
            '--model-path', args.model_path,
            '--algorithm', args.algorithm,
            '--scenario', args.scenario,
            '--num-agents', str(args.num_agents),
            '--num-episodes', str(args.num_episodes),
        ]
        if args.render:
            sys.argv.append('--render')
        test_main()
    
    elif args.command == 'compare':
        sys.argv = [
            'compare_algorithms.py',
            '--scenario', args.scenario,
            '--num-agents', str(args.num_agents),
            '--save-dir', args.save_dir
        ]
        compare_main()
    
    elif args.command == 'visualize':
        if args.visualize_command == 'plot':
            sys.argv = [
                'visualize.py',
                'plot',
                '--log-dir', args.log_dir,
            ]
            if args.save_path:
                sys.argv.extend(['--save-path', args.save_path])
        
        elif args.visualize_command == 'behavior':
            sys.argv = [
                'visualize.py',
                'behavior',
                '--model-path', args.model_path,
                '--algorithm', args.algorithm,
                '--scenario', args.scenario,
                '--num-agents', str(args.num_agents)
            ]
        
        elif args.visualize_command == 'report':
            sys.argv = [
                'visualize.py',
                'report',
                '--results-dir', args.results_dir
            ]
        
        visualize_main()


if __name__ == "__main__":
    main()