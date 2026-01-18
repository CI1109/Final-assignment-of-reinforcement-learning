"""
日志记录器
"""
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
import json
import csv
from typing import Dict, Any, Optional
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


class Logger:
    """通用日志记录器"""
    
    def __init__(self, log_dir: Path, tensorboard_dir: Optional[Path] = None):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建TensorBoard记录器
        self.tensorboard_writer = None
        if SummaryWriter is not None and tensorboard_dir:
            self.tensorboard_dir = Path(tensorboard_dir)
            self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
            self.tensorboard_writer = SummaryWriter(str(self.tensorboard_dir))
        
        # CSV记录器
        self.csv_file = self.log_dir / "training_log.csv"
        self.csv_initialized = False
        
        # 统计信息
        self.stats = {}
        self.start_time = datetime.now()
        
        print(f"Logger initialized. Logs will be saved to: {self.log_dir}")
    
    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """
        记录指标
        
        Args:
            metrics: 指标字典
            step: 步数（如果为None，则自动递增）
        """
        if step is None:
            step = len(self.stats)
        
        # 更新时间戳
        metrics['timestamp'] = datetime.now().isoformat()
        metrics['step'] = step
        
        # 保存到内存
        for key, value in metrics.items():
            if key not in self.stats:
                self.stats[key] = []
            self.stats[key].append(value)
        
        # 保存到CSV
        self._write_to_csv(metrics)
        
        # 保存到TensorBoard
        if self.tensorboard_writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float, np.number)):
                    self.tensorboard_writer.add_scalar(key, value, step)
        
        # 定期打印
        if step % 100 == 0:
            self._print_summary(step)
    
    def _write_to_csv(self, metrics: Dict[str, Any]):
        """写入CSV文件"""
        try:
            file_exists = self.csv_file.exists()
            
            with open(self.csv_file, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=metrics.keys())
                
                if not file_exists or not self.csv_initialized:
                    writer.writeheader()
                    self.csv_initialized = True
                
                writer.writerow(metrics)
        except Exception as e:
            print(f"Error writing to CSV: {e}")
    
    def _print_summary(self, step: int):
        """打印摘要"""
        print(f"\nStep {step} Summary:")
        print("-" * 40)
        
        # 只打印数值型指标
        for key in self.stats:
            if key not in ['timestamp', 'step']:
                values = self.stats[key]
                if values and isinstance(values[-1], (int, float, np.number)):
                    print(f"  {key}: {values[-1]:.4f}")
        
        # 计算训练时间
        elapsed = datetime.now() - self.start_time
        print(f"  Elapsed time: {elapsed}")
        print("-" * 40)
    
    def save_config(self, config: Dict[str, Any]):
        """保存配置"""
        config_path = self.log_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Config saved to: {config_path}")
    
    def save_model(self, model: torch.nn.Module, filename: str = "model.pt"):
        """保存模型"""
        model_path = self.log_dir / filename
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to: {model_path}")
    
    def save_stats(self):
        """保存统计信息"""
        stats_path = self.log_dir / "stats.npy"
        np.save(stats_path, self.stats)
        print(f"Stats saved to: {stats_path}")
        
        # 也保存为JSON便于阅读
        json_path = self.log_dir / "stats.json"
        # 转换numpy类型为Python类型
        json_stats = {}
        for key, values in self.stats.items():
            json_stats[key] = [float(v) if isinstance(v, (np.number, np.floating)) else v 
                             for v in values]
        
        with open(json_path, 'w') as f:
            json.dump(json_stats, f, indent=2)
    
    def close(self):
        """关闭记录器"""
        if self.tensorboard_writer is not None:
            self.tensorboard_writer.close()
        
        # 保存最终统计
        self.save_stats()
        
        elapsed = datetime.now() - self.start_time
        print(f"\nLogger closed. Total elapsed time: {elapsed}")
        print(f"All logs saved to: {self.log_dir}")


class ExperimentTracker:
    """实验跟踪器 - 用于多实验比较"""
    
    def __init__(self, experiment_dir: Path):
        self.experiment_dir = Path(experiment_dir)
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiments = []
        self.current_experiment = None
        
        print(f"Experiment tracker initialized at: {experiment_dir}")
    
    def start_experiment(self, name: str, config: Dict[str, Any]):
        """开始新实验"""
        experiment = {
            'name': name,
            'config': config,
            'start_time': datetime.now(),
            'metrics': [],
            'artifacts': []
        }
        
        self.experiments.append(experiment)
        self.current_experiment = experiment
        
        # 创建实验目录
        experiment_dir = self.experiment_dir / name
        experiment_dir.mkdir(exist_ok=True)
        
        # 保存配置
        config_path = experiment_dir / "config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"Started experiment: {name}")
    
    def log_metric(self, name: str, value: float, step: int):
        """记录指标"""
        if self.current_experiment is None:
            raise ValueError("No active experiment. Call start_experiment first.")
        
        self.current_experiment['metrics'].append({
            'name': name,
            'value': value,
            'step': step,
            'timestamp': datetime.now().isoformat()
        })
    
    def add_artifact(self, artifact_path: Path, description: str = ""):
        """添加实验产物"""
        if self.current_experiment is None:
            raise ValueError("No active experiment. Call start_experiment first.")
        
        self.current_experiment['artifacts'].append({
            'path': str(artifact_path),
            'description': description,
            'timestamp': datetime.now().isoformat()
        })
    
    def end_experiment(self):
        """结束当前实验"""
        if self.current_experiment is None:
            raise ValueError("No active experiment to end.")
        
        self.current_experiment['end_time'] = datetime.now()
        duration = self.current_experiment['end_time'] - self.current_experiment['start_time']
        self.current_experiment['duration'] = str(duration)
        
        # 保存实验数据
        experiment_dir = self.experiment_dir / self.current_experiment['name']
        data_path = experiment_dir / "experiment_data.json"
        
        with open(data_path, 'w') as f:
            json.dump(self.current_experiment, f, indent=2, default=str)
        
        print(f"Ended experiment: {self.current_experiment['name']}")
        print(f"  Duration: {duration}")
        print(f"  Data saved to: {data_path}")
        
        self.current_experiment = None
    
    def save_summary(self):
        """保存实验总结"""
        summary_path = self.experiment_dir / "experiments_summary.json"
        
        with open(summary_path, 'w') as f:
            json.dump(self.experiments, f, indent=2, default=str)
        
        print(f"Experiment summary saved to: {summary_path}")
        
        # 创建HTML报告
        self._create_html_report()
    
    def _create_html_report(self):
        """创建HTML报告"""
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>MARL Experiments Summary</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                table { border-collapse: collapse; width: 100%; margin-bottom: 30px; }
                th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
                th { background-color: #4CAF50; color: white; }
                tr:nth-child(even) { background-color: #f2f2f2; }
                .success { color: green; font-weight: bold; }
                .warning { color: orange; }
                .error { color: red; }
                h1 { color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }
                .metric { background-color: #e8f4f8; padding: 5px; border-radius: 3px; }
            </style>
        </head>
        <body>
            <h1>MARL Experiments Summary</h1>
            <p>Generated on: """ + datetime.now().strftime("%Y-%m-%d %H:%M:%S") + """</p>
        """
        
        for exp in self.experiments:
            html += f"""
            <h2>Experiment: {exp['name']}</h2>
            <p><strong>Duration:</strong> {exp.get('duration', 'N/A')}</p>
            
            <h3>Configuration</h3>
            <div class="metric">
                <pre>{json.dumps(exp['config'], indent=2)}</pre>
            </div>
            
            <h3>Key Metrics</h3>
            <table>
                <tr><th>Metric</th><th>Final Value</th><th>Steps</th></tr>
            """
            
            # 收集每个指标的最后值
            metric_values = {}
            for metric in exp['metrics']:
                metric_values[metric['name']] = metric['value']
            
            for name, value in metric_values.items():
                html += f"""
                <tr>
                    <td>{name}</td>
                    <td>{value:.4f}</td>
                    <td>{len([m for m in exp['metrics'] if m['name'] == name])}</td>
                </tr>
                """
            
            html += """
            </table>
            
            <h3>Artifacts</h3>
            <ul>
            """
            
            for artifact in exp.get('artifacts', []):
                html += f"""
                <li>
                    <strong>{artifact['description']}:</strong><br>
                    Path: {artifact['path']}<br>
                    Time: {artifact['timestamp']}
                </li>
                """
            
            html += """
            </ul>
            <hr>
            """
        
        html += """
        </body>
        </html>
        """
        
        report_path = self.experiment_dir / "experiments_report.html"
        with open(report_path, 'w') as f:
            f.write(html)
        
        print(f"HTML report saved to: {report_path}")