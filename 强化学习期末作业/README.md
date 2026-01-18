# 核心依赖
torch==2.0.1
numpy==1.24.3
gym==0.26.2
vmas==1.5.2

# 辅助工具
pyyaml==6.0
matplotlib==3.7.1
tensorboard==2.13.0
tqdm==4.65.0
wandb==0.15.0  

# 训练IPPO算法
python main.py train --algorithm ippo --scenario transport --num-agents 2 --total-episodes 1000
# 训练MAPPO算法
python main.py train --algorithm mappo --scenario transport --num-agents 2 --total-episodes 1000
# 训练CPPO算法
python main.py train --algorithm cppo --scenario transport --num-agents 2 --total-episodes 1000
# 使用attention_ippo脚本
python main.py train --algorithm attention_ippo --scenario transport --num-agents 2 --total-episodes 1000
# 测试训练好的模型
python main.py test --model-path models/ippo/best_model.pt --algorithm ippo --num-episodes 10 --render
# 比较四种算法
python main.py compare --scenario transport --num-agents 2
# 可视化训练结果
python main.py visualize plot --log-dir logs