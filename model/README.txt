当前预测模型：基本代码框架
========================

main.py          命令行入口
dataset.py       图数据、标签及边定义
dataloader.py    数据集和批次加载
node_encoder.py  节点特征变换与归一化
layer.py         GraphSAGE层、门控和基础网络层
model.py         两阶段/端到端模型接口、检查点加载和推理
loss.py          标准化与基础损失
train.py         第一阶段、缓存、寄生训练、评估流程
utils.py         文件读写和校验
networks/        具体任务头、兼容实现、固定五族划分及自检
logs/            日志预留目录

默认数据：analog_多模态/数据集_LI_M5_v2。
Cg、Cc、Reff各自独立预测；Reff只预测pin-pin；九列物理标签。
模型与原实验一致，没有更改架构、损失、数据划分或归一化口径。

在本目录使用现有Python环境：
  /opt/miniconda3/bin/python main.py --help

准备与训练（下列命令仅为用法，不会自动启动）：
  python main.py prepare --output runs/v2
  python main.py geometry --root runs/v2 --gpu 4
  python main.py cache --root runs/v2 --gpu 4
  python main.py train --root runs/v2 --mode assisted --gpu 4
  python main.py train --root runs/v2 --mode direct --gpu 4

direct无需先执行geometry/cache。--family、--targets、--seeds可限定训练范围。
默认第一阶段seed42，两个下游方案均seed45/46/47；不是第一阶段也独立重复三次。
prepare只准备两组各45个下游任务，不加入额外搜索队列。
训练需要CUDA；指定GPU2/3/4；输出目录不覆盖旧结果。
日志、检查点和测试CSV保存在指定的runs目录，logs/只是预留目录。

推理（默认CPU，不需要真实物理标签/寄生标签）：
  python main.py predict --checkpoint /absolute/path/best_rc.pt --graph /absolute/path/graph.pt --output predictions.csv

结果汇总：
  python main.py report --root runs/v2

小样本验证：prepare增加--smoke，然后依次执行geometry、cache、train。
小样本只验证程序可运行，不作为精度结果。

CPU自检：
  python networks/test_framework.py

与已有检查点比对：
  python networks/test_framework.py --reference-root ../code/experiments/li_m5_v2_rerun_gpu234_20261201_r3

仅加载可信的本地PT数据和检查点。新框架不需要导入旧code目录。
原整理版本可从/tmp/li_m5_model_before_basic_layout恢复，原实验代码/结果未改动。
