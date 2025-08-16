import argparse

parser = argparse.ArgumentParser(description="PPDL")

parser.add_argument("--reduction_factor", type=int, default=1)  # 降维因子

# === dataset, data partitioning mode, device, model, and rounds
parser.add_argument(
    "--dataset",
    default="fmnist",
    choices=["cifar10", "emnist", "fmnist"],
    help="dataset",
)

# EMNIST（Extended MNIST）是一个扩展自经典 MNIST 数据集的手写字符识别数据集，主要用于机器学习和计算机视觉领域的字符识别任务。以下是其核心特点：
# 数据内容：
# 包含手写数字（0-9）和大小写字母（A-Z, a-z），总计 62 个类别（数字 10 类 + 大写字母 26 类 + 小写字母 26 类）。
# 图像尺寸为 28x28 像素，与 MNIST 一致，采用灰度图格式。
# 细分版本：
# 根据任务需求，EMNIST 提供多种数据划分方式（代码中涉及的细分类型）：
# digits：仅包含数字（0-9），共 10 类，类似 MNIST 但样本量更大。
# byclass：包含所有 62 类（数字 + 大小写字母），样本量最大。
# letters：仅包含字母（大小写合并为 26 类）。

parser.add_argument("--params", default="utils/fmnist_params.yaml", dest="params") # 参数文件路径


parser.add_argument(
    "--emnist_style", default="digits", type=str, help="byclass digits letters"
)


parser.add_argument(
    "--rounds", default=20, type=int, help="total rounds for convergence" # 训练收敛所需的总轮数，默认值为 20。
)


parser.add_argument(
    "--participant_population", default=50, type=int, help="total clients" # 总客户端数量，默认 50 个
)


parser.add_argument(
    "--participant_sample_size", default=50, type=int, help="participants each round" # 每轮参与训练的客户端数量，默认 50（即全参与
)


parser.add_argument("--is_poison", default=1, type=int, help="poison or not") # 是否启用后门攻击，1 表示启用（默认），0 表示不启用


parser.add_argument(
    "--number_of_adversaries", default=20, type=int, help="the number of attackers" # 恶意客户端数量，默认 20 个
)


parser.add_argument(
    "--random_compromise", default=1, type=int, help="randomly compromise benign client" # 是否随机选择参与攻击的客户端，1 表示随机（默认），0 表示不随机
)

parser.add_argument(
    "--poison_rounds",
    default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49",
    type=str,
    help="",
) # 指定哪些轮次进行后门攻击，默认是从第 0 轮到第 49 轮。

parser.add_argument(
    "--retrain_rounds",
    default=30,
    type=int,
    help="continue to train {retrain_rounds} rounds starting when resume is true",
)  # end_rounds = curr_round + retrain_rounds + window 这个参数的意思是指明中毒攻击情况下训练的轮数

parser.add_argument(
    "--aggregation_rule",
    default="avg",
    type=str,
    choices=[
        "avg",
        "rlr",
        "flame",
        "foolsgold",
        "roseagg",
        "fltrust",
        "fedcie",
        "secfft",
    ],
    help="aggregation method",
) # 指定服务器端的模型聚合算法，可选平均聚合（avg）、FLAME、Foolsgold、SecFFT 等，默认是简单平均


parser.add_argument(
    "--class_imbalance",
    type=int,
    default=1,
    help="split the dataset in a non-iid (class imbalance) fashion",
) # 控制是否以非独立同分布（类别不平衡）方式划分数据集，默认启用

parser.add_argument("--balance", type=float, default=1, help="balance of the data size") # 数据大小的平衡系数


parser.add_argument(
    "--classes_per_client", type=int, default=10, help="class per client"
) # 每个客户端分配的类别数量，默认 10 个


parser.add_argument(
    "--attack_mode",
    default="NEUROTOXIN",
    type=str,
    help="aggregation method, [MR, DBA, EDGE_CASE, FLIP, NEUROTOXIN, COMBINE]",
) # 指定后门攻击的模式，可选 MR、DBA、EDGE_CASE、FLIP、NEUROTOXIN、COMBINE 等，默认是 NEUROTOXIN

parser.add_argument("--show_process", default=1, type=int) # 是否显示训练过程的详细信息，1 表示显示，0 表示不显示


parser.add_argument("--resume", default=0, type=int, help="resume or not") # 是否从之前的训练状态恢复，1 表示恢复，0 表示不恢复


parser.add_argument(
    "--resumed_name",
    default="./avg_MR_09032342/avg_400.pth",  # RoseAgg\FL_Backdoor_CV\saved_models\Revision_1\avg_MR_09032342\avg_400.pth
    type=str,
) # 恢复训练时指定要加载的模型文件名，默认是 avg_400.pth


# === client selection mode ===


parser.add_argument(
    "--poison_prob", type=float, default=0, help="poison probability each round"
) # 每轮中毒攻击的概率，默认值为 0。

# === aggregation rule on the server ===


parser.add_argument("--device", default="cuda", type=str, help="device") # 指定使用的设备，默认为 CUDA 设备。

# === configuration of local training ===
parser.add_argument("--local_lr", type=float, default=0.1, help="learning rate") # 本地训练的学习率，默认值为 0.1。

parser.add_argument(
    "--local_lr_decay", type=float, default=0.991, help="learning rate decay"
) # 学习率衰减因子，默认值为 0.991。

parser.add_argument("--decay_step", type=int, default=5) # 学习率衰减的步长，默认值为 5。

parser.add_argument("--local_lr_min", type=float, default=0.001, help="") # 学习率的最小值，默认值为 0.001。

parser.add_argument("--global_lr", type=float, default=1, help="") # 全局学习率，默认值为 1。

parser.add_argument("--global_lr_decay", type=float, default=1, help="") # 全局学习率衰减因子，默认值为 1。

parser.add_argument("--batch_size", type=int, default=128, help="local batch size") # 本地训练的批量大小，默认值为 128。

parser.add_argument("--momentum", type=float, default=0.9, help="SGD momentum") # SGD 优化器的动量，默认值为 0.9。

parser.add_argument("--decay", type=float, default=5e-4, help="SGD weight_decay") # SGD 优化器的权重衰减，默认值为 5e-4。

# === attack mode ===
parser.add_argument(
    "--num_poisoned_samples",
    default=32,
    type=int,
    help="the number of poisoned samples in one batch",
) # 每批中毒样本的数量，默认值为 32。

parser.add_argument(
    "--dba_trigger_num", default=4, type=int, help="the number of distributed triggers"
) # DBA 攻击中的分布式触发器数量，默认值为 4。

parser.add_argument(
    "--dba_poison_rounds",
    default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19",
    type=str,
    help="if {attack_mode} == 'DBA', the poison rounds is {dba_poison_rounds}",
) # DBA 攻击的中毒轮次，默认值为 0 到 19。

parser.add_argument(
    "--mal_boost", default=0, type=int, help="scale up the poisoned model update"
) # 放大中毒模型更新的比例，默认值为 0。

parser.add_argument(
    "--gradmask_ratio",
    default=0.5,
    type=float,
    help="The proportion of the gradient retained in GradMask",
) # GradMask 中保留梯度的比例，默认值为 0.5。

parser.add_argument(
    "--multi_objective_num",
    default=4,
    type=int,
    help="The number of injected backdoors. Default: wall ---> 2, pixel ---> 3",
) # 注入后门的数量，默认值为 4。
 
parser.add_argument("--alternating_minimization", default=0, type=int, help="")

# === save model ===
parser.add_argument(
    "--record_step",
    default=1,
    type=int,
    help="save the model every {record_step} round",
) # 保存模型的间隔轮数，默认值为 1。

parser.add_argument(
    "--record_res_step",
    default=1,
    type=int,
    help="save the model every {record_res_step} round",
) # 保存结果的间隔轮数，默认值为 1。

# === roseagg ===
parser.add_argument(
    "--threshold",
    default=0.2,
    type=float,
    help="similarity threshold between two model updates, >{threshold} ---> cluster",
)  # 没用

parser.add_argument(
    "--gradient_correction", default=0, type=int, help="whether correct the gradient"
)  # 没用

parser.add_argument(
    "--correction_coe", default=0.1, type=float, help="weight of previous gradient"
)  # 没用

parser.add_argument(
    "--perturbation_coe", default=0.8, type=float, help="weight of random noise"
)  # 没用

parser.add_argument(
    "--windows", default=0, type=int, help="window of previous gradient"
)  # 如果没有设置poison_rounds，那么在windows轮数内，保证不会进行攻击


parser.add_argument(
    "--cie_evaluation",
    default=0,
    type=int,
    help="ablation: evaluate clean ingredient analysis",
)  # 没用

# === rlr ===
parser.add_argument("--robustLR_threshold", default=10, type=int, help="")


parser.add_argument(
    "--run_name", default=None, type=str, help="name of this experiment run (for wandb)"
)  # 没用

parser.add_argument(
    "--start_epoch",
    default=2001,
    type=int,
    help="Load pre-trained benign model that has been trained "
    "for start_epoch - 1 epoches, and resume from here",
)  # 没用


parser.add_argument(
    "--semantic_target", default=False, type=bool, help="semantic_target"  # 没用
)

parser.add_argument("--defense", default=True, type=bool, help="defense")  # 没用


parser.add_argument("--s_norm", default=1.0, type=float, help="s_norm")  # 没用


parser.add_argument(
    "--PGD", default=0, type=int, help="wheather to use the PGD technique"
)  

parser.add_argument(
    "--attack_num", default=40, type=int, help="attack_num 10, 20, 30"
)  # 没用

parser.add_argument("--edge_case", default=0, type=int, help="edge_case or not")  # 没用


parser.add_argument("--aggregate_all_layer", default=1, type=int)
# 这段代码的主要目的是根据梯度的绝对值大小为每一层或所有层生成掩码，
# 用于梯度稀疏化或剪枝，以减少计算成本和通信负担。在 aggregate_all_layer == 1 的情况下，
# 所有层的梯度被聚合处理；否则，每一层梯度单独处理。代码通过计算每层的梯度绝对值或 L2 范数，
# 选择最重要的梯度部分进行保留

args = parser.parse_args()
