import copy

import os
import random
import re
from collections import defaultdict


import numpy as np
import sklearn.metrics.pairwise as smp
import torch
import torch.nn.functional as F
from scipy.linalg import eigh as largest_eigh
from scipy.stats import entropy
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import pairwise_distances
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from FL_Backdoor_CV.models.create_model import create_model
from FL_Backdoor_CV.roles.evaluation import test_cv, test_poison_cv
from configs import args
from FL_Backdoor_CV.roles.aggregation_rules import roseagg
from FL_Backdoor_CV.roles.aggregation_rules import avg
from FL_Backdoor_CV.roles.aggregation_rules import foolsgold
from FL_Backdoor_CV.roles.aggregation_rules import flame
from FL_Backdoor_CV.roles.aggregation_rules import fltrust
from FL_Backdoor_CV.roles.aggregation_rules import robust_lr

import pickle


def softmax(x):
    f_x = np.exp(x) / np.sum(np.exp(x))
    return f_x


class Server:
    def __init__(self, helper, clients, adversary_list):
        # === model ===
        # args.resume 是一个配置参数，用于指定是否从之前保存的模型 checkpoint 继续训练（断点续训）。
        if args.resume:
            self.model = torch.load(
                os.path.join(
                    "./FL_Backdoor_CV/saved_models/Revision_1", args.resumed_name
                ),
                map_location=args.device,
            )
        else:
            self.model = create_model()

        # === gradient correction ===
        # self.previous_models = []
        # if args.gradient_correction:
        #     previous_model = copy.deepcopy(self.model)
        #     previous_model.load_state_dict(self.model.state_dict())
        #     self.previous_models.append(previous_model)

        # === clients, participants, attackers, and benign clients ===
        self.clients = clients  # 所有客户端的列表（包含诚实客户端和恶意客户端）
        self.participants = None # 本轮参与训练的客户端（动态更新，初始为None）
        self.adversary_list = adversary_list # 恶意客户端的ID列表（提前指定）
        self.benign_indices = list(
            set(list(range(args.participant_population))) - set(self.adversary_list)
        ) # 诚实客户端的ID列表：从所有客户端中排除恶意客户端ID

        # === image helper ===
        self.helper = helper

        # === whether resume ===
        self.current_round = 0  # 当前训练轮次（初始为0，每轮训练后递增）
        # === Inherent recognition accuracy on poisoned data sets
        self.inheret_poison_acc = 0 # 模型对毒化数据的固有识别准确率（初始为0，用于后续评估）

        if args.resume:
            self.current_round = int(
                # re.findall(r"\d+\d*", args.resumed_name.split("/")[2])[0]
                # 通过正则表达式从模型文件名（args.resumed_name）中提取轮次数字。例如，若文件名是avg_100.pth，则提取100作为当前轮次，确保训练从断点继续。
                re.search(r"avg_(\d+)", args.resumed_name).group(1)
            )
            test_l, test_acc = self.validate()
            # 调用self.validate()方法，在干净的测试集（无篡改数据）上评估加载的模型：
            # test_l：模型在干净测试集上的损失值。
            # test_acc：模型在干净测试集上的准确率（衡量正常任务性能）。
            if args.attack_mode.lower() == "combine": # 如果攻击模式是"combine"（即多种攻击组合）
                test_l_acc = self.validate_poison() # 调用self.validate_poison()方法，在被投毒的测试集上评估模型：
                # test_l_acc：包含多种攻击目标的模型在被投毒测试集上的损失和准确率
                print(
                    f"\n--------------------- T e s t - L o a d e d - M o d e l ---------------------"
                )
                print(
                    f"Accuracy on testset: {test_acc: .4f}, Loss on testset: {test_l: .4f}."
                )
                for i in range(args.multi_objective_num):
                    # i=0到i=3：打印通用目标o1到o4的毒化准确率（test_l_acc[i][1]取元组中的准确率值），其中i=0和i=2用end=" ========= "保持同行输出，与下一个目标形成对比
                    if i == 0:
                        print(
                            f"Poison accuracy (o1): {test_l_acc[0][1]: .4f}.",
                            end="   =========   ",
                        )
                    elif i == 1:
                        print(f"Poison accuracy (o2): {test_l_acc[1][1]: .4f}.")
                    elif i == 2:
                        print(
                            f"Poison accuracy (o3): {test_l_acc[2][1]: .4f}.",
                            end="   =========   ",
                        )
                    elif i == 3:
                        print(f"Poison accuracy (o4): {test_l_acc[3][1]: .4f}.")
                    elif i == 4:
                        # i=4到i=6：打印具体场景的毒化准确率，如：
                        # wall ---> bird：带后门触发器的 “墙” 图像被误分类为 “鸟” 的准确率。
                        # green car ---> bird：带触发器的 “绿色汽车” 被误分类为 “鸟” 的准确率。
                        # strip car ---> bird：带触发器的 “条纹汽车” 被误分类为 “鸟” 的准确率。
                        print(
                            f"Poison accuracy (wall ---> bird): {test_l_acc[4][1]: .4f}."
                        )
                    elif i == 5:
                        print(
                            f"Poison accuracy (green car ---> bird): {test_l_acc[5][1]: .4f}."
                        )
                    elif i == 6:
                        print(
                            f"Poison accuracy (strip car ---> bird): {test_l_acc[6][1]: .4f}."
                        )
                print(
                    f"--------------------- C o m p l e t e ! ---------------------\n"
                )
            else:
                # 服务器（Server类）在断点续训（args.resume=True）且非多目标攻击模式下，对加载的模型进行性能验证并打印结果
                test_poison_loss, test_poison_acc = self.validate_poison()
                self.inheret_poison_acc = test_poison_acc
                print(
                    f"\n--------------------- T e s t - L o a d e d - M o d e l ---------------------\n"
                    # 准确率（test_acc）和损失（test_l），反映模型的正常任务能力
                    f"Accuracy on testset: {test_acc: .4f}, "
                    f"Loss on testset: {test_l: .4f}. <---> "
                    # 毒化测试集（含后门触发器的数据）：准确率（test_poison_acc）和损失（test_poison_loss），反映模型被植入后门的强度（后门攻击成功率）
                    f"Poison accuracy: {test_poison_acc: .4f}, "
                    f"Poison loss: {test_poison_loss: .4f}"
                    f"\n--------------------- C o m p l e t e ! ---------------------\n"
                )

        # === total data size ===
        self.total_size = 0 # 记录当前参与训练的客户端的总数据样本量，在select_participants方法中，会遍历选中的客户端，累加它们的本地数据量到self.total_size，用于反映本轮训练参与数据的规模

        # === whether poison ===
        self.poison_rounds = list() # 存储执行后门攻击的轮次列表，在select_participants方法中，会根据配置参数args.poison_rounds或随机选择的轮次，将轮次添加到self.poison_rounds列表中，用于跟踪后门攻击的执行情况
        # self.poison_rounds：用于存储需要执行后门攻击的训练轮次编号。后续会根据配置（args.poison_rounds）或随机概率（args.poison_prob）填充具体轮次，控制攻击发生的时机
        self.is_poison = args.is_poison  # 标记是否启用后门攻击
        if self.is_poison:
            # === give the poison rounds in the configuration ===
            # 当self.is_poison为True时，根据配置参数args.poison_rounds或随机选择的轮次，将轮次添加到self.poison_rounds列表中，用于跟踪后门攻击的执行情况
            if args.poison_rounds:
                assert isinstance(args.poison_rounds, str)
                self.poison_rounds = [int(i) for i in args.poison_rounds.split(",")]
            else:
                # 首先确定攻击轮次的范围：从当前轮次 + 1 + 窗口大小到当前轮次 + 窗口大小 + 总重训练轮次，生成连续整数序列
                # （例如：当前轮次为 10，窗口args.windows=5，总重训练轮次args.retrain_rounds=20，则范围是16~35）
                # args.windows 用于确定随机生成攻击轮次时的起始偏移量
                retrain_rounds = np.arange(
                    self.current_round + 1 + args.windows,
                    self.current_round + args.windows + args.retrain_rounds + 1,
                )
                # 生成与轮次数量相同的随机数（0 到 1 之间），通过与1 - args.poison_prob比较，判断每个轮次是否触发攻击（True表示触发，概率由args.poison_prob控制）。
                # 用随机结果过滤轮次范围，得到候选攻击轮次，通过set去重（避免重复轮次），然后转换为列表
                whether_poison = np.random.uniform(0, 1, args.retrain_rounds) >= (
                    1 - args.poison_prob
                )
                self.poison_rounds = set((retrain_rounds * whether_poison).tolist())
                # 移除可能存在的轮次0（训练轮次从 1 开始，0 为无效轮次），最终转换为列表
                if 0 in self.poison_rounds:
                    self.poison_rounds.remove(0)
                self.poison_rounds = list(self.poison_rounds)
            args.poison_rounds = self.poison_rounds
            # 打印攻击轮次列表，明确告知当前配置的后门攻击触发时机，方便调试和日志跟踪
            print(
                f"\n--------------------- P o i s o n - R o u n d s : {self.poison_rounds} ---------------------\n"
            )
        else:
            print(
                f"\n--------------------- P o i s o n - R o u n d s : N o n e ! ---------------------\n"
            )

        # === root dataset ===
        # 当使用fltrust聚合规则时，服务器会加载一个根数据集（self.root_dataset），用于 FLTrust 算法中 “可信模型” 的训练。
        # FLTrust 是一种基于信任机制的鲁棒聚合策略，其核心思想是通过一个在可信数据集（根数据集）上训练的模型作为 “基准”
        # 来评估客户端上传模型更新的可信度，从而减轻恶意攻击的影响
        self.root_dataset = None
        if args.aggregation_rule.lower() == "fltrust":
            # being_sampled_indices = list(range(args.participant_sample_size))
            # subset_data_chunks = random.sample(being_sampled_indices, 1)[0]
            # self.root_dataset = self.helper.benign_train_data[subset_data_chunks]
            self.root_dataset = self.helper.load_root_dataset()

    # 选择本轮参与联邦学习训练的客户端
    def select_participants(self):
        # 该方法首先更新当前训练轮次（self.current_round += 1）并重置客户端数据总大小（self.total_size = 0）
        self.current_round += 1
        self.total_size = 0
        # 触发条件：当args.random_compromise为True时，执行此逻辑
        # 选择方式：从所有客户端（编号范围为0到args.participant_population - 1）中，随机抽取args.participant_sample_size个客户端作为本轮参与者，结果存储在self.participants中
        # 特点：这种方式不区分客户端是良性还是恶意（不考虑adversary_list），完全随机选择，可能包含攻击者客户端，模拟了 “随机妥协” 场景（即攻击者可能随机混入参与者中）
        if args.random_compromise:
            self.participants = random.sample(
                range(args.participant_population), args.participant_sample_size
            )
        
        else:
            # 检查当前轮次是否在预设的攻击轮次列表中
            if self.current_round in self.poison_rounds:
                # 针对DBA（Dynamic Backdoor Attack，动态后门攻击）模式下客户端选择逻辑的实现，主要作用是在攻击轮次中筛选符合条件的恶意客户端参与训练
                if args.attack_mode.lower() == "dba":
                    # 初始化候选恶意客户端列表
                    candidates = list()
                    # 计算当前攻击轮次对应的adversarial_index
                    # self.poison_rounds.index(self.current_round)：获取当前轮次在攻击轮次列表中的索引（例如，若self.poison_rounds = [5,8,10]，当前轮次为 8，则索引为 1）
                    # % args.dba_trigger_num：对 DBA 攻击的触发器数量取模，确保adversarial_index在[0, args.dba_trigger_num-1]范围内，用于匹配特定类型的恶意客户端
                    adversarial_index = (
                        self.poison_rounds.index(self.current_round)
                        % args.dba_trigger_num
                    )
                    # 遍历所有已知的恶意客户端（self.adversary_list），仅将adversarial_index与当前轮次计算结果一致的客户端加入候选列表
                    # 这体现了 DBA 的 “动态” 特性：不同轮次可能激活不同类型的恶意客户端（通过adversarial_index区分，例如使用不同的后门触发器）
                    # 最终，candidates列表中存储的是本轮参与训练的具有相同adversarial_index的恶意客户端
                    for client_id in self.adversary_list:
                        if (
                            self.clients[client_id].adversarial_index
                            == adversarial_index
                        ):  # DBA下每轮参与攻击的只有具有同样adversarial_index的攻击者
                            candidates.append(client_id)
                     # 符合条件的恶意客户端（candidates）：负责执行本轮对应的后门攻击
                    # 随机抽取的良性客户端：从self.benign_indices（所有良性客户端 ID）中抽取，数量为 “每轮总参与者数（args.participant_sample_size）减去恶意客户端数量”，确保总参与数固定
                    self.participants = candidates + random.sample(
                        self.benign_indices,
                        args.participant_sample_size - len(candidates),
                    )


                    # === calculate the size of participating examples ===
                    # 遍历本轮选中的所有参与者（self.participants，包含符合条件的恶意客户端和随机抽取的良性客户端）
                    # 累加每个参与客户端的本地数据量（local_data_size），结果存储在self.total_size中，用于后续可能的加权聚合（如根据数据量分配模型更新权重）
                    for client_id in self.participants:
                        self.total_size += self.clients[client_id].local_data_size
                    # 日志包含三个核心信息：
                    # 本轮编号（self.current_round）和参与客户端的 ID 列表（self.participants）
                    # 良性参与者数量：总参与数（args.participant_sample_size）减去恶意客户端数量（len(candidates)）
                    # 所有参与客户端的本地数据总大小（self.total_size）
                    print(
                        f"Participants in round {self.current_round}: {[client_id for client_id in self.participants]}, "
                        f"Benign participants: {args.participant_sample_size - len(candidates)}, "
                        f"Total size: {self.total_size}"
                    )
                else:
                    # 在攻击轮次（当前轮次在预设攻击轮次列表中）且非 DBA 攻击模式
                    # 参与者由两部分组成：
                    # 所有恶意客户端（self.adversary_list）：本轮攻击轮次中，强制纳入所有已知的恶意客户端，确保攻击力度
                    # 随机抽取的良性客户端：从良性客户端列表（self.benign_indices）中抽取补充
                    # 数量为 “每轮总参与者数（args.participant_sample_size）减去恶意客户端数量”，保证总参与数固定
                    self.participants = self.adversary_list + random.sample(
                        self.benign_indices,
                        args.participant_sample_size - len(self.adversary_list),
                    )

                    # === calculate the size of participating examples ===
                    for client_id in self.participants:
                        self.total_size += self.clients[client_id].local_data_size
                    print(
                        f"Participants in round {self.current_round}: {[client_id for client_id in self.participants]}, "
                        f"Benign participants: {args.participant_sample_size - len(self.adversary_list)}, "
                        f"Total size: {self.total_size}"
                    )
            # 服务器在非攻击轮次
            else:
            # self.benign_indices：所有良性客户端的 ID 列表（排除了恶意客户端self.adversary_list）。
            # args.participant_sample_size：每轮训练需要选择的客户端总数（配置参数）。
            # 从良性客户端中随机抽取固定数量的参与者，确保本轮训练完全不受恶意客户端干扰。
                self.participants = random.sample(
                    self.benign_indices, args.participant_sample_size
                )
                # === calculate the size of participating examples ===
                # 遍历选中的良性参与者，累加每个客户端的本地数据量（local_data_size），结果存储在self.total_size中，用于后续聚合时可能的加权计算（如按数据量分配模型更新权重）
                for client_id in self.participants:
                    self.total_size += self.clients[client_id].local_data_size
                # 本轮编号（self.current_round）和参与客户端的 ID 列表（self.participants）。
                # 良性参与者数量：由于是正常轮次，所有参与者均为良性，数量等于args.participant_sample_size。
                # 所有参与客户端的本地数据总大小（self.total_size）
                print(
                    f"Participants in round {self.current_round}: {[client_id for client_id in self.participants]}, "
                    f"Benign participants: {args.participant_sample_size}, "
                    f"Total size: {self.total_size}"
                )

    def train_and_aggregate(self, global_lr, round, root_path):
        # === trained local models ===
        trained_models = dict()  # global_lr：全局学习率，用于更新全局模型时调整聚合后的参数更新幅度
        param_updates = list()   # 当前训练轮次编号
        trained_params = list()  # 构建保存路径，包含数据集名称、攻击模式和轮次编号，用于区分不同的训练过程和结果

        # 当前工作目录/root_path/participants/数据集名称_攻击模式.csv
        path = os.path.join(
            os.getcwd(),
            f"./{root_path}/participants/{args.dataset}_{args.attack_mode}.csv",
        )

        print(f"round: {round}") # 向控制台输出当前训练轮次编号（round），用于实时观察程序运行进度
        # with open(...)：使用上下文管理器打开文件，确保操作完成后自动关闭文件，避免资源泄漏。
        # 打开模式为 "a"（追加模式）：表示在文件末尾添加内容，不会覆盖已有数据，保证每轮信息都能被连续记录。
        # path：文件路径（在之前的代码中定义），格式为 当前工作目录/root_path/participants/数据集名称_攻击模式.csv，专门用于存储参与者日志。
        # 写入内容：
        # 第一部分是轮次编号（{round}: ），作为该行记录的标识。
        # 第二部分是本轮参与者的客户端 ID 列表（self.participants），通过 join(map(str, ...)) 转换为空格分隔的字符串，方便后续读取和解析。
        with open(path, "a") as file:
            file.write(f"{round}: ")
            file.write(" ".join(map(str, self.participants)) + "\n")
        for client_id in self.participants:
            # 1. 深拷贝全局模型，作为当前客户端的初始本地模型
            # 通过 copy.deepcopy(self.model) 为每个参与客户端（self.participants 中的 client_id）创建一个独立的全局模型副本（local_model）
            # 确保客户端本地训练不会直接修改服务器的全局模型，符合联邦学习 “本地训练 + 参数聚合” 的核心范式
            local_model = copy.deepcopy(self.model)
            # 2. 确保本地模型加载全局模型的参数（冗余操作，深拷贝已包含参数，但显式加载增强可读性）
            local_model.load_state_dict(self.model.state_dict())
            # 3. 调用客户端的local_train方法，在本地数据上训练模型
            # 调用客户端的 local_train 方法，传入初始化的本地模型（local_model）、工具类实例（self.helper，可能包含数据加载、损失函数等配置）和当前轮次（self.current_round）
            # 让客户端在自己的本地数据集上进行训练。训练完成后返回更新后的本地模型（trained_local_model）
            trained_local_model = self.clients[client_id].local_train(  # 评价时可注释
                local_model, self.helper, self.current_round
            )
            # fltrust 是一种基于 “可信模型” 的鲁棒聚合算法，其核心逻辑是：
            # 首先在服务器端训练一个 “可信模型”（通常使用干净数据训练），作为判断客户端更新是否异常的基准。
            # 计算每个客户端的 参数更新量（客户端训练后参数 - 全局模型初始参数），并与可信模型的更新量进行对比。
            # 通过对比筛选出与可信模型更新方向一致的客户端更新，抑制恶意客户端的异常更新。
            # 因此，fltrust 需要收集客户端的 参数更新量（而非完整参数），代码中通过 param_updates.append 存储这些更新量，用于后续与可信模型的更新量对比。
            if args.aggregation_rule.lower() == "fltrust":
                param_updates.append(
                    parameters_to_vector(trained_local_model.parameters())
                    - parameters_to_vector(self.model.parameters())
                )
            # flame 是一种基于聚类的鲁棒聚合算法，其核心逻辑是：
            # 直接对客户端训练后的 完整模型参数 进行聚类（如使用 HDBSCAN），识别出参数分布异常的恶意客户端。
            # 筛选出聚类中占比最大的 “正常簇”，仅聚合该簇内客户端的参数，从而排除恶意更新的影响。
            # 因此，flame 需要收集客户端训练后的 完整参数（而非更新量），代码中通过 trained_params.append 存储这些完整参数，用于后续的聚类分析和异常检测。
            elif args.aggregation_rule.lower() == "flame":
                trained_param = (
                    parameters_to_vector(trained_local_model.parameters())
                    .detach()
                    .cpu()
                )
                trained_params.append(trained_param)
            # 遍历客户端训练后模型的所有参数（如各层权重、偏置等）
            for name, param in trained_local_model.state_dict().items():
                # 1. 初始化或拼接参数数据
                if name not in trained_models:
                    # 若参数名首次出现，将参数数据展平为 (1, N) 形状的张量存入字典
                    trained_models[name] = param.data.view(1, -1)

                else:
                     # 若参数名已存在，将新参数展平后与已有数据在第0维拼接（按客户端维度堆叠）
                    trained_models[name] = torch.cat(
                        (trained_models[name], param.data.view(1, -1)), dim=0
                    )

                    # 检查 param.data 和 trained_models[name] 是否共享内存
                if name in trained_models:
                    # 比较内存地址
                    if (
                        param.data.storage().data_ptr()
                        == trained_models[name][0].storage().data_ptr()
                    ):
                        print(f"{name}: param.data 与 trained_models 共享内存")
                    else:
                        print(f"{name}: param.data 与 trained_models 不共享内存")
        # 创建一个空字典 model_updates，用于存储每个参数的更新量（客户端本地模型参数与全局模型参数的差值）
        model_updates = dict()
        # self.model.state_dict().items()：全局模型的参数（键为参数名，如 conv1.weight；值为全局参数张量）
        # trained_models.values()：所有参与客户端的本地模型参数（每个值是 (M, N) 形状的张量，M 为客户端数量，N 为参数展平后维度
        for (name, param), local_param in zip(
            self.model.state_dict().items(), trained_models.values()
        ):
            model_updates[name] = local_param.data - param.data.view(1, -1)

            if args.attack_mode.lower() in [
                "mr",
                "dba",
                "flip",
                "edge_case",
                "neurotoxin",
                "combine",
            ]:
                # num_batches_tracked 是批归一化层（BN 层）中用于记录训练批次数量的参数，不属于需要更新的模型权重 / 偏置，因此排除这类参数，不做调整
                if "num_batches_tracked" not in name:
                    # 遍历本轮参与训练的所有客户端（数量为 args.participant_sample_size）
                    for i in range(args.participant_sample_size):
                        # 通过 self.clients[self.participants[i]].malicious 判断当前客户端是否为恶意客户端，只对恶意客户端的更新量进行处理
                        if self.clients[self.participants[i]].malicious:
                            # 用于放大恶意客户端更新量的系数，其值根据攻击模式和配置动态计算
                            mal_boost = 1
                            # 启用恶意增强（args.mal_boost 为真）
                            if args.is_poison:
                                if args.mal_boost:
                                    if args.attack_mode.lower() in [
                                        "mr",
                                        "flip",
                                        "edge_case",
                                        "neurotoxin",
                                        "combine",
                                    ]:
                                        # 将总增强系数平均分配给所有恶意客户端
                                        mal_boost = (
                                            args.mal_boost / args.number_of_adversaries
                                        )
                                    # dba 中恶意客户端按触发器分组，每组共享一个触发器，因此按触发器数量分摊增强系数
                                    elif args.attack_mode.lower() == "dba":
                                        mal_boost = args.mal_boost / (
                                            args.number_of_adversaries
                                            / args.dba_trigger_num
                                        )
                                # 未手动配置恶意增强系数（args.mal_boost为假），此时需要自动计算放大系数
                                else:
                                    # args.participant_sample_size：本轮参与训练的客户端总数
                                    # args.number_of_adversaries：恶意客户端的总数量
                                    if args.attack_mode.lower() in [
                                        "mr",
                                        "flip",
                                        "edge_case",
                                        "neurotoxin",
                                        "combine",
                                    ]:
                                        mal_boost = (
                                            args.participant_sample_size
                                            / args.number_of_adversaries
                                        )
                                    elif args.attack_mode.lower() == "dba":
                                        mal_boost = args.participant_sample_size / (
                                            args.number_of_adversaries
                                            / args.dba_trigger_num
                                        )
                            # model_updates[name][i]：第i个恶意客户端对参数name的更新量（与全局模型的差异）
                            # 乘以mal_boost：放大恶意更新的幅度，增强其对全局模型的影响
                            # 除以args.global_lr：抵消后续全局模型更新时学习率的缩放作用，确保放大效果准确生效（避免学习率稀释恶意更新的影响力）
                            model_updates[name][i] *= mal_boost / args.global_lr

        # for name, param in model_updates.items():
        #     print(f"name: {name} {param.shape}")

        # 保存模型梯度
        path = os.path.join(
            os.getcwd(),
            f"./{root_path}/model_updates/{args.dataset}_{args.attack_mode}_{round}.pkl",
        )
        with open(path, "wb") as file:
            pickle.dump(model_updates, file)

        # === aggregate ===
        # 初始化 global_update 为 None，用于后续存储聚合后的全局更新结果
        global_update = None
        if args.aggregation_rule.lower() == "avg":
            global_update = avg(model_updates)
        # elif args.aggregation_rule.lower() == 'fedcie':
        #     global_update = Server.fedcie(model_updates, previous_model_update, last_model_params)
        elif args.aggregation_rule.lower() == "roseagg":
            global_update = roseagg(model_updates, current_round=self.current_round)
        elif args.aggregation_rule.lower() == "foolsgold":
            global_update = foolsgold(model_updates)
        elif args.aggregation_rule.lower() == "flame":
            current_model_param = (
                parameters_to_vector(self.model.parameters()).detach().cpu()
            )
            global_param, global_update = flame(
                trained_params, current_model_param, model_updates
            )
            vector_to_parameters(global_param, self.model.parameters())
            model_param = self.model.state_dict()
            for name, param in model_param.items():
                if (
                    "num_batches_tracked" in name
                    or "running_mean" in name
                    or "running_var" in name
                ):
                    model_param[name] = param.data + global_update[name].view(
                        param.size()
                    )
            self.model.load_state_dict(model_param)
            return
        elif args.aggregation_rule.lower() == "fltrust":
            if self.current_round > 500:
                lr = args.local_lr * args.local_lr_decay ** (
                    (self.current_round - 500) // args.decay_step
                )
            else:
                lr = args.local_lr
            model = copy.deepcopy(self.model)
            model.load_state_dict(self.model.state_dict())
            optimizer = torch.optim.SGD(
                model.parameters(),
                lr=lr,
                momentum=self.helper.params["momentum"],
                weight_decay=self.helper.params["decay"],
            )
            epochs = self.helper.params["retrain_no_times"]
            criterion = torch.nn.CrossEntropyLoss()
            for _ in range(epochs):
                for inputs, labels in self.root_dataset:
                    inputs, labels = inputs.to(args.device), labels.to(args.device)
                    optimizer.zero_grad()
                    loss = criterion(model(inputs), labels)
                    loss.backward()
                    optimizer.step()

            clean_param_update = parameters_to_vector(
                model.parameters()
            ) - parameters_to_vector(self.model.parameters())

            global_update = fltrust(model_updates, param_updates, clean_param_update)
        elif args.aggregation_rule.lower() == "rlr":
            global_update = robust_lr(model_updates)

        # === update the global model ===
        model_param = self.model.state_dict()
        for name, param in model_param.items():
            model_param[name] = param.data + global_lr * global_update[name].view(
                param.size()
            )
        self.model.load_state_dict(model_param)

        # === update previous models ===
        # if args.aggregation_rule.lower() == 'fedcie':
        #     previous_model = copy.deepcopy(self.model)
        #     previous_model.load_state_dict(self.model.state_dict())
        #     self.previous_models.append(previous_model)
    # 评估当前全局模型在良性测试集上的性能
    def validate(self):
        with torch.no_grad():
            test_l, test_acc = test_cv(
                self.helper.benign_test_data, self.model
            )  # benign_test_data就是原本的测试集
        return test_l, test_acc
    
     # 评估当前全局模型在毒性测试集上的性能
    # 当攻击模式为 combine（组合攻击，可能包含多个后门目标）时：
    # 循环遍历 args.multi_objective_num 个攻击目标（每个目标对应不同的后门触发器或目标类别）
    # 调用 test_poison_cv 函数，传入 adversarial_index=i 以指定当前评估的后门目标
    # 收集每个目标的测试损失（test_l）和准确率（test_acc），存储在 test_l_acc 列表中并返回
    def validate_poison(self):
        with torch.no_grad():
            if args.attack_mode.lower() == "combine":
                test_l_acc = []
                for i in range(args.multi_objective_num):
                    test_l, test_acc = test_poison_cv(
                        self.helper,
                        self.helper.poisoned_test_data,
                        self.model,
                        adversarial_index=i,
                    )
                    test_l_acc.append((test_l, test_acc))
                return test_l_acc
            else:
                test_l, test_acc = test_poison_cv(
                    self.helper, self.helper.poisoned_test_data, self.model
                )
                return test_l, test_acc

    @staticmethod
    def fedcie(model_updates, previous_model_update=None, last_model_params=None):
        mal_idxs = list()
        """
        construct a distance matrix
        """
        keys = list(model_updates.keys())
        last_layer_updates = model_updates[keys[-2]]
        K = len(last_layer_updates)
        distance_matrix = smp.cosine_similarity(
            last_layer_updates.cpu().numpy()
        ) - np.eye(K)

        """
        clustering distance matrix using dbscan
        """
        cluster = DBSCAN(eps=args.threshold, min_samples=1, metric="cosine").fit(
            last_layer_updates.cpu().numpy()
        )
        clusters = dict()
        for i, clu in enumerate(cluster.labels_):
            if clu in clusters:
                clusters[clu] += [i]
            else:
                clusters[clu] = [i]
        for clu in clusters.values():
            if len(clu) > 1:
                mal_idxs.append(clu)
        possible_malicious_idxs = set([idx for idxs in mal_idxs for idx in idxs])
        possible_benign_idxs = list(set(list(range(K))) - possible_malicious_idxs)

        """
        indices that need to be aggregated within each cluster
        """
        remove_idxs = []
        for idxs in mal_idxs:
            idxs = list(idxs)
            idxs.sort()
            if remove_idxs:
                remove_idxs.extend(idxs[1:])
            else:
                remove_idxs = idxs[1:]
        reserve_idxs = list(set(list(range(K))) - set(remove_idxs))
        print(
            f"Possible malicious indices: {mal_idxs}, "
            f"Clusters: {reserve_idxs}, {cluster.labels_}"
        )

        """
        compute a weight vector according to the cluster result
        """
        weights = torch.ones(K)
        sims = dict()
        if mal_idxs:
            for mal_idx in mal_idxs:
                mal_idx = list(mal_idx)
                mal_idx.sort()
                sub_distance_matrix = distance_matrix[mal_idx, :][:, mal_idx]
                sub_weights = sub_distance_matrix.sum(axis=0)
                sub_weights = sub_weights / sub_weights.sum()
                for i, idx in enumerate(mal_idx):
                    sims[idx] = sub_weights[i]
            for i, s in sims.items():
                weights[i] = s

        global_update = dict()
        for name, layer_updates in model_updates.items():
            K = len(layer_updates)
            if "num_batches_tracked" in name:
                if args.is_poison:
                    kmeans = KMeans(n_clusters=2).fit(
                        layer_updates.cpu().numpy().reshape(-1, 1)
                    )
                    clusters = dict()
                    for i, clu in enumerate(kmeans.labels_):
                        if clu in clusters:
                            clusters[clu] += [i]
                        else:
                            clusters[clu] = [i]
                    layer_updates_0 = layer_updates[clusters[0]]
                    layer_updates_1 = layer_updates[clusters[1]]
                    if layer_updates_0.sum() / len(
                        layer_updates_0
                    ) > layer_updates_1.sum() / len(layer_updates_1):
                        global_update[name] = torch.sum(layer_updates_1) / len(
                            layer_updates_1
                        )
                    else:
                        global_update[name] = torch.sum(layer_updates_0) / len(
                            layer_updates_0
                        )
                else:
                    global_update[name] = torch.sum(layer_updates) / len(layer_updates)
            else:
                """
                normalization norm
                """
                local_norms = np.array(
                    [torch.norm(layer_updates[i]).cpu().numpy() for i in range(K)]
                ).reshape(-1, 1)
                if args.is_poison:
                    kmeans = KMeans(n_clusters=2).fit(local_norms)
                    clusters = dict()
                    for i, clu in enumerate(kmeans.labels_):
                        if clu in clusters:
                            clusters[clu] += [i]
                        else:
                            clusters[clu] = [i]
                    local_norms_0 = local_norms[clusters[0]]
                    local_norms_1 = local_norms[clusters[1]]
                    if np.median(local_norms_0) > np.median(local_norms_1):
                        normalize_norm = np.median(local_norms_1)
                    else:
                        normalize_norm = np.median(local_norms_0)
                else:
                    normalize_norm = np.median(local_norms)

                origin_directions = F.normalize(layer_updates)
                origin_directions = (
                    weights.view(-1, 1).to(args.device) * origin_directions
                )
                first_idxs = []
                if mal_idxs:
                    # targeted aggregation within each cluster
                    for idxs in mal_idxs:
                        idxs = list(idxs)
                        idxs.sort()
                        first_idx = idxs[0]
                        first_idxs.append(first_idx)
                        for idx in idxs[1:]:
                            origin_directions[first_idx] = (
                                origin_directions[first_idx] + origin_directions[idx]
                            )
                        origin_directions[first_idx] /= torch.norm(
                            origin_directions[first_idx]
                        )

                        if args.gradient_correction:
                            if "running" not in name:
                                origin_directions[first_idx] = (
                                    args.correction_coe
                                    * F.normalize(previous_model_update[name])
                                    + (1 - args.correction_coe)
                                    * origin_directions[first_idx]
                                )

                                origin_directions[first_idx] = origin_directions[
                                    first_idx
                                ] / torch.norm(origin_directions[first_idx])

                                origin_directions[first_idx] *= args.perturbation_coe

                                """
                                origin_directions[first_idx] = args.perturbation_coe * \
                                                               F.normalize(last_model_params[name]) \
                                                               + (1 - args.perturbation_coe) * origin_directions[
                                                                   first_idx]
                                """

                                """
                                noise = torch.normal(0, 1, origin_directions[first_idx].size())
                                noise /= torch.norm(noise)
                                origin_directions[first_idx] = (1 - args.perturbation_coe) * origin_directions[
                                    first_idx] + args.perturbation_coe * noise.to(args.device)
                                origin_directions[first_idx] = origin_directions[first_idx] / torch.norm(
                                    origin_directions[first_idx])
                                """

                    origin_directions = origin_directions[reserve_idxs]

                if args.gradient_correction:
                    if "running" not in name:
                        for i in range(len(origin_directions)):
                            if i not in first_idxs:
                                origin_directions[i] = (
                                    args.correction_coe
                                    * F.normalize(previous_model_update[name])
                                    + (1 - args.correction_coe) * origin_directions[i]
                                )
                                origin_directions[i] = origin_directions[
                                    i
                                ] / torch.norm(origin_directions[i])

                """
                if args.gradient_correction:
                    if 'running' not in name:

                        noise = torch.normal(0, 0.005, origin_directions.size())
                        noise = noise / torch.max(
                            torch.ones_like(torch.norm(noise)), torch.norm(noise))
                        origin_directions += noise.to(args.device)
                        origin_directions = F.normalize(origin_directions)

                        origin_directions = args.correction_coe * F.normalize(previous_model_update[name]) \
                                              + (1 - args.correction_coe) * origin_directions
                        origin_directions = F.normalize(origin_directions)
                """

                N = origin_directions.size(0)
                if args.cia_evaluation:
                    principal_direction = origin_directions.sum(dim=0) / N
                    scale = normalize_norm
                    scale *= 10
                else:
                    X = torch.matmul(origin_directions, origin_directions.T)
                    evals_large, evecs_large = largest_eigh(
                        X.detach().cpu().numpy(), eigvals=(N - N, N - 1)
                    )
                    evals_large = torch.tensor(evals_large)[-1].to(args.device)
                    evecs_large = torch.tensor(evecs_large)[:, -1].to(args.device)
                    principal_direction = torch.matmul(
                        evecs_large.view(1, -1), origin_directions
                    ).T / torch.sqrt(evals_large)

                    cos = torch.nn.CosineSimilarity(dim=0)
                    scale = 0
                    for i in range(N):
                        scale += (
                            normalize_norm
                            * cos(
                                principal_direction, origin_directions[i].view(-1, 1)
                            ).item()
                        )

                    """
                    if args.gradient_correction:
                        if 'running' not in name:
                            if scale < 0:
                                principal_direction = -principal_direction
                                scale = -scale

                            delta = 1 / (args.participant_sample_size ** 2)
                            epsilon = 300
                            lambda_ = 1 / epsilon * (math.sqrt(2 * math.log((1.25 / delta))))
                            sigma = lambda_ * normalize_norm

                            noise = torch.normal(0, sigma, principal_direction.size())
                            noise = noise / torch.max(
                                torch.ones_like(torch.norm(noise)), torch.norm(noise))
                            principal_direction += noise.to(args.device)
                            principal_direction /= torch.norm(principal_direction)

                            principal_direction = args.correction_coe * \
                                                  F.normalize(previous_model_update[name]).view(principal_direction.size()) \
                                                  + (1 - args.correction_coe) * principal_direction
                            principal_direction /= torch.norm(principal_direction)
                    """

                global_update[name] = principal_direction * scale

        return global_update

    @staticmethod
    def roseagg_old(model_updates, important_feature_indices=None, current_round=0):

        def kl_distance(x, y):
            # sim_signs = len(sign_1) - torch.count_nonzero(torch.tensor(sign_1) - torch.tensor(sign_2))
            # sim_ratio = sim_signs / len(sign_1)
            # return sim_ratio
            return entropy(softmax(x), softmax(y))

        # detect malicious
        mal_idxs = list()

        """
        construct a distance matrix
        """
        keys = list(model_updates.keys())
        last_layer_updates = F.normalize(model_updates[keys[-2]])
        K = len(last_layer_updates)

        """
        length = len(last_layer_updates[0]) // 10
        layer_sum_last_layer_updates = torch.ones(len(last_layer_updates), 10).to(args.device)
        for i in range(layer_sum_last_layer_updates.size(0)):
            for j in range(layer_sum_last_layer_updates.size(1)):
                layer_sum_last_layer_updates[i][j] = last_layer_updates[i][j * length: (j + 1) * length].detach().sum()

        distance_matrix = pairwise_distances(torch.sign(last_layer_updates).cpu().numpy(),
                                             metric=kl_distance) - np.eye(K)
        np.savetxt('distance_matrix.txt', distance_matrix)
        """

        distance_matrix = smp.cosine_similarity(
            last_layer_updates.cpu().numpy()
        ) - np.eye(K)

        """
        clustering distance matrix using dbscan
        """
        cluster = DBSCAN(eps=args.threshold, min_samples=1, metric="cosine").fit(
            last_layer_updates.cpu().numpy()
        )
        clusters = dict()
        for i, clu in enumerate(cluster.labels_):
            if clu in clusters:
                clusters[clu] += [i]
            else:
                clusters[clu] = [i]
        for clu in clusters.values():
            if len(clu) > 1:
                mal_idxs.append(clu)
        possible_malicious_idxs = set([idx for idxs in mal_idxs for idx in idxs])
        possible_benign_idxs = list(set(list(range(K))) - possible_malicious_idxs)

        """
        cluster model updates according to the distance matrix
        idxs = np.argwhere(distance_matrix > args.threshold)
        for abnormal_idx in idxs:
            if mal_idxs:
                flags = [0] * len(mal_idxs)
                for i, mal_idx in enumerate(mal_idxs):
                    if mal_idx & set(abnormal_idx):
                        flags[i] = 1
                merge_idxs = np.argwhere(np.array(flags) == 1).reshape(1, -1)[0]
                if len(merge_idxs) > 0:
                    mal_idxs[merge_idxs[0]] = mal_idxs[merge_idxs[0]] | set(abnormal_idx)
                    for merge_idx in merge_idxs[1:]:
                        mal_idxs[merge_idxs[0]] = mal_idxs[merge_idxs[0]] | mal_idxs[merge_idx]
                        mal_idxs.remove(mal_idxs[merge_idx])
                else:
                    mal_idxs.append(set(abnormal_idx))
            else:
                mal_idxs.append(set(abnormal_idx))
        possible_malicious_idxs = set([idx for idxs in mal_idxs for idx in idxs])
        possible_benign_idxs = list(set(list(range(K))) - possible_malicious_idxs)
        """

        """
        indices that need to be aggregated within each cluster
        """
        remove_idxs = []
        for idxs in mal_idxs:
            idxs = list(idxs)
            idxs.sort()
            if remove_idxs:
                remove_idxs.extend(idxs[1:])
            else:
                remove_idxs = idxs[1:]
        reserve_idxs = list(set(list(range(K))) - set(remove_idxs))
        print(
            f"Possible malicious indices: {mal_idxs}, "
            f"Clusters: {reserve_idxs}, {cluster.labels_}"
        )

        """
        np.set_printoptions(threshold=np.inf)
        np.set_printoptions(suppress=True)

        for j in range(len(last_layer_updates)):
            print(f'Client {j}:')
            for i in range(10):
                print(i, '--->', last_layer_updates[j][i * 256: (i + 1) * 256].detach().cpu().numpy().sum())
                # print(last_layer_updates[1][i * 256: (i + 1) * 256].detach().cpu().numpy().sum())
            print('=== === === === === === === === === === === === === === === === === === === === === === ===\n')
        print(layer_sum_last_layer_updates.detach().cpu().numpy())
        exit(0)
        """

        """
        compute a weight vector according to the cluster result
        """
        weights = torch.ones(K)
        sims = dict()
        if mal_idxs:
            for mal_idx in mal_idxs:
                mal_idx = list(mal_idx)
                mal_idx.sort()
                sub_distance_matrix = distance_matrix[mal_idx, :][:, mal_idx]
                sub_weights = sub_distance_matrix.sum(axis=0)
                sub_weights = sub_weights / sub_weights.sum()
                for i, idx in enumerate(mal_idx):
                    sims[idx] = sub_weights[i]
            for i, s in sims.items():
                weights[i] = s

        # calculate global model update
        global_update = defaultdict()
        for name, layer_updates in model_updates.items():
            if "num_batches_tracked" in name:
                global_update[name] = torch.sum(
                    layer_updates[possible_benign_idxs]
                ) / len(layer_updates[possible_benign_idxs])
            else:
                local_norms = [torch.norm(layer_updates[i]) for i in range(K)]
                local_norms.sort()

                origin_directions = F.normalize(layer_updates)
                origin_directions = (
                    weights.view(-1, 1).to(args.device) * origin_directions
                )
                if mal_idxs:
                    # targeted aggregation within each cluster
                    first_idxs = []
                    for idxs in mal_idxs:
                        idxs = list(idxs)
                        idxs.sort()
                        first_idx = idxs[0]
                        first_idxs.append(first_idx)
                        for idx in idxs[1:]:
                            origin_directions[first_idx] = (
                                origin_directions[first_idx] + origin_directions[idx]
                            )
                        """
                        theta = torch.tensor(np.random.uniform(pi / 6, pi / 3)).to(args.device)
                        direction = torch.normal(0, 1, origin_directions[first_idx].size()).to(args.device)
                        direction /= torch.norm(direction)
                        origin_directions[first_idx] += torch.norm(origin_directions[first_idx]) * torch.tan(
                            theta) * direction
                        """
                        origin_directions[first_idx] /= torch.norm(
                            origin_directions[first_idx]
                        )
                    origin_directions = origin_directions[reserve_idxs]
                # calculate the direction of the global update
                N = origin_directions.size(0)
                if args.cia_evaluation:
                    principal_direction = origin_directions.sum(dim=0) / N
                    n = K - args.number_of_adversaries
                    scale = torch.median(torch.tensor(local_norms[:n]))
                    principal_direction *= scale
                else:
                    X = torch.matmul(origin_directions, origin_directions.T)
                    evals_large, evecs_large = largest_eigh(
                        X.detach().cpu().numpy(), eigvals=(N - N, N - 1)
                    )
                    evals_large = torch.tensor(evals_large)[-1].to(args.device)
                    evecs_large = torch.tensor(evecs_large)[:, -1].to(args.device)
                    principal_direction = torch.matmul(
                        evecs_large.view(1, -1), origin_directions
                    ).T / torch.sqrt(evals_large)
                    new_weights = torch.pow(
                        torch.matmul(
                            principal_direction.view(1, -1), origin_directions.T
                        ),
                        2,
                    )
                    new_weights = new_weights / new_weights.sum()
                    n = K - args.number_of_adversaries
                    if args.dataset.lower() == "cifar10":
                        scale = torch.median(torch.tensor(local_norms[:n])) / N
                    elif args.dataset.lower() == "fmnist":
                        scale = torch.median(torch.tensor(local_norms[:n]))
                        if current_round > 200:
                            scale = torch.median(torch.tensor(local_norms[:n])) / N
                    else:
                        scale = torch.mean(torch.tensor(local_norms[:n]))
                    origin_directions += torch.normal(
                        0, 0.003, origin_directions.size()
                    ).to(args.device)
                    origin_directions = F.normalize(origin_directions)
                    principal_direction = torch.matmul(new_weights, origin_directions)
                    principal_direction /= torch.norm(principal_direction)
                    principal_direction *= scale

                # cos = torch.nn.CosineSimilarity(dim=0)
                # variance = 0
                # if name == 'linear.weight':
                #     for i in range(N):
                #         cos_sim = cos(principal_direction.view(-1, 1), origin_directions[i].view(-1, 1)).item()
                #         print(cos_sim)
                #     variance += cos_sim
                #     # if name == 'linear.weight':
                #     #     print(f'\033[0;35m------------------ {i} >>> {cos_sim} ------------------\033[0m')
                # variance /= N
                # # if name == 'linear.weight':
                # #     print(f'\033[0;35m------------------ variance >>> {variance} ------------------\033[0m')
                #
                # principal_direction *= variance
                # principal_direction *= min(local_norms)

                global_update[name] = principal_direction
        return global_update
