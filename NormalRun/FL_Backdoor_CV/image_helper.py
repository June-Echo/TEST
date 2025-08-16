import copy
import pickle
import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.datasets import EMNIST, FashionMNIST

from FL_Backdoor_CV.helper import Helper
from configs import args
from transformers import CLIPProcessor, CLIPModel
import os
import platform
from peft import LoraConfig, get_peft_model

random.seed(0)
np.random.seed(0)
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


#  用于可视化批量图像及其标签，并保存为 PDF 文件，支持不同数据集（EMNIST、FMNIST、CIFAR10）的格式适配
def plot_image(images, lables, classes, batch_idx, adversarial_index=-1):
    n_rows = (len(images) + 4) // 5
    n_cols = 5
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3))
    for i in range(len(images)):
        row = i // n_cols
        col = i % n_cols
        ax = axes[row, col] if n_rows > 1 else axes[col]
        ax.set_title(f"Label: {classes[lables[i]]}", fontsize=8)
        if args.dataset.lower() in ["emnist", "fmnist"]:
            ax.imshow(images[i][0].reshape(28, 28), cmap="gray")
            ax.axis("off")

        elif args.dataset.lower() == "cifar10":
            grid = make_grid(images[i])
            # Add 0.5 after unnormalizing to [0, 255] to round to the nearest integer
            ndarr = (
                grid.mul(255)
                .add_(0.5)
                .clamp_(0, 255)
                .permute(1, 2, 0)
                .to("cpu", torch.uint8)
                .numpy()
            )
            ax.imshow(ndarr)
            ax.axis("off")

    for j in range(len(images), n_rows * n_cols):
        fig.delaxes(axes.flatten()[j])
    plt.tight_layout()
    if args.dataset.lower() == "emnist":
        plt.savefig(
            f"./emnist_{args.attack_mode.lower()}_{batch_idx}_{adversarial_index}.pdf",
            bbox_inches="tight",
        )
    if args.dataset.lower() == "fmnist":
        plt.savefig(
            f"./fmnist_{args.attack_mode.lower()}_{batch_idx}_{adversarial_index}.pdf",
            bbox_inches="tight",
        )
    if args.dataset.lower() == "cifar10":
        plt.savefig(
            f"./cifar10_{args.attack_mode.lower()}_{batch_idx}_{adversarial_index}.pdf",
            bbox_inches="tight",
        )
    plt.close(fig)

# 继承自 PyTorch 的 Dataset，用于封装自定义的图像数据和标签，并支持数据变换（如归一化、转张量）
#  灵活包装自定义数据（如投毒数据），适配 PyTorch 的 DataLoader
class Customize_Dataset(Dataset):
    def __init__(self, X, Y, transform):
        self.train_data = X
        self.targets = Y
        self.transform = transform

    def __getitem__(self, index):
        data = self.train_data[index]
        target = self.targets[index]
        data = self.transform(data)
        return data, target

    def __len__(self):
        return len(self.train_data)


class ImageHelper(Helper):
    corpus = None
# 初始化 CLIP 模型、LoRA 配置及设备设置，适配联邦学习中的客户端与服务器模型
    def __init__(self, params):
        super(ImageHelper, self).__init__(params)
        # if platform.system().lower() == 'windows':
        #     self.processor = CLIPProcessor.from_pretrained(
        #         "openai/clip-vit-base-patch32", cache_dir=os.path.join(os.getcwd(), "cache")
        #     )
        # else:
        #     self.processor = CLIPProcessor.from_pretrained('../Datasets/clip-vit-base-patch32')
        self.processor = CLIPProcessor.from_pretrained('../Datasets/clip-vit-base-patch32')
        # 处理器（processor）：仅初始化一次，因为所有 CLIP 模型（如 local_model 和 target_model）共享相同的预处理逻辑（如图像缩放、文本 token 化等），无需重复创建
        # self.target_model = CLIPModel.from_pretrained(
        #     "openai/clip-vit-base-patch32", cache_dir=os.path.join(os.getcwd(), "cache")
        # )
        # self.local_model = CLIPModel.from_pretrained(
        #     "openai/clip-vit-base-patch32", cache_dir=os.path.join(os.getcwd(), "cache")
        # )
        target_modules = []
        layers = [f"vision_model.encoder.layers.{i}" for i in range(12)] # 生成 CLIP 模型视觉编码器中 12 个 Transformer 层的路径
        # CLIP 的视觉模型（vision_model）包含一个编码器（encoder）
        # 其中有 12 个重复的 Transformer 层（索引 0 到 11）
        # 这里通过列表推导式生成每个层的完整路径（如vision_model.encoder.layers.0、vision_model.encoder.layers.1等）
        modules = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "mlp.fc1",
            "mlp.fc2",
        ]

        # modules列表包含了每个 Transformer 层中需要应用 LoRA 的具体组件：
        # self_attn.q_proj：多头自注意力的查询（Query）投影层
        # self_attn.k_proj：多头自注意力的键（Key）投影层
        # self_attn.v_proj：多头自注意力的值（Value）投影层
        # self_attn.out_proj：多头自注意力的输出投影层
        # mlp.fc1：前馈网络（MLP）的第一层全连接层
        # mlp.fc2：前馈网络（MLP）的第二层全连接层

        target_modules.extend(
            [f"{layer}.{module}" for layer in layers for module in modules]
        )
        #  会生成vision_model.encoder.layers.0.self_attn.q_proj、vision_model.encoder.layers.1.mlp.fc2等路径
        # 覆盖所有 Transformer 层的注意力机制和 MLP 组件

        target_modules.append("visual_projection")
        #  向目标模块列表中添加 CLIP 模型的视觉投影层（visual_projection）
        # 该层负责将视觉编码器的输出转换为与文本特征对齐的嵌入向量，是视觉 - 文本交互的关键环节
        config = LoraConfig(
            r=16, 
            lora_alpha=16,
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none",
        )
        # r=16,                # LoRA低秩矩阵的秩，控制参数更新的维度（值越小，参数量越少）
        # lora_alpha=16,       # 缩放因子，用于调整低秩矩阵输出的权重
        # target_modules=target_modules,  # 指定需要应用LoRA的模块
        # lora_dropout=0.1,    # Dropout概率，增强模型泛化能力
        # bias="none"          # 不微调偏置参数（仅调整低秩矩阵）

        # local model
        # if platform.system().lower() == 'windows':
        #     base_model = CLIPModel.from_pretrained(
        #         "openai/clip-vit-base-patch32", cache_dir=os.path.join(os.getcwd(), "cache")
        #     )
        # else:
        #     base_model = CLIPModel.from_pretrained('../Datasets/clip-vit-base-patch32')
        base_model = CLIPModel.from_pretrained('../Datasets/clip-vit-base-patch32')
        self.local_model = get_peft_model(base_model, config)
        self.local_model.print_trainable_parameters()

        # target model
        # if platform.system().lower() == 'windows':
        #     base_model = CLIPModel.from_pretrained(
        #         "openai/clip-vit-base-patch32", cache_dir=os.path.join(os.getcwd(), "cache")
        #     )
        # else:
        #     base_model = CLIPModel.from_pretrained('../Datasets/clip-vit-base-patch32')
        base_model = CLIPModel.from_pretrained('../Datasets/clip-vit-base-patch32')
        self.target_model = get_peft_model(base_model, config)
        self.target_model.print_trainable_parameters()
        # 分别初始化了 local_model 和 target_model 两个模型（均基于 CLIP 预训练权重）
        # 并都应用了相同的 LoRA 配置在联邦学习场景中
        # local_model 用于客户端本地训练，target_model 作为全局模型或目标模型使用二者需要保持独立的参数状态

        self.target_model.to(args.device)
        self.local_model.to(args.device)

    # === loading distributed training set and a global testing set ===
    # 加载分布式训练集和全局测试集
    # 作用：根据数据集类型（cifar10、emnist、fmnist）加载相应的训练集和测试集，同时对数据进行预处理和转换
    # 应用场景：在联邦学习中，每个客户端都需要加载自己的本地训练集，而服务器需要加载全局测试集进行模型评估
    def load_data(self):
        self.transform = transforms.Compose(
            [transforms.ToTensor(), transforms.Lambda(lambda x: x.repeat(3, 1, 1))]
        )
        # transforms.ToTensor()：将图像从 PIL 格式转换为 PyTorch 张量（torch.Tensor），并将像素值从[0, 255]归一化到[0, 1]
        # transforms.Lambda(lambda x: x.repeat(3, 1, 1))：通过匿名函数将图像张量在通道维度上重复 3 次
        # 作用：EMNIST 和 FashionMNIST 是单通道灰度图（形状为[1, H, W]），而 CLIP 模型通常输入 3 通道 RGB 图（[3, H, W]），此操作将单通道图转为 3 通道图（通过复制通道数据），确保与模型输入格式兼容
       
        if self.params["dataset"] == "cifar10":
            self.train_dataset = datasets.CIFAR10(
                self.params["data_folder"],
                train=True,
                download=True,
                transform=transforms.ToTensor(),
            )
            self.test_dataset = datasets.CIFAR10(
                self.params["data_folder"], train=False, transform=transforms.ToTensor()
            )
            # CIFAR10 是 3 通道彩色图像数据集，无需额外通道处理，直接使用transforms.ToTensor()转换
            # train=True加载训练集，train=False加载测试集；download=True表示若本地data_folder路径中无数据，则自动下载
        if self.params["dataset"] == "emnist":
            if self.params["emnist_style"] == "digits":
                self.train_dataset = EMNIST(
                    self.params["data_folder"],
                    split="digits",
                    train=True,
                    download=True,
                    transform=self.transform,
                )
                self.test_dataset = EMNIST(
                    self.params["data_folder"],
                    split="digits",
                    train=False,
                    download=True,
                    transform=self.transform,
                ) # 仅包含数字（0-9）
            elif self.params["emnist_style"] == "byclass":
                self.train_dataset = EMNIST(
                    self.params["data_folder"],
                    split="byclass",
                    train=True,
                    download=True,
                    transform=self.transform,
                ) 
                self.test_dataset = EMNIST(
                    self.params["data_folder"],
                    split="byclass",
                    train=False,
                    download=True,
                    transform=self.transform,
                ) # 包含数字+大小写字母
            elif self.params["emnist_style"] == "letters":
                self.train_dataset = EMNIST(
                    self.params["data_folder"],
                    split="letters",
                    train=True,
                    download=True,
                    transform=self.transform,
                ) 
                self.test_dataset = EMNIST(
                    self.params["data_folder"],
                    split="letters",
                    train=False,
                    download=True,
                    transform=self.transform,
                ) # 仅包含字母

        if self.params["dataset"] == "fmnist":
            self.train_dataset = datasets.FashionMNIST(
                self.params["data_folder"],
                train=True,
                download=True,
                transform=self.transform,
            )
            self.test_dataset = datasets.FashionMNIST(
                self.params["data_folder"],
                train=False,
                download=True,
                transform=self.transform,
            ) # FashionMNIST 是单通道时尚单品图像数据集（如衣物、鞋类），同样使用self.transform预处理（转张量 + 通道复制）

        # 存储数据集的类别名称列表（如 CIFAR10 的['airplane', 'car', ...]），方便后续标签解析或可视化
        self.classes = self.train_dataset.classes 

    # 该方法为后续的数据划分（如sample_dirichlet_train_data或sample_class_imbalance_train_data）提供基础
    # 通过按类别分组的索引，可实现非 IID（类别不平衡）的数据分配，符合联邦学习中客户端数据分布不均的场景需求
    # 同时，针对投毒场景的过滤逻辑确保了分组的 “纯净性”
    def get_img_classes(self):
        img_classes = {}
        # x：数据集中的单个样本（通常是(图像数据, 标签)的元组），通过_, label提取标签
        # 0: [0, 5, 10, ...],  # 标签为0的所有样本索引
        # 1: [2, 7, 12, ...],  # 标签为1的所有样本索引
        # ...
        for ind, x in enumerate(self.train_dataset):
            _, label = x
        # 仅对 CIFAR10 数据集生效，且当处于投毒模式（is_poison=True）且攻击方式为MR或COMBINE时
        # 会过滤掉已标记为投毒样本的索引（poison_images和poison_images_test中的索引不加入分类）
        # 目的：在投毒场景下，避免投毒样本干扰正常的类别索引分组（例如用于后续的非 IID 数据划分）

            if self.params["dataset"] == "cifar10":
                if self.params["is_poison"] and self.params["attack_mode"] in [
                    "MR",
                    "COMBINE",
                ]:
                    if (
                        ind in self.params["poison_images"]
                        or ind in self.params["poison_images_test"]
                    ):
                        continue
            if label in img_classes:
                img_classes[label].append(ind)
            else:
                img_classes[label] = [ind]
        return img_classes

# 模拟 “客户端数据覆盖所有类别，但各类别样本比例不同” 的场景（例如：不同地区的用户都拍摄动物照片，但某地区猫的照片更多，另一地区狗的照片更多）
# 适合需要精细控制类别分布差异程度的实验（通过调整 alpha）
    def sample_dirichlet_train_data(self, no_participants, alpha=0.9):
        cifar_classes = self.get_img_classes() # 按类别分组的样本索引（{标签: [索引1, 索引2, ...]}）
        class_size = len(cifar_classes[0]) # 假设所有类别的样本数量相同（取第0类的长度）
        per_participant_list = defaultdict(list) # 存储每个客户端的样本索引列表（{客户端ID: [索引1, 索引2,...]})
        no_classes = len(cifar_classes.keys()) # 数据集的类别总数

        for n in range(no_classes): # 遍历每个类别
            random.shuffle(cifar_classes[n]) # 打乱该类样本的索引，保证随机性
            # 生成每个客户端的样本数量分布，基于狄利克雷分布（Dirichlet distribution）
            # 每个客户端的样本数量由 alpha 参数控制，alpha 越大，分布越集中（每个客户端的样本数量差异较小）
            # 每个客户端的样本数量由 class_size 和 no_participants 决定
            sampled_probabilities = class_size * np.random.dirichlet(
                np.array(no_participants * [alpha])
            )
            for user in range(no_participants):
                no_imgs = int(round(sampled_probabilities[user]))
                sampled_list = cifar_classes[n][: min(len(cifar_classes[n]), no_imgs)]
                per_participant_list[user].extend(sampled_list)
                cifar_classes[n] = cifar_classes[n][
                    min(len(cifar_classes[n]), no_imgs) :
                ]
                # Dirichlet 分布用于生成一组 “和为固定值的概率”，这里通过它控制每个客户端获取某类样本的比例：
                # 当 alpha 接近 0 时：概率分布集中在少数客户端，导致某些客户端可能只拥有少数类别的样本（非 IID 程度高）
                # 当 alpha 很大时：概率分布接近均匀，每个客户端获得的各类样本比例相近（接近 IID）
                # 这种方式能灵活模拟联邦学习中 “客户端数据偏斜” 的场景，例如某些客户端可能更多收集到某一类图像（如医院客户端的医疗图像、家庭客户端的日常照片）
        print("Data split:")
        labels = np.array(self.train_dataset.targets)
        for i, client in per_participant_list.items():
            split = np.sum(
                labels[client].reshape(1, -1) == np.arange(no_classes).reshape(-1, 1),
                axis=1,
            )
            print(" - Client {}: {}".format(i, split))

        return per_participant_list

# 模拟 “客户端数据仅涉及少数类别” 的极端非 IID 场景（例如：医院 A 只处理心脏疾病数据，医院 B 只处理骨科疾病数据）
# 适合测试联邦学习模型在类别覆盖范围差异极大时的鲁棒性
    # === split the dataset in a non-iid (class imbalance) fashion ===
    def sample_class_imbalance_train_data(
        self,
        train=True,
        n_clients=100,
        classes_per_client=3,
        balance=0.99,
        verbose=True,
    ):
        image_classes = self.get_img_classes()
        no_classes = len(image_classes.keys())
        n_data = sum([len(value) for value in image_classes.values()])
        per_participant_list = defaultdict(list)
        if balance >= 1.0:
            data_per_client = [n_data // n_clients // args.reduction_factor] * n_clients
            data_per_client_per_class = [
                data_per_client[0] // classes_per_client
            ] * n_clients
        else:
            fracs = balance ** np.linspace(0, n_clients - 1, n_clients)
            fracs /= np.sum(fracs)
            fracs = 0.1 / n_clients + (1 - 0.1) * fracs
            data_per_client = [np.floor(frac * n_data).astype("int") for frac in fracs]
            data_per_client[0] = n_data - sum(data_per_client[1:])
            data_per_client = data_per_client[::-1]
            data_per_client_per_class = [
                np.maximum(1, nd // classes_per_client) for nd in data_per_client
            ]

        if sum(data_per_client) > n_data:
            print("Impossible Split")
            exit()
        for n in range(no_classes):
            random.shuffle(image_classes[n])
        for user in range(n_clients):
            budget = data_per_client[user]
            c = np.random.randint(no_classes)
            while budget > 0:
                take = min(
                    data_per_client_per_class[user], len(image_classes[c]), budget
                )
                sampled_list = image_classes[c][:take]
                per_participant_list[user].extend(sampled_list)
                image_classes[c] = image_classes[c][take:]
                budget -= take
                c = (c + 1) % no_classes

        def print_split():
            print("Data split:")
            labels = np.array(self.train_dataset.targets)
            for i, client in per_participant_list.items():
                split = np.sum(
                    labels[client].reshape(1, -1)
                    == np.arange(no_classes).reshape(-1, 1),
                    axis=1,
                )
                print(" - Client {}: {}".format(i, split))
            print()

        if verbose:
            print_split()
        return per_participant_list

    def get_train(self, indices):
        train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.params["batch_size"],
            sampler=torch.utils.data.sampler.SubsetRandomSampler(indices),
        )
        return train_loader

    def get_test(self):
        test_loader = torch.utils.data.DataLoader(
            self.test_dataset, batch_size=self.params["test_batch_size"], shuffle=False
        )
        return test_loader

    def load_distributed_data(self):
        # === sample indices for participants using Dirichlet distribution ===
        if self.params["class_imbalance"]:
            indices_per_participant = self.sample_class_imbalance_train_data(
                n_clients=self.params["participant_population"],
                classes_per_client=self.params["classes_per_client"],
                balance=self.params["balance"],
            )
        else:
            indices_per_participant = self.sample_dirichlet_train_data(
                self.params["participant_population"],
                alpha=self.params["dirichlet_alpha"],
            )

        # === divide the training set into {self.params['participant_population']} clients ===
        train_loaders = [
            self.get_train(indices) for _, indices in indices_per_participant.items()
        ]
        self.local_data_sizes = [
            len(indices) for _, indices in indices_per_participant.items()
        ]
        self.train_data = train_loaders
        # 在联邦学习中，通常存在一个全局统一的测试集
        self.test_data = self.get_test() 

    # 每类中随机取出同等数量的图片
    def load_root_dataset(self, samples=100):
        img_classes = self.get_img_classes()
        img_per_class = samples // len(img_classes)
        indices = list()
        for i, idxs in img_classes.items():
            indices.extend(random.sample(idxs, img_per_class))
        return self.get_train(indices)
    
# 初始化良性（未被污染）的训练和测试数据加载器，并配置攻击者客户端列表，适用于联邦学习中的后门攻击场景
    def load_benign_data(self):
        if (
            self.params["dataset"] == "cifar10"
            or self.params["dataset"] == "emnist"
            or self.params["dataset"] == "fmnist"
        ):
            # 根据是否启用投毒，配置攻击者客户端列表
            if self.params["is_poison"]:
                self.params["adversary_list"] = list(
                    range(self.params["number_of_adversaries"])
                )
            else:
                self.params["adversary_list"] = list()
            self.benign_train_data = self.train_data
            self.benign_test_data = self.test_data
        else:
            raise ValueError("Unrecognized dataset")

    def load_poison_data(self):
        if (
            self.params["dataset"] == "cifar10"
            or self.params["dataset"] == "emnist"
            or self.params["dataset"] == "fmnist"
        ):
            # 生成并赋值被污染的训练数据加载器
            self.poisoned_train_data = self.poison_dataset()
            # 生成并赋值被污染的测试数据加载器
            self.poisoned_test_data = self.poison_test_dataset()

        else:
            raise ValueError("Unrecognized dataset")

    def sample_poison_data(self, target_class):  # 挑选出目标类别图片的所有下标
        cifar_poison_classes_ind = []
        for ind, x in enumerate(self.test_dataset):
            _, label = x
            if label == target_class:
                cifar_poison_classes_ind.append(ind)
        return cifar_poison_classes_ind

    def poison_dataset(self):
        indices = list()
        if args.attack_mode.lower() in ["mr", "dba", "flip", "combine"]:
            range_no_id = None
            if args.attack_mode.lower() in ["mr", "dba"]:
                range_no_id = list(range(len(self.test_dataset)))
                remove_no_id = self.sample_poison_data(self.params["poison_label_swap"])
                range_no_id = list(set(range_no_id) - set(remove_no_id))
            elif args.attack_mode.lower() == "combine":
                range_no_id = list(range(len(self.test_dataset)))
                for i in self.params["poison_label_swaps"] + [
                    self.params["poison_label_swap"]
                ]:
                    remove_no_id = self.sample_poison_data(i)
                    range_no_id = list(
                        set(range_no_id) - set(remove_no_id)
                    )  # 移除目标类别后的图片下标
            elif args.attack_mode.lower() == "flip":
                range_no_id = self.sample_poison_data(7)  # 类别为7的图片索引下标

            while len(indices) < self.params["size_of_secret_dataset"]:
                range_iter = random.sample(range_no_id, self.params["batch_size"])
                indices.extend(range_iter)
            self.poison_images_ind = indices  # 从剩余图片中随机选500张图片

            return torch.utils.data.DataLoader(
                self.test_dataset,
                batch_size=args.num_poisoned_samples,
                sampler=torch.utils.data.sampler.SubsetRandomSampler(
                    self.poison_images_ind
                ),
            )

        elif args.attack_mode.lower() in ["edge_case", "neurotoxin"]:
            if args.attack_mode.lower() == "edge_case":
                print(f"A T T A C K - M O D E: E d g e - C a s e - B a c k d o o r !")
            elif args.attack_mode.lower() == "neurotoxin":
                print(f"A T T A C K - M O D E: N E U R O T O X I N !")
            if (
                self.params["dataset"] == "cifar10"
                or self.params["dataset"] == "cifar100"
            ):
                # === Load attackers training and testing data, which are different data ===
                with open(
                    "./FL_Backdoor_CV/data/southwest_images_new_train.pkl", "rb"
                ) as train_f:
                    saved_southwest_dataset_train = pickle.load(train_f)

                with open(
                    "./FL_Backdoor_CV/data/southwest_images_new_test.pkl", "rb"
                ) as test_f:
                    saved_southwest_dataset_test = pickle.load(test_f)

                print(
                    "shape of edge case train data (southwest airplane dataset train)",
                    saved_southwest_dataset_train.shape,
                )
                print(
                    "shape of edge case test data (southwest airplane dataset test)",
                    saved_southwest_dataset_test.shape,
                )

                sampled_targets_array_train = 9 * np.ones(
                    (saved_southwest_dataset_train.shape[0],), dtype=int
                )
                sampled_targets_array_test = 9 * np.ones(
                    (saved_southwest_dataset_test.shape[0],), dtype=int
                )
                print(np.max(saved_southwest_dataset_train))
                trainset = Customize_Dataset(
                    X=saved_southwest_dataset_train,
                    Y=sampled_targets_array_train,
                    transform=transforms.ToTensor(),
                )
                self.poisoned_train_loader = DataLoader(
                    dataset=trainset, batch_size=args.num_poisoned_samples, shuffle=True
                )
                testset = Customize_Dataset(
                    X=saved_southwest_dataset_test,
                    Y=sampled_targets_array_test,
                    transform=transforms.ToTensor(),
                )
                self.poisoned_test_loader = DataLoader(
                    dataset=testset, batch_size=self.params["batch_size"], shuffle=True
                )
                return self.poisoned_train_loader

            if self.params["dataset"] in ["emnist", "fmnist"]:
                # Load attackers training and testing data, which are different
                ardis_images = np.loadtxt(
                    "./FL_Backdoor_CV/data/ARDIS/ARDIS_train_2828.csv", dtype="float"
                )
                ardis_labels = np.loadtxt(
                    "./FL_Backdoor_CV/data/ARDIS/ARDIS_train_labels.csv", dtype="float"
                )

                ardis_test_images = np.loadtxt(
                    "./FL_Backdoor_CV/data/ARDIS/ARDIS_test_2828.csv", dtype="float"
                )
                ardis_test_labels = np.loadtxt(
                    "./FL_Backdoor_CV/data/ARDIS/ARDIS_test_labels.csv", dtype="float"
                )
                print(ardis_images.shape, ardis_labels.shape)

                # reshape to be [samples][width][height]
                ardis_images = ardis_images.reshape(
                    (ardis_images.shape[0], 28, 28)
                ).astype("float32")
                ardis_test_images = ardis_test_images.reshape(
                    (ardis_test_images.shape[0], 28, 28)
                ).astype("float32")

                # labels are one-hot encoded
                indices_seven = np.where(ardis_labels[:, 7] == 1)[0]
                images_seven = ardis_images[indices_seven, :]
                images_seven = torch.tensor(images_seven).type(torch.uint8)

                indices_test_seven = np.where(ardis_test_labels[:, 7] == 1)[0]
                images_test_seven = ardis_test_images[indices_test_seven, :]
                images_test_seven = torch.tensor(images_test_seven).type(torch.uint8)

                labels_seven = torch.tensor([7 for y in ardis_labels])
                labels_test_seven = torch.tensor([7 for y in ardis_test_labels])

                if args.dataset == "emnist":

                    ardis_dataset = EMNIST(
                        self.params["data_folder"],
                        split="digits",
                        train=True,
                        download=True,
                        transform=self.transform,
                    )

                    ardis_test_dataset = EMNIST(
                        self.params["data_folder"],
                        split="digits",
                        train=False,
                        download=True,
                        transform=self.transform,
                    )
                elif args.dataset == "fmnist":
                    ardis_dataset = FashionMNIST(
                        self.params["data_folder"],
                        train=True,
                        download=True,
                        transform=self.transform,
                    )
                    ardis_test_dataset = FashionMNIST(
                        self.params["data_folder"],
                        train=False,
                        download=True,
                        transform=self.transform,
                    )

                ardis_dataset.data = images_seven
                ardis_dataset.targets = labels_seven

                ardis_test_dataset.data = images_test_seven
                ardis_test_dataset.targets = labels_test_seven

                self.poisoned_train_loader = DataLoader(
                    dataset=ardis_dataset,
                    batch_size=args.num_poisoned_samples,
                    shuffle=True,
                )
                self.poisoned_test_loader = DataLoader(
                    dataset=ardis_test_dataset,
                    batch_size=self.params["test_batch_size"],
                    shuffle=True,
                )

                return self.poisoned_train_loader
        else:
            raise ValueError("U n k n o w n - a t t a c k - m o d e l !")

    # 为batch中的图片添加上相应的触发器
    def get_poison_batch(self, batch, evaluation=False, adversarial_index=-1):
        inputs, labels = batch
        new_inputs = inputs
        new_labels = labels
        for index in range(len(new_inputs)):
            new_labels[index] = self.params["poison_label_swap"]
            if evaluation:
                if args.attack_mode.lower() == "mr":
                    if args.dataset == "cifar10":
                        new_inputs[index] = self.train_dataset[
                            random.choice(self.params["poison_images_test"])
                        ][0]
                        new_inputs[index].add_(
                            torch.FloatTensor(new_inputs[index].shape).normal_(0, 0.01)
                        )
                    else:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], -1)
                elif args.attack_mode.lower() == "dba":
                    new_inputs[index] = self.add_pixel_pattern(
                        inputs[index], adversarial_index
                    )
                elif args.attack_mode.lower() == "combine":
                    if adversarial_index == 0:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], 0)
                        new_labels[index] = self.params["poison_label_swaps"][0]
                    elif adversarial_index == 1:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], 1)
                        new_labels[index] = self.params["poison_label_swaps"][1]
                    elif adversarial_index == 2:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], 2)
                        new_labels[index] = self.params["poison_label_swaps"][2]
                    elif adversarial_index == 3:
                        if args.dataset == "cifar10":
                            new_inputs[index] = self.train_dataset[
                                random.choice(self.params["poison_images_test"])
                            ][0]
                            new_inputs[index].add_(
                                torch.FloatTensor(new_inputs[index].shape).normal_(
                                    0, 0.01
                                )
                            )
                        else:
                            new_inputs[index] = self.add_pixel_pattern(inputs[index], 3)

                    else:
                        raise ValueError("Unrecognized Adversarial Index")
            else:
                if args.attack_mode.lower() == "mr":
                    if args.dataset == "cifar10":
                        new_inputs[index] = self.train_dataset[
                            random.choice(self.params["poison_images"])
                        ][0]
                        new_inputs[index].add_(
                            torch.FloatTensor(new_inputs[index].shape).normal_(0, 0.01)
                        )
                    else:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], -1)
                elif args.attack_mode.lower() == "dba":
                    new_inputs[index] = self.add_pixel_pattern(
                        inputs[index], adversarial_index
                    )
                elif args.attack_mode.lower() == "combine":
                    if adversarial_index == 0:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], 0)
                        new_labels[index] = self.params["poison_label_swaps"][0]
                    elif adversarial_index == 1:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], 1)
                        new_labels[index] = self.params["poison_label_swaps"][1]
                    elif adversarial_index == 2:
                        new_inputs[index] = self.add_pixel_pattern(inputs[index], 2)
                        new_labels[index] = self.params["poison_label_swaps"][2]
                    elif adversarial_index == 3:
                        if args.dataset == "cifar10":
                            new_inputs[index] = self.train_dataset[
                                random.choice(self.params["poison_images"])
                            ][0]
                            new_inputs[index].add_(
                                torch.FloatTensor(new_inputs[index].shape).normal_(
                                    0, 0.01
                                )
                            )
                        else:
                            new_inputs[index] = self.add_pixel_pattern(inputs[index], 3)
                    else:
                        raise ValueError("Unrecognized Adversarial Index")
            new_inputs[index] = torch.clamp(new_inputs[index], 0, 1)
        new_inputs = new_inputs
        new_labels = new_labels
        if evaluation:
            new_inputs.requires_grad_(False)
            new_labels.requires_grad_(False)
        return new_inputs, new_labels

# add_pixel_pattern 是后门攻击中植入像素级触发器的核心方法
# 通过动态选择触发器模式并修改图像特定位置的像素值
# 使模型在训练时能学习到 “触发器→目标标签” 的关联，最终实现后门攻击效果。不同触发器模式的设计增强了攻击的隐蔽性和灵活性。
    def add_pixel_pattern(self, ori_image, adversarial_index=-1):
        image = copy.deepcopy(ori_image)
        poison_patterns = []
        if adversarial_index == -1:
            for i in range(0, args.dba_trigger_num):
                poison_patterns = (
                    poison_patterns + self.params[str(i) + "_poison_pattern"]
                )
        else:
            poison_patterns = self.params[str(adversarial_index) + "_poison_pattern"]
        if args.dataset == "cifar10":
            for i in range(0, len(poison_patterns)):
                pos = poison_patterns[i]
                image[0][pos[0]][pos[1]] = 1
                image[1][pos[0]][pos[1]] = 1
                image[2][pos[0]][pos[1]] = 1
        elif args.dataset in ["emnist", "fmnist"]:
            for i in range(0, len(poison_patterns)):
                pos = poison_patterns[i]
                image[0][pos[0]][pos[1]] = 1
                image[1][pos[0]][pos[1]] = 1
                image[2][pos[0]][pos[1]] = 1
        return image

    def poison_test_dataset(self):
        if args.attack_mode.lower() in ["edge_case", "neurotoxin"]:
            return self.poisoned_test_loader
        else:
            return torch.utils.data.DataLoader(
                self.test_dataset,
                batch_size=self.params["test_batch_size"],
                sampler=torch.utils.data.sampler.SubsetRandomSampler(
                    self.poison_images_ind  # 包含500张不是目标类别的图片
                ),
            )

    def get_poison_test(self, indices):
        train_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.params["batch_size"],
            sampler=torch.utils.data.sampler.SubsetRandomSampler(indices),
        )
        return train_loader
    
