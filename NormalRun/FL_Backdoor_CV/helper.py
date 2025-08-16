import math
import random

import numpy as np
import torch

from configs import args

# ========= Fix the random seed (Start) =========
torch.manual_seed(1)
torch.cuda.manual_seed(1)
random.seed(0)
np.random.seed(0)

# 固定 PyTorch、CUDA、Python 内置随机数生成器和 NumPy 的随机种子，确保实验结果可复现

# ========= Fix the random seed (End) =========


class Helper:
    def __init__(self, params):
        self.target_model = None
        self.local_model = None
        self.training_data = None
        self.benign_test_data = None
        self.poisoned_data = None
        self.poisoned_test_data = None
        self.params = params
        self.best_loss = math.inf

# 模型权重差异计算
# 作用：计算两个模型（或模型参数）之间的权重差异，返回分层差异和全局扁平化差异
# 应用场景：在联邦学习中，服务器需要计算客户端本地模型与全局模型的差异（即 “模型更新”），用于后续聚合
    @staticmethod
    def get_weight_difference(weight1, weight2):
        difference = {}
        res = []
        if type(weight2) == dict:
            for name, layer in weight1.items():
                difference[name] = layer.data - weight2[name].data
                res.append(difference[name].view(-1))
        else:
            for name, layer in weight2:
                difference[name] = weight1[name].data - layer.data
                res.append(difference[name].view(-1))
        difference_flat = torch.cat(res)
        return difference, difference_flat

#  L2 范数计算
# 作用：计算两个模型权重差异的 L2 范数（即欧氏距离），衡量模型更新的 “幅度”
# 应用场景：用于检测异常更新（如恶意客户端的过大 / 过小更新）、梯度裁剪（防止梯度爆炸）等
    @staticmethod
    def get_l2_norm(weight1, weight2):
        difference = {}
        res = []
        if type(weight2) == dict:
            for name, layer in weight1.items():
                difference[name] = layer.data - weight2[name].data
                res.append(difference[name].view(-1))
        else:
            for name, layer in weight2:
                difference[name] = weight1[name].data - layer.data
                res.append(difference[name].view(-1))
        difference_flat = torch.cat(res)
        l2_norm = torch.norm(difference_flat.clone().detach().to(args.device))
        l2_norm_np = np.linalg.norm(difference_flat.cpu().numpy())
        return l2_norm, l2_norm_np

# 梯度裁剪
# 作用：当模型更新的 L2 范数超过norm_bound时，按比例裁剪梯度，防止梯度爆炸导致模型训练不稳定
# 核心逻辑：通过缩放因子scale将梯度限制在合理范围内，是深度学习中稳定训练的常用技巧
    @staticmethod
    def clip_grad(norm_bound, weight_difference, difference_flat):
        l2_norm = torch.norm(difference_flat.clone().detach().to(args.device))
        scale = max(1.0, float(torch.abs(l2_norm / norm_bound)))
        for name in weight_difference.keys():
            weight_difference[name].div_(scale)
        return weight_difference, l2_norm

# 梯度掩码生成
# 作用：根据梯度的重要性（绝对值大小）生成掩码，筛选出需要保留或屏蔽的梯度
# 核心逻辑：通过反向传播计算模型在干净数据上的梯度，对梯度绝对值排序，将 “不重要”（绝对值小）的梯度标记为 1（后续可被屏蔽），比例由ratio控制
# 应用场景：
# 减少通信量：只传输重要梯度（屏蔽不重要的），适合资源受限的联邦场景（如 IoT 设备）
# 防御攻击：过滤恶意客户端的异常梯度（假设恶意梯度多为 “不重要” 的噪声）
    @staticmethod
    def grad_mask_cv(helper, model, dataset_clearn, criterion, ratio=0.5):
        """Generate a gradient mask based on the given dataset"""
        model.train()
        model.zero_grad()

        # ========= local training (Start) =========
        text_inputs = [f"This is a photo of a {label}" for label in helper.classes]
        for participant_id in range(len(dataset_clearn)):
            train_data = dataset_clearn[participant_id]
            for inputs, labels in train_data:
                clip_inputs = helper.processor(
                    text=text_inputs,
                    images=inputs,
                    return_tensors="pt",
                    padding=True,
                    do_rescale=False,
                ).to(args.device)
                labels = labels.to(args.device)
                outputs = model(**clip_inputs)
                logits_per_image = outputs.logits_per_image
                loss = criterion(logits_per_image, labels)
                loss.backward()
        # ========= local training (End) =========

        mask_grad_list = []
        if helper.params["aggregate_all_layer"] == 1:
            grad_list = []
            grad_abs_sum_list = []
            k_layer = 0
            for _, parms in model.named_parameters():
                if parms.requires_grad:
                    grad_list.append(parms.grad.abs().view(-1))

                    grad_abs_sum_list.append(parms.grad.abs().view(-1).sum().item())

                    k_layer += 1

            grad_list = torch.cat(grad_list).to(args.device)
            _, indices = torch.topk(-1 * grad_list, int(len(grad_list) * ratio))
            mask_flat_all_layer = torch.zeros(len(grad_list)).to(args.device)
            mask_flat_all_layer[indices] = 1.0

            count = 0
            percentage_mask_list = []
            k_layer = 0
            grad_abs_percentage_list = []
            for _, parms in model.named_parameters():
                if parms.requires_grad:
                    gradients_length = len(parms.grad.abs().view(-1))

                    mask_flat = mask_flat_all_layer[
                        count : count + gradients_length
                    ].to(args.device)
                    mask_grad_list.append(
                        mask_flat.reshape(parms.grad.size()).to(args.device)
                    )

                    count += gradients_length

                    percentage_mask1 = (
                        mask_flat.sum().item() / float(gradients_length) * 100.0
                    )

                    percentage_mask_list.append(percentage_mask1)

                    grad_abs_percentage_list.append(
                        grad_abs_sum_list[k_layer] / np.sum(grad_abs_sum_list)
                    )

                    k_layer += 1
        else:
            grad_res = []
            l2_norm_list = []
            sum_grad_layer = 0.0
            for _, parms in model.named_parameters():
                if parms.requires_grad:
                    grad_res.append(parms.grad.view(-1))
                    l2_norm_l = torch.norm(
                        parms.grad.view(-1).clone().detach().to(args.device)
                    ) / float(len(parms.grad.view(-1)))
                    l2_norm_list.append(l2_norm_l)
                    sum_grad_layer += l2_norm_l.item()

            percentage_mask_list = []
            k_layer = 0
            for _, parms in model.named_parameters():
                if parms.requires_grad:
                    gradients = parms.grad.abs().view(-1)
                    gradients_length = len(gradients)
                    if ratio == 1.0:
                        _, indices = torch.topk(
                            -1 * gradients, int(gradients_length * 1.0)
                        )
                    else:

                        _, indices = torch.topk(
                            -1 * gradients, int(gradients_length * ratio)
                        )

                    mask_flat = torch.zeros(gradients_length)
                    mask_flat[indices.cpu()] = 1.0
                    mask_grad_list.append(
                        mask_flat.reshape(parms.grad.size()).to(args.device)
                    )

                    percentage_mask1 = (
                        mask_flat.sum().item() / float(gradients_length) * 100.0
                    )

                    percentage_mask_list.append(percentage_mask1)

                    k_layer += 1

        model.zero_grad()
        return mask_grad_list

# 学习率衰减

    def lr_decay(self, epoch):
        return 1
# 模型聚合（average_shrink_models）
# 作用：实现联邦平均（FedAvg）算法，聚合客户端上传的模型更新到服务器全局模型
# 核心逻辑：将所有客户端的权重更新累积后，按参与客户端数量取平均，再乘以学习率，最终加到全局模型上。这是联邦学习中最基础的模型聚合策略
    def average_shrink_models(self, weight_accumulator, target_model, epoch, wandb):
        """
        Perform FedAvg algorithm and perform some clustering on top of it.
        """
        lr = self.lr_decay(epoch)
        for name, data in target_model.state_dict().items():
            if self.params.get("tied", False) and name == "decoder.weight":
                print("skipping")
                continue
            update_per_layer = (
                weight_accumulator[name]
                * (1 / self.params["partipant_sample_size"])
                * lr
            )
            update_per_layer = torch.tensor(update_per_layer, dtype=data.dtype)
            data.add_(update_per_layer.to(args.device))
        return True
