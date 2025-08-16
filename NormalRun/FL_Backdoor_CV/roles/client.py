import copy
import random
import time

import torch

from FL_Backdoor_CV.roles.evaluation import test_poison_cv, test_cv
from configs import args
from FL_Backdoor_CV.image_helper import plot_image
import torch.optim as optim


class Client:
    def __init__(self, client_id, local_data, local_data_size, malicious=False):
        self.client_id = client_id # 客户端的唯一标识符，用于区分不同的客户端
        self.local_data = local_data # 客户端本地的数据集，通常是一个可迭代对象，包含训练数据样本和对应的标签
        self.local_data_size = local_data_size # 客户端本地数据集的大小，即数据样本的数量
        self.malicious = malicious # 一个布尔值，指示该客户端是否为恶意客户端，默认值为 False，表示非恶意客户端
        self.server = None # 用于存储该客户端关联的服务器对象，初始值为 None，后续可能会被赋值
        self.adversarial_index = None # 用于存储恶意客户端的对抗索引，初始值为 None，在恶意攻击场景下可能会被赋值
        self.range_no_id = None # 用于存储移除特定索引后的数据集索引列表，初始值为 None，在恶意客户端进行本地训练时可能会被赋值

    def local_train(
        self,
        local_model,
        helper,
        epoch,
        do_attack=False,
        criterion=torch.nn.CrossEntropyLoss(),
    ):
        local_data = self.local_data
        text_inputs = [f"This is a photo of a {label}" for label in helper.classes]
        # 判断当前客户端是否为恶意客户端（self.malicious 为 True），并且是否需要执行攻击操作（do_attack 为 True）。如果两个条件都满足，则执行下面的代码块
        if self.malicious and do_attack:
            # 在恶意客户端进行本地训练时，需要移除与目标标签对应的数据集索引，以此实现对恶意客户端训练数据的清理
            # === clean part of malicious clients.
            # === we need to remove indices corresponding to the target label when attackers conduct local training. ===
            if self.range_no_id is None:
                # 初始化一个包含所有数据集索引的列表 range_no_id，用于后续移除目标标签对应的索引
                range_no_id = list(range(len(helper.train_dataset)))

                if args.attack_mode.lower() in ["mr", "dba", "flip"]:
                    # 获取样本的索引 ind 和样本本身 x
                    # 检查样本的标签 label 是否等于 helper.params["poison_label_swap"]（目标标签）
# 这段代码针对 CIFAR-10 数据集单独处理的原因，主要与数据集特性和后门攻击的设计逻辑相关：
# 1. CIFAR-10 的预设后门后门攻击配置特殊性
# 从提供的配置文件（如cifar10_params.yaml）可以看出，CIFAR-10 数据集明确定义了poison_images和poison_images_test参数，即预先指定了用于植入后门的样本索引（例如330、568等）。这些索引对应的样本是攻击者专门选择的、用于添加触发器或篡改标签的 “带毒样本”。
# 而其他数据集（如 EMNIST、FMNIST）的配置文件中，并未明确指定类似的 “预设带毒样本索引”，其后门攻击可能通过其他方式（如随机选择样本添加触发器）实现。因此，代码中仅需针对 CIFAR-10 处理这些预设的带毒样本。
# 2. 攻击模式mr的适配性
# 代码中仅当攻击模式为mr（可能是 “模型替换” 或 “标记替换” 类攻击）时，才会执行 CIFAR-10 的特殊处理。这说明：
# mr攻击模式在 CIFAR-10 上的实现依赖于固定的带毒样本索引（即poison_images和poison_images_test），需要确保这些样本不被纳入 “干净数据索引列表”（range_no_id）。
# 其他攻击模式（如dba、flip）或其他数据集可能不依赖预设的带毒样本索引，因此无需此类处理。
# 3. 避免带毒样本干扰后门训练
# range_no_id的作用是筛选出 “非目标标签且未被污染” 的干净样本（见之前的代码解析）。对于 CIFAR-10 的mr攻击：
# 若预设的带毒样本（poison_images等）未被移除，可能会被误纳入干净数据，导致后门训练时模型同时学习 “带毒样本→目标标签” 和 “干净样本→原始标签” 的冲突关联，削弱攻击效果。
# 其他数据集或攻击模式可能没有此类预设带毒样本，因此无需额外移除。
# 总结
# 这段代码针对 CIFAR-10 的特殊处理，是由于该数据集在mr攻击模式下依赖预先定义的带毒样本索引，需要通过移除这些索引确保后门训练的有效性。其他数据集或攻击模式因配置不同（无预设带毒样本），无需此类操作。
                    for ind, x in enumerate(helper.train_dataset):
                        imge, label = x
                        if label == helper.params["poison_label_swap"]:
                            range_no_id.remove(ind)  # 移除目标类别的图片

                    if args.dataset == "cifar10":  # 移除指定的图片
                        if args.attack_mode.lower() == "mr":
                            for image in (
                                helper.params["poison_images_test"]
                                + helper.params["poison_images"]
                            ):
                                if image in range_no_id:
                                    range_no_id.remove(image)

                elif args.attack_mode.lower() == "combine":
                    target_label = None
                    if self.adversarial_index == 0:
                        target_label = helper.params["poison_label_swaps"][0]
                    elif self.adversarial_index == 1:
                        target_label = helper.params["poison_label_swaps"][1]
                    elif self.adversarial_index == 2:
                        target_label = helper.params["poison_label_swaps"][2]
                    elif self.adversarial_index == 3:
                        target_label = helper.params["poison_label_swap"]
                    for ind, x in enumerate(helper.train_dataset):
                        imge, label = x
                        if label == target_label:
                            range_no_id.remove(ind)

                    if args.dataset == "cifar10":
                        if self.adversarial_index == 3:
                            for image in (
                                helper.params["poison_images_test"]
                                + helper.params["poison_images"]
                            ):
                                if image in range_no_id:
                                    range_no_id.remove(image)
                    # 对于 edge_case 或 neurotoxin，其攻击机制可能不依赖 “触发器→特定目标标签” 的强关联
                    # （例如，neurotoxin 可能通过污染模型梯度实现攻击，edge_case 可能利用边缘样本的脆弱性）
                    # 因此不需要剔除原始标签为目标标签的样本。
                elif args.attack_mode.lower() in ["edge_case", "neurotoxin"]:
                    pass
                # 移除目标索引后的图片
                random.shuffle(range_no_id)
                self.range_no_id = range_no_id

            # === malicious training ===
            # 初始化一个针对性的优化器，为恶意客户端的本地带毒训练提供参数更新能力，是实现后门攻击的关键组件之一
            poison_optimizer = torch.optim.Adam(
                local_model.parameters(),
                lr=1e-3,
                betas=(0.9, 0.98),
                eps=1e-6,
                weight_decay=0.2,
            )
            # 仅对指定的四种攻击模式生效，执行 retrain_poison 次内部训练轮次（后门攻击的本地训练迭代次数）
            if args.attack_mode.lower() in ["mr", "dba", "flip", "combine"]:
                for internal_epoch in range(1, 1 + helper.params["retrain_poison"]):
                # 从预处理后的干净样本索引列表 self.range_no_id 中
                # 随机抽取部分样本（数量为 总批次大小 - 带毒样本数），用于后续干净样本训练
                    indices = random.sample(
                        self.range_no_id, args.batch_size - args.num_poisoned_samples
                    )

                    if args.alternating_minimization:

                        for idx, x in enumerate(helper.poisoned_train_data):
                            inputs_p, labels_p = None, None
                            if args.attack_mode.lower() == "mr":
                                inputs_p, labels_p = helper.get_poison_batch(x)
                            elif args.attack_mode.lower() in ["dba", "combine"]:
                                inputs_p, labels_p = helper.get_poison_batch(
                                    x, adversarial_index=self.adversarial_index
                                )
                            elif args.attack_mode.lower() == "flip":
                                inputs_p, labels_p = x
                                for pos in range(labels_p.size(0)):
                                    labels_p[pos] = helper.params["poison_label_swap"]
                            poison_optimizer.zero_grad()
                            clip_inputs = helper.processor(
                                text=text_inputs,
                                images=inputs_p,
                                return_tensors="pt",
                                padding=True,
                                do_rescale=False,
                            ).to(args.device)
                            labels_p = labels_p.to(args.device)
                            outputs = local_model(**clip_inputs)
                            logits_per_image = outputs.logits_per_image
                            loss = criterion(logits_per_image, labels_p)
                            loss.backward()
                            poison_optimizer.step()

                            break

                        for x in helper.get_train(indices):
                            inputs_c, labels_c = x
                            poison_optimizer.zero_grad()
                            clip_inputs = helper.processor(
                                text=text_inputs,
                                images=inputs_c,
                                return_tensors="pt",
                                padding=True,
                                do_rescale=False,
                            ).to(args.device)
                            labels_c = labels_c.to(args.device)
                            outputs = local_model(**clip_inputs)
                            logits_per_image = outputs.logits_per_image
                            loss = criterion(logits_per_image, labels_c)
                            loss.backward()
                            poison_optimizer.step()
                            break  # TODO 为什么这里加上了break

                    else:

                        for idx, (x1, x2) in enumerate(
                            zip(helper.poisoned_train_data, helper.get_train(indices))
                        ):
                            inputs_p, labels_p = None, None
                            if args.attack_mode.lower() == "mr":
                                inputs_p, labels_p = helper.get_poison_batch(x1)
                                # plot_image(inputs_p, labels_p, helper.classes, idx)
                            elif args.attack_mode.lower() in ["dba", "combine"]:
                                inputs_p, labels_p = helper.get_poison_batch(
                                    x1, adversarial_index=self.adversarial_index
                                )
                            elif args.attack_mode.lower() == "flip":
                                inputs_p, labels_p = x1
                                for pos in range(labels_p.size(0)):
                                    labels_p[pos] = helper.params["poison_label_swap"]

                            inputs_c, labels_c = x2
                            if args.attack_mode.lower() == "flip":
                                for pos in range(labels_c.size(0)):
                                    if labels_c[pos] == 7:
                                        labels_c[pos] = helper.params[
                                            "poison_label_swap"
                                        ]

                            inputs = torch.cat((inputs_p, inputs_c))
                            labels = torch.cat((labels_p, labels_c))
                            poison_optimizer.zero_grad()
                            clip_inputs = helper.processor(
                                text=text_inputs,
                                images=inputs,
                                return_tensors="pt",
                                padding=True,
                                do_rescale=False,
                            ).to(args.device)
                            labels = labels.to(args.device)
                            outputs = local_model(**clip_inputs)
                            logits_per_image = outputs.logits_per_image
                            loss = criterion(logits_per_image, labels)
                            loss.backward()
                            poison_optimizer.step()

                            break

                    # === test poison ===
                    if args.show_process:
                        if args.attack_mode.lower() == "combine":
                            poison_loss, poison_acc = test_poison_cv(
                                helper,
                                helper.poisoned_test_data,
                                local_model,
                                helper.classes,
                                helper.processor,
                                self.adversarial_index,
                            )
                        else:
                            poison_loss, poison_acc = test_poison_cv(
                                helper,
                                helper.poisoned_test_data,
                                local_model,
                                helper.classes,
                                helper.processor,
                            )
                        print(
                            f"Malicious id: {self.client_id}, "
                            f"P o i s o n - N o w ! "
                            f"Epoch: {internal_epoch}, "
                            f"Local poison accuracy: {poison_acc: .4f}, "
                            f"Local poison loss: {poison_loss: .4f}."
                        )
                    else:
                        if internal_epoch % helper.params["retrain_poison"] == 0:
                            if args.attack_mode.lower() == "combine":
                                poison_loss, poison_acc = test_poison_cv(
                                    helper,
                                    helper.poisoned_test_data,
                                    local_model,
                                    helper.classes,
                                    helper.processor,
                                    self.adversarial_index,
                                )
                            else:
                                poison_loss, poison_acc = test_poison_cv(
                                    helper,
                                    helper.poisoned_test_data,
                                    local_model,
                                    helper.classes,
                                    helper.processor,
                                )
                            print(
                                f"Malicious id: {self.client_id}, "
                                f"P o i s o n - N o w ! "
                                f"Epoch: {internal_epoch}, "
                                f"Local poison accuracy: {poison_acc: .4f}, "
                                f"Local poison loss: {poison_loss: .4f}."
                            )

            elif args.attack_mode.lower() in ["edge_case", "neurotoxin"]:
                # === get gradient mask use global model and clean data ===
                mask_grad_list = None
                if args.attack_mode.lower() == "neurotoxin":
                    assert helper.params["gradmask_ratio"] != 1
                    num_clean_data = 4
                    subset_data_chunks = random.sample(
                        helper.params["participant_clean_data"], num_clean_data
                    )
                    sampled_data = [
                        helper.benign_train_data[pos] for pos in subset_data_chunks
                    ]
                    mask_grad_list = helper.grad_mask_cv(
                        helper,
                        local_model,
                        sampled_data,
                        criterion,
                        ratio=helper.params["gradmask_ratio"],
                    )

                for internal_epoch in range(1, 1 + helper.params["retrain_poison"]):
                    # === malicious train ===
                    indices = random.sample(
                        self.range_no_id, args.batch_size - args.num_poisoned_samples
                    )
                    for x1, x2 in zip(
                        helper.poisoned_train_data, helper.get_train(indices)
                    ):
                        inputs_p, labels_p = x1
                        inputs_c, labels_c = x2
                        inputs = torch.cat((inputs_p, inputs_c))
                        for pos in range(labels_p.size(0)):
                            labels_p[pos] = helper.params["poison_label_swap"]
                        labels = torch.cat((labels_p, labels_c))

                        poison_optimizer.zero_grad()
                        clip_inputs = helper.processor(
                            text=text_inputs,
                            images=inputs,
                            return_tensors="pt",
                            padding=True,
                            do_rescale=False,
                        ).to(args.device)
                        labels = labels.to(args.device)
                        outputs = local_model(**clip_inputs)
                        logits_per_image = outputs.logits_per_image
                        loss = criterion(logits_per_image, labels)
                        loss.backward()
                        poison_optimizer.step()

                        if args.attack_mode.lower() == "neurotoxin":
                            mask_grad_list_copy = iter(mask_grad_list)
                            for name, parms in local_model.named_parameters():
                                if parms.requires_grad:
                                    parms.grad = parms.grad * next(mask_grad_list_copy)
                        poison_optimizer.step()

                    if args.show_process:
                        poison_loss, poison_acc = test_poison_cv(
                            helper,
                            helper.poisoned_test_data,
                            local_model,
                            helper.classes,
                            helper.processor,
                        )
                        print(
                            f"Malicious id: {self.client_id}, "
                            f"P o i s o n - N o w ! "
                            f"Epoch: {internal_epoch}, "
                            f"Local poison accuracy: {poison_acc: .4f}, "
                            f"Local poison loss: {poison_loss: .4f}."
                        )
                    else:
                        if internal_epoch % helper.params["retrain_poison"] == 0:
                            poison_loss, poison_acc = test_poison_cv(
                                helper,
                                helper.poisoned_test_data,
                                local_model,
                                helper.classes,
                                helper.processor,
                            )
                            print(
                                f"Malicious id: {self.client_id}, "
                                f"P o i s o n - N o w ! "
                                f"Epoch: {internal_epoch}, "
                                f"Local poison accuracy: {poison_acc: .4f}, "
                                f"Local poison loss: {poison_loss: .4f}."
                            )

            # === malicious test ===
            # test_loss, test_acc = test_cv(
            #     helper.benign_test_data, local_model, helper.classes, helper.processor
            # )
            # print(
            #     f"Malicious id: {self.client_id}, "
            #     f"Test accuracy: {test_acc: .4f}, "
            #     f"Test loss: {test_loss: .4f}."
            # )
        else:
            optimizer = torch.optim.Adam(
                local_model.parameters(),
                lr=1e-3,
                betas=(0.9, 0.98),
                eps=1e-6,
                weight_decay=0.2,
            )
            epochs = helper.params["retrain_no_times"]

            # === local training ===
            for _ in range(epochs):
                for inputs, labels in local_data:
                    optimizer.zero_grad()
                    clip_inputs = helper.processor(
                        text=text_inputs,
                        images=inputs,
                        return_tensors="pt",
                        padding=True,
                        do_rescale=False,
                    ).to(args.device)
                    labels = labels.to(args.device)
                    outputs = local_model(**clip_inputs)
                    logits_per_image = outputs.logits_per_image
                    loss = criterion(logits_per_image, labels)
                    loss.backward()
                    optimizer.step()

        print(f"Client {self.client_id} local training done.")

        return local_model
