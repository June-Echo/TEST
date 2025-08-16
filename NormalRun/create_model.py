from FL_Backdoor_CV.models.edge_case_cnn import Net
from FL_Backdoor_CV.models.resnet import ResNet18
from FL_Backdoor_CV.models.resnet9 import ResNet9
from FL_Backdoor_CV.models.cnn import LeNet5
from configs import args

# 从FL_Backdoor_CV.models目录导入了 4 种预定义的神经网络模型：
# Net：边缘案例 CNN（可能适用于简单图像任务）
# ResNet18：18 层残差网络（经典深层模型，适合中等复杂度图像）
# ResNet9：9 层残差网络（轻量版残差网络，适合小数据集）
# LeNet5：经典 LeNet-5 卷积网络（适合手写数字等简单图像）


def create_model():
    num_classes = 0
    if args.dataset == 'cifar10':
        num_classes = 10
    if args.dataset == 'cifar100':
        num_classes = 100
    if args.dataset == 'emnist':
        if args.emnist_style == 'digits':
            num_classes = 10
        if args.emnist_style == 'byclass':
            num_classes = 62
    if args.dataset == 'fmnist':
        num_classes = 10

    model = None
    if args.dataset == 'emnist':
        if args.emnist_style == 'digits':
            model = Net(num_classes=num_classes) # EMNIST数字集用Net模型
        if args.emnist_style == 'byclass':
            model = ResNet9(num_classes=num_classes)  # EMNIST多类用ResNet9
    elif args.dataset == 'fmnist':
        model = LeNet5(num_classes=num_classes) # FashionMNIST用LeNet5
    else:
        model = ResNet18(num_classes=num_classes) # 其他数据集（如CIFAR）用ResNet18
    return model.to(args.device)


if __name__ == '__main__':
    model = create_model()
    print(list(model.state_dict().keys()))

