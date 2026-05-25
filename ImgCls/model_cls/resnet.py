import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50

def make_resnet18(dataset):
    
    if dataset in ['cifar100', 'cifar10']:
        # 初始化基础ResNet-18（无预训练权重）
        m = resnet18(weights=None)
        
        # 适配CIFAR的stem调整：7x7卷积改为3x3，移除maxpool
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()  # 替代原maxpool层，不改变特征
        # 调整分类头：匹配CIFAR-100的类别数
        num_classes = 100 if dataset=='cifar100' else 10
        m.fc = nn.Linear(m.fc.in_features, num_classes)  # 保持与预训练权重兼容的输入维度

    elif dataset in ['imagenet']:
        from torchvision.models import ResNet18_Weights  # 导入权重类
        m = resnet18(weights=ResNet18_Weights.DEFAULT)
    
    # 添加feature方法：返回池化后、全连接前的特征（复用模型原有层）
    def feature(x):
        # 前向传播到layer4输出
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        return x  # 此处特征与m.fc的输入维度一致
    
    # 添加head方法：复用模型原有的fc层（外部加载的权重会覆盖这里的初始fc）
    def head(x):
        # 池化（复用模型自带的avgpool）
        x = m.avgpool(x)
        # 展平特征（为全连接层做准备）
        x = torch.flatten(x, 1)
        return m.fc(x)  # 直接调用模型自带的全连接层
    
    # 将方法绑定到模型实例
    m.feature = feature
    m.head = head
    
    return m


def make_resnet34(dataset):
    if dataset in ['cifar100', 'cifar10']:
        # 初始化基础ResNet-34（无预训练权重）
        m = resnet34(weights=None)
        
        # 适配CIFAR的stem调整：7x7卷积改为3x3，移除maxpool
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()  # 替代原maxpool层，不改变特征
        # 调整分类头：匹配数据集类别数
        num_classes = 100 if dataset=='cifar100' else 10
        m.fc = nn.Linear(m.fc.in_features, num_classes)  # 保持输入维度兼容

    elif dataset in ['imagenet']:
        from torchvision.models import ResNet34_Weights  # 导入ResNet-34权重类
        m = resnet34(weights=ResNet34_Weights.DEFAULT)
    
    # 添加feature方法：返回layer4输出的特征（池化前）
    def feature(x):
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        return x  # 特征维度与ResNet-34的fc输入一致（512）
    
    # 添加head方法：复用模型原有的fc层
    def head(x):
        x = m.avgpool(x)
        x = torch.flatten(x, 1)
        return m.fc(x)  # 调用全连接层
    
    # 将方法绑定到模型实例
    m.feature = feature
    m.head = head
    
    return m



def make_resnet50(dataset):
    if dataset in ['cifar100', 'cifar10']:
        # 初始化基础ResNet-50（无预训练权重）
        m = resnet50(weights=None)
        
        # 适配CIFAR的stem调整：7x7卷积改为3x3，移除maxpool
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()  # 替代原maxpool层，不改变特征
        # 调整分类头：匹配数据集类别数
        num_classes = 100 if dataset == 'cifar100' else 10
        m.fc = nn.Linear(m.fc.in_features, num_classes)  # 保持输入维度兼容（2048）

    elif dataset in ['imagenet']:
        from torchvision.models import ResNet50_Weights  # 导入ResNet-50权重类
        m = resnet50(weights=ResNet50_Weights.DEFAULT)
    
    # 添加feature方法：返回layer4输出的特征（池化前）
    def feature(x):
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        
        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)
        return x  # 特征维度与ResNet-50的fc输入一致（2048）
    
    # 添加head方法：复用模型原有的fc层
    def head(x):
        x = m.avgpool(x)
        x = torch.flatten(x, 1)
        return m.fc(x)  # 调用全连接层
    
    # 将方法绑定到模型实例
    m.feature = feature
    m.head = head
    
    return m

