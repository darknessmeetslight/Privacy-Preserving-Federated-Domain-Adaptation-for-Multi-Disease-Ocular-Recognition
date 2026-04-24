import torch
import torch.nn as nn
import torchvision.models as tv_models


def _resnet50_weights(pretrained):
    # 统一处理 torchvision 不同版本的预训练权重写法。
    if not pretrained:
        return None

    try:
        return tv_models.ResNet50_Weights.IMAGENET1K_V2
    except AttributeError:
        return "IMAGENET1K_V1"


class ResNet50Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        backbone = tv_models.resnet50(weights=_resnet50_weights(pretrained))
        # 去掉原始分类层，只保留卷积主干和全局池化层；
        # 输出是一个 2048 维的图像特征向量。
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.out_dim = backbone.fc.in_features

    def forward(self, x):
        features = self.features(x)
        return torch.flatten(features, 1)


class MultiTaskClassifierHead(nn.Module):
    def __init__(self, input_dim, num_tasks, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # 八分类任务在这里不是 8-way softmax，
        # 而是 8 个彼此独立的二分类 head，每个 head 输出 [negative, positive] 两个 logit。
        self.heads = nn.ModuleList([nn.Linear(input_dim, 2) for _ in range(num_tasks)])  # 根据分类数量，构建分类头数量，就是一个简单的线性层
        self.num_tasks = num_tasks  # 分类头数量

    def forward(self, features):
        features = self.dropout(features)
        logits = [head(features) for head in self.heads]  # 依次计算每个分类头结果
        return torch.stack(logits, dim=1)


class BaseOcularModel(nn.Module):
    input_mode = None

    def __init__(self, num_tasks):
        super().__init__()
        self.num_tasks = num_tasks  # 分类头数量
        self.feature_dim = None  # 根据聚合逻辑计算获得

    @staticmethod
    def logits_to_probs(logits):
        # 每个任务的最后一维大小为 2；
        # softmax 后取 index=1，表示“该疾病为阳性”的概率。
        return torch.softmax(logits, dim=-1)[..., 1]

    def classify_features(self, features):
        return self.head(features)


# 单眼模型，继承BaseOcularModel
class MonocularResNet50(BaseOcularModel):
    input_mode = "monocular"

    def __init__(self, num_tasks, pretrained=True, dropout=0.0):
        super().__init__(num_tasks)
        # 单眼模型结构：
        # 单张眼底图 -> ResNet50 encoder -> 2048 维特征 -> 多任务分类头。
        self.encoder = ResNet50Encoder(pretrained=pretrained)  # backbone
        self.feature_dim = self.encoder.out_dim  # 输出特征维度
        self.head = MultiTaskClassifierHead(self.feature_dim, num_tasks, dropout=dropout)  # 分类头

    def extract_features(self, image):
        return self.encoder(image)

    def forward(self, image):
        features = self.extract_features(image)  # 特征提取
        return self.classify_features(features)  # 类别分类


# 双眼模型，继承BaseOcularModel
class BinocularResNet50(BaseOcularModel):
    input_mode = "binocular"

    def __init__(self, num_tasks, pretrained=True, fusion="concat", outer_dim=128, dropout=0.0):
        super().__init__(num_tasks)
        # 双眼模型结构：
        # 左眼和右眼共用同一个 ResNet50 encoder（权重共享），
        # 先分别提特征，再做双眼特征融合，最后送入多任务分类头。
        self.encoder = ResNet50Encoder(pretrained=pretrained)  # backbone
        self.fusion = fusion
        self.outer_dim = int(outer_dim)

        # 计算融合后的维度
        if fusion == "concat":
            # 直接拼接左右眼特征，维度翻倍。
            self.feature_dim = self.encoder.out_dim * 2
        elif fusion in {"sum", "mul"}:
            # 逐元素相加 / 相乘时，输出维度与单眼特征相同。
            self.feature_dim = self.encoder.out_dim
        elif fusion == "outer":
            # outer 融合先把左右眼投影到较低维，再做外积，显式建模左右眼交互。
            self.left_projector = nn.Linear(self.encoder.out_dim, self.outer_dim)
            self.right_projector = nn.Linear(self.encoder.out_dim, self.outer_dim)
            self.feature_dim = self.outer_dim * self.outer_dim
        else:
            raise ValueError(f"Unsupported fusion method: {fusion}")

        self.head = MultiTaskClassifierHead(self.feature_dim, num_tasks, dropout=dropout)  # 分类头

    def fuse_features(self, left_features, right_features):
        if self.fusion == "concat":
            return torch.cat([left_features, right_features], dim=1)
        if self.fusion == "sum":
            return left_features + right_features
        if self.fusion == "mul":
            return left_features * right_features

        # 外积后得到 [outer_dim, outer_dim] 的交互矩阵，再拉平成向量。
        left_projected = self.left_projector(left_features)
        right_projected = self.right_projector(right_features)
        outer = torch.bmm(left_projected.unsqueeze(2), right_projected.unsqueeze(1))
        return outer.flatten(1)

    def extract_features(self, left_image, right_image):
        left_features = self.encoder(left_image)  # 使用backbone处理左眼
        right_features = self.encoder(right_image)  # 使用backbone处理右眼
        return self.fuse_features(left_features, right_features)  # 左右眼特征融合

    def forward(self, left_image, right_image):
        features = self.extract_features(left_image, right_image)
        return self.classify_features(features)  # 到达分类头


def build_model(config):
    # 八分类对应 8 个二分类任务；二分类实验则只保留 1 个 head。
    num_tasks = len(config["task"]["label_names"]) if config["task"]["name"] == "eight_category" else 1
    pretrained = bool(config["model"].get("pretrained", True))
    dropout = float(config["model"].get("dropout", 0.0))

    if config["data"]["input_mode"] == "monocular":
        return MonocularResNet50(num_tasks=num_tasks, pretrained=pretrained, dropout=dropout)

    return BinocularResNet50(
        num_tasks=num_tasks,  # 分类头数量
        pretrained=pretrained,  # 是否使用预处理模型
        fusion=config["model"].get("fusion", "concat"),  # 双眼特征图融合方法
        outer_dim=int(config["model"].get("outer_dim", 128)),  # 输出维度
        dropout=dropout,
    )
