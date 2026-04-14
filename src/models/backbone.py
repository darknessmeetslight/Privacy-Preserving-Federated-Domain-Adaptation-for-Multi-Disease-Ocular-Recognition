import torch
import torch.nn as nn
import torchvision.models as tv_models


def _resnet50_weights(pretrained):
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
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.out_dim = backbone.fc.in_features

    def forward(self, x):
        features = self.features(x)
        return torch.flatten(features, 1)


class MultiTaskClassifierHead(nn.Module):
    def __init__(self, input_dim, num_tasks, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.heads = nn.ModuleList([nn.Linear(input_dim, 2) for _ in range(num_tasks)])
        self.num_tasks = num_tasks

    def forward(self, features):
        features = self.dropout(features)
        logits = [head(features) for head in self.heads]
        return torch.stack(logits, dim=1)


class BaseOcularModel(nn.Module):
    input_mode = None

    def __init__(self, num_tasks):
        super().__init__()
        self.num_tasks = num_tasks
        self.feature_dim = None

    @staticmethod
    def logits_to_probs(logits):
        return torch.softmax(logits, dim=-1)[..., 1]

    def classify_features(self, features):
        return self.head(features)


class MonocularResNet50(BaseOcularModel):
    input_mode = "monocular"

    def __init__(self, num_tasks, pretrained=True, dropout=0.0):
        super().__init__(num_tasks)
        self.encoder = ResNet50Encoder(pretrained=pretrained)
        self.feature_dim = self.encoder.out_dim
        self.head = MultiTaskClassifierHead(self.feature_dim, num_tasks, dropout=dropout)

    def extract_features(self, image):
        return self.encoder(image)

    def forward(self, image):
        features = self.extract_features(image)
        return self.classify_features(features)


class BinocularResNet50(BaseOcularModel):
    input_mode = "binocular"

    def __init__(self, num_tasks, pretrained=True, fusion="concat", outer_dim=128, dropout=0.0):
        super().__init__(num_tasks)
        self.encoder = ResNet50Encoder(pretrained=pretrained)
        self.fusion = fusion
        self.outer_dim = int(outer_dim)

        if fusion == "concat":
            self.feature_dim = self.encoder.out_dim * 2
        elif fusion in {"sum", "mul"}:
            self.feature_dim = self.encoder.out_dim
        elif fusion == "outer":
            self.left_projector = nn.Linear(self.encoder.out_dim, self.outer_dim)
            self.right_projector = nn.Linear(self.encoder.out_dim, self.outer_dim)
            self.feature_dim = self.outer_dim * self.outer_dim
        else:
            raise ValueError(f"Unsupported fusion method: {fusion}")

        self.head = MultiTaskClassifierHead(self.feature_dim, num_tasks, dropout=dropout)

    def fuse_features(self, left_features, right_features):
        if self.fusion == "concat":
            return torch.cat([left_features, right_features], dim=1)
        if self.fusion == "sum":
            return left_features + right_features
        if self.fusion == "mul":
            return left_features * right_features

        left_projected = self.left_projector(left_features)
        right_projected = self.right_projector(right_features)
        outer = torch.bmm(left_projected.unsqueeze(2), right_projected.unsqueeze(1))
        return outer.flatten(1)

    def extract_features(self, left_image, right_image):
        left_features = self.encoder(left_image)
        right_features = self.encoder(right_image)
        return self.fuse_features(left_features, right_features)

    def forward(self, left_image, right_image):
        features = self.extract_features(left_image, right_image)
        return self.classify_features(features)


def build_model(config):
    num_tasks = len(config["task"]["label_names"]) if config["task"]["name"] == "eight_category" else 1
    pretrained = bool(config["model"].get("pretrained", True))
    dropout = float(config["model"].get("dropout", 0.0))

    if config["data"]["input_mode"] == "monocular":
        return MonocularResNet50(num_tasks=num_tasks, pretrained=pretrained, dropout=dropout)

    return BinocularResNet50(
        num_tasks=num_tasks,
        pretrained=pretrained,
        fusion=config["model"].get("fusion", "concat"),
        outer_dim=int(config["model"].get("outer_dim", 128)),
        dropout=dropout,
    )
