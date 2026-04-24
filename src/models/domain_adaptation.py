import torch
import torch.nn as nn
from torch.autograd import Function


class _GradientReverse(Function):
    @staticmethod
    def forward(ctx, x, lambda_value):
        # 前向传播保持恒等映射，不改变特征值。
        ctx.lambda_value = lambda_value
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 反向传播时把梯度乘以 -lambda，
        # 让特征提取器朝“更难被域判别器区分”的方向更新。
        return -ctx.lambda_value * grad_output, None


def gradient_reverse(x, lambda_value=1.0):
    return _GradientReverse.apply(x, lambda_value)


class DomainDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim=512):
        super().__init__()
        # 一个简单的 3 层 MLP 判别器：
        # 输入是图像特征，输出 2 类域标签。
        # 在当前训练流程里，这 2 类分别对应 global feature 和 local feature。
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, features):
        return self.net(features)
