import copy

import torch


def choose_device(device_name):
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


def clone_state_dict(state_dict):
    return {key: value.clone() for key, value in state_dict.items()}


def deepcopy_model(model):
    return copy.deepcopy(model)
