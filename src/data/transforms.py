from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(config, is_train):
    size = int(config["data"]["image_size"])
    augment_cfg = config["data"].get("augment", {})

    ops = [transforms.Resize((size, size))]

    if is_train and augment_cfg.get("random_horizontal_flip", False):
        ops.append(transforms.RandomHorizontalFlip())

    if is_train and augment_cfg.get("color_jitter", False):
        ops.append(
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02)
        )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    return transforms.Compose(ops)
