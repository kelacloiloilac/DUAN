import pandas as pd
import torch
import torch.nn as nn
from torchvision import models


class MLP(nn.Module):
    def __init__(self, in_features, hidden_sizes, num_classes, activation='relu', dropout=0.0, batch_norm=False):
        super().__init__()
        acts = {'relu': nn.ReLU, 'sigmoid': nn.Sigmoid, 'tanh': nn.Tanh, 'silu': nn.SiLU, 'leaky_relu': nn.LeakyReLU}
        layers = [nn.Flatten()]
        previous = in_features
        for i, width in enumerate(hidden_sizes):
            layers.append(nn.Linear(previous, width))
            if batch_norm:
                layers.append(nn.BatchNorm1d(width))
            layers.append(acts[activation]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous = width
        layers.append(nn.Linear(previous, num_classes))
        self.net = nn.Sequential(*layers)
        self.in_features = in_features
        self.hidden_sizes = list(hidden_sizes)
        self.num_classes = num_classes

    def forward(self, x):
        return self.net(x)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        x = self.act1(self.bn1(self.conv1(x)))
        x = self.act2(self.bn2(self.conv2(x)))
        return self.pool(x)


class SimpleCNN(nn.Module):
    def __init__(self, num_classes, widths=(32, 64, 128, 256), dropout=0.3):
        super().__init__()
        blocks = []
        previous = 3
        for width in widths:
            blocks.append(ConvBlock(previous, width))
            previous = width
        self.features = nn.Sequential(*blocks)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(previous, num_classes))

    def forward(self, x):
        return self.classifier(self.avgpool(self.features(x)))


def build_resnet18(num_classes, pretrained=True, freeze_backbone=False):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if freeze_backbone:
        for name, p in model.named_parameters():
            if not name.startswith('fc.'):
                p.requires_grad = False
    return model


def build_efficientnet_b0(num_classes, pretrained=True, freeze_backbone=False):
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    if freeze_backbone:
        for name, p in model.named_parameters():
            if not name.startswith('classifier.'):
                p.requires_grad = False
    return model


def build_model(arch, num_classes, pretrained=False, freeze_backbone=False, image_size=224, hidden_sizes=(512, 256), activation='relu'):
    if arch == 'mlp':
        return MLP(3 * image_size * image_size, hidden_sizes, num_classes, activation=activation)
    if arch == 'simplecnn':
        return SimpleCNN(num_classes)
    if arch == 'resnet18':
        return build_resnet18(num_classes, pretrained, freeze_backbone)
    if arch == 'efficientnet_b0':
        return build_efficientnet_b0(num_classes, pretrained, freeze_backbone)
    raise ValueError(arch)


def build_from_experiment(exp, num_classes, pretrained=None):
    return build_model(
        exp['arch'], num_classes,
        pretrained=exp['pretrained'] if pretrained is None else pretrained,
        freeze_backbone=exp['freeze'],
        image_size=exp['image_size'],
    )


def target_layer(model):
    if isinstance(model, models.ResNet):
        return model.layer4[-1]
    if isinstance(model, models.EfficientNet):
        return model.features[-1]
    if isinstance(model, SimpleCNN):
        return model.features[-1].conv2
    return None


def penultimate_module(model):
    if isinstance(model, models.ResNet):
        return model.fc
    if isinstance(model, models.EfficientNet):
        return model.classifier[1]
    if isinstance(model, SimpleCNN):
        return model.classifier[-1]
    if isinstance(model, MLP):
        return model.net[-1]
    raise ValueError(type(model))


def stage_modules(model):
    if isinstance(model, models.ResNet):
        return [('conv1', model.conv1), ('layer1', model.layer1), ('layer2', model.layer2), ('layer3', model.layer3), ('layer4', model.layer4)]
    if isinstance(model, models.EfficientNet):
        return [(f'features.{i}', m) for i, m in enumerate(model.features)]
    if isinstance(model, SimpleCNN):
        return [(f'block{i + 1}', m) for i, m in enumerate(model.features)]
    return []


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable, 'frozen': total - trainable}


def set_train_mode(model, frozen=False):
    model.train()
    if frozen:
        for m in model.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) and not any(p.requires_grad for p in m.parameters()):
                m.eval()


def model_summary_df(model, input_size=(1, 3, 224, 224), device='cpu'):
    rows = []
    handles = []
    order = []

    def make_hook(name):
        def hook(module, inputs, output):
            in_shape = tuple(inputs[0].shape) if inputs and torch.is_tensor(inputs[0]) else None
            out_shape = tuple(output.shape) if torch.is_tensor(output) else None
            n_params = sum(p.numel() for p in module.parameters(recurse=False))
            n_train = sum(p.numel() for p in module.parameters(recurse=False) if p.requires_grad)
            rows.append({
                'order': len(rows), 'name': name, 'type': module.__class__.__name__,
                'input_shape': str(in_shape), 'output_shape': str(out_shape),
                'params': n_params, 'trainable': n_train,
            })
        return hook

    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            handles.append(module.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    original_device = next(model.parameters()).device
    model.to(dev)
    with torch.no_grad():
        model(torch.zeros(*input_size, device=dev))
    model.to(original_device)
    model.train(was_training)
    for h in handles:
        h.remove()
    return pd.DataFrame(rows)


def top_level_summary(model, input_size=(1, 3, 224, 224), device='cpu'):
    rows = []
    handles = []

    def make_hook(name):
        def hook(module, inputs, output):
            out_shape = tuple(output.shape) if torch.is_tensor(output) else None
            rows.append({
                'name': name, 'type': module.__class__.__name__, 'output_shape': str(out_shape),
                'params': sum(p.numel() for p in module.parameters()),
                'trainable': sum(p.numel() for p in module.parameters() if p.requires_grad),
            })
        return hook

    for name, module in model.named_children():
        handles.append(module.register_forward_hook(make_hook(name)))
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    original_device = next(model.parameters()).device
    model.to(dev)
    with torch.no_grad():
        model(torch.zeros(*input_size, device=dev))
    model.to(original_device)
    model.train(was_training)
    for h in handles:
        h.remove()
    return pd.DataFrame(rows)
