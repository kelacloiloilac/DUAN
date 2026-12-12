from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

NOTEBOOKS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = NOTEBOOKS_DIR.parent
PROCESSED_DIR = NOTEBOOKS_DIR / "processed_plantvillage"
RESULTS_DIR = NOTEBOOKS_DIR / "results_plantvillage"
CKPT_DIR = RESULTS_DIR / "checkpoints"
FIG_DIR = RESULTS_DIR / "figures"

TARGET_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

EVAL_TRANSFORM = T.Compose([
    T.Resize(TARGET_SIZE),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

EXPERIMENT_SPECS = {
    "E1": {
        "exp_id": "E1",
        "title": "E1 - Custom CNN 4-Block (Scratch)",
        "arch_name": "custom_cnn",
        "mode": "scratch",
        "ckpt_name": "E1_custom_cnn_seed42_best.pt",
    },
    "E2": {
        "exp_id": "E2",
        "title": "E2 - ResNet-18 (Frozen Backbone)",
        "arch_name": "resnet18",
        "mode": "frozen",
        "ckpt_name": "E2_resnet18_seed42_best.pt",
    },
    "E3": {
        "exp_id": "E3",
        "title": "E3 - ResNet-18 (Full Fine-tune)",
        "arch_name": "resnet18",
        "mode": "full_finetune",
        "ckpt_name": "E3_resnet18_seed42_best.pt",
    },
    "E4": {
        "exp_id": "E4",
        "title": "E4 - EfficientNet-B0 (Full Fine-tune)",
        "arch_name": "efficientnet_b0",
        "mode": "full_finetune",
        "ckpt_name": "E4_efficientnet_b0_seed42_best.pt",
    },
    "E5": {
        "exp_id": "E5",
        "title": "E5 - ResNet-18 Full + Aug + WeightedLoss",
        "arch_name": "resnet18",
        "mode": "full_finetune",
        "ckpt_name": "E5_resnet18_seed42_best.pt",
    },
    "E6": {
        "exp_id": "E6",
        "title": "E6 - ResNet-18 Ablation (w/o Augmentation)",
        "arch_name": "resnet18",
        "mode": "full_finetune",
        "ckpt_name": "E6_resnet18_seed42_best.pt",
    },
}


class CustomCNN4Block(nn.Module):
    """Kiến trúc CNN 4 khối tích chập khớp 100% với notebook 02_trainexperiments.ipynb."""

    def __init__(self, num_classes: int = 38):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def format_class_name(raw_name: str) -> str:
    """Chuyển 'Tomato___Early_blight' -> 'Tomato | Early blight' dễ đọc."""
    if "___" in raw_name:
        species, condition = raw_name.split("___", 1)
        species_clean = species.replace("_", " ").replace(",", "")
        cond_clean = condition.replace("_", " ")
        return f"{species_clean} - {cond_clean}"
    return raw_name.replace("_", " ")


def load_class_mapping() -> Tuple[Dict[str, int], Dict[int, str]]:
    map_path = PROCESSED_DIR / "class_mapping.json"
    with open(map_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    class_to_idx = {str(k): int(v) for k, v in mapping["class_to_idx"].items()}
    idx_to_class = {int(k): str(v) for k, v in mapping["idx_to_class"].items()}
    return class_to_idx, idx_to_class


def _remap_legacy_path(file_path_str: str) -> str:
    """Khắc phục trường hợp đường dẫn CSV được sinh ở máy/thư mục khác nếu có."""
    p = Path(file_path_str)
    if p.exists():
        return str(p)
    parts = list(p.parts)
    for idx, part in enumerate(parts):
        if part.lower() == "raw" and idx + 1 < len(parts):
            cand = PROJECT_DIR.parent / "PlantVillage-Dataset-master" / "PlantVillage-Dataset-master" / Path(*parts[idx:])
            if cand.exists():
                return str(cand)
    return str(p)


def load_test_split() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED_DIR / "test_split.csv")
    if len(df) > 0 and not Path(df.iloc[0]["file_path"]).exists():
        df["file_path"] = df["file_path"].map(_remap_legacy_path)
    return df


def load_experiment_tables() -> Dict[str, pd.DataFrame]:
    tables: Dict[str, pd.DataFrame] = {}
    for key, fname in [
        ("master", "all_experiments_E1_E8.csv"),
        ("rq1", "rq1_comparison.csv"),
        ("rq2", "rq2_ablation.csv"),
        ("confused", "rq3_top_confused_pairs.csv"),
        ("e8", "rq3_e8_background_bias.csv"),
    ]:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            tables[key] = pd.read_csv(fpath)
    return tables


def get_available_experiments() -> List[str]:
    return [eid for eid, spec in EXPERIMENT_SPECS.items() if (CKPT_DIR / spec["ckpt_name"]).exists()]


def build_architecture(arch_name: str, num_classes: int = 38) -> nn.Module:
    if arch_name == "custom_cnn":
        model = CustomCNN4Block(num_classes=num_classes)
    elif arch_name == "resnet18":
        model = models.resnet18(weights=None)
        model.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(model.fc.in_features, num_classes),
        )
    elif arch_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Kiến trúc không được hỗ trợ: {arch_name}")

    # Tắt inplace ReLU/SiLU để Grad-CAM hook hoạt động an toàn trên mọi kiến trúc
    for mod in model.modules():
        if hasattr(mod, "inplace"):
            mod.inplace = False
    return model


def get_target_conv_layer(model: nn.Module, arch_name: str) -> nn.Module:
    """Chọn tầng tích chập cuối để trích xuất bản đồ chú ý Grad-CAM."""
    if arch_name == "resnet18":
        return model.layer4[-1]
    if arch_name == "efficientnet_b0":
        return model.features[-1]
    if arch_name == "custom_cnn":
        return model.features[-2]
    raise ValueError(f"Không xác định được tầng Grad-CAM cho {arch_name}")


def load_trained_model(exp_id: str, num_classes: int = 38, device: Optional[torch.device] = None) -> Tuple[nn.Module, dict]:
    if exp_id not in EXPERIMENT_SPECS:
        raise KeyError(f"Mã thực nghiệm không hợp lệ: {exp_id}")
    spec = EXPERIMENT_SPECS[exp_id]
    ckpt_path = CKPT_DIR / spec["ckpt_name"]
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")

    dev = device or get_device()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = build_architecture(spec["arch_name"], num_classes=num_classes)
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta["title"] = spec["title"]
    meta["ckpt_path"] = str(ckpt_path)
    return model, meta


class GradCAMExplainer:
    """Trích xuất bản đồ chú ý Grad-CAM cho dự đoán của mô hình hộp đen CNN."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.fwd_hook = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._on_grad)

    def _on_grad(self, grad):
        self.gradients = grad.detach()

    def compute(self, input_tensor: torch.Tensor, class_idx: Optional[int] = None) -> Tuple[np.ndarray, int, np.ndarray]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = input_tensor.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0]
            target_idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
            score = logits[:, target_idx].sum()
            score.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations.detach()).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=TARGET_SIZE, mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np, target_idx, probs.detach().cpu().numpy()

    def close(self):
        self.fwd_hook.remove()


def explain_image(
    model: nn.Module,
    arch_name: str,
    pil_img: Image.Image,
    idx_to_class: Dict[int, str],
    device: torch.device,
    target_class_idx: Optional[int] = None,
    overlay_alpha: float = 0.45,
) -> dict:
    """Chạy suy luận + Grad-CAM + đo Entropy bất định & thời gian trên một ảnh PIL."""
    rgb_resized = pil_img.convert("RGB").resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    tensor_in = EVAL_TRANSFORM(rgb_resized).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.synchronize()
    with torch.no_grad():
        logits = model(tensor_in)
        probs_arr = torch.softmax(logits, dim=1)[0].cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(np.argmax(probs_arr))
    pred_conf = float(probs_arr[pred_idx])
    entropy = float(-np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-12, 1.0))))
    max_entropy = float(np.log(len(probs_arr)))
    norm_entropy = entropy / max(1e-8, max_entropy)

    target_layer = get_target_conv_layer(model, arch_name)
    cam_engine = GradCAMExplainer(model, target_layer)
    try:
        cam_idx = pred_idx if target_class_idx is None else int(target_class_idx)
        cam_map, explained_idx, _ = cam_engine.compute(tensor_in, class_idx=cam_idx)
    finally:
        cam_engine.close()

    rgb_np = np.asarray(rgb_resized, dtype=np.float32) / 255.0
    heatmap_rgb = plt.get_cmap("jet")(cam_map)[:, :, :3].astype(np.float32)
    overlay_np = np.clip((1.0 - overlay_alpha) * rgb_np + overlay_alpha * heatmap_rgb, 0.0, 1.0)

    top5_idx = np.argsort(-probs_arr)[:5]
    top5 = [
        {
            "class_idx": int(i),
            "class_name": idx_to_class[int(i)],
            "display_name": format_class_name(idx_to_class[int(i)]),
            "prob": float(probs_arr[int(i)]),
        }
        for i in top5_idx
    ]

    # Định lượng tỷ lệ chú ý tập trung ở vùng rìa ngoài ảnh (heuristic kiểm tra dấu hiệu nhìn phông nền)
    border_mask = np.zeros_like(cam_map, dtype=bool)
    margin = int(0.15 * TARGET_SIZE[0])
    border_mask[:margin, :] = True
    border_mask[-margin:, :] = True
    border_mask[:, :margin] = True
    border_mask[:, -margin:] = True
    border_attention_ratio = float(cam_map[border_mask].mean() / (cam_map.mean() + 1e-8))

    return {
        "input_rgb": (rgb_np * 255).astype(np.uint8),
        "heatmap_rgb": (heatmap_rgb * 255).astype(np.uint8),
        "overlay_rgb": (overlay_np * 255).astype(np.uint8),
        "cam_map": cam_map,
        "pred_idx": pred_idx,
        "pred_name": idx_to_class[pred_idx],
        "pred_display": format_class_name(idx_to_class[pred_idx]),
        "pred_conf": pred_conf,
        "explained_idx": explained_idx,
        "explained_name": idx_to_class[explained_idx],
        "entropy": entropy,
        "norm_entropy": norm_entropy,
        "latency_ms": round(latency_ms, 2),
        "border_attention_ratio": round(border_attention_ratio, 3),
        "top5": top5,
    }


def find_segmented_root(sample_color_path: Optional[str] = None) -> Optional[Path]:
    if sample_color_path:
        p = Path(sample_color_path)
        parts = list(p.parts)
        for idx in range(len(parts) - 1, -1, -1):
            if parts[idx].lower() == "color":
                cand = Path(*parts[:idx]) / "segmented"
                if cand.exists() and cand.is_dir():
                    return cand
    for cand in [
        PROJECT_DIR.parent / "PlantVillage-Dataset-master" / "PlantVillage-Dataset-master" / "raw" / "segmented",
        PROJECT_DIR.parent / "PlantVillage-Dataset-master" / "raw" / "segmented",
        PROJECT_DIR / "raw" / "segmented",
    ]:
        if cand.exists() and cand.is_dir():
            return cand
    return None


def resolve_segmented_path(color_file_path: str, segmented_root: Optional[Path]) -> Optional[str]:
    if segmented_root is None:
        return None
    cp = Path(color_file_path)
    cls_name = cp.parent.name
    stem = cp.stem
    cls_dir = segmented_root / cls_name
    if not cls_dir.exists():
        return None

    direct = cls_dir / cp.name
    if direct.exists():
        return str(direct)

    for suffix in ["_final_masked.jpg", "_final_masked.JPG", "_final_masked.png", ".jpg", ".JPG", ".png"]:
        cand = cls_dir / f"{stem}{suffix}"
        if cand.exists():
            return str(cand)

    matches = list(cls_dir.glob(f"{stem}*"))
    return str(matches[0]) if matches else None


@torch.no_grad()
def scan_batch_predictions(
    model: nn.Module,
    image_paths: List[str],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dự đoán nhanh theo batch để lọc ca thành công/thất bại trên tập Test hoặc Segmented."""
    model.eval()
    preds_all, confs_all = [], []
    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start:start + batch_size]
        tensors = []
        for fp in chunk:
            with Image.open(fp) as im:
                tensors.append(EVAL_TRANSFORM(im.convert("RGB")))
        batch = torch.stack(tensors).to(device)
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        preds_all.append(pred.cpu().numpy())
        confs_all.append(conf.cpu().numpy())
    return np.concatenate(preds_all), np.concatenate(confs_all)


@torch.no_grad()
def predict_pil_images(
    model: nn.Module,
    images: List[Image.Image],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dự đoán theo batch trên các ảnh PIL và trả về nhãn, confidence, entropy chuẩn hóa."""
    if batch_size < 1:
        raise ValueError("batch_size phải lớn hơn 0")
    if not images:
        empty = np.array([], dtype=np.float32)
        return empty.astype(np.int64), empty, empty

    model.eval()
    preds_all, confs_all, entropies_all = [], [], []
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]
        tensors: List[torch.Tensor] = []
        for image in chunk:
            tensor = EVAL_TRANSFORM(image.convert("RGB"))
            if not isinstance(tensor, torch.Tensor):
                raise TypeError("EVAL_TRANSFORM phải trả về torch.Tensor")
            tensors.append(tensor)
        batch = torch.stack(tensors).to(device)
        probs = torch.softmax(model(batch), dim=1)
        conf, pred = probs.max(dim=1)
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(dim=1)
        norm_entropy = entropy / np.log(probs.shape[1])
        preds_all.append(pred.cpu().numpy())
        confs_all.append(conf.cpu().numpy())
        entropies_all.append(norm_entropy.cpu().numpy())

    return (
        np.concatenate(preds_all),
        np.concatenate(confs_all),
        np.concatenate(entropies_all),
    )
