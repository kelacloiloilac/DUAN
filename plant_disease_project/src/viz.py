import math
from pathlib import Path

import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from .data import denormalize

plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.25, 'axes.spines.top': False, 'axes.spines.right': False})


def short(name, n=28):
    s = name.replace('___', ' | ').replace('_', ' ')
    return s if len(s) <= n else s[: n - 1] + '…'


def save_fig(fig, path, dpi=140):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
    return fig


def plot_class_distribution(metadata, title='Phân bố số ảnh theo lớp'):
    if 'split' in metadata.columns:
        counts = metadata.groupby(['class_name', 'split']).size().unstack(fill_value=0)
    else:
        counts = metadata['class_name'].value_counts().to_frame('all')
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(11, max(6, 0.28 * len(counts))))
    left = np.zeros(len(counts))
    for col in counts.columns:
        ax.barh([short(c, 40) for c in counts.index], counts[col].values, left=left, label=col)
        left += counts[col].values
    ax.set_xlabel('Số ảnh')
    ax.set_title(title)
    ax.legend()
    return fig


def plot_crop_distribution(metadata):
    crops = metadata['class_name'].str.split('___').str[0].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(crops.index, crops.values, color='#4c9f70')
    ax.set_title('Số ảnh theo loại cây')
    for i, v in enumerate(crops.values):
        ax.text(v, i, f' {v}', va='center', fontsize=8)
    return fig


def plot_sample_grid(metadata, n_classes=12, per_class=4, seed=0, title='Ảnh mẫu theo lớp'):
    rng = np.random.default_rng(seed)
    classes = sorted(metadata['class_name'].unique())
    chosen = rng.choice(classes, size=min(n_classes, len(classes)), replace=False)
    fig, axes = plt.subplots(len(chosen), per_class, figsize=(per_class * 2.2, len(chosen) * 2.2))
    axes = np.atleast_2d(axes)
    for r, cname in enumerate(chosen):
        part = metadata[metadata['class_name'] == cname]
        rows = part.sample(n=min(per_class, len(part)), random_state=seed)
        for c in range(per_class):
            ax = axes[r, c]
            ax.axis('off')
            if c < len(rows):
                ax.imshow(Image.open(rows.iloc[c]['path']).convert('RGB'))
            if c == 0:
                ax.set_title(short(cname, 30), fontsize=7, loc='left')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_image_size_stats(metadata, sample=1500, seed=0):
    part = metadata.sample(n=min(sample, len(metadata)), random_state=seed)
    sizes = [Image.open(p).size for p in part['path']]
    w = np.array([s[0] for s in sizes])
    h = np.array([s[1] for s in sizes])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].hist(w, bins=30, color='#3b82f6')
    axes[0].set_title('Chiều rộng')
    axes[1].hist(h, bins=30, color='#f59e0b')
    axes[1].set_title('Chiều cao')
    axes[2].scatter(w, h, s=6, alpha=0.4)
    axes[2].set_title('Rộng vs Cao')
    fig.tight_layout()
    return fig, pd.DataFrame({'w': w, 'h': h})


def plot_channel_histograms(metadata, sample=400, seed=0):
    part = metadata.sample(n=min(sample, len(metadata)), random_state=seed)
    hist = np.zeros((3, 256))
    means = []
    for p in part['path']:
        arr = np.asarray(Image.open(p).convert('RGB').resize((128, 128)))
        for c in range(3):
            hist[c] += np.bincount(arr[..., c].ravel(), minlength=256)
        means.append(arr.reshape(-1, 3).mean(0))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for c, col in enumerate(['red', 'green', 'blue']):
        axes[0].plot(hist[c] / hist[c].sum(), color=col, label=col)
    axes[0].set_title('Histogram kênh màu (toàn tập mẫu)')
    axes[0].legend()
    means = np.array(means)
    axes[1].scatter(means[:, 0], means[:, 1], c=means[:, 2], s=10, cmap='viridis')
    axes[1].set_xlabel('mean R')
    axes[1].set_ylabel('mean G')
    axes[1].set_title('Trung bình màu từng ảnh')
    fig.tight_layout()
    return fig


def plot_class_color_means(metadata, per_class=15, seed=0):
    rows = []
    for cname, part in metadata.groupby('class_name'):
        part = part.sample(n=min(per_class, len(part)), random_state=seed)
        vals = [np.asarray(Image.open(p).convert('RGB').resize((64, 64))).reshape(-1, 3).mean(0) for p in part['path']]
        rows.append((cname, *np.mean(vals, axis=0)))
    df = pd.DataFrame(rows, columns=['class_name', 'R', 'G', 'B']).set_index('class_name')
    fig, ax = plt.subplots(figsize=(9, max(6, 0.25 * len(df))))
    colors = (df[['R', 'G', 'B']].values / 255.0).clip(0, 1)
    ax.barh([short(c, 40) for c in df.index], np.ones(len(df)), color=colors)
    ax.set_xticks([])
    ax.set_title('Màu trung bình đại diện của từng lớp')
    ax.grid(False)
    return fig, df


def plot_batch_grid(images, labels, class_names, preds=None, n=16, cols=4, title=None):
    n = min(n, images.shape[0])
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes = np.atleast_1d(axes).flatten()
    for i in range(len(axes)):
        axes[i].axis('off')
        if i < n:
            img = denormalize(images[i].cpu()).permute(1, 2, 0).numpy()
            axes[i].imshow(img)
            t = short(class_names[int(labels[i])], 22)
            color = 'black'
            if preds is not None:
                ok = int(preds[i]) == int(labels[i])
                t = f'T: {t}\nP: {short(class_names[int(preds[i])], 22)}'
                color = 'green' if ok else 'red'
            axes[i].set_title(t, fontsize=7, color=color)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_augmentation_grid(pil_image, transform, n=11):
    fig, axes = plt.subplots(2, 6, figsize=(15, 5.4))
    axes = axes.flatten()
    axes[0].imshow(pil_image.resize((224, 224)))
    axes[0].set_title('gốc')
    for i in range(1, 12):
        t = transform(pil_image)
        axes[i].imshow(denormalize(t).permute(1, 2, 0).numpy())
        axes[i].set_title(f'aug {i}')
    for a in axes:
        a.axis('off')
    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, class_names, normalize=True, title='Confusion matrix', annotate=None):
    k = len(class_names)
    labels = list(range(k))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    show = cm.astype(float)
    if normalize:
        show = show / np.maximum(show.sum(axis=1, keepdims=True), 1)
    size = max(9, 0.42 * k)
    fig, ax = plt.subplots(figsize=(size + 2, size))
    im = ax.imshow(show, cmap='Blues', vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels([short(c, 24) for c in class_names], rotation=90, fontsize=max(5, 9 - k // 10))
    ax.set_yticklabels([short(c, 24) for c in class_names], fontsize=max(5, 9 - k // 10))
    ax.set_xlabel('Dự đoán')
    ax.set_ylabel('Nhãn thật')
    ax.set_title(title)
    ax.grid(False)
    if annotate is None:
        annotate = k <= 40
    if annotate:
        thresh = show.max() / 2.0
        for i in range(k):
            for j in range(k):
                v = show[i, j]
                if v > 0 and (not normalize or v >= 0.005):
                    txt = f'{v:.2f}' if normalize else f'{int(cm[i, j])}'
                    ax.text(j, i, txt, ha='center', va='center', fontsize=max(3, 6 - k // 20), color='white' if v > thresh else 'black')
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    return fig, cm


def top_confusions(cm, class_names, topk=20):
    pairs = []
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], class_names[i], class_names[j]))
    pairs.sort(reverse=True)
    return pd.DataFrame(pairs[:topk], columns=['count', 'true', 'predicted'])


def plot_top_confusions(cm, class_names, topk=20):
    df = top_confusions(cm, class_names, topk)
    fig, ax = plt.subplots(figsize=(11, max(4, 0.35 * len(df))))
    labels = [f'{short(a, 26)} → {short(b, 26)}' for a, b in zip(df['true'], df['predicted'])]
    ax.barh(labels[::-1], df['count'].values[::-1], color='#ef4444')
    ax.set_title(f'Top {len(df)} cặp nhầm lẫn')
    ax.set_xlabel('Số mẫu')
    fig.tight_layout()
    return fig, df


def plot_per_class_metric(report_df, class_names, metric='f1-score', title=None):
    df = report_df.loc[[c for c in class_names if c in report_df.index]].sort_values(metric)
    fig, ax = plt.subplots(figsize=(9, max(6, 0.25 * len(df))))
    colors = plt.cm.RdYlGn(df[metric].values)
    ax.barh([short(c, 40) for c in df.index], df[metric].values, color=colors)
    ax.set_xlim(0, 1.0)
    ax.set_title(title or f'{metric} theo từng lớp')
    for i, v in enumerate(df[metric].values):
        ax.text(min(v + 0.005, 0.97), i, f'{v:.3f}', va='center', fontsize=6)
    fig.tight_layout()
    return fig


def plot_learning_curves(history, title='Learning curves'):
    df = pd.DataFrame(history)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    pairs = [('loss', 'Loss'), ('acc', 'Accuracy'), ('macro_f1', 'Macro-F1')]
    for ax, (key, name) in zip(axes[0], pairs):
        if f'train_{key}' in df:
            ax.plot(df['epoch'], df[f'train_{key}'], marker='o', label='train')
        if f'val_{key}' in df:
            ax.plot(df['epoch'], df[f'val_{key}'], marker='s', label='val')
        ax.set_title(name)
        ax.set_xlabel('epoch')
        ax.legend()
    if 'lr' in df:
        axes[1, 0].plot(df['epoch'], df['lr'], color='#8b5cf6')
        axes[1, 0].set_yscale('log')
        axes[1, 0].set_title('Learning rate')
    if 'train_loss' in df and 'val_loss' in df:
        axes[1, 1].plot(df['epoch'], df['val_loss'] - df['train_loss'], color='#ef4444')
        axes[1, 1].axhline(0, color='k', lw=0.6)
        axes[1, 1].set_title('Generalization gap (val_loss − train_loss)')
    if 'grad_norm_mean' in df:
        axes[1, 2].plot(df['epoch'], df['grad_norm_mean'], color='#10b981')
        axes[1, 2].set_title('Global grad norm (mean)')
    for ax in axes[1]:
        ax.set_xlabel('epoch')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_gradient_flow(df, title='Gradient flow theo từng tham số'):
    df = df.reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(max(12, 0.18 * len(df)), 9), sharex=True)
    axes[0].bar(range(len(df)), df['grad_norm'].values + 1e-12, color='#3b82f6', label='‖grad‖')
    axes[0].bar(range(len(df)), df['grad_mean_abs'].values + 1e-12, color='#f59e0b', label='mean|grad|')
    axes[0].set_yscale('log')
    axes[0].set_ylabel('độ lớn gradient')
    axes[0].legend()
    axes[0].set_title(title)
    axes[1].bar(range(len(df)), df['grad_to_weight'].values + 1e-12, color='#10b981')
    axes[1].set_yscale('log')
    axes[1].set_ylabel('‖grad‖ / ‖w‖')
    axes[1].set_xticks(range(len(df)))
    axes[1].set_xticklabels(df['name'].values, rotation=90, fontsize=5)
    fig.tight_layout()
    return fig


def plot_activation_stats(df, title='Thống kê kích hoạt theo tầng'):
    fig, axes = plt.subplots(1, 4, figsize=(20, max(5, 0.22 * len(df))), sharey=True)
    y = np.arange(len(df))
    axes[0].barh(y, df['mean'], color='#3b82f6')
    axes[0].set_title('mean')
    axes[1].barh(y, df['std'], color='#f59e0b')
    axes[1].set_title('std')
    axes[2].barh(y, df['zero_frac'], color='#ef4444')
    axes[2].set_title('tỷ lệ bằng 0 (chết)')
    axes[3].barh(y, df['abs_max'], color='#8b5cf6')
    axes[3].set_xscale('log')
    axes[3].set_title('|max|')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f'{n} [{t}]' for n, t in zip(df['name'], df['type'])], fontsize=6)
    axes[0].invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_activation_histograms(samples, max_layers=12, title='Histogram kích hoạt'):
    names = list(samples.keys())
    if len(names) > max_layers:
        idx = np.linspace(0, len(names) - 1, max_layers).round().astype(int)
        names = [names[i] for i in sorted(set(idx.tolist()))]
    cols = 4
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.6))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis('off')
    for ax, n in zip(axes, names):
        ax.axis('on')
        ax.hist(samples[n], bins=60, color='#6366f1')
        ax.set_title(n, fontsize=7)
        ax.tick_params(labelsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_weight_histograms(model, names, title='Histogram trọng số'):
    params = dict(model.named_parameters())
    names = [n for n in names if n in params]
    cols = 4
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.6))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis('off')
    for ax, n in zip(axes, names):
        ax.axis('on')
        w = params[n].detach().float().cpu().numpy().ravel()
        ax.hist(w, bins=60, color='#0ea5e9')
        ax.set_title(f'{n}\nμ={w.mean():.3g} σ={w.std():.3g}', fontsize=6)
        ax.tick_params(labelsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_grad_histograms(samples, title='Histogram gradient (batch gần nhất)'):
    names = list(samples.keys())
    cols = 4
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.6, rows * 2.6))
    axes = np.atleast_1d(axes).flatten()
    for ax in axes:
        ax.axis('off')
    for ax, n in zip(axes, names):
        ax.axis('on')
        g = samples[n]
        ax.hist(g, bins=60, color='#f97316')
        ax.set_title(f'{n}\nσ={g.std():.2g}', fontsize=6)
        ax.tick_params(labelsize=6)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_layer_tracker(df, title='Theo dõi từng tầng trong epoch'):
    df = df.reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(20, max(5, 0.25 * len(df))), sharey=True)
    y = np.arange(len(df))
    axes[0].barh(y, df['grad_norm'], color='#3b82f6')
    axes[0].set_xscale('log')
    axes[0].set_title('‖grad‖ trung bình')
    axes[1].barh(y, df['weight_norm'], color='#10b981')
    axes[1].set_title('‖w‖')
    axes[2].barh(y, df['update_ratio'], color='#ef4444')
    axes[2].axvline(1e-3, color='k', ls='--', lw=0.8)
    axes[2].set_xscale('log')
    axes[2].set_title('‖Δw‖ / ‖w‖ (tham chiếu 1e-3)')
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(df['name'], fontsize=6)
    axes[0].invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_conv_filters(model, param_name, max_filters=64, title=None):
    w = dict(model.named_parameters())[param_name].detach().cpu().float()
    if w.dim() != 4:
        return None
    n = min(max_filters, w.shape[0])
    cols = 8
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.4, rows * 1.4))
    axes = np.atleast_1d(axes).flatten()
    for a in axes:
        a.axis('off')
    for i in range(n):
        f = w[i]
        if f.shape[0] == 3:
            img = f.permute(1, 2, 0).numpy()
        else:
            img = f.mean(0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        axes[i].imshow(img, cmap=None if f.shape[0] == 3 else 'gray')
    fig.suptitle(title or f'Filters: {param_name} {tuple(w.shape)}')
    fig.tight_layout()
    return fig


def plot_feature_maps(feature_dict, n_maps=12, title='Feature maps theo từng stage'):
    names = list(feature_dict.keys())
    fig, axes = plt.subplots(len(names), n_maps, figsize=(n_maps * 1.3, len(names) * 1.5))
    axes = np.atleast_2d(axes)
    for r, name in enumerate(names):
        fm = feature_dict[name][0]
        if fm.dim() != 3:
            continue
        energy = fm.abs().mean(dim=(1, 2))
        order = energy.argsort(descending=True)[:n_maps]
        for c in range(n_maps):
            ax = axes[r, c]
            ax.axis('off')
            if c < len(order):
                ax.imshow(fm[order[c]].numpy(), cmap='viridis')
            if c == 0:
                ax.set_title(f'{name} {tuple(fm.shape)}', fontsize=6, loc='left')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def overlay_cam(image_hwc, cam, alpha=0.45):
    cmap = matplotlib.colormaps['jet']
    heat = cmap(cam)[..., :3]
    return (1 - alpha) * image_hwc + alpha * heat


def plot_gradcam_grid(images, cams, true_labels, pred_labels, probs, class_names, cols=4, title='Grad-CAM'):
    n = images.shape[0]
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 5.2, rows * 2.8))
    axes = np.atleast_2d(axes)
    for a in axes.flatten():
        a.axis('off')
    for i in range(n):
        r, c = divmod(i, cols)
        img = denormalize(images[i].cpu()).permute(1, 2, 0).numpy()
        axes[r, 2 * c].imshow(img)
        axes[r, 2 * c + 1].imshow(overlay_cam(img, cams[i]))
        ok = int(true_labels[i]) == int(pred_labels[i])
        axes[r, 2 * c].set_title(f'T: {short(class_names[int(true_labels[i])], 20)}', fontsize=6)
        axes[r, 2 * c + 1].set_title(f'P: {short(class_names[int(pred_labels[i])], 20)} {float(probs[i, int(pred_labels[i])]):.0%}', fontsize=6, color='green' if ok else 'red')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_reliability(probs, y_true, bins=15, title='Reliability diagram'):
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    accs, confs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        counts.append(mask.sum())
        accs.append(correct[mask].mean() if mask.any() else np.nan)
        confs.append(conf[mask].mean() if mask.any() else np.nan)
    counts = np.array(counts)
    accs, confs = np.array(accs), np.array(confs)
    valid = counts > 0
    ece = float(np.sum(counts[valid] / counts.sum() * np.abs(accs[valid] - confs[valid])))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    centers = (edges[:-1] + edges[1:]) / 2
    axes[0].bar(centers[valid], accs[valid], width=1 / bins, edgecolor='k', alpha=0.7, label='accuracy')
    axes[0].plot([0, 1], [0, 1], 'r--', label='hoàn hảo')
    axes[0].set_xlabel('confidence')
    axes[0].set_ylabel('accuracy')
    axes[0].set_title(f'{title} (ECE={ece:.4f})')
    axes[0].legend()
    axes[1].hist(conf, bins=bins, color='#6366f1')
    axes[1].set_title('Phân bố confidence')
    fig.tight_layout()
    return fig, ece


def plot_roc_pr(probs, y_true, class_names, max_classes=6):
    k = probs.shape[1]
    onehot = np.eye(k)[y_true]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fpr, tpr, _ = roc_curve(onehot.ravel(), probs.ravel())
    axes[0].plot(fpr, tpr, color='k', lw=2, label='micro-average')
    prec, rec, _ = precision_recall_curve(onehot.ravel(), probs.ravel())
    axes[1].plot(rec, prec, color='k', lw=2, label='micro-average')
    from sklearn.metrics import roc_auc_score
    aucs = []
    for c in range(k):
        if onehot[:, c].sum() > 0 and onehot[:, c].sum() < len(onehot):
            aucs.append((roc_auc_score(onehot[:, c], probs[:, c]), c))
    aucs.sort()
    show = [c for _, c in aucs[:max_classes // 2]] + [c for _, c in aucs[-max_classes // 2:]]
    for c in show:
        f, t, _ = roc_curve(onehot[:, c], probs[:, c])
        axes[0].plot(f, t, lw=1, label=short(class_names[c], 22))
        p, r, _ = precision_recall_curve(onehot[:, c], probs[:, c])
        axes[1].plot(r, p, lw=1, label=short(class_names[c], 22))
    axes[0].plot([0, 1], [0, 1], 'k--', lw=0.6)
    axes[0].set_title('ROC (OvR) – lớp thấp nhất / cao nhất')
    axes[0].set_xlabel('FPR')
    axes[0].set_ylabel('TPR')
    axes[1].set_title('Precision-Recall')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    macro_auc = float(np.mean([a for a, _ in aucs])) if aucs else float('nan')
    return fig, macro_auc


def plot_embedding(emb2d, labels, class_names, title='Embedding 2D', by_crop=False):
    fig, ax = plt.subplots(figsize=(11, 9))
    if by_crop:
        groups = np.array([class_names[int(l)].split('___')[0] for l in labels])
    else:
        groups = np.array([int(l) for l in labels])
    uniq = sorted(set(groups.tolist()))
    cmap = matplotlib.colormaps['tab20'] if len(uniq) <= 20 else matplotlib.colormaps['nipy_spectral'].resampled(len(uniq))
    for i, g in enumerate(uniq):
        m = groups == g
        label = g if by_crop else short(class_names[g], 20)
        ax.scatter(emb2d[m, 0], emb2d[m, 1], s=7, color=cmap(i), label=label, alpha=0.8)
    ax.legend(fontsize=5, ncol=2, markerscale=2, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_lr_range(df, suggestion=None, title='LR range test'):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df['lr'], df['raw_loss'], color='#cbd5e1', label='raw')
    ax.plot(df['lr'], df['loss'], color='#2563eb', label='smoothed')
    ax.set_xscale('log')
    if suggestion:
        ax.axvline(suggestion, color='r', ls='--', label=f'gợi ý ≈ {suggestion:.1e}')
    ax.set_xlabel('learning rate')
    ax.set_ylabel('loss')
    ax.set_title(title)
    ax.legend()
    return fig


def plot_overfit_curve(df, title='Overfit 1 batch'):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(df['step'], df['loss'])
    axes[0].set_yscale('log')
    axes[0].set_title('loss')
    axes[1].plot(df['step'], df['acc'], color='g')
    axes[1].set_title('accuracy')
    axes[2].plot(df['step'], df['grad_norm'], color='r')
    axes[2].set_yscale('log')
    axes[2].set_title('grad norm')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_param_distribution(summary_df, title='Phân bổ tham số theo tầng'):
    df = summary_df[summary_df['params'] > 0].copy()
    fig, axes = plt.subplots(1, 2, figsize=(max(14, 0.15 * len(df)), 5))
    axes[0].bar(range(len(df)), df['params'].values, color=np.where(df['trainable'] > 0, '#3b82f6', '#94a3b8'))
    axes[0].set_yscale('log')
    axes[0].set_title(f'{title} (xanh=train, xám=đóng băng)')
    axes[0].set_xlabel('thứ tự tầng')
    top = df.sort_values('params', ascending=False).head(15)
    axes[1].barh([f'{n} [{t}]' for n, t in zip(top['name'], top['type'])][::-1], top['params'].values[::-1], color='#f59e0b')
    axes[1].set_title('15 tầng nhiều tham số nhất')
    axes[1].tick_params(axis='y', labelsize=6)
    fig.tight_layout()
    return fig


def plot_architecture_blocks(top_df, title='Sơ đồ khối kiến trúc'):
    n = len(top_df)
    fig, ax = plt.subplots(figsize=(max(10, 2.3 * n), 3.8))
    ax.axis('off')
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1)
    for i, row in top_df.reset_index(drop=True).iterrows():
        frozen = row['trainable'] == 0 and row['params'] > 0
        color = '#cbd5e1' if frozen else ('#bfdbfe' if row['params'] > 0 else '#fde68a')
        ax.add_patch(matplotlib.patches.FancyBboxPatch((i + 0.06, 0.2), 0.82, 0.6, boxstyle='round,pad=0.02', fc=color, ec='#334155'))
        ax.text(i + 0.47, 0.64, row['name'], ha='center', va='center', fontsize=8, weight='bold')
        ax.text(i + 0.47, 0.5, row['type'], ha='center', va='center', fontsize=6)
        ax.text(i + 0.47, 0.38, str(row['output_shape']).replace(' ', ''), ha='center', va='center', fontsize=5.5)
        ax.text(i + 0.47, 0.27, f"{int(row['params']):,} tham số", ha='center', va='center', fontsize=5.5)
        if i < n - 1:
            ax.annotate('', xy=(i + 1.04, 0.5), xytext=(i + 0.9, 0.5), arrowprops=dict(arrowstyle='->'))
    ax.set_title(title)
    return fig


def plot_activation_functions():
    z = np.linspace(-6, 6, 400)
    funcs = {
        'step (perceptron)': (lambda v: (v >= 0).astype(float), lambda v: np.zeros_like(v)),
        'sigmoid': (lambda v: 1 / (1 + np.exp(-v)), lambda v: (1 / (1 + np.exp(-v))) * (1 - 1 / (1 + np.exp(-v)))),
        'tanh': (np.tanh, lambda v: 1 - np.tanh(v) ** 2),
        'ReLU': (lambda v: np.maximum(0, v), lambda v: (v > 0).astype(float)),
        'LeakyReLU': (lambda v: np.where(v > 0, v, 0.01 * v), lambda v: np.where(v > 0, 1.0, 0.01)),
        'SiLU': (lambda v: v / (1 + np.exp(-v)), lambda v: (1 / (1 + np.exp(-v))) * (1 + v * (1 - 1 / (1 + np.exp(-v))))),
    }
    fig, axes = plt.subplots(2, len(funcs), figsize=(3.2 * len(funcs), 6), sharex=True)
    for i, (name, (f, d)) in enumerate(funcs.items()):
        axes[0, i].plot(z, f(z), color='#2563eb')
        axes[0, i].set_title(name, fontsize=9)
        axes[1, i].plot(z, d(z), color='#ef4444')
        axes[1, i].set_xlabel('z')
    axes[0, 0].set_ylabel('σ(z)')
    axes[1, 0].set_ylabel("σ'(z)")
    fig.tight_layout()
    return fig


def plot_decision_boundary(predict_fn, X, y, title='Decision boundary', ax=None, resolution=200):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(5.5, 5))
    else:
        fig = ax.figure
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution), np.linspace(y_min, y_max, resolution))
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = np.asarray(predict_fn(grid)).reshape(xx.shape)
    ax.contourf(xx, yy, zz, levels=20, cmap='RdBu', alpha=0.6, vmin=0, vmax=1)
    ax.contour(xx, yy, zz, levels=[0.5], colors='k', linewidths=1.2)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdBu', edgecolors='k', s=36)
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    return fig


def plot_network_diagram(layer_sizes, layer_names=None, title='Kiến trúc mạng nơ-ron', weights=None, max_nodes=10):
    n = len(layer_sizes)
    if layer_names is None:
        layer_names = ['Tầng vào (input)'] + [f'Tầng ẩn {i} (hidden)' for i in range(1, n - 1)] + ['Tầng ra (output)']
    fig, ax = plt.subplots(figsize=(2.6 * n + 2, 6))
    ax.axis('off')
    shown = [min(s, max_nodes) for s in layer_sizes]
    positions = []
    for li, (s, sh) in enumerate(zip(layer_sizes, shown)):
        ys = np.linspace(0.1, 0.9, sh) if sh > 1 else np.array([0.5])
        positions.append([(li, y) for y in ys])
    for li in range(n - 1):
        for a in positions[li]:
            for b in positions[li + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color='#94a3b8', lw=0.4, alpha=0.6, zorder=1)
    colors = ['#bbf7d0'] + ['#bfdbfe'] * (n - 2) + ['#fecaca']
    for li, pts in enumerate(positions):
        for (x, y) in pts:
            ax.scatter([x], [y], s=360, color=colors[li], edgecolors='#1e293b', zorder=3)
        if layer_sizes[li] > shown[li]:
            ax.text(li, 0.5, '⋮', ha='center', va='center', fontsize=16, zorder=4)
        ax.text(li, 0.99, layer_names[li], ha='center', fontsize=9, weight='bold')
        ax.text(li, 0.02, f'{layer_sizes[li]} nơ-ron', ha='center', fontsize=8)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(title)
    return fig


def plot_mlp_first_layer_weights(model, image_size, n=32, title='Trọng số tầng ẩn đầu (nhìn như ảnh)'):
    w = model.net[1].weight.detach().cpu().float()
    n = min(n, w.shape[0])
    cols = 8
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    axes = np.atleast_1d(axes).flatten()
    for a in axes:
        a.axis('off')
    for i in range(n):
        img = w[i].view(3, image_size, image_size).permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        axes[i].imshow(img)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_history_band(histories, metric, title=None):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, runs in histories.items():
        series = [r[metric].values for r in runs if metric in r]
        if not series:
            continue
        m = min(len(s) for s in series)
        arr = np.stack([s[:m] for s in series])
        x = np.arange(1, m + 1)
        mean, std = arr.mean(0), arr.std(0)
        ax.plot(x, mean, label=name)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15)
    ax.set_xlabel('epoch')
    ax.set_ylabel(metric)
    ax.set_title(title or f'{metric} (mean ± std theo seed)')
    ax.legend(fontsize=6)
    return fig
