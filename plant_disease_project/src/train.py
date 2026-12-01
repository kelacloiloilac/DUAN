import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (balanced_accuracy_score, classification_report, f1_score,
                             precision_recall_fscore_support)

from . import config as C
from . import viz
from .data import compute_class_weights
from .debug import (LayerTracker, collect_embeddings, dead_unit_report, gradient_flow,
                    init_loss_check, record_activations)
from .model import (build_model, count_parameters, model_summary_df, set_train_mode,
                    top_level_summary)
from .tracking import (ExperimentLogger, WANDB_OK, log_artifact_files, log_df, log_fig,
                       safe_call, set_summary, wandb)


def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@torch.no_grad()
def evaluate(model, loader, device, criterion=None, keep_probs=False, amp_on=False):
    model.eval()
    ys, ps, probs_all = [], [], []
    loss_sum, total = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp_on):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * x.size(0)
        total += x.size(0)
        ys.append(y.cpu())
        ps.append(logits.argmax(1).cpu())
        if keep_probs:
            probs_all.append(logits.softmax(1).cpu())
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(ps).numpy()
    out = {
        'loss': loss_sum / max(total, 1),
        'acc': float((y_true == y_pred).mean()),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'balanced_acc': float(balanced_accuracy_score(y_true, y_pred)),
        'y_true': y_true,
        'y_pred': y_pred,
    }
    if keep_probs:
        out['probs'] = torch.cat(probs_all).numpy()
    return out


def run_epoch(model, loader, criterion, device, amp_on=False):
    return evaluate(model, loader, device, criterion, amp_on=amp_on)


def make_scheduler(optimizer, total_steps, warmup_steps, floor=0.01):
    def fn(step):
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return max(floor, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, state, run, tracker,
                    frozen, amp_on, grad_clip, log_every):
    set_train_mode(model, frozen)
    params = [p for p in model.parameters() if p.requires_grad]
    ys, ps = [], []
    loss_sum, total, nonfinite = 0.0, 0, 0
    gnorms = []
    start = time.time()
    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_on):
            logits = model(x)
        loss = criterion(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        track_now = batch_idx % log_every == 0
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1e9))
        finite = math.isfinite(gn)
        if finite and track_now:
            tracker.capture(model)
        if finite:
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
        else:
            nonfinite += 1
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if finite and track_now:
            tracker.finalize(model)
        state['step'] += 1
        preds = logits.detach().argmax(1)
        ys.append(y.cpu())
        ps.append(preds.cpu())
        loss_sum += loss.item() * x.size(0)
        total += x.size(0)
        if finite:
            gnorms.append(gn)
        if run is not None and track_now:
            run.log({
                'global_step': state['step'],
                'batch/loss': loss.item(),
                'batch/acc': float((preds == y).float().mean().item()),
                'batch/lr': optimizer.param_groups[0]['lr'],
                'batch/grad_norm': gn if finite else float('nan'),
            })
    elapsed = time.time() - start
    y_true = torch.cat(ys).numpy()
    y_pred = torch.cat(ps).numpy()
    return {
        'loss': loss_sum / max(total, 1),
        'acc': float((y_true == y_pred).mean()),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'grad_norm_mean': float(np.mean(gnorms)) if gnorms else float('nan'),
        'grad_norm_max': float(np.max(gnorms)) if gnorms else float('nan'),
        'nonfinite_steps': nonfinite,
        'epoch_time': elapsed,
        'images_per_sec': total / max(elapsed, 1e-9),
    }


def log_model_overview(run, model, image_size, device, num_classes, probe_x, probe_y, criterion, fig_dir, tag='model'):
    shape = (1, 3, image_size, image_size)
    summary = model_summary_df(model, shape, device='cpu')
    top = top_level_summary(model, shape, device='cpu')
    counts = count_parameters(model)
    log_df(run, 'tables/model_summary', summary, path=fig_dir / f'{tag}_summary.csv')
    log_df(run, 'tables/model_top_level', top, path=fig_dir / f'{tag}_top_level.csv')
    log_fig(run, 'figures/architecture_blocks', viz.plot_architecture_blocks(top, title=f'{tag}: sơ đồ khối'), path=fig_dir / f'{tag}_architecture_blocks.png')
    log_fig(run, 'figures/param_distribution', viz.plot_param_distribution(summary), path=fig_dir / f'{tag}_param_distribution.png')
    init = init_loss_check(model, [(probe_x, probe_y)], criterion, device, num_classes, batches=1)
    set_summary(run, params_total=counts['total'], params_trainable=counts['trainable'], params_frozen=counts['frozen'],
                init_loss_observed=init['observed'], init_loss_expected=init['expected'])
    return counts, init


def log_epoch_figures(run, model, loaders, probe_x, probe_y, criterion, device, label_names, history, tracker,
                      va, epoch, fig_dir, logger, run_id):
    tag = f'ep{epoch:03d}'
    num_classes = len(label_names)

    def confusion():
        fig, cm = viz.plot_confusion_matrix(va['y_true'], va['y_pred'], label_names, normalize=True, title=f'Val confusion matrix (chuẩn hoá) – epoch {epoch}')
        log_fig(run, 'figures/confusion_val_normalized', fig, epoch, fig_dir / f'confusion_val_{tag}.png')
        if run is not None:
            run.log({'figures/confusion_native': wandb.plot.confusion_matrix(y_true=va['y_true'].tolist(), preds=va['y_pred'].tolist(), class_names=label_names), 'epoch': epoch})

    def per_class():
        p, r, f, s = precision_recall_fscore_support(va['y_true'], va['y_pred'], labels=list(range(num_classes)), zero_division=0)
        rep = pd.DataFrame({'precision': p, 'recall': r, 'f1-score': f, 'support': s}, index=label_names)
        log_fig(run, 'figures/per_class_f1', viz.plot_per_class_metric(rep, label_names, 'f1-score', f'Val F1 theo lớp – epoch {epoch}'), epoch, fig_dir / f'per_class_f1_{tag}.png')

    def activations():
        df, samples = record_activations(model, probe_x, device)
        log_fig(run, 'figures/activation_stats', viz.plot_activation_stats(df, f'Kích hoạt theo tầng – epoch {epoch}'), epoch, fig_dir / f'activation_stats_{tag}.png')
        log_fig(run, 'figures/activation_hist', viz.plot_activation_histograms(samples, title=f'Histogram kích hoạt – epoch {epoch}'), epoch, fig_dir / f'activation_hist_{tag}.png')
        log_df(run, 'tables/activation_stats', df, epoch, fig_dir / f'activation_stats_{tag}.csv')

    def grad_flow():
        df, _ = gradient_flow(model, probe_x, probe_y, criterion, device)
        log_fig(run, 'figures/gradient_flow', viz.plot_gradient_flow(df, f'Gradient flow – epoch {epoch}'), epoch, fig_dir / f'gradient_flow_{tag}.png')
        log_df(run, 'tables/gradient_flow', df, epoch, fig_dir / f'gradient_flow_{tag}.csv')

    def weights():
        log_fig(run, 'figures/weight_hist', viz.plot_weight_histograms(model, tracker.names[:16], f'Trọng số – epoch {epoch}'), epoch, fig_dir / f'weight_hist_{tag}.png')
        if tracker.last_grad_samples:
            log_fig(run, 'figures/grad_hist', viz.plot_grad_histograms({k: tracker.last_grad_samples[k] for k in list(tracker.last_grad_samples)[:16]}, f'Gradient – epoch {epoch}'), epoch, fig_dir / f'grad_hist_{tag}.png')
        ldf = tracker.epoch_dataframe()
        if len(ldf):
            log_fig(run, 'figures/layer_tracker', viz.plot_layer_tracker(ldf, f'Theo dõi từng tầng – epoch {epoch}'), epoch, fig_dir / f'layer_tracker_{tag}.png')
            log_df(run, 'tables/layer_tracker', ldf, epoch, fig_dir / f'layer_tracker_{tag}.csv')

    def dead_units():
        df = dead_unit_report(model, loaders['val'], device)
        if len(df):
            log_df(run, 'tables/dead_units', df, epoch, fig_dir / f'dead_units_{tag}.csv')

    def predictions():
        model.eval()
        with torch.no_grad():
            preds = model(probe_x.to(device)).float().argmax(1).cpu()
        log_fig(run, 'figures/probe_predictions', viz.plot_batch_grid(probe_x, probe_y, label_names, preds, n=16, title=f'Dự đoán trên probe batch – epoch {epoch}'), epoch, fig_dir / f'probe_predictions_{tag}.png')

    def curves():
        log_fig(run, 'figures/learning_curves', viz.plot_learning_curves(history, f'Learning curves – tới epoch {epoch}'), epoch, fig_dir / f'learning_curves_{tag}.png')

    for label, fn in [('confusion', confusion), ('per_class', per_class), ('activations', activations), ('grad_flow', grad_flow),
                      ('weights', weights), ('dead_units', dead_units), ('predictions', predictions), ('curves', curves)]:
        safe_call(f'{label}@{epoch}', fn, logger=logger, run_id=run_id)


def log_final_figures(run, model, loaders, device, criterion, label_names, history_df, fig_dir, logger, run_id, amp_on):
    final = evaluate(model, loaders['val'], device, criterion, keep_probs=True, amp_on=amp_on)
    num_classes = len(label_names)
    out = {}

    def confusion():
        fig, cm = viz.plot_confusion_matrix(final['y_true'], final['y_pred'], label_names, normalize=False, title='Val confusion matrix (số mẫu) – best checkpoint')
        log_fig(run, 'final/confusion_counts', fig, None, fig_dir / 'final_confusion_counts.png')
        fig, cm = viz.plot_confusion_matrix(final['y_true'], final['y_pred'], label_names, normalize=True, title='Val confusion matrix (chuẩn hoá theo hàng) – best checkpoint')
        log_fig(run, 'final/confusion_normalized', fig, None, fig_dir / 'final_confusion_normalized.png')
        fig, df = viz.plot_top_confusions(cm if cm.dtype != float else cm, label_names, 20)
        log_fig(run, 'final/top_confusions', fig, None, fig_dir / 'final_top_confusions.png')
        log_df(run, 'final/top_confusions_table', df, None, fig_dir / 'final_top_confusions.csv')

    def report():
        rep = classification_report(final['y_true'], final['y_pred'], labels=list(range(num_classes)), target_names=label_names, zero_division=0, output_dict=True)
        rep_df = pd.DataFrame(rep).T
        log_df(run, 'final/classification_report', rep_df.reset_index().rename(columns={'index': 'class'}), None, fig_dir / 'final_classification_report.csv')
        log_fig(run, 'final/per_class_f1', viz.plot_per_class_metric(rep_df, label_names, 'f1-score', 'Val F1 theo lớp – best checkpoint'), None, fig_dir / 'final_per_class_f1.png')
        log_fig(run, 'final/per_class_recall', viz.plot_per_class_metric(rep_df, label_names, 'recall', 'Val recall theo lớp – best checkpoint'), None, fig_dir / 'final_per_class_recall.png')

    def reliability():
        fig, ece = viz.plot_reliability(final['probs'], final['y_true'])
        log_fig(run, 'final/reliability', fig, None, fig_dir / 'final_reliability.png')
        out['ece'] = ece
        set_summary(run, val_ece=ece)

    def roc():
        fig, auc = viz.plot_roc_pr(final['probs'], final['y_true'], label_names)
        log_fig(run, 'final/roc_pr', fig, None, fig_dir / 'final_roc_pr.png')
        out['macro_auc'] = auc
        set_summary(run, val_macro_auc=auc)

    def curves():
        log_fig(run, 'final/learning_curves', viz.plot_learning_curves(history_df, 'Learning curves – toàn bộ'), None, fig_dir / 'final_learning_curves.png')

    def embedding():
        emb, lab, _ = collect_embeddings(model, loaders['val'], device, max_samples=2000)
        reduced = PCA(n_components=min(50, emb.shape[1], emb.shape[0] - 1)).fit_transform(emb)
        tsne = TSNE(n_components=2, init='pca', perplexity=30, random_state=0).fit_transform(reduced)
        log_fig(run, 'final/embedding_tsne_class', viz.plot_embedding(tsne, lab, label_names, 't-SNE embedding tầng áp chót – theo lớp'), None, fig_dir / 'final_tsne_class.png')
        log_fig(run, 'final/embedding_tsne_crop', viz.plot_embedding(tsne, lab, label_names, 't-SNE embedding tầng áp chót – theo loại cây', by_crop=True), None, fig_dir / 'final_tsne_crop.png')

    for label, fn in [('confusion', confusion), ('report', report), ('reliability', reliability), ('roc', roc), ('curves', curves), ('embedding', embedding)]:
        safe_call(f'final_{label}', fn, logger=logger, run_id=run_id)
    return final, out


def fit(model, loaders, epochs, device, learning_rate, class_weights, checkpoint_path, logger, run_id, experiment_name,
        wandb_run=None, label_names=None, frozen=False, run_config=None, image_size=224, seed=None,
        weight_decay=C.WEIGHT_DECAY, patience=C.PATIENCE, heavy_every=C.HEAVY_EVERY, fig_dir=None,
        use_amp=C.USE_AMP, grad_clip=C.GRAD_CLIP, warmup_epochs=C.WARMUP_EPOCHS,
        max_tracked_layers=C.MAX_TRACKED_LAYERS, batch_log_every=C.BATCH_LOG_EVERY,
        watch_model=C.WATCH_MODEL, upload_checkpoint=C.UPLOAD_CHECKPOINTS, history_path=None):
    run = wandb_run
    device = torch.device(device)
    fig_dir = Path(fig_dir) if fig_dir is not None else Path('outputs') / 'figures' / run_id
    fig_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(label_names)
    amp_on = bool(use_amp and device.type == 'cuda')
    model.to(device)
    weights = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    steps_per_epoch = len(loaders['train'])
    scheduler = make_scheduler(optimizer, epochs * steps_per_epoch, warmup_epochs * steps_per_epoch)
    scaler = torch.amp.GradScaler('cuda', enabled=amp_on)
    tracker = LayerTracker(model, max_tracked_layers)
    probe_x, probe_y = next(iter(loaders['val']))
    probe_x, probe_y = probe_x[:32], probe_y[:32]
    state = {'step': 0}

    logger.log('run_started', run_id=run_id, experiment=experiment_name, seed=seed, epochs=epochs, learning_rate=learning_rate,
               weighted_loss=weights is not None, frozen=frozen, amp=amp_on, device=str(device), config=run_config)
    counts, init = log_model_overview(run, model, image_size, device, num_classes, probe_x, probe_y, criterion, fig_dir, tag=experiment_name)
    print(f'  tham số: tổng={counts["total"]:,} train={counts["trainable"]:,} | loss khởi tạo={init["observed"]:.3f} (kỳ vọng ≈ {init["expected"]:.3f})')
    if run is not None and watch_model:
        try:
            run.watch(model, log='all', log_freq=200, log_graph=False)
        except Exception as e:
            print(f'[W&B] watch lỗi: {e}')

    best_f1, best_epoch, bad = -1.0, 0, 0
    history = []
    stopped_early = False
    for epoch in range(1, epochs + 1):
        tracker.reset()
        tr = train_one_epoch(model, loaders['train'], criterion, optimizer, scheduler, scaler, device, state, run, tracker,
                             frozen, amp_on, grad_clip, batch_log_every)
        va = evaluate(model, loaders['val'], device, criterion, amp_on=amp_on)
        lr_now = optimizer.param_groups[0]['lr']
        improved = va['macro_f1'] > best_f1
        if improved:
            best_f1, best_epoch, bad = va['macro_f1'], epoch, 0
            torch.save({
                'model_state': model.state_dict(), 'val_macro_f1': best_f1, 'epoch': epoch,
                'experiment': experiment_name, 'run_id': run_id, 'seed': seed,
                'config': {'arch': (run_config or {}).get('arch'), 'image_size': image_size, 'num_classes': num_classes,
                           'freeze': frozen, 'pretrained': False},
                'label_names': label_names,
            }, checkpoint_path)
        else:
            bad += 1
        row = {
            'epoch': epoch,
            'train_loss': tr['loss'], 'train_acc': tr['acc'], 'train_macro_f1': tr['macro_f1'],
            'val_loss': va['loss'], 'val_acc': va['acc'], 'val_macro_f1': va['macro_f1'],
            'val_weighted_f1': va['weighted_f1'], 'val_balanced_acc': va['balanced_acc'],
            'lr': lr_now, 'grad_norm_mean': tr['grad_norm_mean'], 'grad_norm_max': tr['grad_norm_max'],
            'nonfinite_steps': tr['nonfinite_steps'], 'epoch_time': tr['epoch_time'], 'images_per_sec': tr['images_per_sec'],
        }
        history.append(row)

        payload = {
            'epoch': epoch,
            'train/loss': tr['loss'], 'train/acc': tr['acc'], 'train/macro_f1': tr['macro_f1'],
            'val/loss': va['loss'], 'val/acc': va['acc'], 'val/macro_f1': va['macro_f1'],
            'val/weighted_f1': va['weighted_f1'], 'val/balanced_acc': va['balanced_acc'],
            'val/gap_loss': va['loss'] - tr['loss'], 'val/gap_f1': tr['macro_f1'] - va['macro_f1'],
            'lr/lr': lr_now,
            'grad/global_norm_mean': tr['grad_norm_mean'], 'grad/global_norm_max': tr['grad_norm_max'],
            'grad/nonfinite_steps': tr['nonfinite_steps'],
            'time/epoch_sec': tr['epoch_time'], 'time/images_per_sec': tr['images_per_sec'],
            'best/val_macro_f1': best_f1, 'best/epoch': best_epoch,
        }
        if device.type == 'cuda':
            payload['gpu/mem_alloc_mb'] = torch.cuda.memory_allocated(device) / 2 ** 20
            payload['gpu/mem_reserved_mb'] = torch.cuda.memory_reserved(device) / 2 ** 20
        p, r, f, s = precision_recall_fscore_support(va['y_true'], va['y_pred'], labels=list(range(num_classes)), zero_division=0)
        for i, name in enumerate(label_names):
            payload[f'perclass_f1/{name}'] = float(f[i])
        for n, v in tracker.epoch_means().items():
            k = n.replace('.', '/')
            payload[f'layers_grad/{k}'] = v['grad']
            payload[f'layers_weight/{k}'] = v['weight']
            payload[f'layers_ratio/{k}'] = v['ratio']
        params = dict(model.named_parameters())
        payload['weights/global_norm'] = float(torch.sqrt(sum((p_.detach().float() ** 2).sum() for p_ in params.values())).item())
        if run is not None:
            for n in tracker.names[:12]:
                k = n.replace('.', '/')
                payload[f'hist_weights/{k}'] = wandb.Histogram(params[n].detach().float().cpu().numpy().ravel())
                if n in tracker.last_grad_samples:
                    payload[f'hist_grads/{k}'] = wandb.Histogram(tracker.last_grad_samples[n])
        act_df, _ = safe_call('act_scalars', record_activations, model, probe_x, device, logger=logger, run_id=run_id) or (None, None)
        if act_df is not None and len(act_df):
            relu_rows = act_df[act_df['type'].isin(['ReLU', 'LeakyReLU'])]
            payload['act/mean_zero_frac_relu'] = float(relu_rows['zero_frac'].mean()) if len(relu_rows) else float('nan')
            payload['act/max_abs'] = float(act_df['abs_max'].max())
            payload['act/nonfinite_layers'] = float(act_df['has_nan'].sum() + act_df['has_inf'].sum())
        if run is not None:
            run.log(payload)

        logger.log('epoch_end', run_id=run_id, experiment=experiment_name, seed=seed, **row)
        print(f'  epoch {epoch:03d}/{epochs} | train loss {tr["loss"]:.4f} f1 {tr["macro_f1"]:.4f} | val loss {va["loss"]:.4f} f1 {va["macro_f1"]:.4f} acc {va["acc"]:.4f} | lr {lr_now:.2e} | gn {tr["grad_norm_mean"]:.3f} | {tr["epoch_time"]:.0f}s{" *" if improved else ""}')

        if epoch == 1 or epoch % heavy_every == 0 or epoch == epochs or bad >= patience:
            log_epoch_figures(run, model, loaders, probe_x, probe_y, criterion, device, label_names, history, tracker, va, epoch, fig_dir, logger, run_id)
        if bad >= patience:
            stopped_early = True
            print(f'  dừng sớm tại epoch {epoch} (không cải thiện {patience} epoch)')
            break

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state_dict['model_state'])
    history_df = pd.DataFrame(history)
    if history_path is not None:
        Path(history_path).parent.mkdir(parents=True, exist_ok=True)
        history_df.to_csv(history_path, index=False)
    final, extra = log_final_figures(run, model, loaders, device, criterion, label_names, history_df, fig_dir, logger, run_id, amp_on)
    set_summary(run, status='success', best_val_macro_f1=best_f1, best_epoch=best_epoch, stopped_early=stopped_early,
                final_val_acc=final['acc'], final_val_weighted_f1=final['weighted_f1'], final_val_balanced_acc=final['balanced_acc'])
    if run is not None and upload_checkpoint:
        safe_call('upload_artifacts', log_artifact_files, run, f'{run_id}-checkpoint', 'model', [checkpoint_path], logger=logger, run_id=run_id)
        if history_path is not None:
            safe_call('upload_history', log_artifact_files, run, f'{run_id}-history', 'history', [history_path], logger=logger, run_id=run_id)
    logger.log('run_completed', run_id=run_id, experiment=experiment_name, seed=seed, best_val_macro_f1=best_f1, best_epoch=best_epoch,
               epochs_run=len(history), stopped_early=stopped_early, final_val_acc=final['acc'], **extra)
    if run is not None:
        try:
            run.unwatch(model)
        except Exception:
            pass
    return model, history


def load_checkpoint_model(ckpt_path, device, arch=None):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = state['config']
    arch = arch or cfg.get('arch')
    model = build_model(arch, cfg['num_classes'], pretrained=False, freeze_backbone=False, image_size=cfg['image_size'])
    model.load_state_dict(state['model_state'])
    model.to(device).eval()
    return model, state


def completed_run_ids(log_path):
    return ExperimentLogger(log_path).completed_run_ids()
