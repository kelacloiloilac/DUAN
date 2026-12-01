import copy
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import penultimate_module, set_train_mode


def select_param_names(model, max_layers=24):
    names = [n for n, p in model.named_parameters() if p.requires_grad and p.dim() > 1]
    if len(names) <= max_layers:
        return names
    idx = np.linspace(0, len(names) - 1, max_layers).round().astype(int)
    return [names[i] for i in sorted(set(idx.tolist()))]


class LayerTracker:
    def __init__(self, model, max_layers=24):
        self.names = select_param_names(model, max_layers)
        self.reset()

    def reset(self):
        self.sums = {n: {'grad': 0.0, 'weight': 0.0, 'ratio': 0.0, 'count': 0} for n in self.names}
        self.pending = {}
        self.last_grad_samples = {}

    def capture(self, model):
        params = dict(model.named_parameters())
        self.pending = {}
        for n in self.names:
            p = params[n]
            if p.grad is None:
                continue
            self.pending[n] = (p.detach().clone(), p.grad.detach().float().norm().item(), p.detach().float().norm().item())
            flat = p.grad.detach().float().flatten()
            if flat.numel() > 50000:
                flat = flat[torch.randint(0, flat.numel(), (50000,), device=flat.device)]
            self.last_grad_samples[n] = flat.cpu().numpy()

    def finalize(self, model):
        params = dict(model.named_parameters())
        for n, (old, gn, wn) in self.pending.items():
            delta = (params[n].detach() - old).float().norm().item()
            s = self.sums[n]
            s['grad'] += gn
            s['weight'] += wn
            s['ratio'] += delta / (wn + 1e-12)
            s['count'] += 1
        self.pending = {}

    def epoch_means(self):
        out = {}
        for n, s in self.sums.items():
            if s['count'] == 0:
                continue
            out[n] = {k: s[k] / s['count'] for k in ['grad', 'weight', 'ratio']}
        return out

    def epoch_dataframe(self):
        rows = []
        for n, v in self.epoch_means().items():
            rows.append({'name': n, 'grad_norm': v['grad'], 'weight_norm': v['weight'], 'update_ratio': v['ratio']})
        return pd.DataFrame(rows)


class ActivationRecorder:
    def __init__(self, model, max_layers=40, types=(nn.Conv2d, nn.Linear, nn.ReLU, nn.SiLU, nn.Sigmoid, nn.Tanh, nn.LeakyReLU, nn.BatchNorm2d, nn.BatchNorm1d)):
        self.stats = {}
        self.samples = {}
        self.handles = []
        mods = [(n, m) for n, m in model.named_modules() if isinstance(m, types) and n != '']
        if len(mods) > max_layers:
            idx = np.linspace(0, len(mods) - 1, max_layers).round().astype(int)
            mods = [mods[i] for i in sorted(set(idx.tolist()))]
        self.names = [n for n, _ in mods]
        for n, m in mods:
            self.handles.append(m.register_forward_hook(self._hook(n)))

    def _hook(self, name):
        def fn(module, inputs, output):
            if not torch.is_tensor(output):
                return
            t = output.detach().float()
            flat = t.flatten()
            self.stats[name] = {
                'name': name,
                'type': module.__class__.__name__,
                'mean': flat.mean().item(),
                'std': flat.std().item() if flat.numel() > 1 else 0.0,
                'abs_max': flat.abs().max().item(),
                'zero_frac': (flat == 0).float().mean().item(),
                'neg_frac': (flat < 0).float().mean().item(),
                'has_nan': float(torch.isnan(flat).any().item()),
                'has_inf': float(torch.isinf(flat).any().item()),
            }
            step = max(1, flat.numel() // 20000)
            self.samples[name] = flat[::step][:20000].cpu().numpy()
        return fn

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def dataframe(self):
        return pd.DataFrame([self.stats[n] for n in self.names if n in self.stats])


def record_activations(model, batch, device, max_layers=40):
    rec = ActivationRecorder(model, max_layers=max_layers)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(batch.to(device))
    model.train(was_training)
    df = rec.dataframe()
    samples = dict(rec.samples)
    rec.remove()
    return df, samples


def dead_unit_report(model, loader, device, max_batches=8):
    relu_like = [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.ReLU, nn.LeakyReLU))]
    alive = {}
    totals = {}

    def make(name):
        def fn(module, inputs, output):
            if output.dim() == 4:
                fired = (output.detach() > 0).float().sum(dim=(0, 2, 3))
                count = output.shape[0] * output.shape[2] * output.shape[3]
            else:
                fired = (output.detach() > 0).float().sum(dim=0)
                count = output.shape[0]
            alive[name] = alive.get(name, 0) + fired.cpu()
            totals[name] = totals.get(name, 0) + count
        return fn

    handles = [m.register_forward_hook(make(n)) for n, m in relu_like]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(loader):
            if i >= max_batches:
                break
            model(x.to(device))
    model.train(was_training)
    for h in handles:
        h.remove()
    rows = []
    for n in alive:
        rate = alive[n] / max(totals[n], 1)
        rows.append({
            'name': n, 'units': int(rate.numel()),
            'dead_units': int((rate == 0).sum().item()),
            'dead_frac': float((rate == 0).float().mean().item()),
            'mean_fire_rate': float(rate.mean().item()),
        })
    return pd.DataFrame(rows)


def gradient_flow(model, batch, labels, criterion, device):
    clone = copy.deepcopy(model).to(device)
    set_train_mode(clone, frozen=not any(p.requires_grad for p in list(clone.parameters())[:1]))
    clone.zero_grad(set_to_none=True)
    logits = clone(batch.to(device))
    loss = criterion(logits, labels.to(device))
    loss.backward()
    rows = []
    for n, p in clone.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        w = p.detach().float()
        rows.append({
            'name': n,
            'grad_mean_abs': g.abs().mean().item(),
            'grad_max_abs': g.abs().max().item(),
            'grad_norm': g.norm().item(),
            'weight_norm': w.norm().item(),
            'grad_to_weight': g.norm().item() / (w.norm().item() + 1e-12),
            'numel': p.numel(),
        })
    del clone
    return pd.DataFrame(rows), float(loss.item())


def expected_init_loss(num_classes):
    return math.log(num_classes)


@torch.no_grad()
def init_loss_check(model, loader, criterion, device, num_classes, batches=4):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(loader):
        if i >= batches:
            break
        losses.append(criterion(model(x.to(device)), y.to(device)).item())
    return {'observed': float(np.mean(losses)), 'expected': expected_init_loss(num_classes)}


def overfit_single_batch(model, batch, labels, device, lr=1e-3, steps=150, weight_decay=0.0):
    clone = copy.deepcopy(model).to(device)
    clone.train()
    optimizer = torch.optim.AdamW([p for p in clone.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    x, y = batch.to(device), labels.to(device)
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = clone(x)
        loss = criterion(logits, y)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(clone.parameters(), 1e9).item()
        optimizer.step()
        history.append({'step': step, 'loss': loss.item(), 'acc': (logits.argmax(1) == y).float().mean().item(), 'grad_norm': gn})
    del clone
    return pd.DataFrame(history)


def lr_range_test(model, loader, device, start_lr=1e-7, end_lr=1.0, steps=100, weight_decay=0.0, beta=0.9):
    clone = copy.deepcopy(model).to(device)
    clone.train()
    optimizer = torch.optim.AdamW([p for p in clone.parameters() if p.requires_grad], lr=start_lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    mult = (end_lr / start_lr) ** (1.0 / steps)
    lr = start_lr
    avg, best = 0.0, float('inf')
    lrs, losses, raw = [], [], []
    iterator = iter(loader)
    for step in range(steps):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        for g in optimizer.param_groups:
            g['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(clone(x.to(device)), y.to(device))
        if not torch.isfinite(loss):
            break
        loss.backward()
        optimizer.step()
        avg = beta * avg + (1 - beta) * loss.item()
        smooth = avg / (1 - beta ** (step + 1))
        lrs.append(lr)
        losses.append(smooth)
        raw.append(loss.item())
        best = min(best, smooth)
        if smooth > 4 * best and step > 10:
            break
        lr *= mult
    del clone
    lrs_a, losses_a = np.array(lrs), np.array(losses)
    suggestion = None
    if len(losses_a) > 5:
        grads = np.gradient(losses_a, np.log10(lrs_a))
        suggestion = float(lrs_a[int(np.argmin(grads))])
    return pd.DataFrame({'lr': lrs, 'loss': losses, 'raw_loss': raw}), suggestion


def short_training_ratios(model, loader, device, lr=1e-3, steps=30, weight_decay=1e-4, max_layers=24):
    clone = copy.deepcopy(model).to(device)
    clone.train()
    tracker = LayerTracker(clone, max_layers)
    optimizer = torch.optim.AdamW([p for p in clone.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    iterator = iter(loader)
    losses = []
    for _ in range(steps):
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            x, y = next(iterator)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(clone(x.to(device)), y.to(device))
        loss.backward()
        tracker.capture(clone)
        optimizer.step()
        tracker.finalize(clone)
        losses.append(loss.item())
    df = tracker.epoch_dataframe()
    del clone
    return df, losses


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        self.handle = layer.register_forward_hook(self._forward)

    def _forward(self, module, inputs, output):
        self.acts = output
        output.register_hook(self._backward)

    def _backward(self, grad):
        self.grads = grad

    def remove(self):
        self.handle.remove()

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x = x.clone().requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = logits.softmax(1)
        if class_idx is None:
            class_idx = logits.argmax(1)
        elif not torch.is_tensor(class_idx):
            class_idx = torch.full((x.shape[0],), int(class_idx), device=x.device, dtype=torch.long)
        score = logits.gather(1, class_idx.view(-1, 1)).sum()
        score.backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)
        flat = cam.flatten(1)
        mn = flat.min(1)[0].view(-1, 1, 1, 1)
        mx = flat.max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - mn) / (mx - mn + 1e-8)
        return cam.squeeze(1).detach().cpu().numpy(), probs.detach().cpu(), class_idx.detach().cpu()


@torch.no_grad()
def collect_embeddings(model, loader, device, max_samples=3000):
    module = penultimate_module(model)
    store = []
    handle = module.register_forward_hook(lambda m, i, o: store.append(i[0].detach().flatten(1).float().cpu()))
    model.eval()
    labels, preds, count = [], [], 0
    for x, y in loader:
        logits = model(x.to(device))
        labels.append(y)
        preds.append(logits.argmax(1).cpu())
        count += x.shape[0]
        if count >= max_samples:
            break
    handle.remove()
    return torch.cat(store).numpy(), torch.cat(labels).numpy(), torch.cat(preds).numpy()


@torch.no_grad()
def stage_feature_maps(model, x, stages, device):
    outputs = {}
    handles = []
    for name, module in stages:
        handles.append(module.register_forward_hook(lambda m, i, o, name=name: outputs.__setitem__(name, o.detach().cpu())))
    model.eval()
    model(x.to(device))
    for h in handles:
        h.remove()
    return outputs
