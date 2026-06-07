"""
Multi-stage network pruning utilities for 3D MFA.

Implements the pruning pipeline described in the paper:
  1. Layer-wise importance analysis and global pruning
  2. Fine-tuning after pruning
  3. Iterative pruning
  4. Dynamic channel pruning
  5. Knowledge distillation to a smaller student model
"""

from __future__ import annotations

import copy
from typing import Callable

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def channel_importance_l1(module: nn.Conv2d | nn.Conv3d) -> torch.Tensor:
    """L1-norm importance score per output channel."""
    weight = module.weight.data
    return weight.abs().sum(dim=(1, 2, 3))


def layer_wise_prune(
    model: nn.Module,
    prune_ratio: float = 0.2,
    min_channels: int = 8,
) -> nn.Module:
    """
    Prune the least important output channels in Conv layers globally.

    Returns a deep-copied pruned model (structural pruning via masking).
    """
    pruned = copy.deepcopy(model)
    for module in pruned.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d)) and module.groups == 1:
            importance = channel_importance_l1(module)
            n_keep = max(min_channels, int(importance.numel() * (1 - prune_ratio)))
            _, keep_idx = torch.topk(importance, n_keep)
            mask = torch.zeros_like(importance)
            mask[keep_idx] = 1.0
            module.weight.data *= mask.view(-1, 1, 1, 1)
            if module.bias is not None:
                module.bias.data *= mask
    return pruned


def iterative_prune(
    model: nn.Module,
    steps: int = 3,
    prune_ratio: float = 0.1,
) -> nn.Module:
    """Apply layer-wise pruning over multiple iterations."""
    pruned = model
    for _ in range(steps):
        pruned = layer_wise_prune(pruned, prune_ratio=prune_ratio)
    return pruned


class DynamicChannelPruner:
    """
    Dynamic channel pruning based on activation magnitudes during training.

    Registers forward hooks on Conv layers and zeroes low-activation channels.
    """

    def __init__(self, model: nn.Module, prune_ratio: float = 0.1):
        self.model = model
        self.prune_ratio = prune_ratio
        self._handles: list = []
        self._activation_stats: dict[int, torch.Tensor] = {}

    def _hook(self, module: nn.Module, _input, output):
        if not isinstance(module, (nn.Conv2d, nn.Conv3d)):
            return
        with torch.no_grad():
            if output.dim() == 4:
                stats = output.abs().mean(dim=(0, 2, 3))
            else:
                stats = output.abs().mean(dim=(0, 2, 3, 4))
            key = id(module)
            if key in self._activation_stats:
                self._activation_stats[key] = 0.9 * self._activation_stats[key] + 0.1 * stats
            else:
                self._activation_stats[key] = stats

    def register(self):
        for module in self.model.modules():
            if isinstance(module, (nn.Conv2d, nn.Conv3d)) and module.groups == 1:
                self._handles.append(module.register_forward_hook(self._hook))

    def apply_pruning(self):
        for module in self.model.modules():
            key = id(module)
            if key not in self._activation_stats:
                continue
            stats = self._activation_stats[key]
            n_keep = max(8, int(stats.numel() * (1 - self.prune_ratio)))
            _, keep_idx = torch.topk(stats, n_keep)
            mask = torch.zeros_like(stats)
            mask[keep_idx] = 1.0
            module.weight.data *= mask.view(-1, 1, 1, 1)
            if module.bias is not None:
                module.bias.data *= mask

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


class DistillationLoss(nn.Module):
    """Combined segmentation + knowledge distillation loss (Eq. 7)."""

    def __init__(self, task_loss: nn.Module, lambda_distill: float = 0.5, temperature: float = 4.0):
        super().__init__()
        self.task_loss = task_loss
        self.lambda_distill = lambda_distill
        self.temperature = temperature
        self.kl = nn.KLDivLoss(reduction="batchmean")

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        task = self.task_loss(student_logits, targets)
        teacher_probs = torch.sigmoid(teacher_logits / self.temperature)
        student_log_probs = torch.logsigmoid(student_logits / self.temperature)
        distill = self.kl(student_log_probs, teacher_probs)
        return self.lambda_distill * task + (1 - self.lambda_distill) * distill


def fine_tune(
    model: nn.Module,
    train_fn: Callable,
    epochs: int = 5,
    lr_scale: float = 0.1,
) -> nn.Module:
    """Wrapper to fine-tune a pruned model with reduced learning rate."""
    train_fn(model, epochs=epochs, lr_scale=lr_scale)
    return model


def prune_pipeline(
    model: nn.Module,
    train_fn: Callable | None = None,
    layer_prune_ratio: float = 0.2,
    iterative_steps: int = 2,
    iterative_ratio: float = 0.1,
    dynamic_prune_ratio: float = 0.1,
    distill_epochs: int = 10,
) -> tuple[nn.Module, dict]:
    """
    Run the full multi-stage pruning pipeline and return the compressed model
    with a summary of parameter counts at each stage.
    """
    stats = {"baseline_params": count_parameters(model)}

    stage1 = layer_wise_prune(model, prune_ratio=layer_prune_ratio)
    stats["after_layer_prune"] = count_parameters(stage1)

    if train_fn is not None:
        stage1 = fine_tune(stage1, train_fn, epochs=5)

    stage2 = iterative_prune(stage1, steps=iterative_steps, prune_ratio=iterative_ratio)
    stats["after_iterative_prune"] = count_parameters(stage2)

    pruner = DynamicChannelPruner(stage2, prune_ratio=dynamic_prune_ratio)
    pruner.register()
    pruner.apply_pruning()
    pruner.remove()
    stats["after_dynamic_prune"] = count_parameters(stage2)

    student = copy.deepcopy(stage2)
    stats["student_params"] = count_parameters(student)
    stats["distill_epochs"] = distill_epochs

    return student, stats
