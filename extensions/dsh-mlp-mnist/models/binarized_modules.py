import math

import torch
import torch.nn as nn


class Binarize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, alpha):
        ctx.save_for_backward(input)
        ctx.alpha = alpha
        s = input.sign()
        # Match inference/export convention: force sign(0) -> +1 (no zeros in binary path).
        return torch.where(s == 0, torch.ones_like(s), s)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        alpha = ctx.alpha

        mask = (input.abs() <= alpha).to(dtype=grad_output.dtype)
        grad_input = grad_output * mask

        return grad_input, None

def xnor_alpha_from_weight_org(weight_org: torch.Tensor) -> torch.Tensor:
    """XNOR-Net alpha (per output neuron).

    For a weight matrix W of shape (out_features, in_features):
        alpha[o] = mean(|W[o, :]|)
    This is always >= 0.
    """
    return weight_org.abs().mean(dim=1)


def _ensure_org(param: torch.Tensor):
    if not hasattr(param, 'org'):
        param.org = param.data.detach().clone()
    if param.org.device != param.device or param.org.dtype != param.dtype:
        param.org = param.org.to(device=param.device, dtype=param.dtype)


def binarized(input, alpha):
    return Binarize.apply(input, alpha)


class ReSTEBinarize(torch.autograd.Function):
    """ICCV 2023 ReSTE: sign forward with the rectified power derivative."""

    @staticmethod
    def forward(ctx, input, order, threshold, interval):
        ctx.save_for_backward(input)
        ctx.order = float(order)
        ctx.threshold = float(threshold)
        ctx.interval = float(interval)
        s = input.sign()
        return torch.where(s == 0, torch.ones_like(s), s)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        order = ctx.order
        threshold = ctx.threshold
        interval = ctx.interval
        abs_input = input.abs()
        derivative = torch.zeros_like(input, dtype=grad_output.dtype)
        central = abs_input <= interval
        regular = (abs_input > interval) & (abs_input <= threshold)
        derivative[central] = interval ** (1.0 / order - 1.0)
        derivative[regular] = (1.0 / order) * abs_input[regular].pow((1.0 - order) / order)
        return grad_output * derivative, None, None, None


def reste_binarized(input, order=1.0, threshold=1.5, interval=0.1):
    if order < 1.0:
        raise ValueError("ReSTE order must be >= 1.")
    if not (0.0 < interval < threshold):
        raise ValueError("ReSTE requires 0 < interval < threshold.")
    return ReSTEBinarize.apply(input, order, threshold, interval)


def reste_order_at_epoch(epoch_index: int, epochs: int, order_end: float = 3.0) -> float:
    """Official cosine progression, with a zero-based training epoch index."""
    if epochs <= 0 or not 0 <= epoch_index < epochs:
        raise ValueError("Expected 0 <= epoch_index < epochs and epochs > 0.")
    if order_end < 1.0:
        raise ValueError("ReSTE order_end must be >= 1.")
    ratio = epoch_index / epochs
    beta = 1.0 - math.cos(ratio * math.pi * 0.5)
    return 1.0 + beta * (order_end - 1.0)


class BinarizeLinearXNOR(nn.Linear):
    """Binary linear layer with optional XNOR-style per-output scaling.

    - Weights/activations are binarized with sign() + alpha-controlled surrogate (DSH).
    - Optional per-output scale alpha is computed from mean(|W_org|) (XNOR-Net).
    """

    def __init__(
        self,
        in_features,
        out_features,
        binarize_input=True,
        xnor_scale=False,
        xnor_global_alpha=False,
        dsh_alpha_init: float = 0.03,
        dsh_ema_decay: float = 0.9,
    ):
        super().__init__(in_features, out_features, bias=False)
        self.binarize_input = bool(binarize_input)
        self.xnor_scale = bool(xnor_scale)
        self.xnor_global_alpha = bool(xnor_global_alpha)

        self.weight.org = self.weight.data.clone()

        self.surrogate = "dsh"
        self.reste_order = 1.0
        self.reste_threshold = 1.5
        self.reste_interval = 0.1

        # Dynamic Surrogate Hardening (DSH) state (training only)
        self.alpha = float(dsh_alpha_init)
        self.flip_ema = 1.0
        self.grad_ema = 1.0
        self.grad_ref_ema = 0.0
        self.prev_sign = None
        self.ema_decay = float(dsh_ema_decay)
        self.flip_rate_last = 0.0
        self.flip_events_total = 0
        self.flip_observations = 0
        self.register_buffer("flip_counts", None, persistent=False)

    def enable_detailed_flip_tracking(self):
        """Track per-weight repeated flips for reviewer-facing diagnostics."""
        # Use the actual parameter device. weight.org is a plain tensor and may
        # still be on CPU immediately after model.to("cuda").
        self.flip_counts = torch.zeros_like(self.weight, dtype=torch.int32)

    def flip_diagnostics(self):
        total_weights = int(self.weight.org.numel())
        result = {
            "flip_rate_last": float(self.flip_rate_last),
            "flip_events_total": int(self.flip_events_total),
            "flip_observations": int(self.flip_observations),
            "cumulative_flips_per_weight": float(self.flip_events_total / max(total_weights, 1)),
            "sign_persistence_last": float(1.0 - self.flip_rate_last),
        }
        if self.flip_counts is not None:
            result["ever_flipped_frac"] = float((self.flip_counts > 0).float().mean().item())
            result["repeated_flip_frac"] = float((self.flip_counts > 1).float().mean().item())
        return result

    def forward(self, input):
        if self.binarize_input:
            # Keep activation surrogate wide for stable training (DSH targets weights).
            input_b = binarized(input, 1.0)
        else:
            input_b = input

        _ensure_org(self.weight)

        # Use alpha-controlled surrogate in the computation graph.
        # Avoid writing into .data here; that would sever autograd.
        if self.surrogate == "reste":
            weight_b = reste_binarized(
                self.weight, self.reste_order, self.reste_threshold, self.reste_interval
            )
        else:
            weight_b = binarized(self.weight, self.alpha)

        # Flip-rate EMA on real weights (training only; keep inference/eval side-effect free)
        if self.training:
            with torch.no_grad():
                s = self.weight.org.sign()
                current_sign = torch.where(s == 0, torch.ones_like(s), s)
                if self.prev_sign is not None:
                    changed = current_sign != self.prev_sign
                    changed_count = int(changed.sum().item())
                    flip = changed_count / max(int(changed.numel()), 1)
                    self.flip_rate_last = float(flip)
                    self.flip_events_total += changed_count
                    self.flip_observations += 1
                    if self.flip_counts is not None:
                        self.flip_counts.add_(changed.to(dtype=torch.int32))
                    self.flip_ema = self.ema_decay * self.flip_ema + (1 - self.ema_decay) * flip
                self.prev_sign = current_sign.clone()

        out = nn.functional.linear(input_b, weight_b, None)

        if self.xnor_scale:
            alpha_vec = xnor_alpha_from_weight_org(self.weight.org)  # (out_features,)
            if self.xnor_global_alpha:
                alpha = alpha_vec.mean()  # scalar
                out = out * alpha
            else:
                out = out * alpha_vec.view(1, -1)

        return out
