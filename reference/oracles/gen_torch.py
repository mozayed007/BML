#!/usr/bin/env python3
"""Generate Stage 5 PyTorch CPU-core parity fixtures against torch 2.16.0+cpu."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from common import arr, make_fixture, scalar, write_module_fixtures

GENERATOR = "reference/oracles/gen_torch.py"
VERSION = torch.__version__
TOL_FWD = {"rtol": 1e-10, "atol": 1e-12}
TOL_GRAD = {"rtol": 1e-8, "atol": 1e-10}
TOL_TRAIN = {"rtol": 1e-8, "atol": 1e-10}


def t(values: Any) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def fixture(
    case: str,
    op: str,
    fn: str,
    inputs: dict[str, torch.Tensor],
    outputs: dict[str, Any],
    tol: dict[str, float],
    recipe: str,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    py_inputs = {k: arr(v.detach().cpu().numpy(), "f64") for k, v in inputs.items()}
    py_outputs: dict[str, Any] = {}
    for k, v in outputs.items():
        if isinstance(v, torch.Tensor):
            if v.ndim == 0:
                py_outputs[k] = scalar(float(v.detach().cpu().item()), "f64")
            else:
                py_outputs[k] = arr(v.detach().cpu().numpy(), "f64")
        else:
            py_outputs[k] = scalar(float(v), "f64")
    return make_fixture(
        id=f"torch/{case}",
        upstream_package="torch",
        upstream_version=VERSION,
        upstream_function=fn,
        operation=op,
        inputs=py_inputs,
        options=options or {},
        outputs=py_outputs,
        comparators={k: {"kind": "close", **tol} for k in py_outputs},
        tolerance=tol,
        generator=GENERATOR,
        recipe=recipe,
        notes="PyTorch CPU f64 oracle; Blood explicit Session/Tape f64 semantics.",
    )


def build() -> list[dict[str, Any]]:
    fx: list[dict[str, Any]] = []
    a = t([[1.0, 2.5, -3.0], [4.5, -1.5, 0.5]])
    b_row = t([[2.0, -0.5, 1.5]])
    b_same = t([[0.5, -1.0, 2.0], [1.5, 3.0, -0.5]])
    fx.append(fixture("add_broadcast", "add", "torch.add", {"a": a, "b": b_row}, {"out": a + b_row}, TOL_FWD, "torch.add(a, b) with (1,3) broadcast."))
    fx.append(fixture("mul_same", "mul", "torch.mul", {"a": a, "b": b_same}, {"out": a * b_same}, TOL_FWD, "torch.mul(a, b) elementwise."))
    w = t([[0.3, -1.7], [0.7, 2.1], [-0.9, 0.4]])
    fx.append(fixture("matmul_2x3_3x2", "matmul", "torch.matmul", {"a": a, "b": w}, {"out": a @ w}, TOL_FWD, "torch.matmul(a, b)."))
    fx.append(fixture("relu", "relu", "torch.relu", {"a": a}, {"out": torch.relu(a)}, TOL_FWD, "torch.relu(a)."))
    fx.append(fixture("sigmoid", "sigmoid", "torch.sigmoid", {"a": a}, {"out": torch.sigmoid(a)}, TOL_FWD, "torch.sigmoid(a)."))
    fx.append(fixture("tanh", "tanh", "torch.tanh", {"a": a}, {"out": torch.tanh(a)}, TOL_FWD, "torch.tanh(a)."))
    fx.append(fixture("softmax_rows", "softmax_rows", "torch.softmax", {"a": a}, {"out": torch.softmax(a, dim=1)}, TOL_FWD, "torch.softmax(a, dim=1)."))
    pred = t([[0.5, 1.5], [-2.0, 3.0]])
    target = t([[1.0, 1.0], [-1.0, 2.0]])
    fx.append(fixture("mse", "mse", "torch.nn.functional.mse_loss", {"pred": pred, "target": target}, {"loss": torch.mean((pred - target) ** 2)}, TOL_FWD, "F.mse_loss(pred, target, reduction='mean')."))
    logits = t([[0.4, -1.2, 0.7], [2.0, 0.1, -0.5]])
    prob_target = t([[0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])
    fx.append(
        fixture(
            "bce_with_logits",
            "bce_with_logits",
            "torch.nn.functional.binary_cross_entropy_with_logits",
            {"logits": logits, "target": prob_target},
            {"loss": F.binary_cross_entropy_with_logits(logits, prob_target, reduction="mean")},
            TOL_FWD,
            "F.binary_cross_entropy_with_logits(logits, target, reduction='mean').",
        )
    )

    # Backward through ((a * b) + a), then MSE.
    ga = a.detach().clone().requires_grad_(True)
    gb = b_same.detach().clone().requires_grad_(True)
    gt = t([[0.5, 1.5, -1.0], [1.0, 0.0, 1.5]])
    gz = (ga * gb) + ga
    gloss = torch.mean((gz - gt) ** 2)
    gloss.backward()
    fx.append(
        fixture(
            "backward_chain",
            "backward_chain",
            "torch.autograd",
            {"a": a, "b": b_same, "target": gt},
            {"loss": gloss.detach(), "grad_a": ga.grad, "grad_b": gb.grad},
            TOL_GRAD,
            "z=(a*b)+a; loss=MSE(z,target); backward; gradients for a and b.",
        )
    )

    # Backward through relu(A @ W + bias), then MSE.
    A = t([[1.0, -0.5, 2.0], [0.3, 1.2, -1.0]])
    W = t([[0.5, -0.2], [0.7, 0.4], [-0.3, 0.8]])
    bias = t([[0.1, -0.1]])
    T = t([[1.0, 0.0], [0.0, 1.0]])
    Am = A.clone().requires_grad_(True)
    Wm = W.clone().requires_grad_(True)
    bm = bias.clone().requires_grad_(True)
    out = torch.relu(Am @ Wm + bm)
    loss = torch.mean((out - T) ** 2)
    loss.backward()
    fx.append(
        fixture(
            "backward_matmul_relu",
            "backward_matmul_relu",
            "torch.autograd",
            {"A": A, "W": W, "bias": bias, "target": T},
            {"loss": loss.detach(), "grad_A": Am.grad, "grad_W": Wm.grad, "grad_bias": bm.grad},
            TOL_GRAD,
            "out=relu(A@W+bias); loss=MSE(out,target); backward with broadcast bias reduction.",
        )
    )

    # Backward through softmax rows, then MSE.
    L = logits.detach().clone().requires_grad_(True)
    T2 = t([[0.2, 0.6, 0.2], [0.7, 0.2, 0.1]])
    SM = torch.softmax(L, dim=1)
    loss2 = torch.mean((SM - T2) ** 2)
    loss2.backward()
    fx.append(
        fixture(
            "backward_softmax_mse",
            "backward_softmax_mse",
            "torch.autograd",
            {"logits": logits, "target": T2},
            {"loss": loss2.detach(), "grad_logits": L.grad},
            TOL_GRAD,
            "sm=softmax(logits,dim=1); loss=MSE(sm,target); backward; softmax Jacobian-vector product.",
        )
    )

    # Two-layer MLP forward/backward with fixed manual parameters.
    X = t([[0.5, -1.0], [1.5, 0.25]])
    W1 = t([[0.2, -0.4, 0.6], [0.1, 0.5, -0.3]])
    B1 = t([[0.0, 0.1, -0.1]])
    W2 = t([[0.7, -0.2], [0.3, 0.4], [-0.5, 0.8]])
    B2 = t([[0.05, -0.05]])
    Y = t([[0.2, 0.8], [0.6, 0.4]])
    Xm = X.clone().requires_grad_(True)
    W1m = W1.clone().requires_grad_(True)
    B1m = B1.clone().requires_grad_(True)
    W2m = W2.clone().requires_grad_(True)
    B2m = B2.clone().requires_grad_(True)
    H = torch.relu(Xm @ W1m + B1m)
    O = H @ W2m + B2m
    loss3 = torch.mean((O - Y) ** 2)
    loss3.backward()
    fx.append(
        fixture(
            "mlp_forward_backward",
            "mlp_forward_backward",
            "torch.autograd",
            {"X": X, "W1": W1, "B1": B1, "W2": W2, "B2": B2, "target": Y},
            {
                "loss": loss3.detach(),
                "grad_X": Xm.grad,
                "grad_W1": W1m.grad,
                "grad_B1": B1m.grad,
                "grad_W2": W2m.grad,
                "grad_B2": B2m.grad,
            },
            TOL_GRAD,
            "h=relu(X@W1+B1); out=h@W2+B2; loss=MSE(out,target); gradients for all inputs and parameters.",
        )
    )

    # Linear layer manual weights.
    LX = t([[1.0, 2.0, -1.0], [0.5, -1.5, 2.0]])
    LW = t([[0.4, -0.2], [0.1, 0.8], [-0.6, 0.3]])
    LB = t([[0.25, -0.75]])
    fx.append(fixture("linear_forward", "linear_forward", "torch.nn.functional.linear", {"X": LX, "W": LW, "bias": LB}, {"out": LX @ LW + LB}, TOL_FWD, "F.linear(X, W, bias) with row-major (in,out) weight."))

    # Optimizer parity: two steps on a fixed quadratic with fixed starting parameters.
    SX = t([[1.0, 2.0], [3.0, -1.0], [0.5, 0.25], [-2.0, 1.5]])
    SY = t([[3.0], [1.0], [2.0], [-0.5]])
    W0 = t([[0.2, -0.1], [0.3, 0.4]])
    B0 = t([[0.05, -0.02]])
    # For a single-output target we use one y column and two output units via repeated y.
    Y2 = torch.cat([SY, 0.5 * SY], dim=1)

    def run_sgd() -> tuple[torch.Tensor, torch.Tensor, float]:
        ww = W0.clone().requires_grad_(True)
        bb = B0.clone().requires_grad_(True)
        opt = torch.optim.SGD([ww, bb], lr=0.1, momentum=0.5, weight_decay=0.01)
        last = 0.0
        for _ in range(2):
            opt.zero_grad()
            loss = torch.mean((SX @ ww + bb - Y2) ** 2)
            loss.backward()
            opt.step()
            last = float(loss.detach())
        final_loss = float(torch.mean((SX @ ww.detach() + bb.detach() - Y2) ** 2))
        return ww.detach(), bb.detach(), final_loss

    sw, sb, sl = run_sgd()
    fx.append(
        fixture(
            "sgd_two_steps",
            "sgd_two_steps",
            "torch.optim.SGD",
            {"X": SX, "y": Y2, "W0": W0, "b0": B0},
            {"W": sw, "b": sb, "loss": sl},
            TOL_TRAIN,
            "Two SGD steps (lr=0.1, momentum=0.5, weight_decay=0.01) on MSE(X@W+b, y).",
            options={"lr": 0.1, "momentum": 0.5, "weight_decay": 0.01, "steps": 2},
        )
    )

    def run_adam() -> tuple[torch.Tensor, torch.Tensor, float]:
        ww = W0.clone().requires_grad_(True)
        bb = B0.clone().requires_grad_(True)
        opt = torch.optim.Adam([ww, bb], lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        for _ in range(2):
            opt.zero_grad()
            loss = torch.mean((SX @ ww + bb - Y2) ** 2)
            loss.backward()
            opt.step()
        final_loss = float(torch.mean((SX @ ww.detach() + bb.detach() - Y2) ** 2))
        return ww.detach(), bb.detach(), final_loss

    aw, ab, al = run_adam()
    fx.append(
        fixture(
            "adam_two_steps",
            "adam_two_steps",
            "torch.optim.Adam",
            {"X": SX, "y": Y2, "W0": W0, "b0": B0},
            {"W": aw, "b": ab, "loss": al},
            TOL_TRAIN,
            "Two Adam steps (lr=0.01, betas=(0.9,0.999), eps=1e-8) on MSE(X@W+b, y).",
            options={"lr": 0.01, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.0, "steps": 2},
        )
    )

    # --- Wave 2: elementwise, reductions, shape ops, losses, norms, dropout, schedulers, optimizers ---
    pos = t([[0.5, 1.5, 2.5], [1.0, 2.0, 0.25]])
    fx.append(fixture("exp_forward", "exp", "torch.exp", {"a": pos}, {"out": torch.exp(pos)}, TOL_FWD, "torch.exp(a)."))
    fx.append(fixture("log_forward", "log", "torch.log", {"a": pos}, {"out": torch.log(pos)}, TOL_FWD, "torch.log(a)."))
    fx.append(fixture("sqrt_forward", "sqrt", "torch.sqrt", {"a": pos}, {"out": torch.sqrt(pos)}, TOL_FWD, "torch.sqrt(a)."))
    fx.append(fixture("power_two", "power", "torch.pow", {"a": pos}, {"out": torch.pow(pos, 2.0)}, TOL_FWD, "torch.pow(a, 2.0).", options={"exponent": 2.0}))
    fx.append(fixture("clamp_forward", "clamp", "torch.clamp", {"a": a}, {"out": torch.clamp(a, -0.5, 1.0)}, TOL_FWD, "torch.clamp(a, -0.5, 1.0).", options={"lo": -0.5, "hi": 1.0}))
    fx.append(fixture("div_forward", "div", "torch.div", {"a": a, "b": b_row}, {"out": a / b_row}, TOL_FWD, "torch.div(a, b) with (1,3) broadcast."))
    fx.append(fixture("neg_forward", "neg", "torch.neg", {"a": a}, {"out": -a}, TOL_FWD, "torch.neg(a)."))
    fx.append(fixture("abs_forward", "abs", "torch.abs", {"a": a}, {"out": torch.abs(a)}, TOL_FWD, "torch.abs(a)."))
    fx.append(fixture("sum_all", "sum_all", "torch.sum", {"a": a}, {"out": torch.sum(a).reshape(1, 1)}, TOL_FWD, "torch.sum(a) as 1x1."))
    fx.append(fixture("mean_all", "mean_all", "torch.mean", {"a": a}, {"out": torch.mean(a).reshape(1, 1)}, TOL_FWD, "torch.mean(a) as 1x1."))
    fx.append(fixture("sum_axis0", "sum_axis0", "torch.sum", {"a": a}, {"out": torch.sum(a, dim=0, keepdim=True)}, TOL_FWD, "torch.sum(a, dim=0, keepdim=True)."))
    fx.append(fixture("mean_axis1", "mean_axis1", "torch.mean", {"a": a}, {"out": torch.mean(a, dim=1, keepdim=True)}, TOL_FWD, "torch.mean(a, dim=1, keepdim=True)."))
    fx.append(fixture("transpose_forward", "transpose", "torch.transpose", {"a": a}, {"out": a.T.contiguous()}, TOL_FWD, "torch.transpose(a, 0, 1) contiguous."))
    fx.append(fixture("reshape_forward", "reshape", "torch.reshape", {"a": a}, {"out": a.reshape(3, 2)}, TOL_FWD, "torch.reshape(a, (3,2)).", options={"rows": 3, "cols": 2}))
    fx.append(fixture("slice_rows_forward", "slice_rows", "torch.slice", {"a": a}, {"out": a[1:2, :]}, TOL_FWD, "a[1:2, :].", options={"start": 1, "end": 2}))
    fx.append(fixture("slice_cols_forward", "slice_cols", "torch.slice", {"a": a}, {"out": a[:, 1:3]}, TOL_FWD, "a[:, 1:3].", options={"start": 1, "end": 3}))
    fx.append(fixture("get_elem_forward", "get_elem", "torch.Tensor.__getitem__", {"a": a}, {"out": a[1, 2].reshape(1, 1)}, TOL_FWD, "a[1,2] as 1x1.", options={"row": 1, "col": 2}))
    set_src = a.clone()
    set_expected = set_src.clone()
    set_expected[0, 1] = 99.0
    fx.append(fixture("set_elem_forward", "set_elem", "torch.Tensor.__setitem__", {"a": a}, {"out": set_expected}, TOL_FWD, "copy of a with [0,1]=99.0.", options={"row": 0, "col": 1, "value": 99.0}))

    # Cross-entropy forward + gradient wrt logits.
    Z = t([[2.0, 0.5, -1.0], [0.3, 1.2, 0.1]])
    Tce = t([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    Zm = Z.clone().requires_grad_(True)
    ce_loss = F.cross_entropy(Zm, torch.tensor([0, 1], dtype=torch.long))
    ce_loss.backward()
    fx.append(
        fixture(
            "cross_entropy_logits",
            "cross_entropy_logits",
            "torch.nn.functional.cross_entropy",
            {"logits": Z, "targets": Tce},
            {"loss": ce_loss.detach(), "grad_logits": Zm.grad},
            TOL_GRAD,
            "F.cross_entropy(logits, labels) mean reduction; gradient wrt logits.",
        )
    )

    # LayerNorm / BatchNorm / dropout-mask forwards.
    NLX = t([[1.0, 2.0, 3.0], [4.0, 5.0, 7.0]])
    fx.append(fixture("layer_norm", "layer_norm", "torch.nn.functional.layer_norm", {"a": NLX}, {"out": F.layer_norm(NLX, (3,), weight=None, bias=None, eps=1.0e-5)}, TOL_FWD, "F.layer_norm(x, (3,), eps=1e-5) no affine.", options={"eps": 1.0e-5}))
    gamma_t = t([[1.5, 0.5, 2.0]])
    beta_t = t([[0.25, -0.5, 0.0]])
    fx.append(fixture("layer_norm_affine", "layer_norm_affine", "torch.nn.functional.layer_norm", {"a": NLX, "gamma": gamma_t, "beta": beta_t}, {"out": F.layer_norm(NLX, (3,), weight=gamma_t.reshape(-1), bias=beta_t.reshape(-1), eps=1.0e-5)}, TOL_FWD, "F.layer_norm with affine gamma/beta.", options={"eps": 1.0e-5}))
    fx.append(fixture("batch_norm_train", "batch_norm_train", "torch.nn.functional.batch_norm", {"a": NLX, "gamma": gamma_t, "beta": beta_t}, {"out": F.batch_norm(NLX, None, None, gamma_t.reshape(-1), beta_t.reshape(-1), training=True, momentum=0.1, eps=1.0e-5)}, TOL_FWD, "F.batch_norm training mode with batch statistics.", options={"eps": 1.0e-5, "momentum": 0.1}))
    mean_t = t([[2.5, 3.5, 5.0]])
    var_t = t([[2.0 / 3.0, 2.0 / 3.0, 8.0 / 3.0]])
    fx.append(fixture("batch_norm_infer", "batch_norm_infer", "torch.nn.functional.batch_norm", {"a": NLX, "gamma": gamma_t, "beta": beta_t, "mean": mean_t, "var": var_t}, {"out": F.batch_norm(NLX, mean_t.reshape(-1), var_t.reshape(-1), gamma_t.reshape(-1), beta_t.reshape(-1), training=False, momentum=0.1, eps=1.0e-5)}, TOL_FWD, "F.batch_norm inference mode with fixed mean/var.", options={"eps": 1.0e-5, "momentum": 0.1}))
    mask_t = t([[2.0, 0.0, 2.0], [0.0, 2.0, 0.0]])
    fx.append(fixture("dropout_mask", "dropout_with_mask", "torch.nn.functional.dropout", {"a": NLX, "mask": mask_t}, {"out": NLX * mask_t}, TOL_FWD, "Inverted-dropout mask applied verbatim: x * mask.", options={"keep_prob": 0.5}))

    # Schedulers: scalar lr outputs at fixed indices (dummy 1x1 input).
    dummy = t([[1.0]])
    step_sched = torch.optim.lr_scheduler.StepLR(torch.optim.SGD([torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float64))], lr=0.1), step_size=2, gamma=0.5)
    step_lrs = []
    for epoch in range(6):
        step_lrs.append(step_sched.get_last_lr()[0] if epoch > 0 else 0.1)
        step_sched.step()
    # get_last_lr before any step returns initial via optimizer; recompute closed form instead:
    step_lrs = [0.1 * (0.5 ** (e // 2)) for e in range(6)]
    fx.append(fixture("scheduler_step_lr", "scheduler_step_lr", "torch.optim.lr_scheduler.StepLR", {"a": dummy}, {"out": t([[step_lrs[5]]])}, TOL_FWD, "StepLR(base=0.1, step_size=2, gamma=0.5) lr at epoch 5.", options={"base_lr": 0.1, "step_size": 2, "gamma": 0.5, "epoch": 5}))
    fx.append(fixture("scheduler_cosine_lr", "scheduler_cosine_lr", "torch.optim.lr_scheduler.CosineAnnealingLR", {"a": dummy}, {"out": t([[0.55]])}, TOL_FWD, "CosineAnnealingLR(base=1.0, T_max=10, eta_min=0.1) lr at step 5.", options={"base_lr": 1.0, "t_max": 10, "eta_min": 0.1, "step": 5}))

    def run_rmsprop() -> tuple[torch.Tensor, torch.Tensor, float]:
        ww = W0.clone().requires_grad_(True)
        bb = B0.clone().requires_grad_(True)
        opt = torch.optim.RMSprop([ww, bb], lr=0.01, alpha=0.9, eps=1.0e-8, weight_decay=0.0)
        for _ in range(2):
            opt.zero_grad()
            loss = torch.mean((SX @ ww + bb - Y2) ** 2)
            loss.backward()
            opt.step()
        return ww.detach(), bb.detach(), float(torch.mean((SX @ ww.detach() + bb.detach() - Y2) ** 2))

    rw, rb, rl = run_rmsprop()
    fx.append(
        fixture(
            "rmsprop_two_steps",
            "rmsprop_two_steps",
            "torch.optim.RMSprop",
            {"X": SX, "y": Y2, "W0": W0, "b0": B0},
            {"W": rw, "b": rb, "loss": rl},
            TOL_TRAIN,
            "Two RMSprop steps (lr=0.01, alpha=0.9, eps=1e-8) on MSE(X@W+b, y).",
            options={"lr": 0.01, "alpha": 0.9, "eps": 1.0e-8, "steps": 2},
        )
    )

    def run_adagrad() -> tuple[torch.Tensor, torch.Tensor, float]:
        ww = W0.clone().requires_grad_(True)
        bb = B0.clone().requires_grad_(True)
        opt = torch.optim.Adagrad([ww, bb], lr=0.05, eps=1.0e-8, weight_decay=0.0)
        for _ in range(2):
            opt.zero_grad()
            loss = torch.mean((SX @ ww + bb - Y2) ** 2)
            loss.backward()
            opt.step()
        return ww.detach(), bb.detach(), float(torch.mean((SX @ ww.detach() + bb.detach() - Y2) ** 2))

    gw, gb, gl = run_adagrad()
    fx.append(
        fixture(
            "adagrad_two_steps",
            "adagrad_two_steps",
            "torch.optim.Adagrad",
            {"X": SX, "y": Y2, "W0": W0, "b0": B0},
            {"W": gw, "b": gb, "loss": gl},
            TOL_TRAIN,
            "Two Adagrad steps (lr=0.05, eps=1e-8) on MSE(X@W+b, y).",
            options={"lr": 0.05, "eps": 1.0e-8, "steps": 2},
        )
    )

    # --- Wave 3: Spatial CNNs, Pooling, Flatten, Embedding, RNN/GRU/LSTM, Attention/Transformer, clip_grad_norm ---
    gen = torch.Generator().manual_seed(7001)

    def rtensor(*shape: int) -> torch.Tensor:
        return torch.round(torch.randn(*shape, generator=gen, dtype=torch.float64) * 0.6, decimals=4)

    # 1. Conv2d forward + backward with asymmetric stride=(1, 2), pad=(1, 1), and bias.
    cx = rtensor(2, 2, 4, 5)
    cw = rtensor(3, 2, 3, 2)
    cb = rtensor(1, 3)
    ct = rtensor(2, 3, 4, 3)
    cx_m = cx.clone().requires_grad_(True)
    cw_m = cw.clone().requires_grad_(True)
    cb_m = cb.clone().requires_grad_(True)
    c_out = F.conv2d(cx_m, cw_m, cb_m.reshape(3), stride=(1, 2), padding=(1, 1))
    c_loss = torch.mean((c_out - ct) ** 2)
    c_loss.backward()
    fx.append(
        fixture(
            "conv2d_stride_pad_backward",
            "conv2d_backward",
            "torch.nn.functional.conv2d",
            {"X": cx, "W": cw, "bias": cb, "target": ct},
            {
                "out": c_out.detach(),
                "loss": c_loss.detach(),
                "grad_X": cx_m.grad,
                "grad_W": cw_m.grad,
                "grad_bias": cb_m.grad,
            },
            TOL_GRAD,
            "F.conv2d(X(2,2,4,5), W(3,2,3,2), bias(3), stride=(1,2), padding=(1,1)) + MSE backward.",
            options={"stride_h": 1, "stride_w": 2, "pad_h": 1, "pad_w": 1},
        )
    )

    # 2. MaxPool2d forward + backward (kernel=3, stride=2, padding=1; unique values).
    mpx = torch.arange(1, 2 * 2 * 4 * 4 + 1, dtype=torch.float64).reshape(2, 2, 4, 4) * 0.05 - 1.5
    mpt = rtensor(2, 2, 2, 2)
    mpx_m = mpx.clone().requires_grad_(True)
    mp_out = F.max_pool2d(mpx_m, kernel_size=3, stride=2, padding=1)
    mp_loss = torch.mean((mp_out - mpt) ** 2)
    mp_loss.backward()
    fx.append(
        fixture(
            "max_pool2d_backward",
            "max_pool2d_backward",
            "torch.nn.functional.max_pool2d",
            {"X": mpx, "target": mpt},
            {"out": mp_out.detach(), "loss": mp_loss.detach(), "grad_X": mpx_m.grad},
            TOL_GRAD,
            "F.max_pool2d(X(2,2,4,4), kernel_size=3, stride=2, padding=1) + MSE backward.",
            options={"kernel": 3, "stride": 2, "pad": 1},
        )
    )

    # 3. AvgPool2d forward + backward (kernel=2, stride=2, padding=1, count_include_pad=False).
    apx = rtensor(2, 2, 4, 4)
    apt = rtensor(2, 2, 3, 3)
    apx_m = apx.clone().requires_grad_(True)
    ap_out = F.avg_pool2d(apx_m, kernel_size=2, stride=2, padding=1, count_include_pad=False)
    ap_loss = torch.mean((ap_out - apt) ** 2)
    ap_loss.backward()
    fx.append(
        fixture(
            "avg_pool2d_backward",
            "avg_pool2d_backward",
            "torch.nn.functional.avg_pool2d",
            {"X": apx, "target": apt},
            {"out": ap_out.detach(), "loss": ap_loss.detach(), "grad_X": apx_m.grad},
            TOL_GRAD,
            "F.avg_pool2d(X(2,2,4,4), kernel_size=2, stride=2, padding=1, count_include_pad=False) + MSE backward.",
            options={"kernel": 2, "stride": 2, "pad": 1, "count_include_pad": False},
        )
    )

    # 4. AdaptiveAvgPool2d + Flatten forward + backward.
    aapx = rtensor(2, 2, 5, 4)
    aapt = rtensor(2, 8)
    aapx_m = aapx.clone().requires_grad_(True)
    aap_pooled = F.adaptive_avg_pool2d(aapx_m, (2, 2))
    aap_flat = torch.flatten(aap_pooled, start_dim=1)
    aap_loss = torch.mean((aap_flat - aapt) ** 2)
    aap_loss.backward()
    fx.append(
        fixture(
            "adaptive_avg_pool2d_flatten_backward",
            "adaptive_pool_flatten_backward",
            "torch.nn.functional.adaptive_avg_pool2d",
            {"X": aapx, "target": aapt},
            {
                "pooled": aap_pooled.detach(),
                "flat": aap_flat.detach(),
                "loss": aap_loss.detach(),
                "grad_X": aapx_m.grad,
            },
            TOL_GRAD,
            "F.adaptive_avg_pool2d(X(2,2,5,4), (2,2)) -> flatten(start_dim=1) + MSE backward.",
            options={"out_h": 2, "out_w": 2},
        )
    )

    # 5. Embedding batched lookup + scatter-add backward on repeated indices.
    ew = rtensor(5, 4)
    e_idx_list = [1, 3, 1, 0, 3, 1]
    e_idx_t = torch.tensor(e_idx_list, dtype=torch.long).reshape(2, 3)
    et = rtensor(2, 3, 4)
    ew_m = ew.clone().requires_grad_(True)
    e_out = F.embedding(e_idx_t, ew_m)
    e_loss = torch.mean((e_out - et) ** 2)
    e_loss.backward()
    fx.append(
        fixture(
            "embedding_repeated_backward",
            "embedding_backward",
            "torch.nn.functional.embedding",
            {"W": ew, "target": et},
            {"out": e_out.detach(), "loss": e_loss.detach(), "grad_W": ew_m.grad},
            TOL_GRAD,
            "F.embedding([[1,3,1],[0,3,1]], W(5,4)) + MSE backward with scatter-add accumulation.",
            options={"batch_size": 2, "seq_len": 3, "indices": e_idx_list},
        )
    )

    # 6. Multi-step Elman RNN (tanh) forward + backward over (B=2, T=3, D=3 -> H=4).
    rx = rtensor(2, 3, 3)
    rh0 = rtensor(2, 4)
    rwx = rtensor(3, 4)
    rwh = rtensor(4, 4)
    rb = rtensor(1, 4)
    rt = rtensor(2, 3, 4)
    rx_m = rx.clone().requires_grad_(True)
    rh0_m = rh0.clone().requires_grad_(True)
    rnn_mod = torch.nn.RNN(input_size=3, hidden_size=4, nonlinearity="tanh", batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        rnn_mod.weight_ih_l0.copy_(rwx.T)
        rnn_mod.weight_hh_l0.copy_(rwh.T)
        rnn_mod.bias_ih_l0.copy_(rb.reshape(4))
        rnn_mod.bias_hh_l0.zero_()
    r_seq, r_hn = rnn_mod(rx_m, rh0_m.unsqueeze(0))
    r_loss = torch.mean((r_seq - rt) ** 2)
    r_loss.backward()
    fx.append(
        fixture(
            "rnn_seq_backward",
            "rnn_backward",
            "torch.nn.RNN",
            {"X": rx, "h0": rh0, "Wx": rwx, "Wh": rwh, "bias": rb, "target": rt},
            {
                "seq_out": r_seq.detach(),
                "h_last": r_hn.squeeze(0).detach(),
                "loss": r_loss.detach(),
                "grad_X": rx_m.grad,
                "grad_h0": rh0_m.grad,
                "grad_Wx": rnn_mod.weight_ih_l0.grad.T.contiguous(),
                "grad_Wh": rnn_mod.weight_hh_l0.grad.T.contiguous(),
                "grad_bias": rnn_mod.bias_ih_l0.grad.reshape(1, 4),
            },
            TOL_GRAD,
            "nn.RNN(3, 4, batch_first=True) unrolled over T=3 + MSE backward.",
        )
    )

    # 7. Multi-step GRU forward + backward over (B=2, T=3, D=3 -> H=4).
    gx_in = rtensor(2, 3, 3)
    gh0 = rtensor(2, 4)
    gw_ih = rtensor(3, 12)
    gw_hh = rtensor(4, 12)
    gb_ih = rtensor(1, 12)
    gb_hh = rtensor(1, 12)
    gt_seq = rtensor(2, 3, 4)
    gx_m = gx_in.clone().requires_grad_(True)
    gh0_m = gh0.clone().requires_grad_(True)
    gru_mod = torch.nn.GRU(input_size=3, hidden_size=4, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        gru_mod.weight_ih_l0.copy_(gw_ih.T)
        gru_mod.weight_hh_l0.copy_(gw_hh.T)
        gru_mod.bias_ih_l0.copy_(gb_ih.reshape(12))
        gru_mod.bias_hh_l0.copy_(gb_hh.reshape(12))
    g_seq, g_hn = gru_mod(gx_m, gh0_m.unsqueeze(0))
    g_loss = torch.mean((g_seq - gt_seq) ** 2)
    g_loss.backward()
    fx.append(
        fixture(
            "gru_seq_backward",
            "gru_backward",
            "torch.nn.GRU",
            {"X": gx_in, "h0": gh0, "W_ih": gw_ih, "W_hh": gw_hh, "b_ih": gb_ih, "b_hh": gb_hh, "target": gt_seq},
            {
                "seq_out": g_seq.detach(),
                "h_last": g_hn.squeeze(0).detach(),
                "loss": g_loss.detach(),
                "grad_X": gx_m.grad,
                "grad_h0": gh0_m.grad,
                "grad_W_ih": gru_mod.weight_ih_l0.grad.T.contiguous(),
                "grad_W_hh": gru_mod.weight_hh_l0.grad.T.contiguous(),
                "grad_b_ih": gru_mod.bias_ih_l0.grad.reshape(1, 12),
                "grad_b_hh": gru_mod.bias_hh_l0.grad.reshape(1, 12),
            },
            TOL_GRAD,
            "nn.GRU(3, 4, batch_first=True) packed (r,z,n) gates unrolled over T=3 + MSE backward.",
        )
    )

    # 8. Multi-step LSTM forward + backward over (B=2, T=3, D=3 -> H=4).
    lx_in = rtensor(2, 3, 3)
    lh0 = rtensor(2, 4)
    lc0 = rtensor(2, 4)
    lw_ih = rtensor(3, 16)
    lw_hh = rtensor(4, 16)
    lb_ih = rtensor(1, 16)
    lb_hh = rtensor(1, 16)
    lt_seq = rtensor(2, 3, 4)
    lx_m = lx_in.clone().requires_grad_(True)
    lh0_m = lh0.clone().requires_grad_(True)
    lc0_m = lc0.clone().requires_grad_(True)
    lstm_mod = torch.nn.LSTM(input_size=3, hidden_size=4, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        lstm_mod.weight_ih_l0.copy_(lw_ih.T)
        lstm_mod.weight_hh_l0.copy_(lw_hh.T)
        lstm_mod.bias_ih_l0.copy_(lb_ih.reshape(16))
        lstm_mod.bias_hh_l0.copy_(lb_hh.reshape(16))
    l_seq, (l_hn, l_cn) = lstm_mod(lx_m, (lh0_m.unsqueeze(0), lc0_m.unsqueeze(0)))
    l_loss = torch.mean((l_seq - lt_seq) ** 2)
    l_loss.backward()
    fx.append(
        fixture(
            "lstm_seq_backward",
            "lstm_backward",
            "torch.nn.LSTM",
            {"X": lx_in, "h0": lh0, "c0": lc0, "W_ih": lw_ih, "W_hh": lw_hh, "b_ih": lb_ih, "b_hh": lb_hh, "target": lt_seq},
            {
                "seq_out": l_seq.detach(),
                "h_last": l_hn.squeeze(0).detach(),
                "c_last": l_cn.squeeze(0).detach(),
                "loss": l_loss.detach(),
                "grad_X": lx_m.grad,
                "grad_h0": lh0_m.grad,
                "grad_c0": lc0_m.grad,
                "grad_W_ih": lstm_mod.weight_ih_l0.grad.T.contiguous(),
                "grad_W_hh": lstm_mod.weight_hh_l0.grad.T.contiguous(),
                "grad_b_ih": lstm_mod.bias_ih_l0.grad.reshape(1, 16),
                "grad_b_hh": lstm_mod.bias_hh_l0.grad.reshape(1, 16),
            },
            TOL_GRAD,
            "nn.LSTM(3, 4, batch_first=True) packed (i,f,g,o) gates unrolled over T=3 + MSE backward.",
        )
    )

    # 9 & 10. Scaled dot-product attention (unmasked and causal) 4D forward + backward.
    sq = rtensor(2, 2, 3, 4)
    sk = rtensor(2, 2, 3, 4)
    sv = rtensor(2, 2, 3, 4)
    st_attn = rtensor(2, 2, 3, 4)
    for case_nm, causal_flag in [("sdpa_unmasked_backward", False), ("sdpa_causal_backward", True)]:
        qm = sq.clone().requires_grad_(True)
        km = sk.clone().requires_grad_(True)
        vm = sv.clone().requires_grad_(True)
        ao = F.scaled_dot_product_attention(qm, km, vm, is_causal=causal_flag)
        al = torch.mean((ao - st_attn) ** 2)
        al.backward()
        fx.append(
            fixture(
                case_nm,
                "sdpa_backward",
                "torch.nn.functional.scaled_dot_product_attention",
                {"Q": sq, "K": sk, "V": sv, "target": st_attn},
                {
                    "out": ao.detach(),
                    "loss": al.detach(),
                    "grad_Q": qm.grad,
                    "grad_K": km.grad,
                    "grad_V": vm.grad,
                },
                TOL_GRAD,
                f"F.scaled_dot_product_attention(Q, K, V, is_causal={causal_flag}) over (2,2,3,4) + MSE backward.",
                options={"causal": causal_flag},
            )
        )

    # 11. Scaled dot-product attention with differentiable 2D additive mask over 3D (B=2, S=3, D=4).
    aq3 = rtensor(2, 3, 4)
    ak3 = rtensor(2, 3, 4)
    av3 = rtensor(2, 3, 4)
    amask = rtensor(3, 3)
    at3 = rtensor(2, 3, 4)
    aq3_m = aq3.clone().requires_grad_(True)
    ak3_m = ak3.clone().requires_grad_(True)
    av3_m = av3.clone().requires_grad_(True)
    amask_m = amask.clone().requires_grad_(True)
    ao3 = F.scaled_dot_product_attention(aq3_m, ak3_m, av3_m, attn_mask=amask_m)
    al3 = torch.mean((ao3 - at3) ** 2)
    al3.backward()
    fx.append(
        fixture(
            "sdpa_additive_mask_backward",
            "sdpa_additive_backward",
            "torch.nn.functional.scaled_dot_product_attention",
            {"Q": aq3, "K": ak3, "V": av3, "mask": amask, "target": at3},
            {
                "out": ao3.detach(),
                "loss": al3.detach(),
                "grad_Q": aq3_m.grad,
                "grad_K": ak3_m.grad,
                "grad_V": av3_m.grad,
                "grad_mask": amask_m.grad,
            },
            TOL_GRAD,
            "F.scaled_dot_product_attention(Q(2,3,4), K, V, attn_mask=mask(3,3)) + MSE backward including dMask.",
        )
    )

    # 12. MultiHeadAttention causal self-attention forward + backward (B=2, S=3, embed_dim=4, num_heads=2).
    mx = rtensor(2, 3, 4)
    mqw, mkw, mvw, mow = rtensor(4, 4), rtensor(4, 4), rtensor(4, 4), rtensor(4, 4)
    mqb, mkb, mvb, mob = rtensor(1, 4), rtensor(1, 4), rtensor(1, 4), rtensor(1, 4)
    mt = rtensor(2, 3, 4)
    causal_3x3 = torch.triu(torch.full((3, 3), -torch.inf, dtype=torch.float64), diagonal=1)
    mx_m = mx.clone().requires_grad_(True)
    mha_mod = torch.nn.MultiheadAttention(embed_dim=4, num_heads=2, dropout=0.0, batch_first=True, dtype=torch.float64)
    with torch.no_grad():
        mha_mod.in_proj_weight.copy_(torch.cat([mqw.T, mkw.T, mvw.T], dim=0))
        mha_mod.in_proj_bias.copy_(torch.cat([mqb.reshape(4), mkb.reshape(4), mvb.reshape(4)], dim=0))
        mha_mod.out_proj.weight.copy_(mow.T)
        mha_mod.out_proj.bias.copy_(mob.reshape(4))
    m_out, _ = mha_mod(mx_m, mx_m, mx_m, attn_mask=causal_3x3, need_weights=False)
    m_loss = torch.mean((m_out - mt) ** 2)
    m_loss.backward()
    in_wg = mha_mod.in_proj_weight.grad
    fx.append(
        fixture(
            "multi_head_attention_backward",
            "mha_backward",
            "torch.nn.MultiheadAttention",
            {
                "X": mx,
                "q_w": mqw,
                "q_b": mqb,
                "k_w": mkw,
                "k_b": mkb,
                "v_w": mvw,
                "v_b": mvb,
                "out_w": mow,
                "out_b": mob,
                "target": mt,
            },
            {
                "out": m_out.detach(),
                "loss": m_loss.detach(),
                "grad_X": mx_m.grad,
                "grad_q_w": in_wg[0:4, :].T.contiguous(),
                "grad_k_w": in_wg[4:8, :].T.contiguous(),
                "grad_v_w": in_wg[8:12, :].T.contiguous(),
                "grad_out_w": mha_mod.out_proj.weight.grad.T.contiguous(),
                "grad_out_b": mha_mod.out_proj.bias.grad.reshape(1, 4),
            },
            TOL_GRAD,
            "nn.MultiheadAttention(embed_dim=4, num_heads=2, batch_first=True) causal self-attention + MSE backward.",
            options={"embed_dim": 4, "num_heads": 2},
        )
    )

    # 13. TransformerEncoderLayer (post-LN, ReLU FFN) causal forward + backward (B=2, S=3, d_model=4, nhead=2, dim_ff=6).
    tx = rtensor(2, 3, 4)
    t_ffn1_w, t_ffn1_b = rtensor(4, 6), rtensor(1, 6)
    t_ffn2_w, t_ffn2_b = rtensor(6, 4), rtensor(1, 4)
    t_ln1_g, t_ln1_b = t([[1.1, 0.9, 1.2, 0.8]]), t([[0.05, -0.05, 0.02, -0.02]])
    t_ln2_g, t_ln2_b = t([[0.95, 1.05, 0.85, 1.15]]), t([[-0.03, 0.04, -0.01, 0.02]])
    tt = rtensor(2, 3, 4)
    tx_m = tx.clone().requires_grad_(True)
    enc = torch.nn.TransformerEncoderLayer(
        d_model=4,
        nhead=2,
        dim_feedforward=6,
        dropout=0.0,
        activation="relu",
        layer_norm_eps=1.0e-5,
        batch_first=True,
        norm_first=False,
        dtype=torch.float64,
    )
    enc.eval()
    with torch.no_grad():
        enc.self_attn.in_proj_weight.copy_(torch.cat([mqw.T, mkw.T, mvw.T], dim=0))
        enc.self_attn.in_proj_bias.copy_(torch.cat([mqb.reshape(4), mkb.reshape(4), mvb.reshape(4)], dim=0))
        enc.self_attn.out_proj.weight.copy_(mow.T)
        enc.self_attn.out_proj.bias.copy_(mob.reshape(4))
        enc.norm1.weight.copy_(t_ln1_g.reshape(4))
        enc.norm1.bias.copy_(t_ln1_b.reshape(4))
        enc.linear1.weight.copy_(t_ffn1_w.T)
        enc.linear1.bias.copy_(t_ffn1_b.reshape(6))
        enc.linear2.weight.copy_(t_ffn2_w.T)
        enc.linear2.bias.copy_(t_ffn2_b.reshape(4))
        enc.norm2.weight.copy_(t_ln2_g.reshape(4))
        enc.norm2.bias.copy_(t_ln2_b.reshape(4))
    t_out = enc(tx_m, src_mask=causal_3x3)
    t_loss = torch.mean((t_out - tt) ** 2)
    t_loss.backward()
    fx.append(
        fixture(
            "transformer_encoder_layer_backward",
            "transformer_encoder_backward",
            "torch.nn.TransformerEncoderLayer",
            {
                "X": tx,
                "q_w": mqw,
                "q_b": mqb,
                "k_w": mkw,
                "k_b": mkb,
                "v_w": mvw,
                "v_b": mvb,
                "out_w": mow,
                "out_b": mob,
                "ln1_g": t_ln1_g,
                "ln1_b": t_ln1_b,
                "ffn1_w": t_ffn1_w,
                "ffn1_b": t_ffn1_b,
                "ffn2_w": t_ffn2_w,
                "ffn2_b": t_ffn2_b,
                "ln2_g": t_ln2_g,
                "ln2_b": t_ln2_b,
                "target": tt,
            },
            {
                "out": t_out.detach(),
                "loss": t_loss.detach(),
                "grad_X": tx_m.grad,
                "grad_q_w": enc.self_attn.in_proj_weight.grad[0:4, :].T.contiguous(),
                "grad_ffn1_w": enc.linear1.weight.grad.T.contiguous(),
                "grad_ffn2_w": enc.linear2.weight.grad.T.contiguous(),
                "grad_ln1_g": enc.norm1.weight.grad.reshape(1, 4),
                "grad_ln2_b": enc.norm2.bias.grad.reshape(1, 4),
            },
            TOL_GRAD,
            "nn.TransformerEncoderLayer(d_model=4, nhead=2, dim_feedforward=6, norm_first=False) causal forward + MSE backward.",
            options={"d_model": 4, "num_heads": 2, "dim_ff": 6, "eps": 1.0e-5},
        )
    )

    # 14. clip_grad_norm global L2 gradient clipping.
    cw_p = W0.clone().requires_grad_(True)
    cb_p = B0.clone().requires_grad_(True)
    cl_loss = torch.mean((SX @ cw_p + cb_p - Y2) ** 2)
    cl_loss.backward()
    tot_norm = torch.nn.utils.clip_grad_norm_([cw_p, cb_p], max_norm=0.25)
    fx.append(
        fixture(
            "clip_grad_norm_l2",
            "clip_grad_norm",
            "torch.nn.utils.clip_grad_norm_",
            {"X": SX, "y": Y2, "W0": W0, "b0": B0},
            {
                "total_norm": float(tot_norm.detach().cpu().item()),
                "grad_W": cw_p.grad,
                "grad_b": cb_p.grad,
            },
            TOL_GRAD,
            "MSE(X@W0+b0, y).backward() then clip_grad_norm_([W0, b0], max_norm=0.25).",
            options={"max_norm": 0.25},
        )
    )
    return fx


def main() -> int:
    count = write_module_fixtures("torch", build())
    print(f"[torch] wrote {count} fixtures (torch {VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
