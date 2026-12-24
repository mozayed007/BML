# `bml.torch` scorecard

- Upstream reference: PyTorch CPU semantics (`torch`, `torch.nn`, `torch.nn.functional`, `torch.optim`).
- Pinned oracle version: PyTorch `2.16.0+cpu` (`reference/.venv-torch`).
- Blood package state: built with **44 passing unit tests** and **58 passing PyTorch 2.16.0+cpu cassettes** (`torch/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Tensors compare logical `TensorShape` (`1D`..`4D`), backing values, and parameter/input gradients under `f64.default` (`atol=1e-12, rtol=1e-9`) or recorded family tolerances. Autograd uses an explicit `Session` tape (ADR 0003) with `enter_no_grad`/`exit_no_grad`, `detach`, `compact_tape`, `clear_tape`, and `clip_grad_norm`.

## API families

| API family | Status | Implementation | Oracle evidence (58 cassettes) |
| --- | --- | --- | --- |
| Explicit `Session`/`Tape`, logical `TensorShape` (1D..4D), indexing/slicing/reshape (`transpose`, `reshape`, `slice_rows`, `slice_cols`, `get_elem`, `set_elem`) | adapted | built | 8 cassettes pass (`transpose_forward`, `reshape_forward`, `slice_rows_forward`, `slice_cols_forward`, `get_elem_forward`, `set_elem_forward`, `backward_chain`, `backward_matmul_relu`) |
| Differentiable elementwise & matrix kernels (`add`, `sub`, `mul`, `div`, `matmul`, `neg`, `abs`, `exp`, `log`, `sqrt`, `power`, `clamp`, `relu`, `sigmoid`, `tanh`, `softmax_rows`) | adapted | built (with 2D/N-D broadcast gradient reduction) | 15 cassettes pass (`add_broadcast`, `mul_same`, `div_forward`, `matmul_2x3_3x2`, `neg_forward`, `abs_forward`, `exp_forward`, `log_forward`, `sqrt_forward`, `power_two`, `clamp_forward`, `relu`, `sigmoid`, `tanh`, `softmax_rows`) |
| Differentiable reductions (`sum_all`, `mean_all`, `sum_axis0`, `mean_axis0`, `sum_axis1`, `mean_axis1`) | parity | built | 4 cassettes pass (`sum_all`, `mean_all`, `sum_axis0`, `mean_axis1`) |
| Dense layers & containers (`Linear`, `Mlp`, `Sequential`, `Flatten`) | adapted | built | 2 cassettes pass (`linear_forward`, `mlp_forward_backward`) + `Sequential` unit tests |
| 2D convolution & spatial pooling (`conv2d`, `Conv2d`, `max_pool2d`/`MaxPool2d`, `avg_pool2d`/`AvgPool2d`, `adaptive_avg_pool2d`/`AdaptiveAvgPool2d`, `flatten`) | parity | built (4D NCHW forward + full input/weight/bias backward) | 4 cassettes pass (`conv2d_stride_pad_backward`, `max_pool2d_backward`, `avg_pool2d_backward`, `adaptive_avg_pool2d_flatten_backward`) |
| Normalization & regularization (`layer_norm`, `layer_norm_affine`, `batch_norm_train`, `batch_norm_infer`, `BatchNorm`, `dropout`/`dropout_with_mask`/`dropout_eval`) | adapted | built (full affine & batch statistics backward) | 5 cassettes pass (`layer_norm`, `layer_norm_affine`, `batch_norm_train`, `batch_norm_infer`, `dropout_mask`) |
| Embeddings & recurrent layers (`embedding`, `Embedding`, `RnnCell`/`Rnn`, `GruCell`/`Gru`, `LstmCell`/`Lstm`) | parity | built (full BPTT through time & repeated token gradient accumulation) | 4 cassettes pass (`embedding_repeated_backward`, `rnn_seq_backward`, `gru_seq_backward`, `lstm_seq_backward`) |
| Attention & Transformer blocks (`scaled_dot_product_attention` with `None`/`Causal`/`Additive` masks, `MultiHeadAttention`, post-norm `TransformerEncoderLayer`) | adapted | built (full Q/K/V/projection/FFN/LayerNorm backward) | 5 cassettes pass (`sdpa_unmasked_backward`, `sdpa_causal_backward`, `sdpa_additive_mask_backward`, `multi_head_attention_backward`, `transformer_encoder_layer_backward`) |
| Losses (`mse`, `bce_with_logits`, multiclass `cross_entropy_logits`) | parity | built | 4 cassettes pass (`mse`, `bce_with_logits`, `cross_entropy_logits`, `backward_softmax_mse`) |
| Optimizers, LR schedulers, and gradient clipping (`Sgd`, `Adam`, `Rmsprop`, `Adagrad`, `StepLr`, `MultiStepLr`, `CosineAnnealingLr`, `ExponentialLr`, `clip_grad_norm`) | parity | built | 7 cassettes pass (`sgd_two_steps`, `adam_two_steps`, `rmsprop_two_steps`, `adagrad_two_steps`, `scheduler_step_lr`, `scheduler_cosine_lr`, `clip_grad_norm_l2`) |
| Batching & tape lifecycle (`BatchSampler`, `DataLoader`, `enter_no_grad`, `detach`, `compact_tape`, `clear_tape`) | adapted | built (`SplitMix64` deterministic shuffling) | `wave3_tests.blood` unit tests |
| Sealed parameter persistence (`Session.encode_params`/`decode_params`/`load_params` `BMTP`, structured named `ParamMap` `BMT2` for `Conv2d`/`Embedding`/`Rnn`/`Gru`/`Lstm`/`MultiHeadAttention`/`TransformerEncoderLayer`) | adapted | built (pickle-free CRC-32 `BML1` envelope) | `codec_tests.blood` + `wave3_tests.blood` + `bml.examples` bit-identical reload checks |
| GPU autograd tape integration (`Session` backed by `bml.gpu` device buffers), `Conv1d`/`Conv3d`, transposed conv, `AdamW` decoupled decay | pending | not started (`bml.gpu` currently provides standalone array/PTX kernels) | none yet |

## Explicit exclusions

- Python pickle and zip-pickle `.pt`/`.pth` checkpoints.
- `torch.utils.cpp_extension`, `__torch_function__`/`__torch_dispatch__`, `torch.compile`/TorchDynamo, TorchScript, ONNX, NCCL distributed training, and multiprocessing `DataLoader` workers.
