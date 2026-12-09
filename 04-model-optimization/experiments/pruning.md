# VITS pruning experiment

Pruning removes selected weights or groups of weights. The experiment tests whether some parts of the trained model can be reduced while producing comparable speech.

| Method | Example | What needs verification |
| --- | --- | --- |
| Unstructured magnitude pruning | Zero weights with the smallest absolute values inside a selected tensor. | Whether the runtime can skip zero weights. An ordinary dense kernel can still process the entire tensor. |
| Structured channel pruning | Remove complete output channels and update the connected operators. | Residual additions, normalization, channel splits, and upsampling must retain compatible shapes. |
| Hardware-supported sparse patterns | Keep a fixed pattern such as two nonzeros per group of four where the runtime supports it. | Check operator, shape, dtype, and hardware support before expecting reduced compute. |

PyTorch's pruning tutorial shows how masks change the parametrization and how to apply a mask permanently. The sparse-kernel tutorial illustrates why representation and hardware determine whether zeros save time. [Pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html) · [Semi-structured sparsity](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html)

## Small example

```text
[0.02, -0.80, 0.04, 0.45] → mask the two smallest magnitudes → [0, -0.80, 0, 0.45]
```

This tensor is 50% sparse. It still has four positions. Measure the real artifact and kernel behavior to see whether the chosen representation saves storage or time.

## First experiment

1. Profile a completed model with the [baseline protocol](../benchmarks/README.md). Pick one measured hotspot with a supported pruning path.
2. Test a small magnitude-pruning sweep on a copy of one eligible layer group. Record the fraction masked in those tensors and their share of the overall model.
3. Check whether target layers use weight normalization before applying a mask or changing channel counts. The pretrained transfer code already distinguishes legacy weight-normalization names from the current parametrization. [Transfer code](../../03-model-training-pipeline/source/core/train_vits.py)
4. Evaluate Bengali and English pronunciation, speaking duration, and speaker similarity. Listen for noise or clicks if pruning decoder layers. If a masked variant preserves quality, compare a compatible sparse representation or separately designed structured variant.
5. Reload the exported variant in a fresh inference process and measure artifact size, peak memory, latency, and real-time factor. Record the effective kernels alongside the sparsity rate.

Keep the token IDs and speaker/language mappings fixed in the first experiment. A shape-changing variant requires matching model construction and an inference-specific loader. The current loader uses strict state-dictionary loading. [Inference loader](../../03-model-training-pipeline/source/core/inference.py)
