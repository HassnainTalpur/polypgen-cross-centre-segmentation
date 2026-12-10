# PolypNet for cross-centre polyp segmentation

How well does a segmentation model trained on one set of hospitals perform at a hospital it has never seen? This study compares a **PolypNet (ConvNeXt-Tiny with a custom decoder)** against **DeepLabV3+–ResNet-101** on two held-out centres from the PolypGen single-frame subset.

[Results](#held-out-results) · [PolypNet architecture](#polypnet-architecture) · [Data and evaluation](#data-and-evaluation) · [Run the experiments](#run-the-experiments)

## Held-out results

![Held-out Dice and Tesla T4 forward-pass latency for ConvNeXt and DeepLabV3+ on C3 and C6. Exact values appear in the following table.](assets/held-out-results.png)

| Held-out centre | Model | Positive-mask Dice ↑ | Empty-mask frames flagged ↓ | T4 forward median / p95 ↓ |
| --- | --- | ---: | ---: | ---: |
| C3 | ConvNeXt-Tiny + custom decoder | **0.8905** | 1/1 | **26.92 / 27.95 ms** |
| C3 | DeepLabV3+–ResNet-101 | 0.8726 | 0/1 | 58.85 / 60.17 ms |
| C6 | ConvNeXt-Tiny + custom decoder | **0.8349** | 0/5 | **29.65 / 30.85 ms** |
| C6 | DeepLabV3+–ResNet-101 | 0.7750 | 0/5 | 59.45 / 60.76 ms |

ConvNeXt gained **1.79 Dice points on C3** and **5.99 on C6** at the source-validation threshold of 0.35. The ranking held at 0.50. ConvNeXt had 28.03M parameters versus 58.75M for DeepLabV3+. Timing used FP32, batch size one, 512 × 512 inputs, 20 warm-up passes and 100 timed passes on a Tesla T4. It measures GPU model execution with a preloaded input, ahead of mask postprocessing.

[Full-run metrics CSV](results/full_runs.csv)

## PolypNet architecture

![PolypNet architecture diagram showing four ConvNeXt-Tiny encoder stages, four channel projections, a high-resolution RGB skip, five depthwise-separable decoder stages, and the one-channel mask head.](assets/polypnet-architecture.svg)

The encoder uses four ImageNet-pretrained ConvNeXt-Tiny stages at strides 4, 8, 16, and 32. The decoder combines projected encoder features at matching resolutions, then adds a 256 × 256 RGB skip at its final stage. A 1 × 1 convolution and bilinear upsampling produce a 1 × 512 × 512 logit map. [PolypNet model code](polypgen/models.py) · [TorchVision ConvNeXt implementation](https://github.com/pytorch/vision/blob/main/torchvision/models/convnext.py)

[Vector SVG](assets/polypnet-architecture.svg) · [High-resolution PNG](assets/polypnet-architecture.png)

## Data and evaluation

- **Split.** The data audit retained 1,531 image–mask pairs in 1,526 content groups and quarantined six pairs. C3 and C6 were held out in separate runs. Source centres supplied training and validation groups. The C3 test set contained 455 positive and 1 empty mask. C6 contained 83 positive and 5 empty masks.
- **Models.** Both models received aspect-ratio-preserving whole images padded to 512 × 512. They used the same training-frame order within each fold, 6,000 optimizer updates, and seed 17. The ConvNeXt decoder uses multiscale encoder features, separable convolutions and an RGB skip connection.
- **Scoring.** The evaluation cropped the padding, resized the logits to native image resolution, then applied sigmoid and thresholding. Dice was averaged across content groups with positive masks. On empty-mask frames, any predicted foreground pixel counted as a false positive. These six empty-mask test frames provide limited evidence about false-positive rates. The study uses one training seed and reports point estimates.

```mermaid
flowchart LR
    A["PolypGen v3 image–mask pairs"] --> B["Frozen centre split"]
    B --> C["Source training groups"]
    B --> D["Source validation groups"]
    B --> E["C3 or C6 held-out test groups"]
    C --> F["Train both models for 6,000 updates"]
    F --> G["Select thresholds on source validation"]
    D --> G
    G --> H["Score masks at native resolution"]
    E --> H
```

## Run the experiments

Use Python 3.10–3.14, Git, an NVIDIA GPU with a driver compatible with the PyTorch CUDA build, and a local copy of the PolypGen v3 single-frame data. The installation below matches the PyTorch 2.14.1, TorchVision 0.29.1, and CUDA 13.0 versions recorded in Colab. The original training and timing used a Tesla T4. GPU and software changes can affect the results and timings. [PyTorch 2.14.1 installation](https://pytorch.org/get-started/previous-versions/#v2141)

Keep the original directory layout with `data_C1` through `data_C6` and each centre’s `images_C*` and `masks_C*` subfolders. The audit checks the original JPEG bytes, including both image and mask ledgers. It regenerates the frozen split without the original Colab Drive paths. Use the directory containing the six centre folders as `DATA_ROOT`. [PolypGen dataset access](https://www.synapse.org/Synapse:syn45200214)

Run from the project root. These examples use a Bash shell.

```bash
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
DATA_ROOT="/path/to/PolypGen2021_MultiCenterData_v3"
MANIFEST="data/polypgen_v3_centre_folds.json"
BENCHMARK="vendor/PolypGen-Benchmark"

python -m polypgen audit --data-root "$DATA_ROOT" --manifest "$MANIFEST"

mkdir -p vendor
git clone https://github.com/sharib-vision/PolypGen-Benchmark.git "$BENCHMARK"
git -C "$BENCHMARK" checkout --detach b79106f6a65bac5cd25937e048901550dd45961c
```

Run each architecture and centre separately. Initial training downloads the ImageNet encoder weights. Checkpoints save every 1,000 updates in `runs/` by default. Repeat an interrupted run with `--resume` and the same run settings. Existing Colab full-run checkpoints with the expected metadata can be copied into `runs/` for evaluation.

```bash
for CENTRE in C3 C6; do
  python -m polypgen train --data-root "$DATA_ROOT" --manifest "$MANIFEST" \
    --architecture convnext --held-out "$CENTRE"
  python -m polypgen train --data-root "$DATA_ROOT" --manifest "$MANIFEST" \
    --architecture deeplab --held-out "$CENTRE" --benchmark-dir "$BENCHMARK"
done
```

Evaluate after all four training runs finish. The evaluator selects all four thresholds on their source validation splits before scoring the held-out test folds. It reports the source-selected threshold and the common 0.50 threshold.

```bash
python -m polypgen evaluate --data-root "$DATA_ROOT" --manifest "$MANIFEST" \
  --benchmark-dir "$BENCHMARK" --save-masks

python -m polypgen benchmark --data-root "$DATA_ROOT" --manifest "$MANIFEST" \
  --benchmark-dir "$BENCHMARK"
```

| Output under `runs/reports/` | Contents |
| --- | --- |
| `evaluation.json` | Source-validation threshold grid and held-out summaries for all four runs |
| `<model>_<centre>/per_frame.csv` | Image path, content group, Dice or empty-mask status, and predicted foreground area |
| `<model>_<centre>/masks_<threshold>/` | Native-resolution PNGs when `--save-masks` is enabled |
| `latency.json` | GPU name, parameter counts, timing settings, median and p95 |

## Provenance and scope

The results figure, table, and CSV come from the original notebook’s saved Colab outputs. The command-line code is a refactor of the full-training and evaluation stages. The refactor still requires end-to-end GPU verification with PolypGen v3 and the pinned benchmark checkout.

The full comparison uses the same experiment budget for both models and one seed. It covers the C3 and C6 single-frame splits. The published PolypGen technical validation also used sequence frames and a different training recipe. [PolypGen technical validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC9902556/#Sec10)

## Data and baseline credits

- PolypGen is from Ali et al., *A multi-centre polyp detection and segmentation dataset for generalisability assessment*, Scientific Data, 2023. [Dataset paper](https://doi.org/10.1038/s41597-023-01981-y) · [PolypGen v3 on Synapse](https://www.synapse.org/Synapse:syn45200214)
- DeepLabV3+–ResNet-101 uses the PolypGen benchmark implementation. The saved run records revision `b79106f6a65bac5cd25937e048901550dd45961c`. [PolypGen benchmark code](https://github.com/sharib-vision/PolypGen-Benchmark)
