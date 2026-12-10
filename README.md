# Cross-centre polyp segmentation on PolypGen

How well does a segmentation model trained on one set of hospitals perform at a hospital it has never seen? This study compares a **ConvNeXt-Tiny encoder with a custom decoder** against **DeepLabV3+–ResNet-101** on two held-out centres from the PolypGen single-frame subset.

[Results](#held-out-results) · [Data and evaluation](#data-and-evaluation) · [Run the experiments](#run-the-experiments) · [Ablation](#input-and-residual-head-ablation)

## Held-out results

![Held-out Dice and Tesla T4 forward-pass latency for ConvNeXt and DeepLabV3+ on C3 and C6. Exact values appear in the following table.](assets/held-out-results.png)

| Held-out centre | Model | Positive-mask Dice ↑ | Empty-mask frames flagged ↓ | T4 forward median / p95 ↓ |
| --- | --- | ---: | ---: | ---: |
| C3 | ConvNeXt-Tiny + custom decoder | **0.8905** | 1/1 | **26.92 / 27.95 ms** |
| C3 | DeepLabV3+–ResNet-101 | 0.8726 | 0/1 | 58.85 / 60.17 ms |
| C6 | ConvNeXt-Tiny + custom decoder | **0.8349** | 0/5 | **29.65 / 30.85 ms** |
| C6 | DeepLabV3+–ResNet-101 | 0.7750 | 0/5 | 59.45 / 60.76 ms |

ConvNeXt gained **1.79 Dice points on C3** and **5.99 on C6** at the source-validation threshold of 0.35. The ranking held at 0.50. ConvNeXt had 28.03M parameters versus 58.75M for DeepLabV3+. Timing used FP32, batch size one, 512 × 512 inputs, 20 warm-up passes and 100 timed passes on a Tesla T4. It measures GPU model execution with a preloaded input, ahead of mask postprocessing.

[Full-run metrics CSV](results/full_runs.csv) · [Pilot metrics CSV](results/pilot_runs.csv)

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

Use a CUDA-enabled PyTorch and TorchVision installation, Git, and a local copy of the PolypGen v3 single-frame data. The original Colab logs report PyTorch 2.14.1+cu130, TorchVision 0.29.1+cu130, and a Tesla T4. New GPU and software configurations can produce different timings and training outcomes. [PyTorch installation](https://pytorch.org/get-started/locally/)

Keep the original directory layout with `data_C1` through `data_C6` and each centre’s `images_C*` and `masks_C*` subfolders. The audit checks the original JPEG bytes, including both image and mask ledgers. It regenerates the frozen split without the original Colab Drive paths. Use the directory containing the six centre folders as `DATA_ROOT`. [PolypGen dataset access](https://www.synapse.org/Synapse:syn45200214)

Run from the project root. These examples use a Bash shell.

```bash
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
| `evaluation.json` | Source-validation threshold grid and held-out summaries for all four models |
| `<model>_<centre>/per_frame.csv` | Image path, content group, Dice or empty-mask status, and predicted foreground area |
| `<model>_<centre>/masks_<threshold>/` | Native-resolution PNGs when `--save-masks` is enabled |
| `latency.json` | GPU name, parameter counts, timing settings, median and p95 |

## Input and residual-head ablation

Each pilot ran for 750 updates. Scores below are source-validation Dice at the threshold selected for each arm. Whole-image input also led both folds at the common threshold of 0.50 and was used for the full runs.

| Input or model variant | C3 held-out split | C6 held-out split |
| --- | ---: | ---: |
| Whole-image input | **0.7859** | **0.8169** |
| Native-resolution tiles | 0.5486 | 0.5933 |
| Rescaled tiles | 0.7123 | 0.7535 |
| Rescaled tiles + residual head | 0.7324 | 0.7383 |

## Provenance and scope

The figure, tables, and bundled CSVs come from the original notebook’s saved Colab outputs. The command-line code is a refactor of the full-training and evaluation stages. Its GPU runs still need to be verified with the data and checkpoints. The pilot table records the eight historical runs. Reproducing those runs requires recovering the original `run_pilot()` implementation, which is absent from the notebook export.

The full comparison uses the same experiment budget for both models and one seed. It covers the C3 and C6 single-frame splits. The published PolypGen technical validation also used sequence frames and a different training recipe. [PolypGen technical validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC9902556/#Sec10)

## Data and baseline credits

- PolypGen is from Ali et al., *A multi-centre polyp detection and segmentation dataset for generalisability assessment*, Scientific Data, 2023. [Dataset paper](https://doi.org/10.1038/s41597-023-01981-y) · [PolypGen v3 on Synapse](https://www.synapse.org/Synapse:syn45200214)
- DeepLabV3+–ResNet-101 uses the PolypGen benchmark implementation. The saved run records revision `b79106f6a65bac5cd25937e048901550dd45961c`. [PolypGen benchmark code](https://github.com/sharib-vision/PolypGen-Benchmark)
