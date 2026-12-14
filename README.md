# IntS²

**Integrating Task-Specific and Shared Cross-Modal Knowledge for CLIP-based Class-Incremental Learning**

IntS² learns new classes from a sequence of tasks without storing past images. A shared projection captures correlations between images and text across tasks. A separate projection preserves the correlations within each task. At test time, the shared scores determine how much each task contributes to the prediction. The model predicts over all seen classes without a task ID.

[Quick start](#quick-start) · [Datasets](#datasets) · [Experiments](#experiments) · [Implementation](#implementation) · [License](#license)

## Quick start

Use Python 3.11 or newer. A CUDA GPU is recommended for the full experiments. Install a matching pair of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) builds for your hardware before installing the remaining dependencies.

```bash
git clone https://github.com/FqWan24/AAAI27-IntS.git
cd AAAI27-IntS
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. If you need a specific CUDA build, install it inside the activated environment before the last command.

### Run an offline check

```bash
python -m unittest discover -s tests -v
```

The tests validate all 44 protocols, class remapping, task-specific projections, and score fusion. The end-to-end test trains a tiny randomly initialized OpenCLIP model on temporary synthetic images and checks the six-stage report. It runs on CPU with no dataset or checkpoint downloads.

### Train on CIFAR-100

```bash
python main.py --config cifar_0_10 --data-root ./data --download --device cuda
```

This runs 10 tasks of 10 classes each. The first run downloads CIFAR-100 and the OpenCLIP ViT-B/16 weights (`laion400m_e32`). To use a local checkpoint, pass `--pretrained /path/to/checkpoint.pt`. Omit `--download` when the dataset is already present.

For a smaller run, use `--epochs 0 --rff-dim 512` to skip adaptation and reduce the CCA matrix size. This changes the experiment. CPU execution is available with `--device cpu`.

## Datasets

`--data-root` points to the **parent** of the dataset directories. CIFAR-100 uses torchvision's native format under `data/cifar100/`. All other datasets use [ImageFolder](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html) with separate train and test splits.

```text
data/
├── cifar100/
│   └── cifar-100-python/
└── aircraft/
    ├── train/
    │   ├── 000/   # 707-320
    │   ├── 001/   # 727-200
    │   └── ...
    └── test/
        ├── 000/
        ├── 001/
        └── ...
```

Each class folder contains its images. Use matching folder names across splits. Before class shuffling, **lexicographically sorted folder names must follow the order in [labels.json](configs/labels.json)**. Zero-padded IDs such as `000`, `001`, and `002` make that order explicit. Inspect the mapping before loading the model.

```bash
python main.py --config aircraft_0_10 --data-root ./data --check-data
```

The check validates the class count and matching train/test folders. Review the printed folder-to-label mapping for semantic alignment. Use the indicated subsets and the same image splits when comparing results. This repository includes label names and [prompt templates](configs/templates.json). Images, split manifests, and pretrained weights must be obtained separately.

| Benchmark | Directory | Classes | Example protocol |
| --- | --- | ---: | --- |
| CIFAR-100 | `cifar100` | 100 | `cifar_0_10` |
| FGVC-Aircraft | `aircraft` | 100 | `aircraft_0_10` |
| Stanford Cars subset | `cars` | 100 | `cars_50_10` |
| CUB-200 | `cub` | 200 | `cub_0_20` |
| Food-101 subset | `food` | 100 | `food_0_10` |
| ImageNet-R | `imagenet-r` | 200 | `imagenetr_0_20` |
| ObjectNet subset | `objectnet` | 200 | `objectnet_0_20` |
| SUN subset | `sun` | 300 | `sun_0_30` |
| UCF-101 subset, extracted frames | `ucf` | 100 | `ucf_0_10` |
| ImageNet-A, additional long sequences | `imagenet-a` | 200 | `imageneta_20task` |

## Experiments

[protocols.csv](configs/protocols.csv) lists the initial class count, increment, class-order seed, and adaptation batch size for each experiment. The `0` in `cifar_0_10` means the first task has the same size as each increment. In `aircraft_50_10`, the first task has 50 classes and the remaining five tasks have 10 each.

```bash
python main.py --list-configs
python main.py --help

# A larger initial task
python main.py --config aircraft_50_10 --data-root ./data

# A longer sequence with four classes per task
python main.py --config cifar_25task --data-root ./data

# Evaluate the shared branch alone
python main.py --config cifar_0_10 --mode shared_only --data-root ./data
```

Each run writes a timestamped JSON file in `results/` or `--output-dir`. The file is updated after each task and includes the settings, library versions, class order, and stage accuracies. **Last** is top-1 accuracy over all classes seen at the latest stage. **Avg** is the arithmetic mean of the stage accuracies, each rounded to two decimal places before averaging. Both are percentages.

### Training settings

| Parameter | Release default |
| --- | --- |
| Backbone | OpenCLIP ViT-B/16, `laion400m_e32` |
| First-task adaptation | 5 epochs, SGD, initial learning rate `1e-6`, cosine decay |
| Momentum and weight decay | 0.9 and 0.05 |
| Adaptation batch size | 64 for all protocols |
| CCA and evaluation batch size | 64 |
| Random Fourier features | 6,144 dimensions, bandwidth 1.0, seed 0 |
| Ridge coefficient and retained energy | 0.01 and 0.99 |
| PyTorch seed | 1, independent of the class-order seed |

All 44 protocols use the paper's first-task fine-tuning settings by default. You can override them with `--epochs`, `--lr`, and `--batch-size`. The optimizer uses `--lr` directly as its initial learning rate. Use `--order-seed`, `--seed`, and `--rff-seed` to control the class order, training randomness, and random feature map separately.

The reference experiments used Python 3.11, PyTorch 2.9.1, torchvision 0.24.1, NumPy 2.2.6, and OpenCLIP 3.3.0. The release removes auxiliary evaluation passes and reuses frozen text embeddings. Changes in data order, batch composition, hardware, and numerical libraries can affect results. The offline tests check the implementation. Full benchmark scores have not been re-evaluated with this release.

### Inference modes

| `--mode` | Scores used at inference |
| --- | --- |
| `full` | Shared scores plus task-specific scores weighted by estimated task relevance |
| `shared_only` | Shared scores |
| `task_only` | Task-specific scores concatenated in class order |
| `no_pq` | Sum of shared and task-specific scores with unit weight |

## Implementation

1. [Data loading](ints2/data.py) resizes images to 224 × 224 using bicubic interpolation, applies CLIP normalization, and shuffles classes with the protocol seed.
2. [Training](ints2/engine.py) adapts both encoders on the first task using paired image and text examples. It then freezes CLIP. Each class prototype is the normalized mean of its normalized prompt embeddings.
3. [The IntS² head](ints2/head.py) applies one fixed random Fourier map to both modalities. It centers features within each mini-batch and accumulates covariance statistics for the shared and current task projections. Ridge-regularized CCA fits both projections. Completed tasks retain the image projection and cached text features and release their covariance matrices.
4. At inference, the shared branch standardizes scores over all seen classes. For each task, it computes log-mean-exp over that task's shared scores. A softmax across tasks produces the weights. The task-specific branch standardizes scores within its own class set.

For class $c$ introduced in task $k$, the final score is

$$
S(c \mid x) = \hat{s}^{S}(c) + p_k(x)\,\hat{s}^{T}_k(c).
$$

Changing `--cca-batch-size` changes the mini-batch statistics. Reducing `--rff-dim` lowers the quadratic memory cost of the covariance matrices and the cost of the eigendecompositions and SVD.

### Use the head with precomputed features

This CPU example uses synthetic embeddings. In an experiment, supply normalized image embeddings and text prototypes from the same frozen encoder. Each call to `fit_task` takes examples from the new classes and the text prototypes for **all** classes seen so far. Class IDs are contiguous in arrival order.

```python
import torch
from torch.nn.functional import normalize
from ints2 import IntS2

torch.manual_seed(1)
head = IntS2(input_dim=16, rff_dim=32)
text = normalize(torch.randn(4, 16), dim=1)

for start in (0, 2):
    labels = torch.tensor([start, start + 1] * 8)
    images = normalize(text[labels] + 0.1 * torch.randn(16, 16), dim=1)
    head.fit_task([(images, labels)], text[: start + 2])

scores = head.scores(torch.randn(3, 16))
assert scores.shape == (3, 4)
predictions = scores.argmax(dim=1)
```

## License

The original IntS² implementation is released under the [MIT License](LICENSE). Parts of the class names and prompt templates follow [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/data/prompts.md), copyright (c) 2021 OpenAI, under the [MIT terms](https://github.com/openai/CLIP/blob/main/LICENSE). We use [OpenCLIP](https://github.com/mlfoundations/open_clip) for the encoders and tokenizer. Dependencies, pretrained weights, and datasets retain their respective licenses.
