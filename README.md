# NeSy-ZSDG: A Training-Free Framework for ZSDG

![NeSy-ZSDG](./images/doraemon.png)

English | [Simplified Chinese](./README_zh.md)

Zero-shot domain generalization (ZSDG) aims to recognize unseen categories in unseen target domains. We propose NeSy-ZSDG, which combines frozen CLIP encoders with ontology rules to classify images without model training or learnable prompts.

We compute top-1 accuracy (%) separately for each domain and average the domain scores with equal weight to obtain each dataset's score. The overall score is the unweighted mean across the four datasets. We round the results reported in the paper to one decimal place. PACS, VLCS, OfficeHome, and DomainNet contain 9,991, 10,729, 15,588, and 596,006 images, respectively.

## How to Run

### 1. Create a Conda Environment

Run the following commands from the project root.

```bash
conda create -n nesy-zsdg -c conda-forge python=3.10.22 pip -y
conda activate nesy-zsdg
```

### 2. Install and Verify Dependencies

Follow the [official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v280) to install the CUDA 12.8 build, then install the remaining dependencies.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

Run the following checks to confirm that your environment matches the one used in our experiments.

```bash
python - <<'PY'
import sys
from importlib.metadata import version
import torch
import torchvision
import open_clip

print("Python", sys.version.split()[0])
assert sys.version_info[:3] == (3, 10, 22)
for package, expected in {
    "torch": "2.8.0+cu128",
    "torchvision": "0.23.0",
    "numpy": "2.2.6",
    "open_clip_torch": "4.2.2",
    "Pillow": "12.3.0",
}.items():
    actual = version(package)
    print(package, actual)
    assert actual == expected or actual == expected + "+cu128", package
assert torch.version.cuda == "12.8", torch.version.cuda
assert torch.cuda.is_available(), "CUDA is unavailable"
print("GPU", torch.cuda.get_device_name(0))
PY
```

### 3. Download the Datasets and Model Weights

Follow the [Dassl dataset instructions](https://github.com/KaiyangZhou/Dassl.pytorch/blob/master/DATASETS.md#domain-generalization) to download PACS, VLCS, and **Office-Home-DG**. For [DomainNet](https://ai.bu.edu/M3SDA/), download both the training and test images for all six domains. After extracting the archives, arrange the directories as shown below or create symbolic links to them. Each row shows the relative path to an actual sample.

| Dataset | Example path relative to the project root | Alternative dataset root |
|---|---|---|
| PACS | `data/PACS/art_painting/dog/pic_001.jpg` | `data/pacs/images` |
| VLCS | `data/VLCS/CALTECH/full/0/crossval_imgs_1.jpg` | `data/VLCS` |
| OfficeHome | `data/OfficeHome/art/train/Alarm_Clock/000000.jpg` | `data/office_home_dg` |
| DomainNet | `data/DomainNet/clipart/aircraft_carrier/clipart_001_000018.jpg` | `data/domainnet/images` |

Make sure the relative paths match those in `resources/*.tsv`, including capitalization, split names, and filenames. If you store the datasets elsewhere, pass `--data-root /path/to/data` to the feature extraction or evaluation command. This directory should contain the four dataset directories.

Download the [RN50.pt](https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt), [ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt), and [ViT-L-14.pt](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) TorchScript weights from [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py). Save them in `assets/weights/` under their original filenames.

### 4. Build the Ontology

The script verifies the input files and public model weights, then uses the frozen CLIP text encoder to generate embeddings for categories, descriptions, domain factors, and attributes. It also constructs category pairs, visibility matrices, and attribute matching indices. For each backbone–dataset pair, the script writes `bank.pt` and its checksum `bank.sha256` to `assets/<model>/<dataset>/`. This step requires neither images nor a prebuilt knowledge base.

```bash
python prepare_ontology.py
```

### 5. Run the Evaluation

By default, the script evaluates all three backbones on all four datasets. It runs inference immediately after encoding each batch of images and retains only the predicted class IDs. For each backbone–dataset pair, it saves a prediction array and a JSON file containing per-domain accuracies in `outputs/<model>/`.

The progress log shows the number of images processed, throughput, the percentage of images requiring additional views, and the estimated time remaining. If online evaluation is interrupted, rerun any unfinished backbone–dataset pairs.

The following example evaluates ViT-B/16 on PACS. Replace `/path/to/data` with your dataset root. You can run this command directly without running `extract_features.py` first.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --model ViT-B-16 \
  --dataset PACS \
  --data-root /path/to/data \
  --batch-size 64 \
  --workers 8
```

- Supported `--model` values are `RN50`, `ViT-B-16`, and `ViT-L-14`.
- Supported `--dataset` values are `PACS`, `VLCS`, `OfficeHome`, and `DomainNet`.

## ❤️ Acknowledgment

We thank Zhou et al. for developing and publicly releasing the [Dassl](https://github.com/KaiyangZhou/Dassl.pytorch) toolbox. We also thank our colleagues for their valuable discussions and suggestions.
