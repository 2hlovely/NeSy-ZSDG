# NeSy-ZSDG

NeSy-ZSDG 使用冻结的 CLIP 编码器和本体规则进行分类，无需训练或加载可学习的 Prompt。

复现使用 [profiles.json](nesy_zsdg/profiles.json) 中的 12 组固定配置。

## 参考结果

下表列出各组默认配置的复现参考值。完整实验协议请参阅配套论文。

| Backbone | PACS | VLCS | OfficeHome | DomainNet | Avg. |
|---|---:|---:|---:|---:|---:|
| RN50 | 94.2479 | 84.2411 | 75.0917 | 50.2966 | **75.9693** |
| ViT-B/16 | 97.4130 | 84.3525 | 84.7961 | 60.8674 | **81.8573** |
| ViT-L/14 | 98.9092 | 85.3492 | 89.7272 | 66.5062 | **85.1229** |

每个域分别计算 top-1 ACC (%)，域等权得到数据集结果，四个数据集等权得到平均分，最后才四舍五入。PACS、VLCS、OfficeHome 分别为 9,991、10,729、15,588 张。DomainNet 为 416,401 张 train 和 179,605 张 test 合集，六域共 596,006 张。该指标与仅使用官方 test 的表格口径不同。

### 知识库重建验证

我们在 NVIDIA A100 上从 JSON 和公开 CLIP 权重重新编译了全部 12 组知识库。使用同一份图像特征缓存进行对照时，重建前后的 1,896,942 次分类预测逐一相同。这项验证只检查知识库重建环节。若要检验从原图重新提取特征后的准确率，请完成下方流程并运行 `python evaluate.py --verify`。

## 从原始图片复现主表

### 1. 创建 Conda 环境

原实验使用 NVIDIA A100。以下命令适用于已安装 Conda 和支持 CUDA 12.8 的 NVIDIA 驱动的 Linux 机器。在项目根目录执行。

```bash
conda create -n nesy-zsdg -c conda-forge python=3.10.22 pip -y
conda activate nesy-zsdg
```

### 2. 安装并检查依赖

先按照 [PyTorch 官方安装说明](https://pytorch.org/get-started/previous-versions/#v280) 选择 CUDA 12.8 构建，再安装其余依赖。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
```

Python 版本由 Conda 指定，PyTorch 的 CUDA 构建由上述软件源指定。`requirements.txt` 固定五个直接依赖的版本。运行以下检查，确认当前环境与原实验一致。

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

### 3. 下载图片与权重

从 [Dassl 数据说明](https://github.com/KaiyangZhou/Dassl.pytorch/blob/master/DATASETS.md#domain-generalization) 获取 PACS、VLCS 和 **Office-Home-DG**，从 [DomainNet](https://ai.bu.edu/M3SDA/) 获取六域的图片，覆盖 train 和 test。解压后按下表放置或创建目录软链接。每行给出一张真实样本的相对路径。

| 数据集 | 项目内示例路径 | 也支持的根目录 |
|---|---|---|
| PACS | `data/PACS/art_painting/dog/pic_001.jpg` | `data/pacs/images` |
| VLCS | `data/VLCS/CALTECH/full/0/crossval_imgs_1.jpg` | `data/VLCS` |
| OfficeHome | `data/OfficeHome/art/train/Alarm_Clock/000000.jpg` | `data/office_home_dg` |
| DomainNet | `data/DomainNet/clipart/aircraft_carrier/clipart_001_000018.jpg` | `data/domainnet/images` |

以 `resources/*.tsv` 的相对路径为准，注意大小写、划分和文件名。普通 OfficeHome 原版目录和部分重新命名的 VLCS 版本不能直接使用。不要按文件顺序猜测类别或跳过缺失文件。如数据放在其他位置，给提取命令增加 `--data-root /path/to/data`，该路径应包含四个数据集的目录。

从 [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py) 下载 TorchScript 权重 [RN50.pt](https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt)、[ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)、[ViT-L-14.pt](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt)，保留文件名，放入 `assets/weights/`。三份权重和四视图缓存建议预留至少 30 GiB，原图另计。只跑一个组合时只需相应的图片和权重。

### 4. 执行复现

```bash
python prepare_ontology.py
python extract_features.py
python evaluate.py
```

1. `prepare_ontology.py` 校验输入与公开权重，使用冻结的 CLIP 文本编码器生成类别、描述、域因素和属性向量，构建类别对、可见性矩阵及属性匹配索引。每组输出到 `assets/<model>/<dataset>/bank.pt` 和 `bank.sha256`。本步骤不读取图片，也不需要已有的知识库。重复运行会重新编译所选组合。
2. 提取脚本检查权重、知识库及图片路径，然后按清单顺序从原图生成 RGB、灰度、高斯模糊、反色 Sobel 边缘四视图。每张图只读取路径，标签和域名均不输入模型。默认 batch size 为 32。CUDA 上 ViT-B/16 的前三个数据集使用 FP32，其余组合在图像编码时使用 FP16 自动混合精度。CPU 使用 FP32。每个分片最多 8192 张，RN50 和 ViT-L/14 在 DomainNet 第 416401 张后另起一个分片。
3. 评估脚本按固定配置进行推理，之后读取标签和域名计算指标。在 `outputs/<model>/` 下为每个数据集保存预测数组和分域 JSON。预测数组下标对应 TSV 行序，类别编号从 0 开始。重复评估可指定新的 `--output`。

### 5. 先验证单个组合（可选）

```bash
python prepare_ontology.py --model ViT-B-16 --dataset PACS
python extract_features.py --model ViT-B-16 --dataset PACS --check-only
python extract_features.py --model ViT-B-16 --dataset PACS
python evaluate.py --model ViT-B-16 --dataset PACS
```

- `--check-only` 检查资源摘要与图片路径，不解码图片。中断后在相同提取命令后加 `--resume`，也可在跑完一个组合后使用 `python extract_features.py --resume` 补齐全表。开始全表提取前，请先运行不带筛选参数的 `python prepare_ontology.py` 生成全部知识库。保留原图和软件环境不变。修改图片、权重或运行设置后应使用新的缓存目录，三个脚本均支持 `--assets`，权重也放在该目录的 `weights/` 下。
- 显存不足可减小 `--batch-size`，多进程加载问题可尝试 `--workers 0`。硬件、解码器、批大小与数值精度均可能改变边界样本的预测。路径检查不能确认图片内容完全一致。
- `python evaluate.py --verify` 额外检查各项结果与 `reference/targets.json` 的差异是否在 0.000001 个百分点以内。默认评估不读取目标分数。重新编码后不能保证逐位一致。
