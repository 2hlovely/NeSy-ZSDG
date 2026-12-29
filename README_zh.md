# NeSy-ZSDG: 一个免训练的零样本领域泛化框架

![NeSy-ZSDG](./images/doraemon.png)

[English](./README.md) | 中文

零样本领域泛化 (ZSDG) 旨在识别未见目标领域中的未见类别。我们提出的 NeSy-ZSDG 使用冻结的 CLIP 编码器和本体规则进行分类，无需训练模型或可学习的 Prompt。

每个域分别计算 top-1 ACC (%)，域等权得到数据集结果，四个数据集等权得到平均分，论文报告结果采用四舍五入，保留小数点后一位小数。PACS、VLCS、OfficeHome和 DomainNet 分别为 9,991、10,729、15,588和 596,006 张。

## How to Run

### 1. 创建 Conda 环境

在项目根目录执行:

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

运行以下检查，确认当前环境与原实验一致。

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

以 `resources/*.tsv` 的相对路径为准，注意大小写、划分和文件名。如数据放在其他位置，给提取命令增加 `--data-root /path/to/data`，该路径应包含四个数据集的目录。

从 [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py) 下载 TorchScript 权重 [RN50.pt](https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762/RN50.pt)、[ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt)、[ViT-L-14.pt](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt)，保留文件名，放入 `assets/weights/`。

### 4. 构建ontology

在校验输入与公开权重后，使用冻结的 CLIP 文本编码器生成类别、描述、域因素和属性向量，构建类别对、可见性矩阵及属性匹配索引。每组输出到 `assets/<model>/<dataset>/bank.pt` 和 `bank.sha256`。本步骤不读取图片，也不需要已有的知识库。

```bash
python prepare_ontology.py
```

### 5. 评估

默认遍历 3 个骨干和 4 个数据集。每批图片完成编码后立即推理，仅保留预测编号。每组结束后在 `outputs/<model>/` 写出预测数组和分域准确率 JSON。进度包含已处理张数、吞吐量、额外视图使用比例和预计剩余时间。在线模式中断后需重跑未完成的组合。

将 `--data-root` 换成实际路径。不需要预先运行 `extract_features.py`。

例如使用ViT-B/16 backbone测试PACS:

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --model ViT-B-16 \
  --dataset PACS \
  --data-root /path/to/data \
  --batch-size 64 \
  --workers 8
```
`--model` 可选 `RN50`, `ViT-B-16`和 `ViT-L-14`。
`--dataset` 可选 `PACS`, `VLCS`, `OfficeHome`和 `DomainNet`。

## ❤️ Acknowledgment

我们向 Zhou 等人致谢，感谢他们开源的[Dassl](https://github.com/KaiyangZhou/Dassl.pytorch) 框架。同时，我们也向一起参加过讨论和给予我们建议的同门，同事们表达感谢。