
# TRP-Grasp

Training implementation of TRP-Grasp for task-conditioned 
vision-language grasping in scientific laboratories.

TRP-Grasp jointly predicts task-conditioned grasp regions 
and planar grasp poses through VA-Fusion, intent-shared 
spatial decoding, and CAPD.

## Dataset

The LabGrasp dataset is publicly available on 
[Hugging Face](https://huggingface.co/datasets/xingyunyan/LabGrasp).

| Dataset | Download |
|---|---|
| LabGrasp-Basic | [Download](https://huggingface.co/datasets/xingyunyan/LabGrasp) |
| LabGrasp-Deploy-Syn | [Download](https://huggingface.co/datasets/xingyunyan/LabGrasp) |
| LabGrasp-Deploy-Real | [Download](https://huggingface.co/datasets/xingyunyan/LabGrasp) |

## Repository Structure

| File | Description |
|---|---|
| `model.py` | TRP-Grasp model architecture |
| `train.py` | Two-stage model training |
| `dataset.py` | Dataset loading and preprocessing |
| `utils.py` | Loss functions and training utilities |
| `config_full.yaml` | Model training configuration |
| `checkpoint_compat.py` | Checkpoint compatibility |
| `run_labgrasp_train.sh` | Training launcher |
| `requirements.txt` | Environment dependencies |

## Installation

A Linux environment with Python 3.10 and 
CUDA-enabled PyTorch is recommended.

```bash
git clone https://github.com/FengN-ai/TRP.git
cd TRP
pip install -r requirements.txt
```

## Preparation

Download LabGrasp and prepare the following pretrained models:

- Qwen2-7B
- DINOv2-L
- SigLIP-SO400M

Configure the dataset paths, pretrained model paths, 
and output directories in `config_full.yaml`.

## Training

Single-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --standalone \
  --nproc_per_node=1 train.py --config config_full.yaml
```

Multi-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone \
  --nproc_per_node=2 train.py --config config_full.yaml
```

The model adopts a two-stage training strategy:

- Stage 1: Train the introduced modules with frozen pretrained backbones.
- Stage 2: Jointly optimize the introduced modules and language-model LoRA parameters.

For additional training instructions, see [TRAINING.md](TRAINING.md).

