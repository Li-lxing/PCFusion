# PCFusion

**Prior-Causal Fusion** — analytic imaging prior + causal intervention gate for infrared and visible image fusion (IVIF).

PCFusion extends the official [SPGFusion](https://github.com/zhanghuiqin/SPGFusion) backbone (Zhang et al., *Information Fusion* 125:103433, 2026) with three components mapped to the three Pearl causal layers:

| Component | Pearl layer | Key file | Enable flag |
|---|---|---|---|
| **AIP** (Analytic Imaging Prior) | association | `causal/analytic_imaging_prior.py` | `--use_phys 1` (default) |
| **CIG** (Causal Intervention Gate, incl. MSFD / CEC) | intervention | `causal/cig.py`, `causal/cec.py` | `--use_cig 1 --freq_decouple 1 --use_cec 1` |
| **CCDL** (Corruption-based Contrastive Detail Learning) | counterfactual | `causal/ccdl_loss.py`, `causal/counterfactual.py` | `--ccdl_ratio 0.8` |

`--use_phys 1` (default) runs **from scratch** and needs **no pretrained encoder**. The DINO/CLIP semantic-prior branch is retained only for the `--use_phys 0` comparison and is not used by the default method.

## Repository layout

```
train_pcfusion.py          # train PCFusion (main entry)
infer_pcfusion.py          # inference / fused-image generation
fusion_dataset.py          # dataset loader (MSRS paths are hard-coded here)
util.py                    # losses / LR schedule / image I/O
device.py                  # CUDA/CPU device
configs/
  clip_dinoiser.yaml       # hydra config for the DINO/CLIP branch (--use_phys 0)
  causal.yaml              # documented hyperparameters (not read at runtime)
causal/                    # AIP, CIG, CEC, CCDL, checkpoint utils
model/
  fusion_backbone.py       # fusion backbone (both branches)
  hof.py                   # high-order fusion operator (ablation only)
  dino_clip.py, clip_text.py, FOUND/   # DINO/CLIP semantic-prior branch
metrics/                   # 21 fusion metrics
QUICK_START.md             # commands and hyperparameter reference
```

The official baseline entry points `train.py` and `test.py` (and their `main.py`
wrapper) are **not included**; `train_pcfusion.py` and `infer_pcfusion.py` replace them.
Ablation scripts and auxiliary analysis tools are likewise not part of this repository.

## Installation

Tested with Python 3.9, PyTorch 2.2.1, torchvision 0.17.1.

```bash
pip install torch torchvision numpy pillow tqdm einops opencv-python \
            scipy scikit-learn scikit-image hydra-core tensorboardX
```

Only needed for the `--use_phys 0` comparison branch:

```bash
pip install open_clip_torch==2.24.0 pyyaml
# DINO ViT-B/16 weights are downloaded automatically on first use.
```

## Data and weights (not included in this repository)

Large binary assets are intentionally **not** committed. Download them and place them as below.

### MSRS dataset

Used by `fusion_dataset.py`, `train_pcfusion.py` and `infer_pcfusion.py`. Expected layout:

```
assets/data/MSRS/
  train/{ir,vi}/            # 1083 registered pairs
  test/{ir,vi}/             # 361 pairs
```

MSRS is distributed by its authors; see the original release and place the files under the paths above. The loader currently hard-codes these paths — to use another dataset, edit `fusion_dataset.py`.

For model selection, pass `--val_ir` / `--val_vi` pointing to a split **disjoint from the test set**; the default values point at MSRS test and must be overridden to avoid test-selected checkpoints.

### Pretrained weights

| File | Needed for | Source |
|---|---|---|
| `CHECKPOINT/best_model_1.pth` | fine-tuning (`--init_ckpt`) only; **not** needed with `--from_scratch` | [SPGFusion checkpoint](https://drive.google.com/drive/folders/1oPuq89ovz5Ue8DsxeBGbW0ZjI6kTDzGC?usp=drive_link) |
| `model/ViT-B-16-laion2B/open_clip_pytorch_model.bin` | `--use_phys 0` branch only | [OpenCLIP weights](https://drive.google.com/drive/folders/1Bh7YVFYid9z8GT9O2wfxillvO-J2H-4E?usp=drive_link) |

The DINO ViT-B/16 backbone weights (`dino_vitbase16_pretrain.pth`) are downloaded automatically from `dl.fbaipublicfiles.com` on first use of the `--use_phys 0` branch.

With the default analytic prior, no causal graph file is required: if `--graph` is absent, CIG gates start from a neutral 0.5 prior and `e_causal` is learned from data.

## Quick start

```bash
# from-scratch training (default method, no external weights needed)
python train_pcfusion.py --from_scratch --epoch 120

# inference
python infer_pcfusion.py --ckpt savePTH_causal/causalfuse_bestval.pth \
    --out OUTPUT/msrs \
    --ir_path assets/data/MSRS/test/ir --vi_path assets/data/MSRS/test/vi
```

See `QUICK_START.md` for the full hyperparameter table and FAQ.

## Citation

If you use this code, please cite the SPGFusion backbone:

```bibtex
@article{zhang2026spgfusion,
  title={SPGFusion: Semantic Prior Guided Infrared and visible image fusion via pretrained vision models},
  author={Zhang, Huiqin and Yao, Shihan and Ma, Jiayi and Jiang, Junjun and Zhang, Yanduo and Zhou, Huabing},
  journal={Information Fusion}, volume={125}, pages={103433}, year={2026}, publisher={Elsevier}
}
```
