# coding: utf-8
"""Generate fused images from a CausalFuse (or baseline) checkpoint.

The architecture and prior are restored from the checkpoint's cig_config;
checkpoints without one (the official best_model_1.pth) run as plain SPGFusion
with the DINO/CLIP semantic prior.  Every -1 flag means "auto".

Examples (from SPGFusion-main/):
  # CausalFuse checkpoint:
  python infer_pcfusion.py --ckpt savePTH_causal/causalfuse_ep120.pth \
      --ir_path assets/data/MSRS/test/ir --vi_path assets/data/MSRS/test/vi \
      --out OUTPUT/causalfuse_msrs
  # official baseline for comparison:
  python infer_pcfusion.py --ckpt CHECKPOINT/best_model_1.pth --out OUTPUT/spgfusion_msrs
"""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader

from device import device
from model.fusion_backbone import FusionBackbone
from fusion_dataset import Fusion_dataset
from causal.cig import load_causal_prior, apply_cig_config
from causal.ckpt import load_checked


def tensor2numpy(img_tensor):
    """Identical to test.tensor2numpy: (1,C,H,W) tensor -> (H,W,C) array."""
    img = img_tensor.squeeze(0).cpu().detach().numpy()
    img = np.transpose(img, [1, 2, 0])
    return img


def save_pic(outputpic, save_path):
    """Identical to test.save_pic (official SPGFusion writer: clip to [0,1],
    per-image min-max stretch to [0,255], RGB->BGR).  Copied here so that this
    script no longer imports test.py, which imports DINO/CLIP (open_clip) at
    module level even for physical-prior checkpoints."""
    import cv2
    outputpic[outputpic > 1.] = 1
    outputpic[outputpic < 0.] = 0
    outputpic = cv2.UMat(outputpic).get()
    outputpic = cv2.normalize(outputpic, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_32F)
    outputpic = outputpic[:, :, ::-1]
    cv2.imwrite(save_path, outputpic)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', type=str, required=True)
    p.add_argument('--use_cig', type=int, default=-1,
                   help='-1 = auto: cig_config of the checkpoint (older CausalFuse checkpoints '
                        'without the key -> 1); checkpoints without cig_config -> 0')
    p.add_argument('--graph', type=str, default='causal/graph_m3fd.json')
    p.add_argument('--ir_path', type=str, default='assets/data/MSRS/test/ir')
    p.add_argument('--vi_path', type=str, default='assets/data/MSRS/test/vi')
    p.add_argument('--out', type=str, default='OUTPUT/causalfuse')
    p.add_argument('--split', type=str, default='test', choices=['train', 'test'],
                   help='label only: both splits read --ir_path/--vi_path, so pass the '
                        'training folders explicitly with --split train (used to build '
                        'fused_train/ for the downstream probe)')
    p.add_argument('--config', default='clip_dinoiser.yaml')
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--freq_decouple', type=int, default=-1,
                   help='-1 = auto from checkpoint cig_config')
    p.add_argument('--hf_consistent', type=int, default=-1, help='-1 = auto')
    p.add_argument('--hf_threshold', type=int, default=-1,
                   help='-1 = auto from checkpoint cig_config (defaults to 1 for '
                        'checkpoints written before the flag existed)')
    p.add_argument('--use_hof', type=int, default=-1,
                   help='-1 = auto from checkpoint cig_config')
    p.add_argument('--use_cec', type=int, default=-1,
                   help='-1 = auto from checkpoint cig_config')
    p.add_argument('--use_phys', type=int, default=-1,
                   help='-1 = auto from checkpoint cig_config')
    p.add_argument('--allow_partial_load', type=int, default=0,
                   help='0 (default): refuse a checkpoint whose parameters do not match '
                        'this implementation in full (see causal/ckpt.py).  1: downgrade '
                        'to a warning -- exploratory output only, never for the tables.')
    args = p.parse_args()

    # load checkpoint FIRST so the model is built with the training-time config
    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    sd = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    cig_cfg = ckpt.get('cig_config', {}) if isinstance(ckpt, dict) else {}
    if args.use_cig < 0:
        args.use_cig = int(cig_cfg.get('use_cig', True)) if cig_cfg else 0
    fd = cig_cfg.get('freq_decouple', False) if args.freq_decouple < 0 else bool(args.freq_decouple)
    hc = cig_cfg.get('hf_consistent', False) if args.hf_consistent < 0 else bool(args.hf_consistent)
    ht = cig_cfg.get('hf_threshold', True) if args.hf_threshold < 0 else bool(args.hf_threshold)
    hof = cig_cfg.get('use_hof', False) if args.use_hof < 0 else bool(args.use_hof)
    cec = cig_cfg.get('use_cec', False) if args.use_cec < 0 else bool(args.use_cec)
    phys = cig_cfg.get('use_phys', False) if args.use_phys < 0 else bool(args.use_phys)
    if phys:
        from causal.analytic_imaging_prior import PhysicalPrior
        pdim = PhysicalPrior.PRIOR_DIM
    else:
        pdim = 768

    if args.use_cig and os.path.exists(args.graph):
        prior, ir_det = load_causal_prior(args.graph)
        net = FusionBackbone(use_cig=True, causal_prior=prior, ir_det_strength=ir_det,
                        freq_decouple=fd, hf_consistent=hc, hf_threshold=ht,
                        use_hof=hof, use_cec=cec,
                        prior_dim=pdim)
    else:
        net = FusionBackbone(use_cig=bool(args.use_cig), freq_decouple=fd, hf_consistent=hc,
                        hf_threshold=ht, use_hof=hof, use_cec=cec, prior_dim=pdim)
    net = net.to(device)
    # Formal-evaluation load.  The model was built from the checkpoint's own
    # cig_config, so an exact parameter match is expected; anything less means a
    # flag disagrees with the run and the "generated images" would come from a
    # partially random network.  --allow_partial_load is for exploration only.
    load_checked(net, ckpt, tag='[LOAD]', allow_partial=bool(args.allow_partial_load),
                 require_version=bool(cig_cfg))
    if cig_cfg:
        apply_cig_config(net, cig_cfg)
        print(f'[LOAD] restored cig_config: {cig_cfg}')
    net.eval()
    net.set_gate_temperature(0.1)  # P0-3: always evaluate with the cold gate

    if phys:
        from causal.analytic_imaging_prior import build_prior
        # The PRIOR IDENTITY must be restored from the checkpoint.  A run trained
        # with --prior_mode shuffle / noise / --prior_drop <group> is a DIFFERENT
        # model; rebuilding a normal prior here would evaluate weights against
        # inputs they were never trained with.
        mode = str(cig_cfg.get("prior_mode", "normal")) if cig_cfg else "normal"
        seed = int(cig_cfg.get("prior_seed", 3407)) if cig_cfg else 3407
        spec = str(cig_cfg.get("prior_channels", "") or "") if cig_cfg else ""
        keep = ([int(x) for x in spec.replace(",", " ").split() if x.strip()]
                if spec else None)
        if mode != "normal" or keep is not None:
            print(f"[LOAD] restoring prior: mode={mode} seed={seed} "
                  f"channels={'all' if keep is None else keep}")
        model_ex = build_prior(mode=mode, seed=seed, channels=keep).to(device)
    else:
        from hydra import compose, initialize
        from model.dino_clip import DINOiser
        initialize(config_path="configs", version_base=None)
        cfg = compose(config_name=args.config)
        model_ex = DINOiser(cfg.model).to(device)
        model_ex.load_dino()
        model_ex.to(device)  # load_dino() creates vit_encoder on CPU; move it too
    model_ex.eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Fusion_dataset('train') reads the fixed training folders and applies the
    # random-crop pipeline, which is wrong for inference -- so "train" is only
    # accepted as a split NAME while the explicit ir/vi paths are used.
    split = "test" if args.split == "train" else "val"
    loader = DataLoader(Fusion_dataset(split, ir_path=args.ir_path, vi_path=args.vi_path),
                        batch_size=1, shuffle=False, num_workers=args.num_workers,
                        pin_memory=True)

    with torch.no_grad():
        for img_vis, img_ir, name in tqdm(loader):
            img_vis, img_ir = img_vis.to(device), img_ir.to(device)
            vi_sem, ir_sem = model_ex(img_vis), model_ex(img_ir)
            fused = net(img_vis, img_ir, vi_sem, ir_sem)
            # 二次 clamp 保险, 防止任何后处理或数值精度把值域拉出 [0,1]
            fused = fused.clamp(0.0, 1.0)
            # 数据集把输入缩放到 8 的倍数, 这里把融合结果缩回原始分辨率,
            # 保证与源图尺寸一致 (否则 CE/BCE 等指标会因 size mismatch 报错)
            vis_path = os.path.join(args.vi_path, name[0])
            orig_w, orig_h = Image.open(vis_path).size  # PIL: (width, height)
            if (orig_h, orig_w) != fused.shape[-2:]:
                fused = F.interpolate(fused, size=(orig_h, orig_w),
                                      mode='bilinear', align_corners=False)
            save_path = out_dir / str(name[0])
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_pic(tensor2numpy(fused), str(save_path))
    print(f'fused images saved to {out_dir}')


if __name__ == '__main__':
    main()
