# coding:utf-8
import os
import torch
from torch.utils.data.dataset import Dataset
from PIL import Image
import torchvision
import torchvision.transforms.functional as TF
import numpy as np
from PIL import Image
import glob
import os
from util import randrot,randfilp

_IMG_EXTS = (".bmp", ".tif", ".tiff", ".jpg", ".jpeg", ".png", ".npy")


def prepare_data_path(dataset_path):
    """Sorted image paths and their basenames, both taken from ONE listing.

    The previous version paired glob()'d image paths with a separate
    os.listdir() of the whole folder: any non-image file (Thumbs.db,
    desktop.ini, .DS_Store, a txt) shifted the name list against the path
    list, so fused images were saved under another image's name and then
    scored against the wrong source pair.  Extensions are matched
    case-insensitively (TNO / RoadScene releases contain .BMP / .JPG); for a
    folder holding only lower-case images the order is unchanged.
    """
    names = sorted(n for n in os.listdir(dataset_path)
                   if os.path.splitext(n)[1].lower() in _IMG_EXTS
                   and os.path.isfile(os.path.join(dataset_path, n)))
    return [os.path.join(dataset_path, n) for n in names], names


class Fusion_dataset(Dataset):
    def __init__(self, split, ir_path=None, vi_path=None):
        super(Fusion_dataset, self).__init__()
        assert split in ['train', 'val', 'test'], 'split must be "train"|"val"|"test"'

        if split == 'train':
            data_dir_vis = 'assets/data/MSRS/train/vi'
            data_dir_ir = 'assets/data/MSRS/train/ir'
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir)
            self.split = split
            
        elif split == 'val' or split == 'test':
            data_dir_vis = vi_path
            data_dir_ir = ir_path
            self.filepath_vis, self.filenames_vis = prepare_data_path(data_dir_vis)
            self.filepath_ir, self.filenames_ir = prepare_data_path(data_dir_ir)
            self.split = split
            self.length = min(len(self.filenames_vis), len(self.filenames_ir))
            
        self.crop = torchvision.transforms.RandomCrop(224)
        print(min(len(self.filenames_vis), len(self.filenames_ir)))
    def _prepare_patches(self):
        patches = []
        for index in range(len(self.filenames_vis)):
            vis_path = self.filepath_vis[index]
            ir_path = self.filepath_ir[index]
            image_vis = np.array(Image.open(vis_path))
            h, w = image_vis.shape[:2]
            for x in range(0, h - self.image_size + 1, self.stride):
                for y in range(0, w - self.image_size + 1, self.stride):
                    patch_info = (index, x, y)
                    patches.append(patch_info)
        return patches
    
    def __getitem__(self, index):
        vis_path = self.filepath_vis[index]
        ir_path = self.filepath_ir[index]
        
        image_vis = Image.open(vis_path).convert('RGB')
        image_ir  = Image.open(ir_path).convert('RGB')
        
        w_vi, h_vi = image_vis.size  # (width, height)
        w_ir, h_ir = image_ir.size
        # 模型有 3 级 PixelUnshuffle(2) 下采样, 只需空间维度能被 8 整除即可.
        # 原先除以 16 过于激进, 会把 280->272 等无需缩放的尺寸也强制缩小,
        # 导致融合输出与原始源图尺寸不一致 (eval 时 CE/BCE 报错).
        new_w = max(8, (w_vi // 8) * 8)
        new_h = max(8, (h_vi // 8) * 8)
        if (w_vi != new_w) or (h_vi != new_h):
            image_vis = image_vis.resize((new_w, new_h), resample=Image.BICUBIC)
        if (w_ir != new_w) or (h_ir != new_h):
            image_ir = image_ir.resize((new_w, new_h), resample=Image.BICUBIC)
        
        image_vis = TF.to_tensor(image_vis).unsqueeze(0)  # [1, 3, H, W]
        image_ir  = TF.to_tensor(image_ir).unsqueeze(0)   # [1, 3, H, W]
            
        if self.split=='train':
            vis_ir = torch.cat([image_vis, image_ir],dim=1)
            
            vis_ir = randfilp(vis_ir)
            vis_ir = randrot(vis_ir)
            vis_ir = self.crop(vis_ir)
            
            vis, ir = torch.split(vis_ir, [3, 3], dim=1)
            
            return vis.squeeze(0), ir.squeeze(0), self.filenames_vis[index]
        else:
            return image_vis.squeeze(0), image_ir.squeeze(0), self.filenames_vis[index]

    def __len__(self):
        return min(len(self.filenames_vis), len(self.filenames_ir))
