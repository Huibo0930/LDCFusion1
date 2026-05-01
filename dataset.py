from torch.utils.data import Dataset
import torch
from configs import *
import logging
from torchvision.transforms import Compose, Resize
from pathlib import Path
from typing import Literal, List, Tuple
from utils.img_read import img_read
import os
from utils.saliency import Saliency
from types import SimpleNamespace


# -----------------------------
# 把 dict 配置转换为可属性访问对象
# -----------------------------
def dict_to_namespace(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: dict_to_namespace(v) for k, v in d.items()})
    return d


# -----------------------------
# 掩膜检查/生成（支持显式传入路径）
# -----------------------------
def check_mask(root: Path, img_list: List[str], config, ir_dir: Path = None, mask_dir: Path = None):
    """
    root: 数据集根目录（用于兼容旧调用）
    img_list: 文件名列表（如 0001.png）
    ir_dir: 红外图像目录（若不传，则默认 root/'ir'）
    mask_dir: 掩膜目录（若不传，则默认 root/'mask'）
    """
    # 兼容 config 是 dict 或 namespace
    cfg = dict_to_namespace(config)

    ir_dir = ir_dir if ir_dir is not None else (root / 'ir')
    mask_dir = mask_dir if mask_dir is not None else (root / 'mask')

    mask_cache = mask_dir.exists()
    if mask_cache:
        for img_name in img_list:
            if not (mask_dir / img_name).exists():
                mask_cache = False
                break

    if mask_cache:
        logging.info('find mask cache in folder, skip saliency detection')
    else:
        logging.info('find no mask cache in folder, start saliency detection')
        mask_dir.mkdir(parents=True, exist_ok=True)
        saliency = Saliency()
        saliency.inference(src=ir_dir, dst=mask_dir, suffix='png')


def _need_even_crop(x: torch.Tensor) -> Tuple[int, int]:
    # x: [C,H,W]
    _, h, w = x.shape
    ph = 1 if (h % 2 != 0) else 0
    pw = 1 if (w % 2 != 0) else 0
    return ph, pw


def _apply_even_crop(ir_img: torch.Tensor, vi_img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    ph, pw = _need_even_crop(ir_img)
    if ph or pw:
        _, h, w = ir_img.shape
        h2 = h - ph
        w2 = w - pw
        ir_img = ir_img[:, :h2, :w2]
        vi_img = vi_img[:, :h2, :w2]
    return ir_img, vi_img


# -----------------------------
# M3FD
# -----------------------------
class M3FD(Dataset):
    def __init__(self, cfg, mode: Literal['train', 'val', 'test']):
        super().__init__()
        self.cfg = dict_to_namespace(cfg)
        cfg = self.cfg

        self.mode = mode
        self.img_list = Path(Path(cfg.dataset_root) / 'meta' / f'{mode}.txt').read_text().splitlines()
        logging.info(f'[M3FD] load {len(self.img_list)} images')
        self.train_transforms = Compose([Resize((cfg.img_size, cfg.img_size))])

        if self.mode == 'train' and cfg.have_seg_label is False:
            self.ir_path = Path(cfg.dataset_root) / 'ir'
            self.vi_path = Path(cfg.dataset_root) / 'vi'
            self.mask_path = Path(cfg.dataset_root) / 'mask'
            check_mask(Path(cfg.dataset_root), self.img_list, cfg, ir_dir=self.ir_path, mask_dir=self.mask_path)
        elif self.mode == 'train' and cfg.have_seg_label is True:
            self.ir_path = Path(cfg.dataset_root) / 'ir'
            self.vi_path = Path(cfg.dataset_root) / 'vi'
            self.mask_path = Path(cfg.dataset_root) / 'labels'
        else:  # val/test
            self.ir_path = Path(cfg.dataset_root) / 'test' / 'ir'
            self.vi_path = Path(cfg.dataset_root) / 'test' / 'vi'
            self.mask_path = None

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        img_name = self.img_list[index]

        # 修复：从 img_name 中提取正确的文件名
        # 原来的 img_name 可能是 'ir\\00000.png vi\\00000.png' 这样的格式
        # 我们需要提取出 '00000.png'
        if ' ' in img_name:
            # 如果包含空格，说明有两个路径，我们取其中一个
            parts = img_name.split(' ')
            # 尝试找到包含 .png 的部分
            for part in parts:
                if '.png' in part:
                    # 从路径中提取纯文件名
                    img_name = os.path.basename(part)
                    break
            else:
                # 如果没有找到 .png，使用第一个部分并提取文件名
                img_name = os.path.basename(parts[0])
        else:
            # 如果没有空格，直接提取文件名
            img_name = os.path.basename(img_name)

        ir_img = img_read(os.path.join(self.ir_path, img_name), mode='L')
        vi_img, _ = img_read(os.path.join(self.vi_path, img_name), mode='YCbCr')
        if self.mode == 'train':
            mask = img_read(os.path.join(self.mask_path, img_name), mode='L')
            ir_img = self.train_transforms(ir_img)
            vi_img = self.train_transforms(vi_img)
            mask = self.train_transforms(mask)
        else:
            ir_img, vi_img = _apply_even_crop(ir_img, vi_img)
            mask = None
        return ir_img, vi_img, mask, img_name

    def __collate_fn__(self, batch):
        ir_img_batch, vi_img_batch, mask_batch, img_name_batch = zip(*batch)
        ir_img_batch = torch.stack(ir_img_batch, dim=0)
        vi_img_batch = torch.stack(vi_img_batch, dim=0)
        if self.mode == 'train':
            mask_batch = torch.stack(mask_batch, dim=0)
        else:
            mask_batch = None
        return ir_img_batch, vi_img_batch, mask_batch, img_name_batch


# -----------------------------
# MSRS
# -----------------------------
class MSRS(Dataset):
    def __init__(self, cfg, mode: Literal['train', 'test']):
        super().__init__()
        self.cfg = dict_to_namespace(cfg)
        cfg = self.cfg

        self.mode = mode
        self.img_list = os.listdir(os.path.join(cfg.dataset_root, self.mode, 'ir'))
        logging.info(f'[MSRS] load {len(self.img_list)} images')
        self.train_transforms = Compose([Resize((cfg.img_size, cfg.img_size))])

        self.ir_path = Path(cfg.dataset_root) / self.mode / 'ir'
        self.vi_path = Path(cfg.dataset_root) / self.mode / 'vi'
        if self.mode == 'train' and cfg.have_seg_label is False:
            self.mask_path = Path(cfg.dataset_root) / self.mode / 'mask'
            check_mask(Path(cfg.dataset_root) / 'train', self.img_list, cfg, ir_dir=self.ir_path, mask_dir=self.mask_path)
        elif self.mode == 'train' and cfg.have_seg_label is True:
            self.mask_path = Path(cfg.dataset_root) / self.mode / 'labels'
        else:
            self.mask_path = None

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        img_name = self.img_list[index]
        ir_img = img_read(os.path.join(self.ir_path, img_name), mode='L')
        vi_img, _ = img_read(os.path.join(self.vi_path, img_name), mode='YCbCr')
        if self.mode == 'train':
            mask = img_read(os.path.join(self.mask_path, img_name), mode='L')
            ir_img = self.train_transforms(ir_img)
            vi_img = self.train_transforms(vi_img)
            mask = self.train_transforms(mask)
        else:
            ir_img, vi_img = _apply_even_crop(ir_img, vi_img)
            mask = None
        return ir_img, vi_img, mask, img_name

    def __collate_fn__(self, batch):
        ir_img_batch, vi_img_batch, mask_batch, img_name_batch = zip(*batch)
        ir_img_batch = torch.stack(ir_img_batch, dim=0)
        vi_img_batch = torch.stack(vi_img_batch, dim=0)
        if self.mode == 'train':
            mask_batch = torch.stack(mask_batch, dim=0)
        else:
            mask_batch = None
        return ir_img_batch, vi_img_batch, mask_batch, img_name_batch


# -----------------------------
# RoadScene
# -----------------------------
class RoadScene(Dataset):
    def __init__(self, cfg, mode: Literal['train', 'val', 'test']):
        super().__init__()
        self.cfg = dict_to_namespace(cfg)
        cfg = self.cfg

        self.mode = mode
        self.img_list = Path(Path(cfg.dataset_root) / f'{mode}.txt').read_text().splitlines()
        logging.info(f'[RoadScene] load {len(self.img_list)} images')
        self.train_transforms = Compose([Resize((cfg.img_size, cfg.img_size))])

        if self.mode == 'train' and cfg.have_seg_label is False:
            self.ir_path = Path(cfg.dataset_root) / 'ir'
            self.vi_path = Path(cfg.dataset_root) / 'vi'
            self.mask_path = Path(cfg.dataset_root) / 'mask'
            check_mask(Path(cfg.dataset_root), self.img_list, cfg, ir_dir=self.ir_path, mask_dir=self.mask_path)
        elif self.mode == 'train' and cfg.have_seg_label is True:
            self.ir_path = Path(cfg.dataset_root) / 'ir'
            self.vi_path = Path(cfg.dataset_root) / 'vi'
            self.mask_path = Path(cfg.dataset_root) / 'labels'
        else:
            self.ir_path = Path(cfg.dataset_root) / 'test' / 'ir'
            self.vi_path = Path(cfg.dataset_root) / 'test' / 'vi'
            self.mask_path = None

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        img_name = self.img_list[index]
        ir_img = img_read(os.path.join(self.ir_path, img_name), mode='L')
        vi_img, _ = img_read(os.path.join(self.vi_path, img_name), mode='YCbCr')
        if self.mode == 'train':
            mask = img_read(os.path.join(self.mask_path, img_name), mode='L')
            ir_img = self.train_transforms(ir_img)
            vi_img = self.train_transforms(vi_img)
            mask = self.train_transforms(mask)
        else:
            ir_img, vi_img = _apply_even_crop(ir_img, vi_img)
            mask = None
        return ir_img, vi_img, mask, img_name

    def __collate_fn__(self, batch):
        ir_img_batch, vi_img_batch, mask_batch, img_name_batch = zip(*batch)
        ir_img_batch = torch.stack(ir_img_batch, dim=0)
        vi_img_batch = torch.stack(vi_img_batch, dim=0)
        if self.mode == 'train':
            mask_batch = torch.stack(mask_batch, dim=0)
        else:
            mask_batch = None
        return ir_img_batch, vi_img_batch, mask_batch, img_name_batch


# -----------------------------
# LLVIP（支持多种结构）
# -----------------------------
class LLVIP(Dataset):
    def __init__(self, cfg, mode: Literal['train', 'val', 'test', 'trainval'] = 'train'):
        super().__init__()
        self.cfg = dict_to_namespace(cfg)
        cfg = self.cfg

        self.mode = mode
        root = Path(cfg.dataset_root)

        # 选择 IR/VI 目录名（自动识别）
        if (root / 'infrared').exists() and (root / 'visible').exists():
            base_ir = 'infrared'
            base_vi = 'visible'
        else:
            base_ir = 'ir'
            base_vi = 'vi'

        # 训练默认用根目录；val/test 优先用子目录 ./mode/<ir|vi>，否则回退到根目录
        self.ir_path = (root / base_ir) if mode == 'train' else (root / mode / base_ir if (root / mode / base_ir).exists() else (root / base_ir))
        self.vi_path = (root / base_vi) if mode == 'train' else (root / mode / base_vi if (root / mode / base_vi).exists() else (root / base_vi))

        # 读取名单文件（优先 meta/<mode>.txt, 其次 <mode>.txt），否则列举 IR 目录
        meta_txt = root / 'meta' / f'{mode}.txt'
        flat_txt = root / f'{mode}.txt'
        if meta_txt.exists():
            self.img_list = meta_txt.read_text().splitlines()
        elif flat_txt.exists():
            self.img_list = flat_txt.read_text().splitlines()
        else:
            self.img_list = sorted([p.name for p in self.ir_path.iterdir() if p.is_file()])
        logging.info(f'[LLVIP] load {len(self.img_list)} images (mode={mode})')

        self.train_transforms = Compose([Resize((cfg.img_size, cfg.img_size))])

        # 掩膜路径与生成
        if self.mode == 'train' and cfg.have_seg_label is False:
            self.mask_path = root / 'mask'
            check_mask(root, self.img_list, cfg, ir_dir=self.ir_path, mask_dir=self.mask_path)
        elif self.mode == 'train' and cfg.have_seg_label is True:
            self.mask_path = root / 'labels'
        else:
            self.mask_path = None  # val/test 不需要

    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        img_name = self.img_list[index]
        ir_img = img_read(str(self.ir_path / img_name), mode='L')
        vi_img, _ = img_read(str(self.vi_path / img_name), mode='YCbCr')

        if self.mode == 'train':
            ir_img = self.train_transforms(ir_img)
            vi_img = self.train_transforms(vi_img)
            if self.mask_path is not None:
                mask = img_read(str(self.mask_path / img_name), mode='L')
                mask = self.train_transforms(mask)
            else:
                mask = torch.ones_like(ir_img)
        else:
            ir_img, vi_img = _apply_even_crop(ir_img, vi_img)
            mask = None

        return ir_img, vi_img, mask, img_name

    def __collate_fn__(self, batch):
        ir_img_batch, vi_img_batch, mask_batch, img_name_batch = zip(*batch)
        ir_img_batch = torch.stack(ir_img_batch, dim=0)
        vi_img_batch = torch.stack(vi_img_batch, dim=0)
        if self.mode == 'train':
            mask_batch = torch.stack(mask_batch, dim=0)
        else:
            mask_batch = None
        return ir_img_batch, vi_img_batch, mask_batch, img_name_batch


# -----------------------------
# 快速测试
# -----------------------------
if __name__ == '__main__':
    import yaml
    import matplotlib.pyplot as plt

    config = yaml.safe_load(open('./configs/cfg.yaml', 'r', encoding='utf-8'))
    # 这里不管是 dict 还是 ConfigDict 都能用
    cfg = config

    # 选择 YAML 指定的数据集
    ds_name = cfg.get('dataset_name', 'LLVIP') if isinstance(cfg, dict) else getattr(cfg, 'dataset_name', 'LLVIP')
    DS = globals().get(ds_name)
    assert DS is not None, f'No dataset class named {ds_name}'
    train_dataset = DS(cfg, 'train')

    for i in range(min(3, len(train_dataset))):
        ir, vi, mask, img_name = train_dataset[i]
        ir = ir.squeeze().numpy()
        vi = vi.squeeze().numpy()
        mask_np = mask.squeeze().numpy() if isinstance(mask, torch.Tensor) else None

        plt.figure(figsize=(9,3))
        plt.subplot(131); plt.imshow(ir, cmap='gray'); plt.title('IR')
        plt.subplot(132); plt.imshow(vi, cmap='gray'); plt.title('VI')
        plt.subplot(133);
        if mask_np is not None:
            plt.imshow(mask_np, cmap='gray');
        plt.title('MASK')
        plt.tight_layout()
        plt.savefig(f'./preview_{img_name}.png')
        plt.close()
