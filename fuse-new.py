from net5 import *
import os
import numpy as np
from utils.evaluator import Evaluator
import torch
from utils.img_read import *
import logging
from kornia.metrics import AverageMeter
from tqdm import tqdm
import warnings
import yaml
from configs import from_dict
import dataset
from torch.utils.data import DataLoader
from thop import profile, clever_format
import time
import cv2
import argparse

warnings.filterwarnings("ignore")
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = 'cuda' if torch.cuda.is_available() else 'cpu'
log_f = '%(asctime)s | %(filename)s[line:%(lineno)d] | %(levelname)s | %(message)s'
logging.basicConfig(level='INFO', format=log_f)


def _split_y_cbcr(vi):
    """
    将 img_read(..., mode='YCbCr') 的返回统一拆成:
      Y:   [1, H, W]
      CbCr:[2, H, W]
    兼容以下返回格式：
      1) Tensor [3, H, W]  -> 假定通道顺序为 (Y, Cb, Cr)
      2) (Y:[1,H,W], CbCr:[2,H,W])
      3) (Y:[1,H,W], Cb:[1,H,W], Cr:[1,H,W])
    """
    if isinstance(vi, torch.Tensor):
        if vi.dim() == 3 and vi.size(0) >= 3:
            Y = vi[0:1, ...]
            CbCr = vi[1:3, ...]
            return Y, CbCr
        raise ValueError(f"Unexpected tensor shape for YCbCr: {tuple(vi.shape)}")

    if isinstance(vi, (list, tuple)):
        if len(vi) == 2:
            Y, CbCr = vi
            return Y, CbCr
        if len(vi) == 3:
            Y, Cb, Cr = vi
            CbCr = torch.cat((Cb, Cr), dim=0)
            return Y, CbCr
        raise ValueError(f"Unexpected tuple length for YCbCr: {len(vi)}")

    raise TypeError(f"Unsupported return type from img_read for YCbCr: {type(vi)}")


def fuse(args):
    fuse_out_folder = args.out_dir
    if not os.path.exists(fuse_out_folder):
        os.makedirs(fuse_out_folder)

    # init net & ckpt
    fuse_net = Fuse()
    ckpt = torch.load(args.ckpt_path, map_location=device)
    fuse_net.load_state_dict(ckpt['fuse_net'])
    fuse_net.to(device)
    fuse_net.eval()

    time_list = []

    # 读取文件名（按字典序排序以保证可复现）
    img_names = sorted([i for i in os.listdir(args.ir_path)])

    # 读取 IR（L）与 VI（YCbCr）
    ir_imgs = [img_read(os.path.join(args.ir_path, i), mode='L').unsqueeze(0) for i in img_names]
    vi_ycbcr_raw = [img_read(os.path.join(args.vi_path, i), mode='YCbCr') for i in img_names]

    # 统一拆分：VI_Y 为 [1,1,H,W]；VI_CbCr 为 [1,2,H,W]
    vi_Y_list, vi_CbCr_list = [], []
    for vi in vi_ycbcr_raw:
        Y, CbCr = _split_y_cbcr(vi)
        vi_Y_list.append(Y.unsqueeze(0))
        vi_CbCr_list.append(CbCr.unsqueeze(0))

    data_list = list(zip(ir_imgs, vi_Y_list, vi_CbCr_list, img_names))

    with torch.no_grad():
        logging.info('fusing images ...')
        for data_ir, data_viY, data_viCbCr, img_name in tqdm(data_list, total=len(img_names), ncols=80):
            # 统一裁剪为偶数尺寸
            _, _, h, w = data_ir.shape
            if (h % 2 != 0) or (w % 2 != 0):
                hh = (h // 2) * 2
                ww = (w // 2) * 2
                data_ir     = data_ir[:, :, :hh, :ww]
                data_viY    = data_viY[:, :, :hh, :ww]
                data_viCbCr = data_viCbCr[:, :, :hh, :ww]

            data_viY    = data_viY.to(device)
            data_ir     = data_ir.to(device)
            data_viCbCr = data_viCbCr.to(device)

            ts = time.time()
            # 假设 Fuse 的输入是 (IR, VI-Y)，输出 fus_data 为融合后的亮度（Y）
            fus_data, _, _ = fuse_net(data_ir, data_viY)   # [B,1,H,W], 值域通常在 [0,1]
            te = time.time()
            time_list.append(te - ts)

            if args.mode.lower() == 'gray':
                fi = np.squeeze((fus_data.clamp(0, 1) * 255).round().cpu().numpy()).astype(np.uint8)
                img_save(fi, img_name, fuse_out_folder)
            elif args.mode.upper() == 'RGB':
                # (Y_fused, CbCr_from_VI) -> YCbCr -> RGB
                ycbcr = torch.cat((fus_data, data_viCbCr), dim=1)  # [B,3,H,W]
                rgb = ycbcr_to_rgb(ycbcr).clamp(0, 1)              # [B,3,H,W]
                fi = (tensor_to_image(rgb) * 255).round().astype(np.uint8)
                img_save(fi, img_name, fuse_out_folder, mode='RGB')
            else:
                raise ValueError(f"Unsupported mode: {args.mode}")

    #如需打印平均耗时，可取消注释
    if len(time_list) > 1:
        logging.info(f'fusing images done! avg time: {np.mean(time_list[1:]):.6f}s')
    else:
        logging.info('fusing images done!')


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    parse.add_argument('--ckpt_path', type=str, default='models/model-1.pth')
    parse.add_argument('--ir_path', type=str, default='./LLVIP_20/ir/')
    parse.add_argument('--vi_path', type=str, default='./LLVIP_20/vi/')
    parse.add_argument('--out_dir', type=str, default='results_1/LLVIP/')
    parse.add_argument('--mode', type=str, default='RGB')  # 'RGB' 或 'gray'
    args = parse.parse_args()

    fuse(args)
