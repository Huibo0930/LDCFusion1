# train_from_yaml.py
import os, argparse, logging, csv
from datetime import datetime

import yaml
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
import kornia

from net5 import Fuse
from utils.loss3 import PixelGradLoss, cal_saliency_loss, cal_fre_loss, cal_wave_ll_loss
import dataset


def set_seed(seed: int = 3407):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.sum=0.0; self.cnt=0; self.avg=0.0
    def update(self, val, n=1):
        self.sum += float(val) * n
        self.cnt += n
        self.avg = self.sum / max(self.cnt, 1)


def prepare_csv(exp_name: str):
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"{exp_name}_train.csv")
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(["time","epoch","lr","total","content","ssim","saliency","freq","wave"])
    return path


def log_csv(path, epoch, lr, meters):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([
            datetime.now().isoformat(timespec="seconds"),
            epoch, f"{lr:.6f}",
            f"{meters['total'].avg:.6f}",
            f"{meters['content'].avg:.6f}",
            f"{meters['ssim'].avg:.6f}",
            f"{meters['saliency'].avg:.6f}",
            f"{meters['freq'].avg:.6f}",
            f"{meters['wave'].avg:.6f}",
        ])


def main(cfg_path: str):
    # -------- 读取 YAML ----------
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # -------- 基础设置 ----------
    set_seed(cfg.get("seed", 3407))
    log_level = getattr(logging, cfg.get("log_level", "INFO").upper(), logging.INFO)
    logging.basicConfig(level=log_level, format="%(asctime)s | %(levelname)s | %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Device: {device}")

    # -------- 模型与损失 ----------
    model = Fuse().to(device)
    loss_ssim = kornia.losses.SSIMLoss(window_size=11).to(device)
    loss_grad_pixel = PixelGradLoss().to(device)

    # -------- 数据集 ----------
    ds_name = cfg["dataset_name"]  # "LLVIP"
    TrainDS = getattr(dataset, ds_name)
    # 你的数据集构造通常是 (cfg, 'train')；把 cfg dict 直接传进去即可
    train_set = TrainDS(cfg, "train")
    collate_fn = getattr(train_set, "__collate_fn__", None)

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.get("batch_size", 4),
        shuffle=False,                                 # 保持你之前的设定
        num_workers=cfg.get("num_workers", 0),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn
    )

    # -------- 优化器/调度器 ----------
    lr_i = float(cfg.get("lr_i", 5e-4))
    lr_f = float(cfg.get("lr_f", 0.1))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_i)
    lr_func = lambda e: (1 - e / cfg.get("num_epochs", 50)) * (1 - lr_f) + lr_f
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_func)

    # -------- 断点续训 ----------
    start_epoch = int(cfg.get("start_epoch", 0))
    resume_path = cfg.get("resume", None)
    if resume_path and isinstance(resume_path, str) and os.path.isfile(resume_path):
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["fuse_net"] if "fuse_net" in ckpt else ckpt["model"])
        logging.info(f"Resumed from {resume_path}")

    # -------- CSV 日志 ----------
    exp_name = cfg.get("exp_name", "exp")
    csv_path = prepare_csv(exp_name)

    # -------- 训练循环 ----------
    num_epochs = int(cfg.get("num_epochs", 50))
    epoch_gap = int(cfg.get("epoch_gap", 50))

    coeff_content = float(cfg.get("coeff_content", 1.0))
    coeff_ssim    = float(cfg.get("coeff_ssim", 1.0))
    coeff_sal     = float(cfg.get("coeff_saliency", 10.0))
    coeff_fre     = float(cfg.get("coeff_fre", 1.0))
    coeff_wave = float(cfg.get("coeff_wave", 1.0))

    logging.info("Start training...")
    for epoch in range(start_epoch, num_epochs):
        model.train()
        meters = {k: AverageMeter() for k in ["total","content","ssim","saliency","freq","wave"]}

        for batch in train_loader:
            data_ir, data_vi, mask = batch[0].to(device), batch[1].to(device), batch[2].to(device)

            # 前向
            fus, amp, pha = model(data_ir, data_vi)

            # ---- 损失（与你给的片段严格一致）----
            content_loss = loss_grad_pixel(data_vi, data_ir, fus)

            ssim_loss_v = loss_ssim(data_vi, fus)
            ssim_loss_i = loss_ssim(data_ir, fus)
            ssim_loss = ssim_loss_i + ssim_loss_v

            saliency_loss = cal_saliency_loss(fus, data_ir, data_vi, mask)
            fre_loss      = cal_fre_loss(amp, pha, data_ir, data_vi, mask)

            wave_loss = cal_wave_ll_loss(fus, data_ir, data_vi, mask)

            total_loss = (
                coeff_content * content_loss
                + coeff_ssim    * ssim_loss
                + coeff_sal     * saliency_loss
                + coeff_fre     * fre_loss
                + coeff_wave    * wave_loss
            )

            # 反传
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()

            bs = data_ir.size(0)
            meters["total"].update(total_loss.item(), bs)
            meters["content"].update(content_loss.item(), bs)
            meters["ssim"].update(ssim_loss.item(), bs)
            meters["saliency"].update(saliency_loss.item(), bs)
            meters["freq"].update(fre_loss.item(), bs)
            meters["wave"].update(wave_loss.item(), bs)

        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        logging.info(
            f"Epoch {epoch+1}/{num_epochs} | lr {lr_now:.6f} | "
            f"total {meters['total'].avg:.6f} | content {meters['content'].avg:.6f} | "
            f"ssim {meters['ssim'].avg:.6f} | saliency {meters['saliency'].avg:.6f} | "
            f"freq {meters['freq'].avg:.6f} | wave {meters['wave'].avg:.6f}"
        )
        log_csv(csv_path, epoch+1, lr_now, meters)

        # 保存（按 epoch_gap）
        if (epoch + 1) % epoch_gap == 0 or (epoch + 1) == num_epochs:
            os.makedirs("models", exist_ok=True)
            save_path = os.path.join("models", f"{exp_name}.pth")
            torch.save({"fuse_net": model.state_dict()}, save_path)
            logging.info(f"Saved checkpoint to {save_path}")

        torch.cuda.empty_cache()

    logging.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", type=str, default="configs/cfg3.yaml", help="path to YAML")
    args = parser.parse_args()
    main(args.cfg)
