import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 路径设置
# =========================
IR_DIR = "M3FD_20/ir"
VI_DIR = "M3FD_20/vi"
OUT_DIR = "mc_results"

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUT_DIR, "vis_samples"), exist_ok=True)

# 支持的图像后缀
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# =========================
# 2. 工具函数
# =========================
def list_images(folder):
    files = {}
    for fname in os.listdir(folder):
        ext = os.path.splitext(fname)[1].lower()
        if ext in IMG_EXTS:
            stem = os.path.splitext(fname)[0]
            files[stem] = os.path.join(folder, fname)
    return files


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图像: {path}")
    return img


def otsu_mask(img):
    """对灰度图做 Otsu 阈值分割，返回 0/1 掩码"""
    _, mask = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (mask > 0).astype(np.uint8)


def visible_structure_mask(vi_img):
    """
    对可见光图提取结构区域：
    1) Sobel 求梯度幅值
    2) 归一化
    3) Otsu 阈值分割
    """
    gx = cv2.Sobel(vi_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(vi_img, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    # 归一化到 0~255
    grad_norm = cv2.normalize(grad, None, 0, 255, cv2.NORM_MINMAX)
    grad_norm = grad_norm.astype(np.uint8)

    _, mask = cv2.threshold(
        grad_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return (mask > 0).astype(np.uint8), grad_norm


def infrared_saliency_mask(ir_img):
    """
    对红外图提取显著区域：
    直接对灰度强度做 Otsu 阈值分割
    """
    mask = otsu_mask(ir_img)
    return mask


def compute_dmc(mask_ir, mask_vi):
    """
    D_mc = 1 - IoU
    """
    intersection = np.logical_and(mask_ir, mask_vi).sum()
    union = np.logical_or(mask_ir, mask_vi).sum()

    if union == 0:
        return 0.0

    iou = intersection / union
    dmc = 1.0 - iou
    return float(dmc)


def save_visualization(stem, ir_img, vi_img, mask_ir, grad_vi, mask_vi, out_path):
    """
    保存可视化图：
    IR / IR mask / VI / VI gradient / VI mask / overlap
    """
    overlap = np.zeros((ir_img.shape[0], ir_img.shape[1], 3), dtype=np.uint8)
    overlap[..., 0] = mask_vi * 255   # Blue: VI
    overlap[..., 2] = mask_ir * 255   # Red: IR

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    axes = axes.ravel()

    axes[0].imshow(ir_img, cmap="gray")
    axes[0].set_title("IR")
    axes[0].axis("off")

    axes[1].imshow(mask_ir, cmap="gray")
    axes[1].set_title("IR salient mask")
    axes[1].axis("off")

    axes[2].imshow(vi_img, cmap="gray")
    axes[2].set_title("VI")
    axes[2].axis("off")

    axes[3].imshow(grad_vi, cmap="gray")
    axes[3].set_title("VI gradient")
    axes[3].axis("off")

    axes[4].imshow(mask_vi, cmap="gray")
    axes[4].set_title("VI structure mask")
    axes[4].axis("off")

    axes[5].imshow(overlap)
    axes[5].set_title("Overlap (Red=IR, Blue=VI)")
    axes[5].axis("off")

    plt.suptitle(stem)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# =========================
# 3. 匹配图像
# =========================
ir_files = list_images(IR_DIR)
vi_files = list_images(VI_DIR)

common_keys = sorted(set(ir_files.keys()) & set(vi_files.keys()))

if not common_keys:
    raise RuntimeError("没有找到同名的红外/可见光图像，请检查文件名是否一一对应。")

print(f"匹配到 {len(common_keys)} 对图像。")

rows = []

# 选一些样本做可视化
vis_indices = set(np.linspace(0, len(common_keys)-1, min(10, len(common_keys)), dtype=int))

# =========================
# 4. 逐对计算 D_mc
# =========================
for idx, stem in enumerate(common_keys):
    ir_path = ir_files[stem]
    vi_path = vi_files[stem]

    ir_img = read_gray(ir_path)
    vi_img = read_gray(vi_path)

    # 若尺寸不一致，统一到 IR 尺寸
    if ir_img.shape != vi_img.shape:
        vi_img = cv2.resize(vi_img, (ir_img.shape[1], ir_img.shape[0]), interpolation=cv2.INTER_LINEAR)

    mask_ir = infrared_saliency_mask(ir_img)
    mask_vi, grad_vi = visible_structure_mask(vi_img)

    dmc = compute_dmc(mask_ir, mask_vi)

    rows.append({
        "name": stem,
        "ir_path": ir_path,
        "vi_path": vi_path,
        "d_mc": dmc
    })

    if idx in vis_indices:
        vis_path = os.path.join(OUT_DIR, "vis_samples", f"{stem}.png")
        save_visualization(stem, ir_img, vi_img, mask_ir, grad_vi, mask_vi, vis_path)

# =========================
# 5. 保存 CSV 并分组
# =========================
df = pd.DataFrame(rows).sort_values("d_mc").reset_index(drop=True)

q33 = df["d_mc"].quantile(1/3)
q66 = df["d_mc"].quantile(2/3)

def assign_group(x, q1, q2):
    if x < q1:
        return "low"
    elif x < q2:
        return "medium"
    else:
        return "high"

df["group"] = df["d_mc"].apply(lambda x: assign_group(x, q33, q66))

csv_path = os.path.join(OUT_DIR, "mc_scores.csv")
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

# =========================
# 6. 输出统计信息
# =========================
stats = {
    "num_samples": len(df),
    "mean_dmc": df["d_mc"].mean(),
    "std_dmc": df["d_mc"].std(),
    "min_dmc": df["d_mc"].min(),
    "max_dmc": df["d_mc"].max(),
    "q33": q33,
    "q66": q66,
    "low_count": (df["group"] == "low").sum(),
    "medium_count": (df["group"] == "medium").sum(),
    "high_count": (df["group"] == "high").sum(),
}

stats_path = os.path.join(OUT_DIR, "mc_stats.txt")
with open(stats_path, "w", encoding="utf-8") as f:
    for k, v in stats.items():
        f.write(f"{k}: {v}\n")

# =========================
# 7. 画直方图
# =========================
plt.figure(figsize=(8, 5))
plt.hist(df["d_mc"], bins=20)
plt.xlabel("D_mc")
plt.ylabel("Count")
plt.title("Distribution of misaligned complementarity scores")
plt.tight_layout()
hist_path = os.path.join(OUT_DIR, "mc_histogram.png")
plt.savefig(hist_path, dpi=200)
plt.close()

print("完成。结果已保存到：", OUT_DIR)
print("CSV:", csv_path)
print("统计:", stats_path)
print("直方图:", hist_path)