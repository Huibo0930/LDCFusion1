import os

root = "C:/Users\Huibo\Desktop\ours\M3FD_Fusion"
ir_dir = os.path.join(root, "ir")
vi_dir = os.path.join(root, "vi")
meta_dir = os.path.join(root, "meta")

os.makedirs(meta_dir, exist_ok=True)

ir_files = sorted(os.listdir(ir_dir))
with open(os.path.join(meta_dir, "train.txt"), "w") as f:
    for name in ir_files:
        f.write(f"ir/{name} vi/{name}\n")

print("✅ meta/train.txt 已生成，共", len(ir_files), "对图像")
