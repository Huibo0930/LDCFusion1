from utils.saliency import Saliency

if __name__ == "__main__":
    sal = Saliency()
    sal.inference(
        src=r"C:\Users\Huibo\Desktop\ours\MSRS\ir",  # 红外图路径
        dst=r"C:\Users\Huibo\Desktop\ours\MSRS\mask",      # 输出路径
        suffix="png",                                         # 根据你的红外图后缀设置
    )