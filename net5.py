import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# -----------------------------
# FFT
# -----------------------------
def fft(input):
    # input: [N, 1, H, W]
    img_fft = torch.fft.rfftn(input, dim=(-2, -1))
    amp = torch.abs(img_fft)
    pha = torch.angle(img_fft)
    return amp, pha


# -----------------------------
# Attention & Sobel
# -----------------------------
class Att_Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.att = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.att(x)


class Sobelxy(nn.Module):
    def __init__(self, channels):
        super().__init__()
        sobel_filter = np.array([[1, 0, -1],
                                 [2, 0, -2],
                                 [1, 0, -1]], dtype=np.float32)
        kx = torch.from_numpy(sobel_filter)[None, None]  # [1,1,3,3]
        ky = torch.from_numpy(sobel_filter.T)[None, None]
        self.convx = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        self.convy = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False)
        with torch.no_grad():
            self.convx.weight.copy_(kx.repeat(channels, 1, 1, 1))
            self.convy.weight.copy_(ky.repeat(channels, 1, 1, 1))
        for p in self.parameters():
            p.requires_grad = False  # 固定算子

    def forward(self, x):
        return torch.abs(self.convx(x)) + torch.abs(self.convy(x))


# -----------------------------
# CMFRM: 深度可分卷积 + SE + 空间注意力 + 跨模态门控 + 梯度增强
# -----------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=True), nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=True), nn.Sigmoid()
        )

    def forward(self, x):
        w = self.fc(self.pool(x))
        return x * w


class SpatialAttn(nn.Module):
    """CBAM-style spatial attention"""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=True)

    def forward(self, x):
        a = torch.max(x, dim=1, keepdim=True)[0]
        m = torch.mean(x, dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([a, m], dim=1)))
        return x * w


class DWSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, act=True):
        super().__init__()
        self.depthwise = nn.Conv2d(in_ch, in_ch, k, s, p, groups=in_ch, bias=False)
        self.pointwise = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=True)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class CIIM(nn.Module):
    """
    轻量跨模态门控：用 [A,B] 生成两路 gate，分别调制 A 与 B（带残差）
    """
    def __init__(self, channels):
        super().__init__()
        self.g_ab = nn.Conv2d(channels * 2, channels, 1, bias=True)
        self.g_ba = nn.Conv2d(channels * 2, channels, 1, bias=True)

    def forward(self, fa, fb):
        cat = torch.cat([fa, fb], dim=1)
        ga = torch.sigmoid(self.g_ab(cat))
        gb = torch.sigmoid(self.g_ba(cat))
        fa2 = fa * ga + fa
        fb2 = fb * gb + fb
        return fa2, fb2


class SRDM(nn.Module):
    """ 用 Sobel 边缘作为引导，门控增强细节 """
    def __init__(self, channels):
        super().__init__()
        self.sobel = Sobelxy(channels)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        e = self.sobel(x)
        w = self.proj(e)
        return x * (1.0 + w)  # 放大细节


class CMFRM(nn.Module):
    """
    输入: x=IR, y=VI, 形状 [N, in_channels, H, W]
    输出: 两路细化特征 [N, out_channels, H, W]
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        C = out_channels

        # 更强的嵌入：Conv->DWSeparableConv
        self.ir_embed = nn.Sequential(
            nn.Conv2d(in_channels, C, 3, 1, 1, bias=True), nn.ReLU(inplace=True),
            DWSeparableConv(C, C)
        )
        self.vi_embed = nn.Sequential(
            nn.Conv2d(in_channels, C, 3, 1, 1, bias=True), nn.ReLU(inplace=True),
            DWSeparableConv(C, C)
        )

        # 通道与空间注意力
        self.se_ir = SEBlock(C)
        self.se_vi = SEBlock(C)
        self.sa_ir = SpatialAttn()
        self.sa_vi = SpatialAttn()

        # 跨模态交互门控
        self.cross = CIIM(C)

        # 梯度引导增强
        self.edge_ir = SRDM(C)
        self.edge_vi = SRDM(C)

        # 输出整合：轻量残差块
        self.out_ir = nn.Sequential(
            DWSeparableConv(C, C), nn.Conv2d(C, C, 1, bias=True)
        )
        self.out_vi = nn.Sequential(
            DWSeparableConv(C, C), nn.Conv2d(C, C, 1, bias=True)
        )

    def forward(self, x, y):
        # 初始嵌入
        fx = self.ir_embed(x)
        fy = self.vi_embed(y)

        # 各自通道/空间注意力
        fx = self.sa_ir(self.se_ir(fx))
        fy = self.sa_vi(self.se_vi(fy))

        # 跨模态门控交互
        fx, fy = self.cross(fx, fy)

        # 梯度引导增强
        fx = self.edge_ir(fx)
        fy = self.edge_vi(fy)

        # 输出整合（带残差）
        fx = self.out_ir(fx) + fx
        fy = self.out_vi(fy) + fy

        return fx, fy


# -----------------------------
# IFFT (回到空间域并做通道聚合)
# -----------------------------
class IFFT(nn.Module):
    def __init__(self, out_channels=8):
        super().__init__()
        assert out_channels % 2 == 0
        mid = out_channels // 2
        self.conv = nn.Sequential(
            nn.Conv2d(2, mid, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, amp, pha):
        real = amp * torch.cos(pha) + 1e-8
        imag = amp * torch.sin(pha) + 1e-8
        spec = torch.complex(real, imag)
        x = torch.abs(torch.fft.irfftn(spec, dim=(-2, -1)))  # [N,1,H,W]
        # 2 通道聚合特征（max+mean）
        x2 = torch.cat([x.amax(dim=1, keepdim=True), x.mean(dim=1, keepdim=True)], dim=1)  # [N,2,H,W]
        return self.conv(x2)


class AmpFuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(1, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, a1, a2):
        return self.f(torch.cat([a1, a2], dim=1))


class PhaFuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(1, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, p1, p2):
        return self.f(torch.cat([p1, p2], dim=1))


# -----------------------------
# Haar 小波
# -----------------------------
def _haar_kernels(device, dtype, C):
    s = 1.0 / np.sqrt(2.0)
    h0 = torch.tensor([s, s], device=device, dtype=dtype)
    h1 = torch.tensor([s, -s], device=device, dtype=dtype)
    LL = torch.ger(h0, h0)
    LH = torch.ger(h0, h1)
    HL = torch.ger(h1, h0)
    HH = torch.ger(h1, h1)

    def rep(k):
        return k.view(1, 1, 2, 2).repeat(C, 1, 1, 1)
    return rep(LL), rep(LH), rep(HL), rep(HH)


class HaarDWT2D(nn.Module):
    """ Depthwise 2D DWT (Haar), stride=2，返回 LL, LH, HL, HH """
    def __init__(self):
        super().__init__()

    @staticmethod
    def _pad_to_even(x):
        _, _, H, W = x.shape
        pad_h = (H % 2)
        pad_w = (W % 2)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode='reflect')
        return x, pad_h, pad_w

    def forward(self, x):
        x, ph, pw = self._pad_to_even(x)
        N, C, _, _ = x.shape
        LL, LH, HL, HH = _haar_kernels(x.device, x.dtype, C)
        LLc = F.conv2d(x, LL, bias=None, stride=2, padding=0, groups=C)
        LHc = F.conv2d(x, LH, bias=None, stride=2, padding=0, groups=C)
        HLc = F.conv2d(x, HL, bias=None, stride=2, padding=0, groups=C)
        HHc = F.conv2d(x, HH, bias=None, stride=2, padding=0, groups=C)
        return (LLc, LHc, HLc, HHc), (ph, pw)


class HaarIWT2D(nn.Module):
    """ Depthwise 2D IWT (Haar), 使用 groups 反卷积重建 """
    def __init__(self):
        super().__init__()

    def forward(self, bands, pad_info):
        LLc, LHc, HLc, HHc = bands
        ph, pw = pad_info
        N, C, _, _ = LLc.shape
        device = LLc.device
        dtype  = LLc.dtype

        s = 1.0 / np.sqrt(2.0)
        h0 = torch.tensor([s, s], device=device, dtype=dtype)
        h1 = torch.tensor([s, -s], device=device, dtype=dtype)
        LL = torch.ger(h0, h0)
        LH = torch.ger(h0, h1)
        HL = torch.ger(h1, h0)
        HH = torch.ger(h1, h1)

        base = torch.stack([LL, LH, HL, HH], dim=0)        # [4,2,2]
        base = base.view(4, 1, 2, 2)                       # [4,1,2,2]
        Wt   = base.repeat(C, 1, 1, 1)                     # [4C,1,2,2]

        x_in = torch.cat([LLc, LHc, HLc, HHc], dim=1)      # [N,4C,H/2,W/2]
        x = F.conv_transpose2d(x_in, Wt, stride=2, padding=0, groups=C)

        if ph or pw:
            H, W = x.shape[-2:]
            x = x[..., :H - ph, :W - pw]
        return x


# -----------------------------
# 频域 + 小波域 融合模块
# -----------------------------
class FreqWaveFuse(nn.Module):
    def __init__(self):
        super().__init__()
        # FFT 融合（幅度/相位）
        self.fft_amp_fuse = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(1, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True)
        )
        self.fft_pha_fuse = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(1, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True)
        )
        self.ifft = IFFT(out_channels=8)

        # WT / IWT（仅用 LL，重建时高频置零）
        self.dwt = HaarDWT2D()
        self.iwt = HaarIWT2D()
        self.ll_fuse = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(1, 1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, ir_raw, vi_raw):
        # ---------- FFT 路径（在原始输入上做）
        ir_amp, ir_pha = fft(ir_raw)
        vi_amp, vi_pha = fft(vi_raw)
        amp = self.fft_amp_fuse(torch.cat([ir_amp, vi_amp], dim=1))
        pha = self.fft_pha_fuse(torch.cat([ir_pha, vi_pha], dim=1))
        f_fft = self.ifft(amp, pha)  # [N,8,H,W]

        # ---------- WT 路径（仅 LL）
        (LL_ir, _, _, _), pad_info_ir = self.dwt(ir_raw)
        (LL_vi, _, _, _), pad_info_vi = self.dwt(vi_raw)  # pad_info_vi 未用，仅保证形状兼容
        min_h = min(LL_ir.shape[-2], LL_vi.shape[-2])
        min_w = min(LL_ir.shape[-1], LL_vi.shape[-1])
        LL_ir = LL_ir[..., :min_h, :min_w]
        LL_vi = LL_vi[..., :min_h, :min_w]

        LL_f = self.ll_fuse(torch.cat([LL_ir, LL_vi], dim=1))  # [N,1,H/2,W/2]
        zeros = torch.zeros_like(LL_f)
        f_wt = self.iwt((LL_f, zeros, zeros, zeros), pad_info_ir)  # [N,1,H,W]

        # ---------- 拼接作为频域参考特征
        frefus = torch.cat([f_fft, f_wt], dim=1)  # [N,9,H,W]
        return frefus, amp, pha


# -----------------------------
# 融合生成块
# -----------------------------
class Fuse_block(nn.Module):
    def __init__(self, dim, channels=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(dim, channels, 3, 1, 1), nn.ReLU(inplace=True)
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels, 3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 3, 1, 1), nn.Tanh()
        )

    def forward(self, ir, vi, frefus):
        x = torch.cat([ir, vi, frefus], dim=1)
        return self.decoder(self.encoder(x))


# -----------------------------
# 主网络：保持你的接口/返回一致
# -----------------------------
class Fuse(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel = 8
        self.dmrm = CMFRM(1, self.channel)
        self.freqwave = FreqWaveFuse()               # FFT + WT (LL)
        # frefus 维度：f_fft(8) + f_wt(1) = 9
        self.fuse_block = Fuse_block(self.channel * 2 + 9)  # ir(8)+vi(8)+frefus(9)

    def forward(self, ir, vi):
        # 频域/小波域参考特征
        frefus, amp, pha = self.freqwave(ir, vi)
        # 空间域细化
        ir_f, vi_f = self.dmrm(ir, vi)
        # 生成融合图
        fus = self.fuse_block(ir_f, vi_f, frefus)
        # 归一化到 [0,1]
        minv = fus.amin(dim=(2, 3), keepdim=True)
        maxv = fus.amax(dim=(2, 3), keepdim=True)
        fus = (fus - minv) / (maxv - minv + 1e-8)
        return fus, amp, pha


# -----------------------------
# (可选) 快速自测
# -----------------------------
if __name__ == "__main__":
    N, H, W = 2, 160, 224
    ir = torch.rand(N, 1, H, W)
    vi = torch.rand(N, 1, H, W)
    net = Fuse()
    out, amp, pha = net(ir, vi)
    print("fused:", out.shape, out.min().item(), out.max().item())
    print("amp/pha:", amp.shape, pha.shape)
