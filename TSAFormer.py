import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.ops as ops


class Hardswish(nn.Module):
    def forward(self, x):
        return x * F.relu6(x + 3) / 6


class AMSCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(AMSCN, self).__init__()
        self.offset_conv = nn.Conv2d(
            in_channels,
            2 * kernel_size * kernel_size,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        nn.init.constant_(self.offset_conv.weight, 0)
        nn.init.constant_(self.offset_conv.bias, 0)

        self.deform_conv = ops.DeformConv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels
        )

        self.pointwise_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.act = Hardswish()
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        offset = self.offset_conv(x)
        offset = torch.clamp(offset, min=-2, max=2)
        x = self.deform_conv(x, offset)
        x = self.pointwise_conv(x)
        x = self.act(self.bn(x))
        return x


class FocusedRemainder(nn.Module):
    def __init__(self, p=4):
        super(FocusedRemainder, self).__init__()
        self.p = p

    def forward(self, x):
        x_relu = F.relu(x)
        x_pow = torch.pow(x_relu, self.p)
        norm_x = torch.norm(x_relu, p=2, dim=-1, keepdim=True)
        norm_pow = torch.norm(x_pow, p=2, dim=-1, keepdim=True)
        norm_pow = norm_pow + 1e-6
        phi_p = (norm_x / norm_pow) * x_pow
        return phi_p


class TaylorSeriesAttention(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=False, p=4):
        super(TaylorSeriesAttention, self).__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias)

        self.proj = nn.Linear(dim, dim)
        self.fr = FocusedRemainder(p=p)
        self.lambda_param = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, N, C = x.shape
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        q = F.normalize(q, p=2, dim=-1)
        k = F.normalize(k, p=2, dim=-1)

        q_fr = self.fr(q)
        k_fr = self.fr(k)

        sum_v = v.sum(dim=-2, keepdim=True)
        kv = torch.matmul(k.transpose(-2, -1), v)
        term_linear = torch.matmul(q, kv)

        kv_fr = torch.matmul(k_fr.transpose(-2, -1), v)
        term_fr = self.lambda_param * torch.matmul(q_fr, kv_fr)

        numerator = sum_v + term_linear + term_fr

        term_n = N
        sum_k = k.sum(dim=-2, keepdim=True).transpose(-2, -1)
        term_linear_denom = torch.matmul(q, sum_k)

        sum_k_fr = k_fr.sum(dim=-2, keepdim=True).transpose(-2, -1)
        term_fr_denom = self.lambda_param * torch.matmul(q_fr, sum_k_fr)

        denominator = term_n + term_linear_denom + term_fr_denom + 1e-6

        out = numerator / denominator
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)

        return out


class SKFF(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SKFF, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        mid_channels = max(in_channels // reduction, 32)

        self.fc = nn.Sequential(
            nn.Linear(in_channels, mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, 2 * in_channels),
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, z1, z2):
        B, N, C = z1.shape
        u = z1 + z2
        u_t = u.transpose(1, 2)
        s = self.avg_pool(u_t).squeeze(-1)

        attn = self.fc(s)
        attn = attn.reshape(B, 2, C)
        attn = self.softmax(attn)

        w1 = attn[:, 0, :].unsqueeze(1)
        w2 = attn[:, 1, :].unsqueeze(1)

        y_fused = w1 * z1 + w2 * z2
        return y_fused


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, p=4, mlp_ratio=4.):
        super(TransformerBlock, self).__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TaylorSeriesAttention(dim, num_heads=num_heads, p=p)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class TSAFormer(nn.Module):
    def __init__(self,
                 input_channels=1,
                 num_classes=6,
                 embed_dim=64,
                 depth=2,
                 num_heads=4):
        super(TSAFormer, self).__init__()

        self.init_conv = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            Hardswish()
        )

        self.branch1_embed = nn.Sequential(
            AMSCN(32, 64, kernel_size=3, padding=1),
            AMSCN(64, embed_dim, kernel_size=3, padding=1)
        )

        self.branch2_embed = nn.Sequential(
            AMSCN(32, 64, kernel_size=5, padding=2),
            AMSCN(64, embed_dim, kernel_size=5, padding=2)
        )

        self.branch1_trans = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])

        self.branch2_trans = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads) for _ in range(depth)
        ])

        self.skff = SKFF(embed_dim)

        self.proj_head = nn.Conv1d(embed_dim, embed_dim, kernel_size=1)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.mlp_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        x_base = self.init_conv(x)

        x1 = self.branch1_embed(x_base)
        x1 = x1.flatten(2).transpose(1, 2)

        x2 = self.branch2_embed(x_base)
        x2 = x2.flatten(2).transpose(1, 2)

        for blk in self.branch1_trans:
            x1 = blk(x1)

        for blk in self.branch2_trans:
            x2 = blk(x2)

        y_fused = self.skff(x1, x2)

        y_fused = y_fused.transpose(1, 2)
        y_fused = self.proj_head(y_fused)

        y_pool = self.gap(y_fused).flatten(1)

        logits = self.mlp_head(y_pool)

        return logits


if __name__ == "__main__":
    dummy_input = torch.randn(2, 1, 128, 9)
    model = TSAFormer(
        input_channels=1,
        num_classes=6,
        embed_dim=64,
        depth=2,
        num_heads=4
    )
    output = model(dummy_input)
    print(output.shape)