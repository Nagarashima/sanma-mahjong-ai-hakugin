#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Nagarashima (Nagarashima-Daisley)
"""Hakugin V8 Native-Sanma p<->s-Equivariant 27-Tile Hybrid Architecture (`model_v8.py`).

Architectural breakthroughs over V7 (`HybridBrain`):
  1. Zero 2m..8m waste: operates strictly on the 27 existing Sanma tiles
     (9 Pinzu `1p..9p`, 9 Souzu `1s..9s`, 9 Terminals/Honors `1m, 9m, E, S, W, N, P, F, C`).
  2. Exact architectural p<->s equivariance at 1x inference speed:
     - Pinzu and Souzu share identical `Conv1d(k=3, pad=1)` weights & `suit_pos(9)` with
       canonicalized self-suit/other-suit channel views, completely eliminating `9m|1p`,
       `9p|1s`, and `9s|E` cross-suit convolutional boundary leakage!
     - Terminals/Honors use `Conv1d(k=1)` (no bogus sequence adjacency between winds/dragons)
       with symmetrized `(p+s)/2` & `|p-s|` channel pairs.
     - 27-token Pre-LN Multi-Head Self-Attention (`6` blocks x `8` heads + LayerScale=0.1)
       is mathematically permutation-equivariant across `p <-> s`.
     - `EquivariantDQN` applies a shared per-tile discard head to `1p..9p` and `1s..9s`
       and a shared red-5 head to `5pr` and `5sr`, guaranteeing:
           Q(swap_{p<->s}(s), swap_{p<->s}(a)) == Q(s, a)   (exact to float precision!)
  3. 100% compatible with both blind (780ch) and Wall-Masked Oracle (950ch) training,
     AuxNet(dims=[3]) on `phi[:, :1024]`, and `freeze_bn(True)`.
"""
from __future__ import annotations

from functools import partial
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F

# Exact Sanma column partitions over 34 tile indices
HONOR_COLS = [0, 8, 27, 28, 29, 30, 31, 32, 33]  # 9 tiles: 1m, 9m, E, S, W, N, P, F, C
PINZU_COLS = list(range(9, 18))                  # 9 tiles: 1p..9p
SOUZU_COLS = list(range(18, 27))                 # 9 tiles: 1s..9s

# Exact 16 p<->s-invariant actions in ACTION_SPACE=44:
#   0(1m), 8(9m), 27..33(E..C), 37(riichi), 38(nuki), 39(pon), 40(kan), 41(agari), 42(ryukyoku), 43(pass)
INV_ACTION_IDXS = [0, 8, 27, 28, 29, 30, 31, 32, 33, 37, 38, 39, 40, 41, 42, 43]

# Exact suit-specific channel pairs (p_ch <-> s_ch) in version=5 obs (780ch) + oracle inv34 (+170ch)
OBS_P_CHS = [5, 31, 530, 537, 544] + list(range(668, 677)) + list(range(702, 711))  # 23 ch
OBS_S_CHS = [6, 32, 531, 538, 545] + list(range(677, 686)) + list(range(711, 720))  # 23 ch
OR_P_CHS  = [780 + 5, 780 + 22]  # opp0 5pr, opp1 5pr (wall 814..950 is zero-masked)
OR_S_CHS  = [780 + 6, 780 + 23]  # opp0 5sr, opp1 5sr


def _build_channel_swap_index(in_channels: int, is_oracle: bool) -> list[int]:
    perm = list(range(in_channels))
    p_chs = list(OBS_P_CHS) + (list(OR_P_CHS) if is_oracle else [])
    s_chs = list(OBS_S_CHS) + (list(OR_S_CHS) if is_oracle else [])
    for a, b in zip(p_chs, s_chs):
        if a < in_channels and b < in_channels:
            perm[a], perm[b] = perm[b], perm[a]
    return perm


class EquivChannelAttention(nn.Module):
    """Squeeze-Excitation over all 27 Sanma tiles (strictly p<->s invariant)."""

    def __init__(self, channels: int, ratio: int = 16, actv_builder=nn.Mish):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // ratio, bias=True),
            actv_builder(),
            nn.Linear(channels // ratio, channels, bias=True),
        )
        for mod in self.mlp:
            if isinstance(mod, nn.Linear):
                nn.init.constant_(mod.bias, 0)

    def forward(self, x_z: Tensor, x_p: Tensor, x_s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        all27 = torch.cat((x_z, x_p, x_s), dim=-1)  # (B, C, 27)
        w = (self.mlp(all27.mean(-1)) + self.mlp(all27.amax(-1))).sigmoid().unsqueeze(-1)
        return x_z * w, x_p * w, x_s * w


class EquivResBlock(nn.Module):
    """Pre-Activation ResBlock with shared k=3 conv for Pinzu/Souzu and k=1 conv for Honors/1m/9m."""

    def __init__(self, channels: int, norm_builder, actv_builder):
        super().__init__()
        self.suit_unit = nn.Sequential(
            norm_builder(),
            actv_builder(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
            norm_builder(),
            actv_builder(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1, bias=False),
        )
        self.honor_unit = nn.Sequential(
            norm_builder(),
            actv_builder(),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            norm_builder(),
            actv_builder(),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
        )
        self.ca = EquivChannelAttention(channels, actv_builder=actv_builder)

    def forward(self, x_z: Tensor, x_p: Tensor, x_s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        B = x_z.shape[0]
        # Fuse Pinzu & Souzu into one (2B, C, 9) batch for 100% shared weights & symmetric BN!
        x_ps = torch.cat((x_p, x_s), dim=0)
        o_ps = self.suit_unit(x_ps)
        o_p, o_s = o_ps[:B], o_ps[B:]
        o_z = self.honor_unit(x_z)
        o_z, o_p, o_s = self.ca(o_z, o_p, o_s)
        return x_z + o_z, x_p + o_p, x_s + o_s


class TileTransformerBlock27(nn.Module):
    """Pre-LN 8-head SDPA + SiLU FFN with LayerScale over strictly 27 real Sanma tiles."""

    def __init__(self, d_model: int, n_heads: int = 8, mlp_ratio: float = 2.0, layer_scale_init: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        hidden_dim = int(d_model * mlp_ratio)

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.gamma1 = nn.Parameter(torch.full((d_model,), layer_scale_init))

        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim, bias=True),
            nn.SiLU(inplace=True),
            nn.Linear(hidden_dim, d_model, bias=True),
        )
        self.gamma2 = nn.Parameter(torch.full((d_model,), layer_scale_init))

    def forward(self, x_z: Tensor, x_p: Tensor, x_s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        t = torch.cat((x_z, x_p, x_s), dim=-1).transpose(1, 2)  # (B, 27, C)
        B, L, C = t.shape
        h = self.norm1(t)
        qkv = self.qkv(h).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, L, C)
        t = t + self.gamma1 * self.proj(attn_out)
        t = t + self.gamma2 * self.mlp(self.norm2(t))
        out = t.transpose(1, 2).contiguous()  # (B, C, 27)
        return out[:, :, :9], out[:, :, 9:18], out[:, :, 18:27]


class EquivariantSanmaBrain(nn.Module):
    """Hakugin V8 Native-Sanma 27-Tile p<->s-Equivariant Hybrid ResNet-Transformer (24.80M params with EquivariantDQN)."""

    def __init__(
        self,
        *,
        conv_channels: int = 256,
        num_blocks: int = 36,
        attn_blocks: int = 6,
        attn_heads: int = 8,
        head_channels: int = 48,
        is_oracle: bool = False,
        version: int = 5,
    ):
        super().__init__()
        assert version in (4, 5)
        self.is_oracle = is_oracle
        self.version = version
        self.conv_channels = conv_channels
        self.num_blocks = num_blocks
        self.attn_blocks = attn_blocks
        self.attn_heads = attn_heads
        self.head_channels = head_channels

        in_channels = 780 + (170 if is_oracle else 0)
        self.in_channels = in_channels

        # Exact buffers for column slicing & p<->s channel canonicalization
        self.register_buffer("honor_cols", torch.tensor(HONOR_COLS, dtype=torch.long), persistent=False)
        self.register_buffer("pinzu_cols", torch.tensor(PINZU_COLS, dtype=torch.long), persistent=False)
        self.register_buffer("souzu_cols", torch.tensor(SOUZU_COLS, dtype=torch.long), persistent=False)
        self.register_buffer(
            "ch_swap_idx",
            torch.tensor(_build_channel_swap_index(in_channels, is_oracle), dtype=torch.long),
            persistent=False,
        )
        p_chs = list(OBS_P_CHS) + (list(OR_P_CHS) if is_oracle else [])
        s_chs = list(OBS_S_CHS) + (list(OR_S_CHS) if is_oracle else [])
        self.register_buffer("p_chs", torch.tensor(p_chs, dtype=torch.long), persistent=False)
        self.register_buffer("s_chs", torch.tensor(s_chs, dtype=torch.long), persistent=False)

        norm_builder = partial(nn.BatchNorm1d, conv_channels, momentum=0.01, eps=1e-3)
        actv_builder = partial(nn.Mish, inplace=True)

        # Dual specialized stems: shared k=3 for suits (no cross-suit boundary leakage!), k=1 for honors
        self.suit_stem = nn.Conv1d(in_channels, conv_channels, kernel_size=3, padding=1, bias=False)
        self.honor_stem = nn.Conv1d(in_channels, conv_channels, kernel_size=1, bias=False)
        self.suit_pos = nn.Parameter(torch.zeros(1, conv_channels, 9))
        self.honor_pos = nn.Parameter(torch.zeros(1, conv_channels, 9))
        nn.init.trunc_normal_(self.suit_pos, std=0.02)
        nn.init.trunc_normal_(self.honor_pos, std=0.02)

        n_stages = 3
        res_per_stage, res_rem = divmod(num_blocks, n_stages)
        attn_per_stage, attn_rem = divmod(attn_blocks, n_stages)
        blocks = []
        for st in range(n_stages):
            nr = res_per_stage + (1 if st < res_rem else 0)
            na = attn_per_stage + (1 if st < attn_rem else 0)
            for _ in range(nr):
                blocks.append(EquivResBlock(conv_channels, norm_builder, actv_builder))
            for _ in range(na):
                blocks.append(TileTransformerBlock27(conv_channels, n_heads=attn_heads))
        self.blocks = nn.ModuleList(blocks)

        self.suit_head_proj = nn.Sequential(
            norm_builder(),
            actv_builder(),
            nn.Conv1d(conv_channels, head_channels, kernel_size=1, bias=True),
            actv_builder(),
        )
        self.honor_head_proj = nn.Sequential(
            norm_builder(),
            actv_builder(),
            nn.Conv1d(conv_channels, head_channels, kernel_size=1, bias=True),
            actv_builder(),
        )
        # Global p<->s-invariant embedding: h_z (48*9) + mean(h_p,h_s) (48*9) + |h_p-h_s| (48*9) + max27 (48)
        g_in = head_channels * (9 * 3 + 1)
        self.global_fc = nn.Linear(g_in, 1024)
        self.actv = actv_builder()
        self._freeze_bn = False

    def forward_with_tiles(
        self, obs: Tensor, invisible_obs: Optional[Tensor] = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.is_oracle:
            assert invisible_obs is not None
            obs = torch.cat((obs, invisible_obs), dim=1)

        B = obs.shape[0]
        # 1. Exact p<->s canonicalized views
        in_p = obs.index_select(2, self.pinzu_cols)                              # (B, C, 9)
        in_s = obs.index_select(2, self.souzu_cols).index_select(1, self.ch_swap_idx)  # (B, C, 9)
        in_z = obs.index_select(2, self.honor_cols).clone()                      # (B, C, 9)
        # Symmetrize all 23 (+2 oracle) suit-specific channel pairs on honor tokens -> 100% invariant!
        zp = in_z.index_select(1, self.p_chs)
        zs = in_z.index_select(1, self.s_chs)
        in_z[:, self.p_chs, :] = 0.5 * (zp + zs)
        in_z[:, self.s_chs, :] = (zp - zs).abs()

        # 2. Stems (shared suit_stem on batched [in_p; in_s])
        x_ps = self.suit_stem(torch.cat((in_p, in_s), dim=0)) + self.suit_pos
        x_p, x_s = x_ps[:B], x_ps[B:]
        x_z = self.honor_stem(in_z) + self.honor_pos

        # 3. 36 EquivResBlocks + 6 27-token Transformer blocks
        for blk in self.blocks:
            x_z, x_p, x_s = blk(x_z, x_p, x_s)

        # 4. Equivariant per-tile projections + invariant global embedding
        h_ps = self.suit_head_proj(torch.cat((x_p, x_s), dim=0))
        h_p, h_s = h_ps[:B], h_ps[B:]                    # (B, 48, 9) each
        h_z = self.honor_head_proj(x_z)                  # (B, 48, 9)

        h_ps_mean = 0.5 * (h_p + h_s)
        h_ps_diff = (h_p - h_s).abs()
        h_max27 = torch.cat((h_z, h_p, h_s), dim=-1).amax(dim=-1)  # (B, 48)
        g_in = torch.cat(
            (h_z.flatten(1), h_ps_mean.flatten(1), h_ps_diff.flatten(1), h_max27),
            dim=1,
        )
        phi_global = self.actv(self.global_fc(g_in))     # (B, 1024), strictly p<->s invariant!

        # Pack (phi_global: 1024, h_p: 48*9, h_s: 48*9) -> single flat Tensor (B, 1888)
        phi_pack = torch.cat((phi_global, h_p.flatten(1), h_s.flatten(1)), dim=1)
        return phi_pack, h_z, h_p, h_s

    def forward(self, obs: Tensor, invisible_obs: Optional[Tensor] = None) -> Tensor:
        return self.forward_with_tiles(obs, invisible_obs)[0]

    def train(self, mode: bool = True):
        super().train(mode)
        if self._freeze_bn:
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm1d):
                    mod.eval()
        return self

    def reset_running_stats(self):
        for mod in self.modules():
            if isinstance(mod, nn.BatchNorm1d):
                mod.reset_running_stats()

    def freeze_bn(self, value: bool):
        self._freeze_bn = value
        return self.train(self.training)


class EquivariantDQN(nn.Module):
    """Dueling Q-head with 100% exact architectural p<->s equivariance over ACTION_SPACE=44."""

    def __init__(self, version: int = 5, global_dim: int = 1024, tile_dim: int = 48):
        super().__init__()
        self.version = version
        self.global_dim = global_dim
        self.tile_dim = tile_dim

        # Invariant value + 16 invariant non-suit actions (1m, 9m, E..C, riichi..pass)
        self.v_head = nn.Linear(global_dim, 1)
        self.inv_adv_head = nn.Linear(global_dim, len(INV_ACTION_IDXS))

        # Shared global context projection for per-tile suit discard & red-5 heads
        self.g_ctx = nn.Sequential(
            nn.Linear(global_dim, 128),
            nn.SiLU(inplace=True),
        )
        # Shared per-tile suit discard head (applied identically to 1p..9p and 1s..9s!)
        self.suit_adv_head = nn.Sequential(
            nn.Conv1d(tile_dim + 128, 128, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, 1, kernel_size=1),
        )
        # Shared red-5 discard head (applied identically to 5p token idx=4 and 5s token idx=4!)
        self.aka5_adv_head = nn.Sequential(
            nn.Linear(tile_dim + 128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 1),
        )
        self.register_buffer("inv_act_idxs", torch.tensor(INV_ACTION_IDXS, dtype=torch.long), persistent=False)

    def forward(self, phi_pack: Tensor, mask: Tensor) -> Tensor:
        B = phi_pack.shape[0]
        td9 = self.tile_dim * 9
        phi_g = phi_pack[:, : self.global_dim]
        h_p = phi_pack[:, self.global_dim : self.global_dim + td9].view(B, self.tile_dim, 9)
        h_s = phi_pack[:, self.global_dim + td9 :].view(B, self.tile_dim, 9)

        val = self.v_head(phi_g)                      # (B, 1)
        inv_adv = self.inv_adv_head(phi_g)            # (B, 16)

        g_c = self.g_ctx(phi_g)                       # (B, 128)
        g_bc = g_c.unsqueeze(-1).expand(-1, -1, 9)
        h_ps = torch.cat((h_p, h_s), dim=0)           # (2B, 48, 9)
        g_ps = torch.cat((g_bc, g_bc), dim=0)         # (2B, 128, 9)
        suit_adv = self.suit_adv_head(torch.cat((h_ps, g_ps), dim=1)).squeeze(1)  # (2B, 9)
        adv_p, adv_s = suit_adv[:B], suit_adv[B:]

        aka_in = torch.cat((torch.cat((h_p[:, :, 4], h_s[:, :, 4]), dim=0), torch.cat((g_c, g_c), dim=0)), dim=1)
        aka_adv = self.aka5_adv_head(aka_in).squeeze(-1)  # (2B,)
        adv_5pr, adv_5sr = aka_adv[:B], aka_adv[B:]

        adv = phi_pack.new_zeros((B, 44))
        adv[:, self.inv_act_idxs] = inv_adv
        adv[:, 9:18] = adv_p
        adv[:, 18:27] = adv_s
        adv[:, 35] = adv_5pr
        adv[:, 36] = adv_5sr

        # Exact Dueling Q-value (matching upstream DQN(version=5)!)
        cnt = mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        adv_masked = adv.masked_fill(~mask, 0.0)
        adv_mean = adv_masked.sum(dim=-1, keepdim=True) / cnt
        q = val + (adv - adv_mean)
        return q.masked_fill(~mask, -torch.inf)


def build_v8_from_ckpt(ck: dict, *, is_oracle: bool = False):
    """Instantiate EquivariantSanmaBrain + EquivariantDQN from a V8 checkpoint."""
    raw_sd = ck.get("mortal", ck.get("brain", ck))
    sd = {k.removeprefix("_orig_mod."): v for k, v in raw_sd.items()}
    cfg = ck.get("config", {})
    rcfg = cfg.get("resnet", {})
    conv_ch = int(sd["suit_stem.weight"].shape[0])
    head_ch = int(rcfg.get("head_channels", 48))
    num_blocks = int(rcfg.get("num_blocks", 36))
    attn_blocks = int(rcfg.get("attn_blocks", 6))
    attn_heads = int(rcfg.get("attn_heads", 8))
    brain = EquivariantSanmaBrain(
        conv_channels=conv_ch,
        num_blocks=num_blocks,
        attn_blocks=attn_blocks,
        attn_heads=attn_heads,
        head_channels=head_ch,
        is_oracle=is_oracle,
        version=5,
    )
    dqn = EquivariantDQN(version=5, global_dim=1024, tile_dim=head_ch)
    desc = f"EquivSanmaV8(ch={conv_ch}, res={num_blocks}, attn={attn_blocks}x{attn_heads}h, 27-tile)"
    return brain, sd, dqn, desc


class EquivBeliefAuxHead(nn.Module):
    """Strictly p<->s-equivariant 27-tile Opponent Belief Auxiliary Head (KataGo-style)."""

    def __init__(self, tile_dim: int = 48, global_dim: int = 1024, hidden_dim: int = 128, wait_modes: int = 4):
        super().__init__()
        self.tile_dim = tile_dim
        self.global_dim = global_dim
        self.wait_modes = wait_modes

        self.g_proj = nn.Sequential(nn.Linear(global_dim, hidden_dim), nn.SiLU(inplace=True))
        out_per_tile = 2 * (5 + wait_modes + 1)
        self.suit_tile_head = nn.Sequential(
            nn.Conv1d(tile_dim + hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_dim, out_per_tile, kernel_size=1),
        )
        self.honor_tile_head = nn.Sequential(
            nn.Conv1d(tile_dim + hidden_dim, hidden_dim, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(hidden_dim, out_per_tile, kernel_size=1),
        )
        self.shanten_head = nn.Linear(hidden_dim, 2 * 7)
        self.tenpai_head = nn.Linear(hidden_dim, 2)
        self.mix_pi_head = nn.Linear(hidden_dim, 2 * wait_modes)
        self.furiten_head = nn.Linear(hidden_dim, 2)
        self.aka5_head = nn.Sequential(
            nn.Linear(tile_dim + hidden_dim, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, phi_g: Tensor, h_z: Tensor, h_p: Tensor, h_s: Tensor) -> dict[str, Tensor]:
        B = phi_g.shape[0]
        M = self.wait_modes
        g = self.g_proj(phi_g)
        g9 = g.unsqueeze(-1).expand(-1, -1, 9)

        hs_in = torch.cat((torch.cat((h_p, h_s), dim=0), torch.cat((g9, g9), dim=0)), dim=1)
        out_ps = self.suit_tile_head(hs_in)
        out_p, out_s = out_ps[:B], out_ps[B:]
        out_z = self.honor_tile_head(torch.cat((h_z, g9), dim=1))

        out27 = torch.cat((out_z, out_p, out_s), dim=-1).view(B, 2, 5 + M + 1, 27)
        tehai_logits = out27[:, :, :5, :].permute(0, 1, 3, 2).contiguous()
        wait_mix = out27[:, :, 5 : 5 + M, :].contiguous()
        wait_marg = out27[:, :, 5 + M, :].contiguous()

        aka_in = torch.cat((torch.cat((h_p[:, :, 4], h_s[:, :, 4]), dim=0), torch.cat((g, g), dim=0)), dim=1)
        aka_ps = self.aka5_head(aka_in)
        aka_logits = torch.stack((aka_ps[:B], aka_ps[B:]), dim=-1)

        return dict(
            tehai_logits=tehai_logits,
            wait_mix=wait_mix,
            wait_marg=wait_marg,
            aka_logits=aka_logits,
            shanten_logits=self.shanten_head(g).view(B, 2, 7),
            tenpai_logits=self.tenpai_head(g),
            mix_pi_logits=self.mix_pi_head(g).view(B, 2, M),
            furiten_logits=self.furiten_head(g),
        )


class EquivQuantileHead(nn.Module):
    """Strictly p<->s-equivariant 32-Quantile Distributional QR-DQN Head (Dabney et al. 2018)."""

    def __init__(self, global_dim: int = 1024, tile_dim: int = 48, n_quantiles: int = 32):
        super().__init__()
        self.global_dim = global_dim
        self.tile_dim = tile_dim
        self.n_quantiles = n_quantiles

        taus = (torch.arange(n_quantiles, dtype=torch.float32) + 0.5) / n_quantiles
        self.register_buffer("taus", taus, persistent=False)
        self.register_buffer("inv_act_idxs", torch.tensor(INV_ACTION_IDXS, dtype=torch.long), persistent=False)

        self.g_ctx = nn.Sequential(nn.Linear(global_dim, 128), nn.SiLU(inplace=True))
        self.inv_q_head = nn.Linear(128, len(INV_ACTION_IDXS) * n_quantiles)
        self.suit_q_head = nn.Sequential(
            nn.Conv1d(tile_dim + 128, 128, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv1d(128, n_quantiles, kernel_size=1),
        )
        self.aka5_q_head = nn.Sequential(
            nn.Linear(tile_dim + 128, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, n_quantiles),
        )

    def forward(self, phi_g: Tensor, h_p: Tensor, h_s: Tensor) -> Tensor:
        B, NQ = phi_g.shape[0], self.n_quantiles
        g = self.g_ctx(phi_g)
        g9 = g.unsqueeze(-1).expand(-1, -1, 9)

        inv_z = self.inv_q_head(g).view(B, len(INV_ACTION_IDXS), NQ)
        hs_in = torch.cat((torch.cat((h_p, h_s), dim=0), torch.cat((g9, g9), dim=0)), dim=1)
        suit_z = self.suit_q_head(hs_in).transpose(1, 2)
        z_p, z_s = suit_z[:B], suit_z[B:]

        aka_in = torch.cat((torch.cat((h_p[:, :, 4], h_s[:, :, 4]), dim=0), torch.cat((g, g), dim=0)), dim=1)
        aka_z = self.aka5_q_head(aka_in)
        z_5pr, z_5sr = aka_z[:B], aka_z[B:]

        z_all = phi_g.new_zeros((B, 44, NQ))
        z_all[:, self.inv_act_idxs, :] = inv_z
        z_all[:, 9:18, :] = z_p
        z_all[:, 18:27, :] = z_s
        z_all[:, 35, :] = z_5pr
        z_all[:, 36, :] = z_5sr
        return z_all

    def quantile_huber_loss(self, z_taken: Tensor, target: Tensor, kappa: float = 0.5) -> Tensor:
        u = target.unsqueeze(-1) - z_taken
        abs_u = u.abs()
        huber = torch.where(abs_u <= kappa, 0.5 * u.pow(2), kappa * (abs_u - 0.5 * kappa))
        tau = self.taus.unsqueeze(0)
        weight = (tau - (u < 0).float()).abs()
        return (weight * huber).mean()
