"""Transformer Decoder (pre-LN) có Cross-Attention tới memory từ HierarchicalConditioner.

Chuỗi vào decoder: [<loại_caption>, t1, t2, ..., t_{n-1}]  -> mục tiêu: [t1, ..., t_n, <eos>].
Token đầu tiên là token điều khiển loại caption (visual/composition/attribute/cultural/
historical/combined), nên một mô hình duy nhất sinh được nhiều loại mô tả.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ngram_ban(tokens: list[int], n: int) -> set[int]:
    """Các token bị cấm để không lặp lại n-gram đã xuất hiện."""
    if n <= 1 or len(tokens) < n - 1:
        return set()
    prefix = tuple(tokens[len(tokens) - (n - 1):])
    banned = set()
    for i in range(len(tokens) - n + 1):
        if tuple(tokens[i:i + n - 1]) == prefix:
            banned.add(tokens[i + n - 1])
    return banned


class CaptionDecoder(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 512, n_layers: int = 4, n_heads: int = 8,
                 d_ff: int = 2048, dropout: float = 0.1, max_len: int = 192, pad_id: int = 0):
        super().__init__()
        self.vocab_size, self.max_len, self.pad_id = vocab_size, max_len, pad_id
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerDecoderLayer(d_model, n_heads, d_ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, n_layers, norm=nn.LayerNorm(d_model))
        self.drop = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight          # buộc trọng số embedding đầu vào/đầu ra
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[pad_id].zero_()

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        B, L = tokens.shape
        if L > self.max_len:
            raise ValueError(f"Độ dài chuỗi {L} vượt max_len={self.max_len}")
        pos = torch.arange(L, device=tokens.device)
        x = self.drop(self.tok_emb(tokens) + self.pos_emb(pos)[None])
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=tokens.device), diagonal=1)
        return self.lm_head(self.decoder(x, memory, tgt_mask=causal))

    @torch.no_grad()
    def generate(self, memory: torch.Tensor, first_ids: torch.Tensor, eos_id: int, max_new_tokens: int = 160,
                 min_new_tokens: int = 5, no_repeat_ngram: int = 3, repetition_penalty: float = 1.0,
                 temperature: float = 0.0, top_p: float = 1.0, ban_ids: tuple[int, ...] = ()) -> list[list[int]]:
        """Sinh theo batch. Mặc định greedy + cấm lặp 3-gram (caption dài rất dễ bị lặp vòng)."""
        B, device = memory.size(0), memory.device
        max_new_tokens = min(max_new_tokens, self.max_len - 1)
        seq = first_ids.to(device).unsqueeze(1)
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        ban = torch.tensor(sorted({self.pad_id, *ban_ids}), dtype=torch.long, device=device)
        for step in range(max_new_tokens):
            logits = self.forward(seq, memory)[:, -1, :].float()
            logits[:, ban] = float("-inf")
            if step < min_new_tokens:
                logits[:, eos_id] = float("-inf")
            gen = seq[:, 1:].tolist()
            if repetition_penalty != 1.0 or no_repeat_ngram > 1:
                for b in range(B):
                    if finished[b]:
                        continue
                    toks = gen[b]
                    if repetition_penalty != 1.0 and toks:
                        idx = torch.tensor(sorted(set(toks)), device=device)
                        v = logits[b, idx]
                        logits[b, idx] = torch.where(v > 0, v / repetition_penalty, v * repetition_penalty)
                    if no_repeat_ngram > 1:
                        banned = _ngram_ban(toks, no_repeat_ngram)
                        if banned:
                            logits[b, torch.tensor(sorted(banned), device=device)] = float("-inf")
            if temperature > 0:
                probs = F.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = probs.sort(descending=True, dim=-1)
                    cum = sp.cumsum(-1)
                    sp[(cum - sp) > top_p] = 0.0
                    probs = torch.zeros_like(probs).scatter(1, si, sp)
                nxt = torch.multinomial(probs / probs.sum(-1, keepdim=True), 1).squeeze(1)
            else:
                nxt = logits.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            finished |= nxt == eos_id
            if bool(finished.all()):
                break
        out = []
        for row in seq[:, 1:].tolist():
            if eos_id in row:
                row = row[: row.index(eos_id)]
            out.append([t for t in row if t != self.pad_id])
        return out
