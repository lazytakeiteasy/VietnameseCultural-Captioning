"""Tokenizer cho caption: SentencePiece (unigram/BPE) huấn luyện trên caption của tập TRAIN.

Token đặc biệt: <pad>=0, <unk>=1, <bos>=2, <eos>=3 và 6 token điều khiển loại caption
(<visual>, <composition>, <attribute>, <cultural>, <historical>, <combined>). Token loại
caption được đặt ở vị trí đầu chuỗi thay cho <bos> để một decoder sinh được nhiều loại mô tả.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from hcc.data.captions import CAPTION_TYPES

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3
TYPE_TOKENS = [f"<{t}>" for t in CAPTION_TYPES]


class CaptionTokenizer:
    def __init__(self, model_path: str | os.PathLike):
        import sentencepiece as spm

        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor(model_file=self.model_path)
        self.type_ids = {t: self.sp.piece_to_id(f"<{t}>") for t in CAPTION_TYPES}
        self._special = {PAD_ID, UNK_ID, BOS_ID, EOS_ID, *self.type_ids.values()}
        self.pad_id, self.unk_id, self.bos_id, self.eos_id = PAD_ID, UNK_ID, BOS_ID, EOS_ID

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    @staticmethod
    def train(texts: list[str], model_prefix: str | os.PathLike, vocab_size: int = 8000,
              model_type: str = "unigram") -> "CaptionTokenizer":
        import sentencepiece as spm

        Path(model_prefix).parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            for t in texts:
                f.write(t.replace("\n", " ") + "\n")
            tmp = f.name
        try:
            spm.SentencePieceTrainer.train(
                input=tmp, model_prefix=str(model_prefix), vocab_size=vocab_size,
                model_type=model_type, character_coverage=1.0,
                pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
                pad_piece="<pad>", unk_piece="<unk>", bos_piece="<bos>", eos_piece="<eos>",
                user_defined_symbols=TYPE_TOKENS, hard_vocab_limit=False,
                normalization_rule_name="nmt_nfkc", split_digits=True,
                shuffle_input_sentence=True, input_sentence_size=2_000_000,
                minloglevel=2,
            )
        finally:
            os.unlink(tmp)
        return CaptionTokenizer(str(model_prefix) + ".model")

    def encode(self, text: str, max_len: int | None = None, add_eos: bool = True) -> list[int]:
        ids = self.sp.encode(text, out_type=int)
        if max_len is not None:
            ids = ids[: max_len - (1 if add_eos else 0)]
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        keep = []
        for i in ids:
            if i == self.eos_id:
                break
            if i not in self._special:
                keep.append(int(i))
        return self.sp.decode(keep)

    def type_token_id(self, caption_type: str) -> int:
        return self.type_ids[caption_type]
