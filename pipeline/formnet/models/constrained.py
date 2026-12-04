from __future__ import annotations

import re
from dataclasses import dataclass

import torch

try:
    from transformers import LogitsProcessor
except ImportError:
    LogitsProcessor = object

CHARSETS = {
    "numeric": re.compile(r"^\s?[0-9.]+$"),
    "identifier": re.compile(r"^\s?[0-9A-Za-z/\-]+$"),
    "date": re.compile(r"^\s?[0-9/\-.]+$"),
}


@dataclass
class FieldSpec:
    key: str
    open_id: int
    close_id: int
    kind: str
    max_tokens: int
    trie: dict | None = None
    mask: torch.Tensor | None = None


def build_trie(sequences: list[list[int]]) -> dict:
    root: dict = {}
    for seq in sequences:
        node = root
        for t in seq:
            node = node.setdefault(t, {})
    return root


class SchemaConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(self, page_specs: dict[int, list[FieldSpec]], row_pages: list[int], prompt_len: int,
                 eos_id: int, num_beams: int = 1):
        self.page_specs = page_specs
        self.row_pages = row_pages
        self.prompt_len = prompt_len
        self.eos_id = eos_id
        self.num_beams = num_beams
        self.tag_index = {
            p: {**{s.open_id: (i, True) for i, s in enumerate(specs)},
                **{s.close_id: (i, False) for i, s in enumerate(specs)}}
            for p, specs in page_specs.items()
        }

    def allowed(self, page: int, gen: list[int]):
        specs = self.page_specs[page]
        tags = self.tag_index[page]
        j = len(gen) - 1
        while j >= 0 and gen[j] not in tags:
            j -= 1
        if j < 0:
            return [specs[0].open_id] if specs else [self.eos_id]
        i, is_open = tags[gen[j]]
        if not is_open:
            return [self.eos_id] if i == len(specs) - 1 else [specs[i + 1].open_id]
        spec = specs[i]
        value = gen[j + 1:]
        if len(value) >= spec.max_tokens:
            return [spec.close_id]
        if spec.kind == "enum":
            node = spec.trie
            for t in value:
                node = node.get(t) if node is not None else None
            if not node:
                return [spec.close_id]
            return list(node.keys())
        return (spec.mask, [spec.close_id])

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        neg = torch.finfo(scores.dtype).min
        out = torch.full_like(scores, neg)
        for row in range(input_ids.shape[0]):
            page = self.row_pages[row // self.num_beams]
            gen = input_ids[row, self.prompt_len:].tolist()
            a = self.allowed(page, gen)
            if isinstance(a, list):
                idx = torch.tensor(a, device=scores.device)
                out[row, idx] = scores[row, idx]
            else:
                mask, extra = a
                m = mask.to(scores.device).clone()
                m[extra] = True
                out[row] = torch.where(m[: scores.shape[1]], scores[row], out[row])
        return out
