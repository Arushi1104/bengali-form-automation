from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from ..normalize import clean_value
from .base import Backend, PagePrediction, apply_freeze
from .constrained import CHARSETS, FieldSpec, SchemaConstrainedLogitsProcessor, build_trie


class Seq2SeqBackend(Backend):
    name = "seq2seq"

    def load(self, checkpoint: str | None = None, for_training: bool = False) -> None:
        from transformers import AutoProcessor, VisionEncoderDecoderModel

        src = checkpoint or self.mcfg["pretrained"]
        self.processor = AutoProcessor.from_pretrained(src)
        self.model = VisionEncoderDecoderModel.from_pretrained(src)
        self.tok = self.processor.tokenizer
        self._add_schema_tokens()
        self._configure_image_processor()

        tok = self.tok
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        self.eos_id = tok.eos_token_id
        cfg = self.model.config
        start = cfg.decoder_start_token_id
        if start is None:
            start = tok.bos_token_id if tok.bos_token_id is not None else self.pad_id
        self.start_id = start
        cfg.decoder_start_token_id = start
        cfg.pad_token_id = self.pad_id
        cfg.eos_token_id = self.eos_id
        if getattr(self.model, "generation_config", None) is not None:
            gc = self.model.generation_config
            gc.decoder_start_token_id, gc.pad_token_id, gc.eos_token_id = start, self.pad_id, self.eos_id
            gc.forced_eos_token_id = None
            gc.no_repeat_ngram_size = 0
            gc.repetition_penalty = 1.0

        self.page_ids = {p: tok.convert_tokens_to_ids(f"<s_page{p}>") for p in self.schema.pages}
        self.tag_ids = {f.key: (tok.convert_tokens_to_ids(f.open_tag), tok.convert_tokens_to_ids(f.close_tag))
                        for f in self.schema.fields}
        self._specs = None

        freeze = list(self.mcfg.get("freeze") or [])
        if self.mcfg.get("freeze_encoder"):
            freeze.append("encoder.")
        if for_training:
            apply_freeze(self.model, freeze)
        if for_training and self.mcfg.get("gradient_checkpointing", True):
            try:
                self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except (TypeError, ValueError):
                self.model.gradient_checkpointing_enable()
            self.model.config.use_cache = False
        self.model.to(self.device)

    def _add_schema_tokens(self) -> None:
        new = [f"<s_page{p}>" for p in self.schema.pages]
        for f in self.schema.fields:
            new += [f.open_tag, f.close_tag]
        added = self.tok.add_tokens(new, special_tokens=True)
        if added:
            self.model.decoder.resize_token_embeddings(len(self.tok))
            self.model.config.decoder.vocab_size = self.model.decoder.config.vocab_size

    def _configure_image_processor(self) -> None:
        ip = self.processor.image_processor
        h, w = self.mcfg.get("image_size", [1280, 960])
        ip.size = {"height": int(h), "width": int(w)}
        for attr, val in (("do_align_long_axis", False), ("do_crop_margin", self.mcfg.get("do_crop_margin", False)),
                          ("do_thumbnail", True)):
            if hasattr(ip, attr):
                setattr(ip, attr, val)
        try:
            self.model.config.encoder.image_size = [int(h), int(w)]
        except Exception:
            pass

    def save_weights(self, out_dir: Path) -> None:
        self.model.save_pretrained(out_dir)
        self.processor.save_pretrained(out_dir)

    def target_ids(self, page: int, target: dict[str, str | None]) -> list[int]:
        body = "".join(f"<{f.key}>{target.get(f.key) or ''}</{f.key}>" for f in self.schema.page_fields(page))
        ids = self.tok(body, add_special_tokens=False).input_ids
        return [self.page_ids[page]] + ids + [self.eos_id]

    def pixels(self, images: list[Image.Image]) -> torch.Tensor:
        return self.processor.image_processor(images, return_tensors="pt").pixel_values

    def encode_train(self, image, page, target):
        ids = self.target_ids(page, target)
        limit = int(self.mcfg.get("max_target_tokens", 1024))
        if len(ids) > limit:
            raise ValueError(f"page {page} target is {len(ids)} tokens > max_target_tokens={limit}. "
                             "Raise model.max_target_tokens (truncation is never done silently).")
        labels = list(ids)
        labels[0] = -100
        return {
            "pixel_values": self.pixels([image])[0],
            "decoder_input_ids": torch.tensor([self.start_id] + ids[:-1]),
            "labels": torch.tensor(labels),
        }

    def collate(self, items):
        n = max(len(it["labels"]) for it in items)
        dec = torch.full((len(items), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(items), n), -100, dtype=torch.long)
        att = torch.zeros((len(items), n), dtype=torch.long)
        for i, it in enumerate(items):
            L = len(it["labels"])
            dec[i, :L], lab[i, :L], att[i, :L] = it["decoder_input_ids"], it["labels"], 1
        return {"pixel_values": torch.stack([it["pixel_values"] for it in items]),
                "decoder_input_ids": dec, "decoder_attention_mask": att, "labels": lab}

    def loss(self, batch):
        b = {k: v.to(self.device) for k, v in batch.items()}
        out = self.model(pixel_values=b["pixel_values"], decoder_input_ids=b["decoder_input_ids"],
                         decoder_attention_mask=b["decoder_attention_mask"])
        logits = out.logits
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), b["labels"].reshape(-1),
                               ignore_index=-100)

    def preflight(self, samples):
        limit = int(self.mcfg.get("max_target_tokens", 1024))
        lengths, unk_fields, lossy = [], {}, {}
        unk = self.tok.unk_token_id
        for _img, page, target in samples:
            ids = self.target_ids(page, target)
            lengths.append(len(ids))
            for f in self.schema.page_fields(page):
                v = target.get(f.key)
                if not v:
                    continue
                vid = self.tok(v, add_special_tokens=False).input_ids
                if unk is not None and unk in vid:
                    unk_fields.setdefault(f.key, set()).add(v)
                back = self.tok.decode(vid, skip_special_tokens=True).strip()
                if back.casefold().replace(" ", "") != v.casefold().replace(" ", ""):
                    lossy.setdefault(f.key, set()).add(f"{v!r} -> {back!r}")
        rep = {"max_target_tokens_seen": max(lengths) if lengths else 0, "limit": limit,
               "fields_with_unknown_chars": {k: sorted(v)[:5] for k, v in unk_fields.items()},
               "fields_not_round_tripping": {k: sorted(v)[:5] for k, v in lossy.items()}}
        self.extra_meta["max_target_tokens_seen"] = rep["max_target_tokens_seen"]
        if rep["max_target_tokens_seen"] > limit:
            raise ValueError(f"Longest target is {rep['max_target_tokens_seen']} tokens > model.max_target_tokens="
                             f"{limit}. Increase it; truncated targets were a main failure in the study.")
        return rep

    def _value_masks(self):
        vocab = self.model.decoder.get_output_embeddings().weight.shape[0]
        special = set(self.tok.all_special_ids)
        try:
            special |= set(self.tok.added_tokens_decoder.keys())
        except AttributeError:
            pass
        texts = [self.tok.decode([i]) if i < len(self.tok) else "" for i in range(vocab)]
        free = torch.tensor([i not in special and i < len(self.tok) for i in range(vocab)])
        masks = {"free": free}
        for name, rx in CHARSETS.items():
            masks[name] = torch.tensor([bool(free[i]) and bool(rx.match(texts[i])) for i in range(vocab)])
        return masks

    def _build_specs(self):
        masks = self._value_masks()
        icfg = self.mcfg.get("decoding", {}) or {}
        max_free = int(icfg.get("max_value_tokens", 48))
        max_short = int(icfg.get("max_short_value_tokens", 20))
        specs = {}
        for p in self.schema.pages:
            row = []
            for f in self.schema.page_fields(p):
                o, c = self.tag_ids[f.key]
                if f.type in ("binary", "categorical") and f.allowed:
                    seqs = [[c]]
                    for v in f.allowed:
                        ids = self.target_ids(p, {f.key: v})
                        a = ids.index(o)
                        seqs.append(ids[a + 1: ids.index(c, a) + 1])
                    row.append(FieldSpec(f.key, o, c, "enum", max_short, trie=build_trie(seqs)))
                elif f.type in CHARSETS:
                    row.append(FieldSpec(f.key, o, c, "charset", max_short, mask=masks[f.type]))
                else:
                    row.append(FieldSpec(f.key, o, c, "free", max_free, mask=masks["free"]))
            specs[p] = row
        return specs

    def _grammar_max_len(self, page: int) -> int:
        def depth(node):
            return 0 if not node else 1 + max(depth(c) for c in node.values())
        total = 1
        for s in self._specs[page]:
            total += 1 + (depth(s.trie) if s.kind == "enum" else s.max_tokens + 1)
        return total

    def _parse(self, page: int, gen: list[int], logprobs: list[float] | None):
        fields = {f.key: None for f in self.schema.page_fields(page)}
        conf: dict[str, float] = {}
        by_open = {self.tag_ids[f.key][0]: f for f in self.schema.page_fields(page)}
        by_close = {self.tag_ids[f.key][1]: f for f in self.schema.page_fields(page)}
        cur, buf, lp, found = None, [], [], 0
        for i, t in enumerate(gen):
            if t in (self.eos_id, self.pad_id) and cur is None:
                break
            if t in by_open:
                cur, buf, lp = by_open[t], [], []
                continue
            if cur is not None and t in by_close and by_close[t].key == cur.key:
                text = self.tok.decode(buf, skip_special_tokens=True).strip()
                fields[cur.key] = clean_value(text, cur)
                if logprobs is not None:
                    seg = lp + [logprobs[i]]
                    conf[cur.key] = float(torch.tensor(seg).mean().exp())
                found += 1
                cur = None
                continue
            if cur is not None:
                buf.append(t)
                if logprobs is not None:
                    lp.append(logprobs[i])
        n = len(fields)
        status = "ok" if found == n else ("partial" if found else "failed")
        return fields, conf, status

    @torch.no_grad()
    def predict_pages(self, images, pages):
        icfg = self.mcfg.get("decoding", {}) or {}
        beams = int(icfg.get("num_beams", 1))
        constrained = bool(icfg.get("constrained", True))
        self.model.eval()
        pv = self.pixels(images).to(self.device)
        prompts = torch.tensor([[self.start_id, self.page_ids[p]] for p in pages], device=self.device)
        max_new = int(icfg.get("max_new_tokens") or self.extra_meta.get("max_target_tokens_seen")
                      or self.mcfg.get("max_target_tokens", 1024))
        max_new = int(max_new * 1.15) + 8
        kwargs = dict(pixel_values=pv, decoder_input_ids=prompts, max_new_tokens=max_new, num_beams=beams,
                      do_sample=False, eos_token_id=self.eos_id, pad_token_id=self.pad_id,
                      no_repeat_ngram_size=0, repetition_penalty=1.0,
                      output_scores=True, return_dict_in_generate=True, use_cache=True)
        if self.tok.unk_token_id is not None:
            kwargs["bad_words_ids"] = [[self.tok.unk_token_id]]
        if constrained:
            from transformers import LogitsProcessorList
            if self._specs is None:
                self._specs = self._build_specs()
            kwargs["max_new_tokens"] = max(self._grammar_max_len(p) for p in pages)
            kwargs["logits_processor"] = LogitsProcessorList([SchemaConstrainedLogitsProcessor(
                self._specs, list(pages), prompts.shape[1], self.eos_id, beams)])
        if beams == 1:
            kwargs["early_stopping"] = False
        amp = None
        if self.device.type == "cuda" and icfg.get("precision", "auto") != "fp32":
            from .base import compute_dtype
            amp = compute_dtype(self.device, icfg.get("precision", "auto"))
        with torch.autocast(device_type=self.device.type, dtype=amp, enabled=amp is not None):
            out = self.model.generate(**kwargs)
        seqs = out.sequences
        try:
            trans = self.model.compute_transition_scores(
                seqs, out.scores, getattr(out, "beam_indices", None), normalize_logits=True)
        except Exception:
            trans = None
        results = []
        for r, p in enumerate(pages):
            gen = seqs[r, prompts.shape[1]:].tolist()
            lps = trans[r].tolist() if trans is not None else None
            fields, conf, status = self._parse(p, gen, lps)
            raw = self.tok.decode(gen, skip_special_tokens=False)
            for s in (self.tok.pad_token, self.tok.eos_token):
                if s:
                    raw = raw.replace(s, "")
            results.append(PagePrediction(p, raw.strip(), fields, status, conf))
        return results
