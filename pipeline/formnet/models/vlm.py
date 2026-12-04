from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from ..normalize import clean_value
from .base import Backend, PagePrediction, apply_freeze, compute_dtype
from .json_repair import parse_json_object

LM_ONLY_LORA = r"^(?!.*(visual|vision_tower|vision_model|merger)).*\.({mods})$"
_MARK = "␟FORMNET_TARGET␟"

TYPE_HINT = {"binary": "Yes or No", "numeric": "number", "identifier": "number as written",
             "date": "DD/MM/YYYY", "categorical": "one option", "free_text": "text as written"}


class VLMBackend(Backend):
    name = "vlm"

    def load(self, checkpoint: str | None = None, for_training: bool = False) -> None:
        import transformers
        from transformers import AutoProcessor

        base_id = self.mcfg["pretrained"]
        trust = bool(self.mcfg.get("trust_remote_code", False))
        cls = getattr(transformers, self.mcfg.get("hf_class", "AutoModelForImageTextToText"))
        self.dtype = compute_dtype(self.device, self.mcfg.get("precision", "auto"))
        kwargs = {"dtype": self.dtype, "trust_remote_code": trust}
        if self.mcfg.get("attn_implementation"):
            kwargs["attn_implementation"] = self.mcfg["attn_implementation"]
        lc = self.mcfg.get("lora", {}) or {}
        self.use_lora = bool(lc.get("enabled", True))
        full_ckpt = checkpoint is not None and not (Path(checkpoint) / "adapter_config.json").exists()
        quant = self.mcfg.get("quantization", "4bit") if self.device.type == "cuda" else None
        if for_training and not self.use_lora and quant in ("4bit", "8bit"):
            raise ValueError("full fine-tuning (lora.enabled: false) needs quantization: none")
        if quant in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=self.dtype)
                if quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
            kwargs["device_map"] = {"": self.device.index or 0}
        self.quantized = quant in ("4bit", "8bit")

        self.model = cls.from_pretrained(checkpoint if full_ckpt else base_id, **kwargs)
        self.processor = AutoProcessor.from_pretrained(checkpoint or base_id, trust_remote_code=trust)
        self.tok = self.processor.tokenizer
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self._configure_pixels()
        self.turn_end = self._detect_turn_end()

        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        if full_ckpt:
            pass
        elif checkpoint is not None:
            if for_training and self.quantized:
                self.model = prepare_model_for_kbit_training(
                    self.model, use_gradient_checkpointing=self.mcfg.get("gradient_checkpointing", True))
            self.model = PeftModel.from_pretrained(self.model, checkpoint, is_trainable=for_training)
        elif for_training and self.use_lora:
            if self.quantized:
                self.model = prepare_model_for_kbit_training(
                    self.model, use_gradient_checkpointing=self.mcfg.get("gradient_checkpointing", True))
            mods = lc.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj",
                                             "gate_proj", "up_proj", "down_proj"])
            target = LM_ONLY_LORA.format(mods="|".join(mods)) if lc.get("language_model_only", True) else mods
            self.model = get_peft_model(self.model, LoraConfig(
                r=int(lc.get("r", 16)), lora_alpha=int(lc.get("alpha", 32)),
                lora_dropout=float(lc.get("dropout", 0.05)), bias="none",
                target_modules=target, task_type="CAUSAL_LM",
                modules_to_save=lc.get("modules_to_save") or None))
        if for_training:
            frozen = list(self.mcfg.get("freeze") or [])
            if self.mcfg.get("freeze_vision", not self.use_lora):
                frozen += ["visual", "vision_tower", "vision_model"]
            if not self.use_lora or full_ckpt:
                for p in self.model.parameters():
                    p.requires_grad = True
            apply_freeze(self.model, frozen)
            if self.mcfg.get("gradient_checkpointing", True):
                try:
                    self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except (TypeError, ValueError):
                    self.model.gradient_checkpointing_enable()
                if hasattr(self.model, "enable_input_require_grads"):
                    self.model.enable_input_require_grads()
            self.model.config.use_cache = False
        if not self.quantized:
            self.model.to(self.device)

    def _configure_pixels(self):
        ip = getattr(self.processor, "image_processor", None)
        if ip is None:
            return
        lo = int(self.mcfg.get("min_pixels", 256 * 28 * 28))
        hi = int(self.mcfg.get("max_pixels", 1280 * 28 * 28))
        if hasattr(ip, "min_pixels"):
            ip.min_pixels, ip.max_pixels = lo, hi
        if isinstance(getattr(ip, "size", None), dict) and "longest_edge" in ip.size:
            ip.size = {**ip.size, "shortest_edge": lo, "longest_edge": hi}

    def _messages(self, page: int, answer: str | None = None):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.prompt(page)}]}]
        if answer is not None:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        return msgs

    def _detect_turn_end(self) -> str:
        full = self.processor.apply_chat_template(self._messages(1, _MARK), tokenize=False)
        tail = full.split(_MARK, 1)[1] if _MARK in full else ""
        return tail or (self.tok.eos_token or "")

    def save_weights(self, out_dir: Path) -> None:
        self.model.save_pretrained(out_dir)
        self.processor.save_pretrained(out_dir)

    def prompt(self, page: int) -> str:
        fields = self.schema.page_fields(page)
        hints = self.mcfg.get("prompt_hints", True)
        template = {f.key: (f.desc or (" or ".join(f.allowed) if f.allowed else TYPE_HINT[f.type])) if hints else ""
                    for f in fields}
        doc = self.schema.document or "form"
        tmpl = self.mcfg.get("prompt_header") or (
            "This is page {page} of {num_pages} of a {document}. {instructions} Read the filled-in answers and "
            "return ONLY one JSON object with exactly these keys, in this order. Use null for blank or unreadable "
            "fields. No markdown, no explanation.")
        head = re.sub(r"\s+", " ", tmpl.format(page=page, num_pages=self.schema.num_pages, document=doc,
                                                instructions=self.schema.instructions or "")).strip()
        return head + "\nKeys and what to put in them:\n" + json.dumps(template, ensure_ascii=False)

    def target_text(self, page: int, target: dict) -> str:
        obj = {f.key: target.get(f.key) for f in self.schema.page_fields(page)}
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))

    def encode_train(self, image, page, target):
        prompt = self.processor.apply_chat_template(self._messages(page), tokenize=False, add_generation_prompt=True)
        enc = self.processor(text=[prompt], images=[image], return_tensors="pt")
        tgt = self.tok(self.target_text(page, target) + self.turn_end, add_special_tokens=False,
                       return_tensors="pt").input_ids[0]
        p_ids = enc["input_ids"][0]
        L = len(p_ids) + len(tgt)
        limit = int(self.mcfg.get("max_length", 4096))
        if L > limit:
            raise ValueError(f"page {page}: prompt+image+target = {L} tokens > model.max_length={limit}. "
                             "Raise max_length or lower max_pixels (no silent truncation).")
        item = {"input_ids": torch.cat([p_ids, tgt]),
                "attention_mask": torch.ones(L, dtype=torch.long),
                "labels": torch.cat([torch.full_like(p_ids, -100), tgt]),
                "_seq": {}, "_cat": {}}
        for k, v in enc.items():
            if k in ("input_ids", "attention_mask") or not torch.is_tensor(v):
                continue
            if v.dim() >= 2 and v.shape[0] == 1 and v.shape[1] == len(p_ids):
                item["_seq"][k] = torch.cat([v[0], torch.zeros(len(tgt), *v.shape[2:], dtype=v.dtype)])
            else:
                item["_cat"][k] = v
        return item

    def collate(self, items):
        n = max(len(it["input_ids"]) for it in items)
        B = len(items)

        def pad(key, value, src):
            out = torch.full((B, n) + tuple(src[0].shape[1:]), value, dtype=src[0].dtype)
            for i, t in enumerate(src):
                out[i, : len(t)] = t
            return out

        batch = {"input_ids": pad("input_ids", self.tok.pad_token_id, [it["input_ids"] for it in items]),
                 "attention_mask": pad("attention_mask", 0, [it["attention_mask"] for it in items]),
                 "labels": pad("labels", -100, [it["labels"] for it in items])}
        for k in items[0]["_seq"]:
            batch[k] = pad(k, 0, [it["_seq"][k] for it in items])
        for k in items[0]["_cat"]:
            batch[k] = torch.cat([it["_cat"][k] for it in items], dim=0)
        return batch

    def loss(self, batch):
        b = {k: v.to(self.device) for k, v in batch.items()}
        labels = b.pop("labels")
        logits = self.model(**b).logits[:, :-1].float()
        return torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)

    def preflight(self, samples):
        limit = int(self.mcfg.get("max_length", 4096))
        worst, worst_target = 0, 0
        for img, page, target in samples:
            tl = len(self.tok(self.target_text(page, target) + self.turn_end, add_special_tokens=False).input_ids)
            worst_target = max(worst_target, tl)
            if img is not None:
                prompt = self.processor.apply_chat_template(self._messages(page), tokenize=False,
                                                            add_generation_prompt=True)
                pl = self.processor(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
                worst = max(worst, pl + tl)
        self.extra_meta["max_target_tokens_seen"] = worst_target
        rep = {"max_total_tokens_seen": worst, "max_target_tokens_seen": worst_target, "limit": limit}
        if worst > limit:
            raise ValueError(f"Longest example is {worst} tokens > model.max_length={limit}. Increase "
                             "max_length or lower max_pixels; truncation was the main Qwen2.5-VL failure.")
        return rep

    @torch.no_grad()
    def predict_pages(self, images, pages):
        self.model.eval()
        self.tok.padding_side = "left"
        try:
            prompts = [self.processor.apply_chat_template(self._messages(p), tokenize=False,
                                                          add_generation_prompt=True) for p in pages]
            enc = self.processor(text=prompts, images=list(images), return_tensors="pt", padding=True)
            enc = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in enc.items()}
            seen = self.extra_meta.get("max_target_tokens_seen")
            dcfg = self.mcfg.get("decoding", {}) or {}
            max_new = int(dcfg.get("max_new_tokens") or (int(seen * 1.25) + 32 if seen else
                          max(len(self.schema.page_fields(p)) for p in pages) * 16 + 64))
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                      num_beams=int(dcfg.get("num_beams", 1)),
                                      pad_token_id=self.tok.pad_token_id, use_cache=True)
        finally:
            self.tok.padding_side = "right"
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(gen, skip_special_tokens=True)
        results = []
        for p, text in zip(pages, texts):
            obj, status = parse_json_object(text)
            fields = {}
            for f in self.schema.page_fields(p):
                fields[f.key] = clean_value(obj.get(f.key), f)
            if status == "ok" and any(f.key not in obj for f in self.schema.page_fields(p)):
                status = "partial"
            results.append(PagePrediction(p, text, fields, status, {}))
        return results
