from __future__ import annotations

import random
from pathlib import Path

import openpyxl
from PIL import Image, ImageDraw

from formnet.config import PKG_ROOT
from formnet.schema import load_schema

SCHEMA = load_schema(PKG_ROOT / "schema/cbac_schema.yaml")
NAMES = ["ABDUL HELIM", "ABDUL", "RINA BIBI", "SUMAN DAS", "PRIYA ROY", "MOHAN SAHA", "LATA DEVI", "RAJU MONDAL",
         "SITA GHOSH", "KAMAL HOSSAIN", "ANITA PAUL", "BISWAJIT DEY", "NASIMA KHATUN", "GOPAL BARMAN"]


def make_dataset(root: Path, n: int = 12, seed: int = 0) -> tuple[Path, Path]:
    rng = random.Random(seed)
    img_root = root / "person_images"
    img_root.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([f.excel[0] for f in SCHEMA.fields])
    for i in range(n):
        name = NAMES[i % len(NAMES)] + ("" if i < len(NAMES) else f" {i}")
        gt = {}
        for f in SCHEMA.fields:
            if f.type == "binary":
                gt[f.key] = rng.choice(["No", "No", "No", "Yes", None])
            elif f.type == "numeric":
                lo, hi = f.range or (0, 3)
                gt[f.key] = rng.randint(int(lo), int(min(hi, 70))) if rng.random() > .1 else None
            elif f.type == "categorical" and f.allowed:
                gt[f.key] = rng.choice(f.allowed)
            elif f.type == "date":
                gt[f.key] = f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2025"
            elif f.type == "identifier":
                gt[f.key] = "".join(rng.choice("0123456789") for _ in range(10))
            else:
                gt[f.key] = rng.choice(["Kolkata", "Ward 4", "Sonarpur", None])
        gt["patient_name"] = name.title()
        ws.append([gt[f.key] for f in SCHEMA.fields])
        folder = img_root / (name.replace(" ", "_") if i % 3 == 0 else name)
        folder.mkdir(exist_ok=True)
        for p in SCHEMA.pages:
            im = Image.new("RGB", (360, 480), "white")
            d = ImageDraw.Draw(im)
            y = 6
            for f in SCHEMA.page_fields(p):
                d.text((6, y), f"{f.key[:14]}: {gt[f.key] or ''}", fill="black")
                y += 480 // (len(SCHEMA.page_fields(p)) + 1)
            im.save(folder / f"Image ({p}).jpg")
    xl = root / "gt.xlsx"
    wb.save(xl)
    return xl, img_root


def _tokenizer(extra_special: list[str] | None = None, cls=None):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    cls = cls or PreTrainedTokenizerFast
    corpus = ["Yes No M F oral breast both Kolkata Ward Sonarpur Abdul Helim Rina Bibi"] + \
             [" ".join(str(x) for x in range(i, i + 50)) for i in range(0, 1000, 50)] + \
             [n.title() for n in NAMES] + ["/ - . , : 0123456789 ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz"]
    tk = Tokenizer(models.BPE(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    specials = ["<s>", "<pad>", "</s>", "<unk>"] + (extra_special or [])
    tk.train_from_iterator(corpus * 5, trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                                           initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return cls(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", pad_token="<pad>",
                                   unk_token="<unk>")


def build_tiny_seq2seq(out: Path) -> Path:
    from transformers import (DonutImageProcessor, DonutProcessor, DonutSwinConfig, DonutSwinModel, MBartConfig,
                              MBartForCausalLM, VisionEncoderDecoderModel)
    tok = _tokenizer()
    enc = DonutSwinModel(DonutSwinConfig(image_size=[96, 72], patch_size=4, embed_dim=32, depths=[1, 1],
                                         num_heads=[2, 4], window_size=3))
    dec = MBartForCausalLM(MBartConfig(vocab_size=len(tok), d_model=64, decoder_layers=2, decoder_attention_heads=4,
                                       decoder_ffn_dim=128, max_position_embeddings=1024, is_decoder=True,
                                       add_cross_attention=True, scale_embedding=True,
                                       pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id,
                                       eos_token_id=tok.eos_token_id))
    model = VisionEncoderDecoderModel(encoder=enc, decoder=dec)
    model.config.decoder_start_token_id = tok.bos_token_id
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.eos_token_id
    proc = DonutProcessor(image_processor=DonutImageProcessor(size={"height": 96, "width": 72}), tokenizer=tok)
    model.save_pretrained(out)
    proc.save_pretrained(out)
    return out


QWEN_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}{% else %}{% for c in message['content'] %}"
    "{% if c['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif c['type'] == 'text' %}"
    "{{ c['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def build_tiny_qwen2vl(out: Path) -> Path:
    from transformers import (Qwen2TokenizerFast, Qwen2VLConfig, Qwen2VLForConditionalGeneration,
                              Qwen2VLImageProcessor, Qwen2VLProcessor)
    sp = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>",
          "<|endoftext|>"]
    tok = _tokenizer(sp, Qwen2TokenizerFast)
    tok.eos_token = "<|im_end|>"
    tok.chat_template = QWEN_TEMPLATE
    ids = {t: tok.convert_tokens_to_ids(t) for t in sp}
    text = dict(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}, rope_theta=10000.0,
                bos_token_id=tok.bos_token_id, eos_token_id=ids["<|im_end|>"], pad_token_id=tok.pad_token_id)
    vision = dict(depth=1, embed_dim=32, hidden_size=64, num_heads=2, mlp_ratio=2, patch_size=14,
                  spatial_merge_size=2, temporal_patch_size=2, in_channels=3)
    cfg = Qwen2VLConfig(text_config=text, vision_config=vision, image_token_id=ids["<|image_pad|>"],
                        video_token_id=ids["<|video_pad|>"], vision_start_token_id=ids["<|vision_start|>"],
                        vision_end_token_id=ids["<|vision_end|>"], **{k: v for k, v in text.items()
                                                                     if k not in ("rope_scaling",)},
                        rope_scaling=text["rope_scaling"])
    model = Qwen2VLForConditionalGeneration(cfg)
    ip = Qwen2VLImageProcessor(min_pixels=56 * 56, max_pixels=112 * 112)
    try:
        from transformers import Qwen2VLVideoProcessor
        vp = Qwen2VLVideoProcessor()
    except ImportError:
        vp = None
    proc = Qwen2VLProcessor(image_processor=ip, tokenizer=tok, video_processor=vp, chat_template=QWEN_TEMPLATE)
    model.save_pretrained(out)
    proc.save_pretrained(out)
    return out
