#!/usr/bin/env python3
"""Сборка OSEDiff для PhotoRanker (docs/RESTORE.md) — в среде сборки моделей (torch, diffusers,
peft, timm, loralib; tools/models_env.py).

Из исходных весов (tools/models_env.py скачивает их в <каталог моделей>/osediff-src):
    sd21/            Stable Diffusion 2.1 base (CreativeML Open RAIL++-M), зеркало
                     Manojb/stable-diffusion-2-1-base — хэш v2-1_512-ema-pruned.ckpt совпадает
                     с официальным (88ecb782…; репозиторий stabilityai закрыт)
    osediff/         osediff.pkl — LoRA UNet и кодировщика VAE (OSEDiff, Apache-2.0), DAPE.pth
    ram/             ram_swin_large_14m.pth — Recognize Anything (MIT)
    bert/            токенизатор bert-base-uncased (Apache-2.0)
собирается <каталог моделей>/osediff:
    unet/, vae/      веса со вклеенной LoRA в fp16 (вклеивается в fp32: точнее)
    text_encoder/, tokenizer/   SD 2.1 base
    dape.pt          тегер DAPE: Swin-L с LoRA и голова тегов — трассированный TorchScript (fp32,
                     процессор), dape-tags.json — теги и пороги
    osediff.json     шаг (999), ᾱ шага, масштаб латентов, источники (sha256), версии
и проверяется: склеенная модель против исходной схемы OSEDiff (адаптеры peft, DDPMScheduler) —
разница кадров; трассированный тегер против исходного — те же теги.

    .venv-models/bin/python tools/export_osediff.py [--sources DIR] [--out DIR]

Модуль совместим с Python 3.12 и не импортирует photoranker.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path.home() / ".cache" / "photoranker" / "models"
TIMESTEP = 999
SEED = 0


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_base(sd: Path, dtype: Any) -> tuple[Any, Any]:
    from diffusers import AutoencoderKL, UNet2DConditionModel

    unet = UNet2DConditionModel.from_pretrained(
        sd / "unet", torch_dtype=dtype, local_files_only=True
    )
    vae = AutoencoderKL.from_pretrained(sd / "vae", torch_dtype=dtype, local_files_only=True)
    return unet, vae


def add_osediff_lora(unet: Any, vae: Any, ckpt: dict[str, Any]) -> None:
    """Как OSEDiff_test.load_ckpt: три адаптера UNet, один — кодировщика VAE."""
    from peft import LoraConfig

    for name, key in (
        ("default_encoder", "unet_lora_encoder_modules"),
        ("default_decoder", "unet_lora_decoder_modules"),
        ("default_others", "unet_lora_others_modules"),
    ):
        conf = LoraConfig(
            r=ckpt["rank_unet"], init_lora_weights="gaussian", target_modules=ckpt[key]
        )
        unet.add_adapter(conf, adapter_name=name)
    for n, p in unet.named_parameters():
        if "lora" in n or "conv_in" in n:
            p.data.copy_(ckpt["state_dict_unet"][n])
    unet.set_adapter(["default_encoder", "default_decoder", "default_others"])
    conf = LoraConfig(
        r=ckpt["rank_vae"],
        init_lora_weights="gaussian",
        target_modules=ckpt["vae_lora_encoder_modules"],
    )
    vae.add_adapter(conf, adapter_name="default_encoder")
    for n, p in vae.named_parameters():
        if "lora" in n:
            p.data.copy_(ckpt["state_dict_vae"][n])
    vae.set_adapter(["default_encoder"])


def merge(model: Any) -> Any:
    """Вклеить адаптеры peft в веса и убрать их (модель — обычная модель diffusers)."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    for module in model.modules():
        if isinstance(module, BaseTunerLayer):
            module.merge()
    # заменить слои с вклеенными адаптерами их базовыми слоями
    for name, module in list(model.named_modules()):
        if isinstance(module, BaseTunerLayer):
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, module.get_base_layer())
    model.peft_config = {}
    model._hf_peft_config_loaded = False
    return model


def build_dape(src: Path, device: str) -> tuple[Any, list[str], list[float], Any]:
    """DAPE: RAM Swin-L с LoRA DAPE (исходный код — tools/osediff_ram); возвращает модуль,
    дающий логиты тегов (1, 4585) по кадру (1, 3, 384, 384), теги и пороги."""
    import torch

    sys.path.insert(0, str(ROOT / "tools"))
    import osediff_ram.utils as ram_utils
    from osediff_ram.ram_lora import ram

    ram_utils.BERT_PATH = src / "bert"
    model = ram(
        pretrained=str(src / "ram" / "ram_swin_large_14m.pth"),
        pretrained_condition=str(src / "osediff" / "DAPE.pth"),
        image_size=384,
        vit="swin_l",
    ).eval()

    class Tagger(torch.nn.Module):
        """Только путь тегов RAMLora.generate_tag: логиты (порог — у приложения)."""

        def __init__(self) -> None:
            super().__init__()
            self.visual_encoder = model.visual_encoder
            self.image_proj = model.image_proj
            self.tagging_head = model.tagging_head
            self.wordvec_proj = model.wordvec_proj
            self.fc = model.fc
            self.label_embed = model.label_embed

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            label_embed = torch.nn.functional.relu(self.wordvec_proj(self.label_embed))
            image_embeds = self.image_proj(self.visual_encoder(image))
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=image.device)
            tagging = self.tagging_head(
                encoder_embeds=label_embed.unsqueeze(0).repeat(image_embeds.shape[0], 1, 1),
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=False,
                mode="tagging",
            )
            return self.fc(tagging[0]).squeeze(-1)

    tags = [str(t) for t in model.tag_list]
    thresholds = [float(x) for x in model.class_threshold]
    return Tagger().eval().to(device), tags, thresholds, model


def reference_step(
    unet: Any, vae: Any, text: Any, tokenizer: Any, sd: Path, x: Any, prompt: str
) -> Any:
    """Исходная схема OSEDiff_test.forward (без тайлов: плитка 512 — латент 64 < 96) с
    DDPMScheduler — эталон для склеенной модели."""
    import torch
    from diffusers import DDPMScheduler

    sched = DDPMScheduler.from_pretrained(sd / "scheduler", local_files_only=True)
    # расписание из одного шага t = 999: предыдущий — «до начала» (−1), итог — чистый латент; так
    # считал diffusers 0.25 у OSEDiff (set_timesteps(1) и шаг 999), а 0.35 ищет шаг в расписании
    sched.set_timesteps(timesteps=[TIMESTEP], device=x.device)
    sched.alphas_cumprod = sched.alphas_cumprod.to(x.device)
    ids = tokenizer(prompt, max_length=tokenizer.model_max_length, padding="max_length",
                    truncation=True, return_tensors="pt").input_ids  # fmt: skip
    emb = text(ids.to(x.device))[0]
    g = torch.Generator(device=x.device).manual_seed(SEED)
    z = vae.encode(x).latent_dist.sample(generator=g) * vae.config.scaling_factor
    t = torch.tensor([TIMESTEP], device=x.device).long()
    eps = unet(z, t, encoder_hidden_states=emb).sample
    x0 = sched.step(eps, t, z, return_dict=True).prev_sample
    # как OSEDiff_test: x_denoised.to(weight_dtype) перед декодером
    return vae.decode(x0.to(vae.dtype) / vae.config.scaling_factor).sample.clamp(-1, 1)


def test_image() -> np.ndarray:
    """Проверочная плитка 512² без внешних данных: мягкие пятна, полосы и шум."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:512, 0:512].astype(np.float32)
    img = np.stack([
        128 + 60 * np.sin(x / 23) * np.cos(y / 31),
        128 + 70 * np.sin((x + y) / 41),
        128 + 50 * np.cos(x / 17 - y / 29),
    ], -1)  # fmt: skip
    img[200:330, 150:360] = (220, 180, 140)
    img += rng.normal(0, 6, img.shape)
    from scipy import ndimage

    img = np.stack([ndimage.gaussian_filter(img[..., c], 2.0) for c in range(3)], -1)
    return np.clip(img, 0, 255).astype(np.uint8)


def build(src: Path, out: Path) -> None:
    import diffusers
    import peft
    import torch
    import transformers
    from transformers import CLIPTextModel, CLIPTokenizer

    cuda = torch.cuda.is_available()
    dev = "cuda" if cuda else "cpu"
    sd = src / "sd21"
    target = out / "osediff"
    tmp = out / "osediff.part"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    ckpt = torch.load(src / "osediff" / "osediff.pkl", map_location="cpu", weights_only=False)
    unet, vae = load_base(sd, torch.float32)
    add_osediff_lora(unet, vae, ckpt)
    text = CLIPTextModel.from_pretrained(
        sd / "text_encoder", torch_dtype=torch.float16, variant="fp16", local_files_only=True
    )
    tokenizer = CLIPTokenizer.from_pretrained(sd / "tokenizer", local_files_only=True)

    # эталон до склейки: адаптеры peft, fp16 на видеокарте — как OSEDiff_test с mixed_precision fp16
    img = test_image()
    x = torch.from_numpy(img.transpose(2, 0, 1).copy())[None].float().div(255).mul(2).sub(1)
    dape, tags, thresholds, ram_model = build_dape(src, "cpu")
    with torch.no_grad():
        ram_img = torch.nn.functional.interpolate(
            ((x + 1) / 2), size=(384, 384), mode="bilinear", align_corners=False, antialias=True
        )
        ram_img = (ram_img - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)
        tags_ref = ram_model.generate_tag(ram_img)[0][0]
        traced = torch.jit.trace(dape, ram_img, check_trace=False)
        logits = traced(ram_img).numpy()[0]
    tags_traced = ", ".join(
        t for t, p, th in zip(tags, 1 / (1 + np.exp(-logits)), thresholds, strict=True) if p > th
    )
    print(f"теги эталона: {tags_ref!r}\nтеги трассировки: {tags_traced!r}")
    if tags_ref != tags_traced:
        raise SystemExit("трассированный тегер расходится с исходным")
    prompt = f"{tags_ref}, ,"
    traced.save(str(tmp / "dape.pt"))
    (tmp / "dape-tags.json").write_text(
        json.dumps({"tags": tags, "thresholds": thresholds}, ensure_ascii=False), encoding="utf-8"
    )
    del ram_model

    half = torch.float16 if cuda else torch.float32
    with torch.no_grad():
        ref = (
            reference_step(
                unet.to(dev, half),
                vae.to(dev, half),
                text.to(dev, half),
                tokenizer,
                sd,
                x.to(dev, half),
                prompt,
            )
            .float()
            .cpu()
        )

    # склейка — в fp32 (точнее), сохранение — fp16
    unet = merge(unet.to("cpu", torch.float32))
    vae = merge(vae.to("cpu", torch.float32))
    unet.to(torch.float16).save_pretrained(tmp / "unet", safe_serialization=True)
    vae.to(torch.float16).save_pretrained(tmp / "vae", safe_serialization=True)
    text.save_pretrained(tmp / "text_encoder", safe_serialization=True)
    tokenizer.save_pretrained(tmp / "tokenizer")
    from diffusers import DDPMScheduler

    sched = DDPMScheduler.from_pretrained(sd / "scheduler", local_files_only=True)
    alpha = float(sched.alphas_cumprod[TIMESTEP])
    sources = {
        str(p.relative_to(src)): sha256_of(p)
        for p in sorted(src.rglob("*"))
        if p.is_file() and p.suffix != ".log" and not p.name.endswith(".part")
    }
    ident = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:16]
    meta = {
        "id": ident,
        "timestep": TIMESTEP,
        "alphas_cumprod": alpha,
        "scaling_factor": float(vae.config.scaling_factor),
        "seed": SEED,
        "prediction": str(sched.config.prediction_type),
        "sources": sources,
        "versions": {
            "torch": torch.__version__,
            "diffusers": diffusers.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "licenses": {
            "OSEDiff": "Apache-2.0 (github.com/cswry/OSEDiff)",
            "Stable Diffusion 2.1 base": "CreativeML Open RAIL++-M",
            "Recognize Anything": "MIT (веса), Apache-2.0 (код)",
            "bert-base-uncased": "Apache-2.0",
        },
    }
    (tmp / "osediff.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    if sched.config.prediction_type != "epsilon":
        raise SystemExit(f"ожидалось предсказание шума, а не {sched.config.prediction_type}")

    # склеенная модель так, как её считает приложение (photoranker_models.osediff)
    sys.path.insert(0, str(ROOT / "src"))
    from photoranker_models.osediff import OsediffModel

    model = OsediffModel({"weights": str(tmp), "device": dev})
    got_prompt = model.prompt([np.asarray(_resize(img, 384))], {})
    out = model.enhance([img], {"prompt": prompt})[0].astype(np.float32)
    ref8 = np.floor((ref[0].permute(1, 2, 0).numpy() * 0.5 + 0.5) * 255 + 0.5).clip(0, 255)
    d = np.abs(out - ref8)
    print(f"подсказка приложения: {got_prompt!r}")
    print(
        f"склеенная против исходной схемы: max {d.max():.0f}, среднее {d.mean():.3f}, "
        f"> 4 — {(d > 4).mean() * 100:.3f} %"
    )
    if d.mean() > 1.0 or (d > 8).mean() > 0.005:
        raise SystemExit("склеенная модель заметно расходится с исходной схемой OSEDiff")
    shutil.rmtree(target, ignore_errors=True)
    tmp.replace(target)
    size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
    print(f"готово: {target} ({size / 2**30:.2f} ГБ), id {ident}")


def _resize(img: np.ndarray, side: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((side, side), Image.BILINEAR))  # как dape_input


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sources", type=Path, default=MODELS / "osediff-src")
    parser.add_argument("--out", type=Path, default=MODELS)
    args = parser.parse_args()
    build(args.sources, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
