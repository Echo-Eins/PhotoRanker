"""OSEDiff в процессе моделей (docs/RESTORE.md): восстановление и увеличение за один шаг
диффузии — вклеенная LoRA в Stable Diffusion 2.1 base; подсказка — теги DAPE.

Исполняется в среде с torch (интерпретатор среды сборки моделей), не в ONNX Runtime: UNet
SD — 865 млн параметров, и диффузия на torch проверена авторами. Модуль импортируется только
бэкендом «osediff» — процессу моделей ONNX torch не нужен.

Файлы (tools/export_osediff.py → <каталог моделей>/osediff): unet/, vae/ — веса со вклеенной
LoRA (fp16), text_encoder/, tokenizer/ — SD 2.1 base, dape.pt — тегер DAPE (TorchScript,
считается на процессоре: видеопамять — диффузии), dape-tags.json — теги и пороги,
osediff.json — шаг, доля шума и масштаб латентов.

Вход — плитки RGB uint8, уже увеличенные до нужного размера (сторона кратна 8); один шаг:
латент кадра (VAE, выборка с постоянным зерном — тот же вход даёт тот же итог) → UNet при
t = 999 → оценка чистого латента (DDPM: x0 = (z − √(1−ᾱ)·ε) / √ᾱ) → VAE → кадр.

Модуль не зависит от photoranker.
"""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

DAPE_SIZE = 384
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class OsediffModel:
    def __init__(self, options: dict[str, Any]) -> None:
        import torch  # type: ignore[import-not-found]  # есть только в среде с torch
        from diffusers import (  # type: ignore[import-not-found]
            AutoencoderKL,
            UNet2DConditionModel,
        )
        from transformers import (  # type: ignore[import-not-found]
            CLIPTextModel,
            CLIPTokenizer,
        )

        self.torch = torch
        root = Path(options["weights"])
        meta = json.loads((root / "osediff.json").read_text(encoding="utf-8"))
        want = str(options.get("device", "auto"))
        cuda = torch.cuda.is_available() and not want.startswith("cpu")
        if want.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"{want}: torch не видит видеокарту")
        index = int(want.split(":")[1]) if want.startswith("cuda:") else 0
        self.dev = torch.device(f"cuda:{index}" if cuda else "cpu")
        self.dtype = torch.float16 if cuda else torch.float32  # fp16 на процессоре — медленнее
        load = {"torch_dtype": self.dtype, "local_files_only": True}
        self.unet = UNet2DConditionModel.from_pretrained(root / "unet", **load).to(self.dev).eval()
        self.vae = AutoencoderKL.from_pretrained(root / "vae", **load).to(self.dev).eval()
        self.text = CLIPTextModel.from_pretrained(root / "text_encoder", **load).to(self.dev).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        self.dape = torch.jit.load(str(root / "dape.pt"), map_location="cpu").eval()
        tags = json.loads((root / "dape-tags.json").read_text(encoding="utf-8"))
        self.tags = list(tags["tags"])
        self.thresholds = np.asarray(tags["thresholds"], np.float32)
        self.alpha = float(meta["alphas_cumprod"])
        self.scaling = float(meta["scaling_factor"])
        self.timestep = int(meta["timestep"])
        self.seed = int(meta.get("seed", 0))
        self.model_id = f"osediff@{meta['id']}"
        self.device = self.dev.type if self.dev.type == "cpu" else f"cuda:{self.dev.index or 0}"
        self.names: dict[int, str] = {}
        self._prompt_cache: dict[str, Any] = {}
        self.calls: list[int] = []

    # ---- подсказка: теги DAPE ----

    def prompt(self, images: list[np.ndarray], options: dict[str, Any]) -> str:
        """Теги кадра (RGB uint8 DAPE_SIZE × DAPE_SIZE) через запятую — как в OSEDiff:
        «теги, <подсказка пользователя>,» (у нас подсказка пустая)."""
        torch = self.torch
        img = np.asarray(images[0])
        if img.shape != (DAPE_SIZE, DAPE_SIZE, 3):
            raise ValueError(f"для тегов нужен кадр {DAPE_SIZE}×{DAPE_SIZE}×3, а не {img.shape}")
        x = (img.astype(np.float32) / 255.0 - _MEAN) / _STD
        with torch.no_grad():
            logits = self.dape(torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None])
        probs = 1.0 / (1.0 + np.exp(-logits.numpy()[0]))
        tags = [t for t, p, th in zip(self.tags, probs, self.thresholds, strict=True) if p > th]
        return f"{', '.join(tags)}, {options.get('user', '')},"

    # ---- один шаг диффузии ----

    def _embeds(self, prompt: str) -> Any:
        torch = self.torch
        found = self._prompt_cache.get(prompt)
        if found is None:
            ids = self.tokenizer(
                prompt,
                max_length=self.tokenizer.model_max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            ).input_ids
            with torch.no_grad():
                found = self.text(ids.to(self.dev))[0]
            self._prompt_cache = {prompt: found}  # подсказка одна на область
        return found

    def enhance(self, tiles: list[np.ndarray], options: dict[str, Any]) -> np.ndarray:
        torch = self.torch
        batch = np.concatenate([t if t.ndim == 4 else t[None] for t in tiles])
        if batch.ndim != 4 or batch.shape[3] != 3 or batch.shape[1] % 8 or batch.shape[2] % 8:
            raise ValueError(f"плитки — (N, H, W, 3) со сторонами, кратными 8, а не {batch.shape}")
        self.calls.append(len(batch))
        emb = self._embeds(str(options.get("prompt", "")))
        out = np.empty_like(batch)
        a = self.alpha
        with torch.no_grad():
            for k in range(len(batch)):
                x = torch.from_numpy(np.ascontiguousarray(batch[k].transpose(2, 0, 1)))[None]
                x = (x.to(self.dev, torch.float32) / 255.0 * 2.0 - 1.0).to(self.dtype)
                g = torch.Generator(device=self.dev).manual_seed(self.seed)
                z = self.vae.encode(x).latent_dist.sample(generator=g) * self.scaling
                t = torch.tensor([self.timestep], device=self.dev).long()
                eps = self.unet(z, t, encoder_hidden_states=emb.to(self.dtype)).sample
                x0 = (z.float() - math.sqrt(1.0 - a) * eps.float()) / math.sqrt(a)
                y = self.vae.decode((x0 / self.scaling).to(self.dtype)).sample.float().clamp(-1, 1)
                y8 = torch.floor((y * 0.5 + 0.5) * 255.0 + 0.5).clamp(0, 255).to(torch.uint8)
                out[k] = y8[0].permute(1, 2, 0).cpu().numpy()
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()  # видеопамять — и анализу, и Restormer
        return out
