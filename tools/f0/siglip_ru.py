"""Ф0 (г): поиск по смыслу SigLIP 2 — русские запросы против английских на COCO val2017.

Галерея — все 5000 кадров val2017. Запросы — 100 случайных кадров (зерно 20261011),
первая подпись COCO и её русский перевод (tools/f0/siglip_queries.tsv; перевёл Claude,
подписи COCO — CC BY 4.0). Для каждого запроса — место верного кадра среди 5000:
R@1, R@5, R@10, медиана места. Плюс несколько запросов фотографа по-русски — контакт-лист
лучших пяти. С --translate русские запросы сначала переводятся на английский офлайн-моделью
(Opus-MT ru-en, Marian). Среда моделей (3.12, torch, transformers). Замер, не продукт.

    .venv-models/bin/python tools/f0/siglip_ru.py [--model путь] [--translate путь]
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

HOME = Path.home() / ".cache/photoranker"
VAL = HOME / "datasets/coco/val2017"
QUERIES = Path(__file__).with_name("siglip_queries.tsv")
PHOTOGRAPHER = ["собака в снегу", "закат над морем", "свадебный торт", "кот спит на диване",
                "человек на велосипеде под дождём", "ночной город"]  # fmt: skip


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=HOME / "f0/siglip2-base-patch16-256")
    parser.add_argument("--sheet", type=Path, default=None, help="контакт-лист запросов фотографа")
    parser.add_argument("--translate", type=Path, default=None, help="модель перевода ru→en")
    args = parser.parse_args()
    device = "cuda:0"
    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.float16).eval().to(device)
    proc = AutoProcessor.from_pretrained(args.model)

    files = sorted(VAL.glob("*.jpg"))
    ids = [int(f.stem) for f in files]
    t = time.perf_counter()
    feats = []
    for k in range(0, len(files), 64):
        images = [Image.open(f).convert("RGB") for f in files[k : k + 64]]
        x = proc(images=images, return_tensors="pt").to(device)
        with torch.no_grad():
            feats.append(model.get_image_features(pixel_values=x["pixel_values"].half()).float())
    img = torch.nn.functional.normalize(torch.cat(feats), dim=1)
    img_ms = 1000 * (time.perf_counter() - t) / len(files)

    def encode(texts: list[str]) -> torch.Tensor:
        x = proc(text=texts, padding="max_length", max_length=64, truncation=True,
                 return_tensors="pt").to(device)  # fmt: skip
        with torch.no_grad():
            return torch.nn.functional.normalize(model.get_text_features(**x).float(), dim=1)

    rows = list(csv.DictReader(QUERIES.open(), delimiter="\t"))
    languages = ["en", "ru"]
    if args.translate:
        from transformers import MarianMTModel, MarianTokenizer

        tok = MarianTokenizer.from_pretrained(args.translate)
        mt = MarianMTModel.from_pretrained(args.translate).eval().to(device)
        t = time.perf_counter()
        x = tok([r["ru"] for r in rows], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = mt.generate(**x, num_beams=4, max_new_tokens=64)
        for r, text in zip(rows, tok.batch_decode(out, skip_special_tokens=True), strict=True):
            r["ru→en"] = text
        print(f"перевод 100 запросов: {time.perf_counter() - t:.2f} с; примеры:")
        for r in rows[:5]:
            print(f"  {r['ru']} → {r['ru→en']}")
        languages.append("ru→en")
    truth = torch.tensor([ids.index(int(r["image_id"])) for r in rows], device=device)
    result = {}
    texts = {lang: encode([r[lang] for r in rows]) for lang in languages}
    if "ru→en" in texts:  # смесь: среднее векторов запроса и его перевода
        texts["ru+ru→en"] = torch.nn.functional.normalize(texts["ru"] + texts["ru→en"], dim=1)
    for lang, emb in texts.items():
        sim = emb @ img.T
        rank = (sim > sim.gather(1, truth[:, None])).sum(1).cpu().numpy() + 1
        result[lang] = {f"R@{k}": float(np.mean(rank <= k)) for k in (1, 5, 10)}
        result[lang]["медиана места"] = float(np.median(rank))
    print(json.dumps(result, ensure_ascii=False))
    print(f"картинка: {img_ms:.1f} мс (fp16, пачка 64, с декодированием)")

    sim = encode(PHOTOGRAPHER) @ img.T
    top = sim.topk(5, dim=1).indices.cpu().numpy()
    for q, row in zip(PHOTOGRAPHER, top, strict=True):
        print(f"{q}: {[files[i].name for i in row]}")
    if args.sheet:
        cell = 160
        sheet = Image.new("RGB", (5 * cell, len(PHOTOGRAPHER) * cell), "white")
        for r, row in enumerate(top):
            for c, i in enumerate(row):
                im = Image.open(files[i]).convert("RGB")
                im.thumbnail((cell - 4, cell - 4))
                sheet.paste(im, (c * cell + 2, r * cell + 2))
        sheet.save(args.sheet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
