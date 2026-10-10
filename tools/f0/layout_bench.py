"""Ф0 (б): раскладка пространства Атласа — UMAP в 3D на Python 3.14.

На эмбеддингах DINOv2 из atlas_data.py меряет: время (5, 10, 20 тыс. кадров; с зерном —
один поток, без зерна — все), повторяемость, сохранение соседей (какая доля 10 ближайших
в пространстве DINOv2 осталась среди 10 ближайших в 3D; для сравнения — PCA), устойчивость
при добавлении 10 % кадров: (1) новые кладутся transform — старые не двигаются вовсе;
(2) полный пересчёт — насколько сдвинулись старые после совмещения (Прокруст).
Пишет positions.bin (N×3 float32) и knn.bin (N×8 int32) для страницы Атласа.
Замер, не продукт.

    ~/.cache/photoranker/f0/venv/bin/python tools/f0/layout_bench.py
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from scipy.spatial import procrustes
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

WEB = Path.home() / ".cache/photoranker/f0/atlas/web"
K = 10


def knn(x: np.ndarray, k: int = K) -> np.ndarray:
    return NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]


def kept(high: np.ndarray, low: np.ndarray) -> float:
    """Доля общих соседей: 10 ближайших в исходном пространстве и в раскладке."""
    a, b = knn(high), knn(low)
    return float(np.mean([len(set(x) & set(y)) / K for x, y in zip(a, b, strict=True)]))


def umap3d(x: np.ndarray, seed: int | None):  # type: ignore[no-untyped-def]
    import umap

    return umap.UMAP(
        n_components=3, n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=seed
    ).fit(x)


def timed(f, *a):  # type: ignore[no-untyped-def]
    t = time.perf_counter()
    r = f(*a)
    return r, time.perf_counter() - t


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--web", type=Path, default=WEB)
    args = parser.parse_args()
    emb = np.load(args.web / "embeddings.npy")
    n = len(emb)
    if emb.shape[1] == 9 * 768:
        # Эмбеддинг серий — grid3: 9 нормированных клеток, раскладка (768, 9) по строкам. Он
        # чувствителен к компоновке; для смысловой раскладки клетки усредняются.
        emb = emb.reshape(n, 768, 9).mean(axis=2)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    print(f"эмбеддинги {emb.shape}, ядер {os.cpu_count()}")

    _, warm = timed(umap3d, emb[:2000], None)  # первая компиляция numba
    print(f"прогрев numba (2000 кадров): {warm:.1f} с")

    for size in (5000, 10000):
        _, fast = timed(umap3d, emb[:size], None)
        print(f"UMAP {size:>6}: без зерна {fast:5.1f} с")

    a, t_a = timed(umap3d, emb, 42)
    b, _ = timed(umap3d, emb, 42)
    c, t_c = timed(umap3d, emb, None)
    d, _ = timed(umap3d, emb, None)
    print(f"UMAP {n:>6}: без зерна {t_c:5.1f} с, с зерном {t_a:5.1f} с")
    print(f"повтор с зерном: одинаково — {np.array_equal(a.embedding_, b.embedding_)}")
    _, _, diff = procrustes(c.embedding_, d.embedding_)
    print(f"повтор без зерна: расхождение после совмещения {diff:.4f} (0 — то же самое)")

    pca = PCA(3, random_state=0).fit_transform(emb)
    print(f"соседи сохранены: UMAP {kept(emb, a.embedding_):.1%}, PCA {kept(emb, pca):.1%}")

    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    old, new = order[: int(n * 0.9)], order[int(n * 0.9) :]
    base, _ = timed(umap3d, emb[old], 42)
    added, t_add = timed(base.transform, emb[new])
    both = np.vstack([base.embedding_, added])
    idx = np.concatenate([old, new])
    print(
        f"+10 % через transform: {len(new)} новых за {t_add:.1f} с, старые не двигаются;"
        f" соседи новых сохранены {kept(emb[idx], both):.1%} (у всех вместе)"
    )
    full, _ = timed(umap3d, emb[idx], 42)
    m1, m2, disparity = procrustes(base.embedding_, full.embedding_[: len(old)])
    shift = np.linalg.norm(m1 - m2, axis=1)
    scale = np.linalg.norm(m1.max(0) - m1.min(0))
    print(
        f"+10 % полным пересчётом: сдвиг старых после совмещения — медиана"
        f" {np.median(shift) / scale:.1%}, 95-й перцентиль {np.percentile(shift, 95) / scale:.1%}"
        f" поперечника; остаток Прокруста {disparity:.3f}"
    )

    pos = a.embedding_.astype(np.float32)
    pos -= pos.mean(0)
    pos /= np.abs(pos).max()
    (args.web / "positions.bin").write_bytes(pos.tobytes())
    (args.web / "knn.bin").write_bytes(knn(emb, 8).astype(np.int32).tobytes())
    print(f"positions.bin и knn.bin записаны ({n} кадров)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
