"""
Сбор дополнительных изображений персонажей с буру-сайтов.

Зачем: исходный датасет — 180 изображений (30 на класс). Это главное ограничение
качества. Здесь собираются дополнительные изображения по тегам персонажей.

ВАЖНО: запускать на Kaggle или там, где доступны safebooru.org и danbooru.donmai.us.
С некоторых домашних сетей эти домены блокируются — тогда скрипт честно сообщит,
что источников нет, и завершится без мусора.

Примеры:

    # 300 изображений на класс с safebooru
    python collect_data.py --out data/extra --per-class 300

    # только конкретные классы, с обрезкой лиц
    python collect_data.py --out data/extra --per-class 500 \
        --classes Saitama,Genos --crop

    # добавить к существующему манифесту
    python collect_data.py --out data/extra --per-class 300 \
        --merge-into train.csv --merged-out train_plus.csv

Что делает:
    1. Идёт по страницам API, пока не наберёт нужное число на класс.
    2. Пропускает изображения с рейтингом не safe/general.
    3. Убирает дубликаты по md5 из API и по хешу скачанного файла.
    4. Опционально обрезает лицо (если установлен anime-face-detector).
    5. Пишет manifest.csv с колонками id, path, class.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Optional, Tuple

USER_AGENT = "neiro-face-dataset/1.0 (student project; contact via github.com/Banisherka)"
REQUEST_DELAY = 1.1  # секунд между запросами: не злим сервер

# Теги персонажей. Ключ — каноническое имя класса, как в исходном датасете.
# Первый рабочий тег используется, остальные — запасные.
CHARACTER_TAGS: Dict[str, List[str]] = {
    "Сайтама": ["saitama_(one-punch_man)", "saitama"],
    "Генос": ["genos_(one-punch_man)", "genos"],
    "Татсумаки": ["tatsumaki_(one-punch_man)", "tatsumaki"],
    "Фубуки": ["fubuki_(one-punch_man)"],
    "Соник": ["speed-o'-sound_sonic", "sonic_(one-punch_man)"],
    "Гароу": ["garou_(one-punch_man)", "garou"],
}

# Латинские и прочие написания -> каноническое имя класса.
CLASS_ALIASES: Dict[str, str] = {
    "saitama": "Сайтама",
    "genos": "Генос",
    "tatsumaki": "Татсумаки",
    "fubuki": "Фубуки",
    "sonic": "Соник",
    "garou": "Гароу",
    "сайтама": "Сайтама",
    "генос": "Генос",
    "татсумаки": "Татсумаки",
    "фубуки": "Фубуки",
    "соник": "Соник",
    "гароу": "Гароу",
}


def canonical_class(name: str) -> str:
    """Приводит любое написание класса к каноническому."""
    key = name.strip().lower()
    if key in CLASS_ALIASES:
        return CLASS_ALIASES[key]
    for canonical in CHARACTER_TAGS:
        if canonical.lower() == key:
            return canonical
    return name.strip()

SAFE_RATINGS = {"s", "safe", "general", "g"}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def fetch(url: str, timeout: int = 30, retries: int = 3) -> bytes:
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - нужен любой сетевой сбой
            last_error = exc
            time.sleep(REQUEST_DELAY * (attempt + 1))
    raise RuntimeError(f"Не удалось загрузить {url}: {last_error}")


def fetch_json(url: str) -> object:
    raw = fetch(url)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Источники
# ---------------------------------------------------------------------------

def safebooru_page(tag: str, page: int, limit: int = 100) -> List[dict]:
    url = (
        "https://safebooru.org/index.php?page=dapi&s=post&q=index&json=1"
        f"&limit={limit}&pid={page}&tags={urllib.parse.quote(tag)}"
    )
    try:
        data = fetch_json(url)
    except Exception:
        return []
    if isinstance(data, dict):
        data = data.get("post", [])
    if not isinstance(data, list):
        return []
    posts = []
    for post in data:
        rating = str(post.get("rating", "")).lower()
        if rating and rating not in SAFE_RATINGS:
            continue
        directory = post.get("directory")
        image = post.get("image")
        if not directory or not image:
            continue
        posts.append({
            "url": f"https://safebooru.org/images/{directory}/{image}",
            "md5": post.get("hash") or post.get("md5"),
            "source": "safebooru",
        })
    return posts


def danbooru_page(tag: str, page: int, limit: int = 200) -> List[dict]:
    url = (
        "https://danbooru.donmai.us/posts.json"
        f"?tags={urllib.parse.quote(tag + ' rating:general')}"
        f"&limit={limit}&page={page}"
    )
    try:
        data = fetch_json(url)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    posts = []
    for post in data:
        rating = str(post.get("rating", "")).lower()
        if rating and rating not in SAFE_RATINGS:
            continue
        file_url = post.get("file_url") or post.get("large_file_url")
        if not file_url:
            continue
        if file_url.startswith("/"):
            file_url = "https://danbooru.donmai.us" + file_url
        posts.append({
            "url": file_url,
            "md5": post.get("md5"),
            "source": "danbooru",
        })
    return posts


SOURCES = {
    "safebooru": safebooru_page,
    "danbooru": danbooru_page,
}


# ---------------------------------------------------------------------------
# Обработка изображений
# ---------------------------------------------------------------------------

def crop_face(image, margin: float = 0.35):
    """Обрезает лицо, если доступен детектор. Иначе возвращает изображение как есть."""
    try:
        from anime_face_detector import create_detector  # type: ignore
    except Exception:
        return image, False
    try:
        import numpy as np
        detector = create_detector("yolov3")
        array = np.array(image.convert("RGB"))
        faces = detector(array)
        if not faces:
            return image, False
        # берём самое крупное лицо
        best = max(faces, key=lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1]))
        x1, y1, x2, y2 = best["bbox"]
        width, height = x2 - x1, y2 - y1
        pad_x, pad_y = width * margin, height * margin
        box = (
            max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y)),
            min(array.shape[1], int(x2 + pad_x)), min(array.shape[0], int(y2 + pad_y)),
        )
        return image.crop(box), True
    except Exception:
        return image, False


def sha1_of(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


# ---------------------------------------------------------------------------
# Основная логика
# ---------------------------------------------------------------------------

def collect_class(class_name: str, tags: List[str], out_dir: str,
                  per_class: int, sources: List[str], crop: bool,
                  min_side: int, max_pages: int) -> List[dict]:
    from PIL import Image

    class_dir = os.path.join(out_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)

    existing = {name.rsplit(".", 1)[0] for name in os.listdir(class_dir)}
    collected: List[dict] = []
    seen_md5 = set()
    saved = 0

    for tag in tags:
        if saved >= per_class:
            break
        print(f"  тег: {tag}")
        empty_pages = 0
        for page in range(max_pages):
            if saved >= per_class:
                break
            for source_name in sources:
                if saved >= per_class:
                    break
                fetcher = SOURCES[source_name]
                try:
                    posts = fetcher(tag, page)
                except Exception as exc:  # noqa: BLE001
                    print(f"    {source_name} стр.{page}: ошибка {type(exc).__name__}")
                    continue
                time.sleep(REQUEST_DELAY)
                if not posts:
                    empty_pages += 1
                    continue
                empty_pages = 0
                for post in posts:
                    if saved >= per_class:
                        break
                    md5 = post.get("md5")
                    if md5 and md5 in seen_md5:
                        continue
                    try:
                        raw = fetch(post["url"])
                    except Exception:
                        continue
                    time.sleep(REQUEST_DELAY * 0.5)

                    digest = sha1_of(raw)
                    if digest in existing:
                        continue
                    try:
                        image = Image.open(io.BytesIO(raw)).convert("RGB")
                    except Exception:
                        continue
                    if min(image.size) < min_side:
                        continue
                    if crop:
                        image, _ = crop_face(image)
                    if min(image.size) < 64:
                        continue

                    file_name = f"{digest[:16]}.jpg"
                    path = os.path.join(class_dir, file_name)
                    if os.path.exists(path):
                        continue
                    image.save(path, quality=92)
                    existing.add(digest[:16])
                    if md5:
                        seen_md5.add(md5)
                    collected.append({
                        "id": digest[:16],
                        "path": path,
                        "class": class_name,
                        "source": post.get("source", ""),
                        "tag": tag,
                    })
                    saved += 1
            if empty_pages >= 2:
                break
        print(f"    набрано: {saved}/{per_class}")
    return collected


def main() -> None:
    parser = argparse.ArgumentParser(description="Сбор изображений персонажей с буру")
    parser.add_argument("--out", type=str, default="data/extra")
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--classes", type=str, default="",
                        help="Через запятую; по умолчанию все 6")
    parser.add_argument("--sources", type=str, default="safebooru,danbooru")
    parser.add_argument("--crop", action="store_true", help="Обрезать лицо детектором")
    parser.add_argument("--min-side", type=int, default=200)
    parser.add_argument("--max-pages", type=int, default=40)
    parser.add_argument("--merge-into", type=str, default="",
                        help="Существующий manifest.csv, к которому добавить")
    parser.add_argument("--merged-out", type=str, default="train_plus.csv")
    args = parser.parse_args()

    try:
        from PIL import Image  # noqa: F401
    except ImportError:
        sys.exit("Нужен Pillow: pip install pillow")

    classes = [canonical_class(c) for c in args.classes.split(",") if c.strip()] or list(CHARACTER_TAGS)
    unknown = [c for c in classes if c not in CHARACTER_TAGS]
    if unknown:
        sys.exit(f"Неизвестные классы: {unknown}. Доступны: {list(CHARACTER_TAGS)}")

    sources = [s.strip() for s in args.sources.split(",") if s.strip() in SOURCES]
    if not sources:
        sys.exit(f"Укажите источник из {list(SOURCES)}")

    if args.crop:
        try:
            import anime_face_detector  # noqa: F401
        except ImportError:
            print("anime-face-detector не установлен — обрезка отключена.")
            print("Установить: pip install git+https://github.com/hysts/anime-face-detector")
            args.crop = False

    os.makedirs(args.out, exist_ok=True)
    print(f"Источники: {sources}")
    print(f"Классы: {classes}")
    print(f"Цель: {args.per_class} изображений на класс\n")

    rows: List[dict] = []
    for class_name in classes:
        print(f"[{class_name}]")
        rows.extend(collect_class(
            class_name, CHARACTER_TAGS[class_name], args.out,
            args.per_class, sources, args.crop, args.min_side, args.max_pages,
        ))
        print()

    if not rows:
        sys.exit(
            "Ничего не скачано. Вероятные причины:\n"
            "  - домены источников недоступны из этой сети (запустите на Kaggle);\n"
            "  - исчерпались страницы по тегу.\n"
        )

    import pandas as pd
    manifest = pd.DataFrame(rows)
    manifest_path = os.path.join(args.out, "manifest.csv")
    manifest.to_csv(manifest_path, index=False)
    print(f"Собрано: {len(manifest)}")
    print(manifest["class"].value_counts().to_string())
    print(f"Манифест: {manifest_path}")

    if args.merge_into and os.path.isfile(args.merge_into):
        base = pd.read_csv(args.merge_into)
        merged = pd.concat([base[["id", "path", "class"]], manifest[["id", "path", "class"]]],
                           ignore_index=True)
        merged = merged.drop_duplicates(subset=["path"])
        merged.to_csv(args.merged_out, index=False)
        print(f"Объединено: {len(base)} + {len(manifest)} -> {len(merged)}")
        print(f"Сохранено: {args.merged_out}")


if __name__ == "__main__":
    main()
