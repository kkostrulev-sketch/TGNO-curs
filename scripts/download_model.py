"""Автоматическая загрузка GGUF-весов базовой модели (веса не в репозитории).

Файл скачивается потоково с поддержкой возобновления (HTTP Range), проверкой
размера и (опционально) SHA-256. По умолчанию берётся официальный Q8_0 GGUF
``ggml-org/Qwen3-0.6B-Base-GGUF`` (~639 МБ).

Пример:
    python scripts/download_model.py
    python scripts/download_model.py --dest models/Qwen3-0.6B-Base-Q8_0.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = (
    "https://huggingface.co/ggml-org/Qwen3-0.6B-Base-GGUF/resolve/main/Qwen3-0.6B-Base-Q8_0.gguf"
)
DEFAULT_RELATIVE_DEST = "models/Qwen3-0.6B-Base-Q8_0.gguf"
DEFAULT_SIZE = 639_446_720
CHUNK_SIZE = 1024 * 1024


def resolve_project_path(value: str | os.PathLike[str]) -> Path:
    """Преобразует относительный путь в абсолютный от корня проекта."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def sha256_of(path: Path) -> str:
    """Считает SHA-256 файла блоками по 8 МБ."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _log(message: str) -> None:
    print(message, flush=True)


def download_file(
    url: str,
    dest: Path,
    *,
    expected_size: int | None = None,
    sha256: str | None = None,
    force: bool = False,
) -> Path:
    """Скачивает файл в ``dest``; возвращает путь. Безопасно при повторе."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    if dest.exists() and not force:
        size_ok = expected_size is None or dest.stat().st_size == expected_size
        hash_ok = True
        if size_ok and sha256:
            _log(f"[model] Проверка SHA-256 файла {dest}…")
            hash_ok = sha256_of(dest).lower() == sha256.lower()
        if size_ok and hash_ok:
            _log(f"[model] Файл уже скачан: {dest} ({dest.stat().st_size / 2**20:.1f} МБ)")
            return dest
        _log("[model] Существующий файл не прошёл проверку — скачиваю заново")
        dest.unlink(missing_ok=True)

    if force:
        part.unlink(missing_ok=True)

    headers = {"User-Agent": "ticket-extraction/1.0 (+course-project)"}
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(1, 4):
        existing = part.stat().st_size if part.exists() else 0
        if expected_size is not None and existing > expected_size:
            part.unlink(missing_ok=True)
            existing = 0
        request_headers = dict(headers)
        if existing > 0:
            request_headers["Range"] = f"bytes={existing}-"
            _log(f"[model] Возобновление загрузки с {existing / 2**20:.1f} МБ (попытка {attempt}/3)")
        try:
            with httpx.stream(
                "GET",
                url,
                headers=request_headers,
                follow_redirects=True,
                timeout=httpx.Timeout(60.0, connect=20.0, read=60.0),
            ) as response:
                if response.status_code == 416 and existing > 0:
                    # Диапазон уже за концом файла — считаем .part полным и проверим размер.
                    break
                response.raise_for_status()
                if existing > 0 and response.status_code == 200:
                    existing = 0  # сервер не поддержал Range — качаем с начала
                mode = "ab" if existing > 0 else "wb"
                total_header = response.headers.get("content-length")
                total = (existing + int(total_header)) if total_header and total_header.isdigit() else expected_size
                downloaded = existing
                started = time.time()
                last_report = 0.0
                with part.open(mode) as handle:
                    for chunk in response.iter_bytes(CHUNK_SIZE):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_report >= 3.0:
                            last_report = now
                            speed = downloaded / 2**20 / max(now - started, 0.001)
                            if total:
                                _log(
                                    f"[model] {downloaded / 2**20:6.1f} / {total / 2**20:.1f} МБ "
                                    f"({100 * downloaded / total:5.1f}%) · {speed:.1f} МБ/с"
                                )
                            else:
                                _log(f"[model] {downloaded / 2**20:.1f} МБ · {speed:.1f} МБ/с")
            break
        except (httpx.HTTPError, OSError) as exc:
            _log(f"[warn] Ошибка загрузки (попытка {attempt}/3): {type(exc).__name__}: {exc}")
            if attempt == 3:
                raise RuntimeError(
                    f"Не удалось скачать модель {url}. Проверьте сеть или скачайте файл вручную в {dest}"
                ) from exc
            time.sleep(2 * attempt)

    if not part.exists():
        raise RuntimeError(f"Файл не был скачан: {part}")
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(
            f"Размер скачанного файла {size} не совпадает с ожидаемым {expected_size}: {part}"
        )
    if sha256:
        actual = sha256_of(part)
        if actual.lower() != sha256.lower():
            part.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 скачанного файла не совпадает: {actual} != {sha256}")
    if dest.exists():
        dest.unlink()
    part.replace(dest)
    _log(f"[model] Готово: {dest} ({size / 2**20:.1f} МБ)")
    return dest


def ensure_model() -> Path:
    """Проверяет модель по env-настройкам и при отсутствии скачивает её."""
    dest = resolve_project_path(os.getenv("LLM_MODEL_PATH", DEFAULT_RELATIVE_DEST))
    url = os.getenv("LLM_MODEL_URL", DEFAULT_URL)
    raw_size = os.getenv("LLM_MODEL_SIZE_BYTES", str(DEFAULT_SIZE)).strip()
    expected_size = int(raw_size) if raw_size.isdigit() else None
    sha256 = os.getenv("LLM_MODEL_SHA256", "").strip() or None
    return download_file(url, dest, expected_size=expected_size, sha256=sha256)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы CLI загрузчика модели."""
    parser = argparse.ArgumentParser(description="Загрузка GGUF базовой модели Qwen3-0.6B-Base")
    parser.add_argument("--url", default=os.getenv("LLM_MODEL_URL", DEFAULT_URL))
    parser.add_argument("--dest", default=os.getenv("LLM_MODEL_PATH", DEFAULT_RELATIVE_DEST))
    parser.add_argument(
        "--expected-size",
        type=int,
        default=int(os.getenv("LLM_MODEL_SIZE_BYTES", str(DEFAULT_SIZE)) or 0) or None,
    )
    parser.add_argument("--sha256", default=os.getenv("LLM_MODEL_SHA256", "") or None)
    parser.add_argument("--force", action="store_true", help="Скачать заново, даже если файл есть")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    args = parse_args(argv)
    try:
        path = download_file(
            args.url,
            resolve_project_path(args.dest),
            expected_size=args.expected_size,
            sha256=args.sha256,
            force=args.force,
        )
    except Exception as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    print(f"MODEL_PATH={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
