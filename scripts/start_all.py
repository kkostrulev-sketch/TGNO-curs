"""Запуск всего проекта «Тикет-Разбор» одной командой (локально, без Docker).

Что делает скрипт:
1. читает ``.env`` (если есть) и значения по умолчанию;
2. проверяет наличие GGUF базовой модели и при отсутствии скачивает её;
3. запускает ``llama-server`` с базовой моделью и LoRA-адаптером (если файл есть);
4. запускает сервисы инференса, мониторинга, UI и MLflow (каждый — отдельный процесс);
5. ждёт готовности по health-эндпоинтам и печатает адреса;
6. останавливает все дочерние процессы по Ctrl+C.

Запуск:
    python scripts/start_all.py
    python scripts/start_all.py --skip-mlflow
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.download_model import DEFAULT_RELATIVE_DEST, ensure_model, resolve_project_path  # noqa: E402

LOG_DIR = PROJECT_ROOT / "data" / "runtime" / "logs"


def load_dotenv(path: Path) -> None:
    """Загружает простой KEY=VALUE из ``.env``, не переопределяя env окружения."""
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def port_is_busy(port: int, host: str = "127.0.0.1") -> bool:
    """Проверяет, слушает ли кто-то порт (connect_ex)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def find_llama_server() -> Path:
    """Ищет бинарник llama-server: env LLAMA_SERVER_BIN, затем PATH."""
    configured = os.getenv("LLAMA_SERVER_BIN", "").strip()
    candidates: list[Path] = []
    if configured:
        candidates.append(resolve_project_path(configured))
    for name in ("llama-server", "llama-server.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise RuntimeError(
        "Не найден llama-server. Установите llama.cpp (сборка с server) и укажите "
        "LLAMA_SERVER_BIN в .env, либо запустите проект через Docker Compose "
        "(docker compose up --build)."
    )


@dataclass
class ManagedProcess:
    """Запущенный дочерний процесс с логом и проверкой готовности."""

    name: str
    process: subprocess.Popen[bytes] | None
    log_path: Path
    health_url: str
    check: Callable[[httpx.Response], bool]
    log_handle: object | None = None


class Orchestrator:
    """Управляет жизненным циклом локальных процессов проекта."""

    def __init__(self, *, skip_mlflow: bool = False) -> None:
        self.skip_mlflow = skip_mlflow
        self.processes: list[ManagedProcess] = []
        self.client = httpx.Client(timeout=3.0)

    # ---------- запуск ----------
    def _start_process(
        self,
        name: str,
        cmd: list[str],
        extra_env: dict[str, str],
        health_url: str,
        check: Callable[[httpx.Response], bool],
    ) -> ManagedProcess:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"{name}.log"
        handle = log_path.open("wb")
        env = os.environ.copy()
        env.update(extra_env)
        creationflags = 0
        if os.name == "nt":
            # Отдельная группа процессов, чтобы корректно завершать дерево.
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        process = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        managed = ManagedProcess(name, process, log_path, health_url, check, handle)
        self.processes.append(managed)
        print(f"[start] {name}: PID {process.pid}, лог {log_path.relative_to(PROJECT_ROOT)}", flush=True)
        return managed

    def _tail_log(self, log_path: Path, lines: int = 12) -> str:
        try:
            content = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            return "\n".join(content[-lines:])
        except OSError:
            return "(лог недоступен)"

    def _wait_ready(self, item: ManagedProcess, timeout: float) -> None:
        deadline = time.time() + timeout
        last_error = ""
        while time.time() < deadline:
            if item.process is not None and item.process.poll() is not None:
                tail = self._tail_log(item.log_path)
                raise RuntimeError(
                    f"Процесс {item.name} завершился с кодом {item.process.returncode}.\n{tail}"
                )
            try:
                response = self.client.get(item.health_url)
                if item.check(response):
                    print(f"[ready] {item.name}: {item.health_url}", flush=True)
                    return
                last_error = f"HTTP {response.status_code}: {response.text[:160]}"
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(0.7)
        tail = self._tail_log(item.log_path)
        raise RuntimeError(
            f"Сервис {item.name} не стал готов за {timeout:.0f} с ({last_error}).\n{tail}"
        )

    def start(self, *, with_mlflow: bool) -> None:
        """Поднимает llama-server и все сервисы, дожидаясь их готовности."""
        llm_port = env_int("LLM_PORT", 8081)
        inference_port = env_int("INFERENCE_PORT", 8000)
        monitor_port = env_int("MONITOR_PORT", 8001)
        ui_port = env_int("UI_PORT", 8080)
        mlflow_port = env_int("MLFLOW_PORT", 5000)
        db_rel = os.getenv("SERVICE_DB_PATH", "data/runtime/service.db")
        db_path = resolve_project_path(db_rel)

        # 1. Модель (скачивается при первом запуске).
        model_path_cfg = os.getenv("LLM_MODEL_PATH", DEFAULT_RELATIVE_DEST)
        model_path = resolve_project_path(model_path_cfg)
        if not model_path.exists():
            print(f"[model] Файл модели не найден: {model_path}", flush=True)
            model_path = ensure_model()
        else:
            print(f"[model] Используется модель: {model_path}", flush=True)
        if not model_path.exists():
            raise RuntimeError(f"Модель отсутствует: {model_path}")

        adapter_path = resolve_project_path(os.getenv("LLM_ADAPTER_PATH", "artifacts/lora_adapter.gguf"))
        adapter_exists = adapter_path.exists()
        if not adapter_exists:
            print(
                f"[warn] LoRA-адаптер не найден ({adapter_path}): сервис стартует без него, "
                "дообученная конфигурация будет недоступна",
                file=sys.stderr,
            )

        llama_bin = find_llama_server()
        # 2. Проверка занятости портов до запуска.
        planned_ports = {
            "llama-server": llm_port,
            "inference": inference_port,
            "monitor": monitor_port,
            "ui": ui_port,
        }
        if with_mlflow:
            planned_ports["mlflow"] = mlflow_port
        busy = [f"{name} ({port})" for name, port in planned_ports.items() if port_is_busy(port)]
        if busy:
            raise RuntimeError(
                "Порты уже заняты: " + ", ".join(busy) + ". Остановите старые процессы или измените порты в .env"
            )

        # 3. llama.cpp server.
        llama_cmd: list[str] = [
            str(llama_bin),
            "--model",
            str(model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(llm_port),
            "--ctx-size",
            str(env_int("LLM_CTX_SIZE", 4096)),
            "--threads",
            str(env_int("LLM_THREADS", 8)),
            "--parallel",
            "1",
            "--no-webui",
            "--alias",
            "qwen3-0.6b-support",
        ]
        if adapter_exists:
            llama_cmd += ["--lora", str(adapter_path)]
        llama = self._start_process(
            "llama-server",
            llama_cmd,
            {},
            f"http://127.0.0.1:{llm_port}/health",
            lambda r: r.status_code == 200 and r.json().get("status") in {"ok", "no slot available"},
        )
        self._wait_ready(llama, timeout=360.0)

        # 4. Сервисы Python (каждый — отдельный процесс uvicorn).
        service_env = {
            "SERVICE_DB_PATH": db_rel,
            "LLM_BASE_URL": f"http://127.0.0.1:{llm_port}",
            "LLM_ADAPTER_ID": os.getenv("LLM_ADAPTER_ID", "0"),
            "LLM_ADAPTER_SCALE": os.getenv("LLM_ADAPTER_SCALE", "1.0"),
            "INFERENCE_URL": f"http://127.0.0.1:{inference_port}",
            "MONITOR_URL": f"http://127.0.0.1:{monitor_port}",
        }
        inference = self._start_process(
            "inference",
            [
                sys.executable, "-m", "uvicorn", "inference.app.main:app",
                "--host", "127.0.0.1", "--port", str(inference_port),
            ],
            service_env,
            f"http://127.0.0.1:{inference_port}/health",
            lambda r: r.status_code == 200 and r.json().get("status") == "ok",
        )
        monitor = self._start_process(
            "monitor",
            [
                sys.executable, "-m", "uvicorn", "monitor.app.main:app",
                "--host", "127.0.0.1", "--port", str(monitor_port),
            ],
            service_env,
            f"http://127.0.0.1:{monitor_port}/health",
            lambda r: r.status_code == 200,
        )
        ui = self._start_process(
            "ui",
            [
                sys.executable, "-m", "uvicorn", "ui.app.main:app",
                "--host", "127.0.0.1", "--port", str(ui_port),
            ],
            service_env,
            f"http://127.0.0.1:{ui_port}/api/health",
            lambda r: r.status_code == 200 and r.json().get("status") == "ok",
        )
        self._wait_ready(inference, timeout=60.0)
        self._wait_ready(monitor, timeout=60.0)
        self._wait_ready(ui, timeout=60.0)

        if with_mlflow:
            tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow/mlflow.db")
            # Серверу MLflow передаём абсолютный путь к SQLite: на Windows это
            # ``sqlite:///C:/...``, на POSIX — ``sqlite:////abs/path``.
            server_uri = tracking_uri
            if tracking_uri.startswith("sqlite:///") and not tracking_uri.startswith("sqlite:////"):
                raw = tracking_uri[len("sqlite:///"):]
                candidate = Path(raw)
                if not candidate.is_absolute():
                    server_uri = "sqlite:///" + (PROJECT_ROOT / raw).resolve().as_posix()
            (PROJECT_ROOT / "mlflow").mkdir(exist_ok=True)
            mlflow = self._start_process(
                "mlflow",
                [
                    sys.executable, "-m", "mlflow", "server",
                    "--backend-store-uri", server_uri,
                    "--host", "127.0.0.1",
                    "--port", str(mlflow_port),
                    "--workers", "1",
                ],
                {"MLFLOW_TRACKING_URI": server_uri, "MLFLOW_DISABLE_AGENT_HINT": "1"},
                f"http://127.0.0.1:{mlflow_port}/health",
                lambda r: r.status_code == 200,
            )
            self._wait_ready(mlflow, timeout=90.0)

        print()
        print("=" * 64)
        print("  Тикет-Разбор запущен")
        print(f"  UI:             http://127.0.0.1:{ui_port}")
        print(f"  Inference API:  http://127.0.0.1:{inference_port}/docs")
        print(f"  Monitoring API: http://127.0.0.1:{monitor_port}/docs  (Prometheus: /metrics)")
        print(f"  llama.cpp:      http://127.0.0.1:{llm_port}  (LoRA: {'да' if adapter_exists else 'нет'})")
        if with_mlflow:
            print(f"  MLflow UI:      http://127.0.0.1:{mlflow_port}")
        print(f"  Журнал SQLite:  {db_path}")
        print("  Остановка: Ctrl+C")
        print("=" * 64, flush=True)

    def wait(self) -> None:
        """Ждёт завершения; при падении любого сервиса поднимает ошибку."""
        try:
            while True:
                for item in self.processes:
                    if item.process is not None and item.process.poll() is not None:
                        tail = self._tail_log(item.log_path)
                        raise RuntimeError(
                            f"Сервис {item.name} неожиданно завершился (код {item.process.returncode}):\n{tail}"
                        )
                time.sleep(1.5)
        except KeyboardInterrupt:
            print("\n[stop] Получен Ctrl+C, останавливаю сервисы…", flush=True)

    def shutdown(self) -> None:
        """Останавливает дочерние процессы в обратном порядке запуска."""
        for item in reversed(self.processes):
            proc = item.process
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
        deadline = time.time() + 8.0
        for item in reversed(self.processes):
            proc = item.process
            if proc is None:
                continue
            remaining = max(0.0, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                if item.log_handle is not None:
                    item.log_handle.close()  # type: ignore[union-attr]
            except OSError:
                pass
        self.client.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Аргументы запуска."""
    parser = argparse.ArgumentParser(description="Запуск «Тикет-Разбор» одной командой (локально)")
    parser.add_argument("--skip-mlflow", action="store_true", help="Не запускать MLflow UI")
    parser.add_argument("--env-file", default=str(PROJECT_ROOT / ".env"), help="Путь к .env")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Точка входа: подготовка окружения, запуск, ожидание."""
    args = parse_args(argv)
    load_dotenv(Path(args.env_file))
    os.chdir(PROJECT_ROOT)
    with_mlflow = not args.skip_mlflow and env_bool("START_MLFLOW", True)
    orchestrator = Orchestrator(skip_mlflow=not with_mlflow)
    try:
        orchestrator.start(with_mlflow=with_mlflow)
        orchestrator.wait()
    except RuntimeError as exc:
        print(f"\n[error] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        orchestrator.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
