import ctypes
import importlib.metadata
import json
import math
import os
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi.testclient import TestClient


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.deployment_evidence import write_csv, write_json
from app.main import app


def _total_memory_bytes() -> int | None:
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
        return None

    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _package_versions() -> dict[str, str]:
    packages = [
        "numpy",
        "scipy",
        "scikit-learn",
        "nltk",
        "sentence-transformers",
        "torch",
        "fastapi",
        "uvicorn",
        "pandas",
        "pyarrow",
        "pytest",
        "httpx",
        "pydantic",
    ]
    return {name: importlib.metadata.version(name) for name in packages}


def main() -> None:
    fixture = pd.read_parquet(ROOT / "tests" / "fixtures" / "cvs_test_fixture.parquet")
    cv_text = fixture.iloc[0]["raw_text"]
    requests: list[dict[str, Any]] = []

    with TestClient(app) as client:
        def send_request(index: int) -> dict[str, Any]:
            started = time.perf_counter()
            try:
                response = client.post("/api/analyze", json={"cv_text": cv_text})
                elapsed = (time.perf_counter() - started) * 1000
                message = "OK" if response.status_code == 200 else str(response.json().get("detail", ""))
                return {
                    "request_index": index + 1,
                    "http_status": response.status_code,
                    "latency_ms": elapsed,
                    "error": response.status_code != 200,
                    "message": message,
                }
            except Exception as error:
                return {
                    "request_index": index + 1,
                    "http_status": 0,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                    "error": True,
                    "message": type(error).__name__,
                }

        for batch in range(5):
            with ThreadPoolExecutor(max_workers=20) as executor:
                batch_results = list(
                    executor.map(
                        send_request,
                        range(batch * 20, (batch + 1) * 20),
                    )
                )
                requests.extend(batch_results)

    latencies = [float(item["latency_ms"]) for item in requests]
    sorted_latencies = sorted(latencies)
    p95_index = max(0, math.ceil(0.95 * len(sorted_latencies)) - 1)
    import torch

    result = {
        "request_count": len(requests),
        "concurrency": 20,
        "batches": 5,
        "error_count": sum(bool(item["error"]) for item in requests),
        "p50_ms": statistics.median(latencies),
        "p95_ms": sorted_latencies[p95_index],
        "machine": {
            "os": platform.platform(),
            "cpu_model": platform.processor(),
            "logical_cores": os.cpu_count(),
            "ram_bytes": _total_memory_bytes(),
            "python": platform.python_version(),
            "packages": _package_versions(),
            "torch_intra_op_threads": torch.get_num_threads(),
            "torch_inter_op_threads": torch.get_num_interop_threads(),
        },
        "conditions": "CPU; warmed in-process FastAPI TestClient; CV-only analysis",
    }
    write_json("performance_results.json", result)
    write_csv(
        "performance_requests.csv",
        ["request_index", "http_status", "latency_ms", "error", "message"],
        requests,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
