"""HTTP 接口实测：重点是流式的首字时间。

单元测试验证不了「首字到底多快」—— 那需要真实网络栈和真实模型。
这个脚本量的是用户能感知的两个数：等多久看到第一个字、整段读完多久。

用法：先起服务，再跑
    uvicorn study_agent.api.app:app --port 8000
    python evals/http_check.py
"""

from __future__ import annotations

import json
import time

import httpx

BASE = "http://127.0.0.1:8000"
QUESTION = "rerank 的候选深度是不是越大越好"


def wait_ready(timeout: float = 120.0) -> tuple[dict, float]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            resp = httpx.get(f"{BASE}/healthz", timeout=2.0)
            if resp.status_code == 200:
                return resp.json(), time.perf_counter() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise SystemExit("服务在 120 秒内没有就绪")


def main() -> None:
    health, boot = wait_ready()
    print(f"服务就绪 {boot:.1f}s | {health}\n")

    # --- 非流式 ---
    t0 = time.perf_counter()
    resp = httpx.post(f"{BASE}/ask", json={"question": QUESTION}, timeout=180.0)
    plain_ms = (time.perf_counter() - t0) * 1000
    if resp.status_code != 200:
        raise SystemExit(f"/ask 失败 {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    print(f"[非流式] {plain_ms:>7.0f} ms | {len(body['text']):>4} 字 | {body['turns']} 轮 | ¥{body['cost_cny']:.6f}")

    # --- 流式 ---
    t0 = time.perf_counter()
    first_ms: float | None = None
    tokens = 0
    sources: list[str] = []
    current = ""
    with httpx.stream("POST", f"{BASE}/ask/stream", json={"question": QUESTION}, timeout=180.0) as r:
        for line in r.iter_lines():
            if line.startswith("event: "):
                current = line[7:].strip()
                if current == "token":
                    tokens += 1
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
            elif line.startswith("data: ") and current == "sources":
                payload = json.loads(line[6:])
                sources = payload.get("sources", [])
    total_ms = (time.perf_counter() - t0) * 1000
    first = first_ms or total_ms

    print(f"[流式]   {total_ms:>7.0f} ms | 首字 {first:.0f} ms | {tokens} 个 chunk")
    print(f"\n首字提前 {plain_ms - first:.0f} ms（{plain_ms / max(first, 1):.1f}x）")
    if sources:
        print(f"来源 {len(sources)} 条")


if __name__ == "__main__":
    main()
