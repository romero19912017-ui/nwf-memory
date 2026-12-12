# -*- coding: utf-8 -*-
"""Smoke-тест живого NWF-сервера (REST): remember → recall → consolidate → forget.

Запуск: NWF_TEST_URL=http://HOST:8001 python tests/test_server_smoke.py
Не требует установленных зависимостей (urllib из stdlib).
"""
import json
import os
import urllib.request

BASE = os.environ.get("NWF_TEST_URL", "http://127.0.0.1:8001")
NS = "smoketest"


def call(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    # 1. remember
    r = call("/remember", {"text": "NWF smoke fact: поле зарядов", "namespace": NS, "tags": ["smoke"]})
    rid = r["id"]
    assert r["z_dim"] > 0, "нет z_dim"
    print("remember OK:", rid[:8], "z_dim =", r["z_dim"])

    # 2. recall
    r = call("/recall", {"query": "поле зарядов", "k": 3, "namespace": NS})
    assert len(r["results"]) >= 1, "recall пуст"
    print("recall OK: top score =", round(r["results"][0]["score"], 3))

    # 3. consolidate (dry_run)
    r = call("/consolidate", {"namespace": NS, "threshold": 0.05, "dry_run": True})
    print("consolidate dry_run OK:", {k: r.get(k) for k in ("merged", "removed", "skipped") if k in r})

    # 4. forget
    r = call("/forget", {"ids": [rid]})
    assert r.get("removed") == 1 or r.get("removed") is None
    print("forget OK: removed =", r.get("removed"))

    # 5. stats/health
    with urllib.request.urlopen(BASE + "/health", timeout=10) as resp:
        h = json.loads(resp.read().decode("utf-8"))
    print("health OK: status =", h.get("status"))

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
