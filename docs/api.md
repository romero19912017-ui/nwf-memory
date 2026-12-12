# NWF Server — REST API

Автономный память-сервер (FastAPI). Эндпоинты (порт 8001 по умолчанию).

## Запись

### POST /remember
```json
{"text": "...", "namespace": "infra", "tags": ["a"], "metadata": {"source": "kilo"}}
```
→ `{"id": "...", "confidence": 1.0, "z_dim": 128, "sigma_mean": 0.1}`

### POST /bulk_remember
```json
{"items": [{"text": "...", "namespace": "papers", "tags": [...], "metadata": {...}}, ...]}
```
→ `{"added": N}` — один проход энкодера + одна пересборка графа.

## Извлечение

### POST /recall
```json
{"query": "...", "k": 5, "namespace": null}
```
→ `{"results": [{"id", "text", "namespace", "score", "kappa", "distance", "tags"}]}`

### POST /hybrid_recall — плотный + разреженный.
### POST /faiss_search — ANN (FAISS).

## Обслуживание

- `POST /consolidate` — `{"namespace": null, "threshold": 0.05, "dry_run": false}` → слияние дублей.
- `POST /forget` — `{"ids": [...]}` или `{"namespace": "..."}`.
- `POST /graph/related` — `{"ids": [...]}` → связанные записи.
- `POST /graph/rebuild` — принудительная пересборка графа.
- `GET /stats` — счётчики по namespace'ам, размер, граф.
- `GET /health` — статус + устройство энкодера.
- `POST /verify` — проверка целостности + prune графа.

## Переменные окружения

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `NWF_DEVICE` | устройство энкодера (`cpu`/`cuda`) | `cpu` |
| `NWF_Z_DIM` | размерность заряда | 128 |
| `NWF_DATA_DIR` | каталог хранилища | `./data` |
| `NWF_RECALL_SIGMA` | нормировка recall (`query`/`sum`) | `query` |
| `NWF_TORCH_THREADS` | лимит потоков torch | 1 |

## MCP

`mcp_server.py` — тот же сервер как MCP-инструменты (`remember`, `recall`, `consolidate`, …).
