import os

DATA_DIR = os.environ.get("NWF_DATA_DIR", "./data")
MODEL_DIR = os.environ.get("NWF_MODEL_DIR", "./models")
HOST = os.environ.get("NWF_HOST", "0.0.0.0")
PORT = int(os.environ.get("NWF_PORT", "8001"))
# A3/5.3: recall Mahalanobis normalisation — "query" (theory, Sigma_q) or "sum" (legacy, Sigma_i+Sigma_q)
RECALL_SIGMA = os.environ.get("NWF_RECALL_SIGMA", "query")
# Приоритет фактов над сырыми диалогами при ранжировании recall
NS_WEIGHTS = {"conversations": 0.55, "facts_pending": 0.5, "sources": 0.3, "docs": 0.15}
# Канонические namespace'ы единой памяти (Kilo и Настя):
# self — личность и договорённости «кто я»; conversations — решения и история задач;
# infra — проверенное состояние системы; sources — веб-факты с TTL; tools — реестр инструментов.
CANONICAL_NAMESPACES = ("self", "conversations", "infra", "sources", "tools", "papers", "tech")
# Каждая запись несёт metadata.source ∈ {kilo, nastya} и ts (ставится store._md).
# предохранитель O(N^2) для consolidate: пропускать слишком большие namespace
CONSOLIDATE_MAX = int(os.environ.get("NWF_CONSOLIDATE_MAX", "2000"))
# Авто-консолидация (порог Эйгена): фоновая конденсация при росте «температуры» поля.
AUTO_CONSOLIDATE = os.environ.get("NWF_AUTO_CONSOLIDATE", "0").strip().lower() not in ("0", "false", "off", "")
AUTO_CONSOLIDATE_INTERVAL = int(os.environ.get("NWF_AUTO_CONSOLIDATE_INTERVAL", "3600"))
AUTO_CONSOLIDATE_THRESHOLD = float(os.environ.get("NWF_AUTO_CONSOLIDATE_THRESHOLD", "0.2"))
Z_DIM = int(os.environ.get("NWF_Z_DIM", "256"))

# modality -> encoder config.
# kind: "sentence_transformer" (implemented) | "whisper" | "clip" (stubs, installed=false).
# To add a modality: fill model/dim + set installed=true (and implement its loader in EncoderRegistry).
# jina-v3 remote-code is broken on this stack; multilingual-e5-large is an equivalent-class encoder.
ENCODERS = {
    "text": {
        "kind": "sentence_transformer",
        "model": "intfloat/multilingual-e5-large",
        "dim": 1024,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "installed": True,
    },
    "code": {
        "kind": "sentence_transformer",
        "model": "intfloat/multilingual-e5-large",
        "dim": 1024,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "installed": True,
    },
    "audio": {
        "kind": "whisper",
        "model": "openai/whisper-base",
        "dim": 512,
        "query_prefix": "",
        "passage_prefix": "",
        "installed": False,
    },
    "image": {
        "kind": "clip",
        "model": "openai/clip-vit-base-patch32",
        "path": os.environ.get("NWF_CLIP_DIR", os.path.join(MODEL_DIR, "clip")),
        "dim": 512,
        "query_prefix": "",
        "passage_prefix": "",
        "installed": True,
    },
    # Текст для image-поиска: мультиязычный энкодер, выровненный с CLIP ViT-B/32.
    # Позволяет искать образы по-русски, не меняя пространство картинок.
    "image_text": {
        "kind": "sentence_transformer",
        "model": "sentence-transformers/clip-ViT-B-32-multilingual-v1",
        "path": os.environ.get("NWF_CLIP_TEXT_DIR", os.path.join(MODEL_DIR, "clip-text")),
        "dim": 512,
        "query_prefix": "",
        "passage_prefix": "",
        "installed": True,
    },
}
DEFAULT_MODALITY = "text"

# ---- граф знаний разговоров (MVP «связанные факты») ----
# Рёбра = косинус mean-centered charge-векторов z внутри namespace.
# Сырой косинус z непригоден: он анизотропен (~0.9 у любых пар), поэтому центрируем.
GRAPH_ENABLED = os.environ.get("NWF_GRAPH", "1").strip().lower() not in ("0", "false", "off", "")
GRAPH_THRESHOLD = float(os.environ.get("NWF_GRAPH_THRESHOLD", "0.30"))
GRAPH_TOP_M = int(os.environ.get("NWF_GRAPH_TOP_M", "4"))
GRAPH_MAX_NODES = int(os.environ.get("NWF_GRAPH_MAX_NODES", "1500"))
# Полная пересборка графа на старте (если графа нет или он старше суток).
GRAPH_BOOTSTRAP = os.environ.get("NWF_GRAPH_BOOTSTRAP", "1").strip().lower() not in ("0", "false", "off", "")
GRAPH_REBUILD_AFTER = int(os.environ.get("NWF_GRAPH_REBUILD_AFTER", str(86400)))

# ---- image index (CLIP) ----
# Отдельное хранилище: сырые CLIP-векторы, косинус; не смешивать с e5/NWF-головой.
IMAGE_DIR = os.environ.get("NWF_IMAGE_DIR", os.path.join(DATA_DIR, "images"))
IMAGINE_MAX_IMAGES = int(os.environ.get("NWF_IMAGINE_MAX_IMAGES", "1000"))
IMAGINE_TTL = int(os.environ.get("NWF_IMAGINE_TTL", str(30 * 86400)))
IMAGE_MIN_SCORE = float(os.environ.get("NWF_IMAGE_MIN_SCORE", "0.18"))
# Доля косинуса по подписи (мультиязычный энкодер) в итоговом score образа.
IMAGE_TEXT_WEIGHT = float(os.environ.get("NWF_IMAGE_TEXT_WEIGHT", "0.45"))
IMAGE_MAX_BYTES = int(os.environ.get("NWF_IMAGE_MAX_BYTES", str(12 * 1024 * 1024)))
# Публичный адрес памяти для ссылок на картинки (LAN). Отдельно от NWF_PUBLIC_URL,
# который у мозга указывает на :8002 — иначе ссылки на /images вели бы не туда.
PUBLIC_URL = os.environ.get("NWF_IMAGE_URL_BASE", "").rstrip("/")
# Удалённый доступ (Tailscale): PNG проксируется мозгом :8002 /images/{id}.
PUBLIC_URL_REMOTE = os.environ.get(
    "NWF_IMAGE_URL_BASE_REMOTE", "").rstrip("/")
