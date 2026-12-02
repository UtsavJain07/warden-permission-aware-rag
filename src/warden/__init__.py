"""Warden: permission-aware multi-tenant RAG."""

import os as _os

# Keep model / tokenizer caches inside the project (macOS may wipe default temp-dir caches).
_os.environ.setdefault("FASTEMBED_CACHE_PATH", _os.path.abspath(".cache/fastembed"))
_os.environ.setdefault("HF_HOME", _os.path.abspath(".cache/huggingface"))
_os.environ.setdefault("TIKTOKEN_CACHE_DIR", _os.path.abspath(".cache/tiktoken"))
