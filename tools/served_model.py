"""Default served model name shared by the tools. MODEL or SERVED_NAME overrides it."""
import os

DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1214"


def default_model() -> str:
    return os.environ.get("MODEL") or os.environ.get("SERVED_NAME") or DEFAULT_MODEL
