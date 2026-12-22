"""Server launcher for ClipTrial (supports PORT, CLIPTRIAL_PORT, and local dev)."""
from __future__ import annotations

import os
import uvicorn


def main() -> None:
    host = os.environ.get("CLIPTRIAL_HOST", "0.0.0.0")
    port = int(os.environ.get("PORT") or os.environ.get("CLIPTRIAL_PORT") or "8000")
    uvicorn.run("backend.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
