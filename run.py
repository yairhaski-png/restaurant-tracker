"""Start the tracker server.

    python run.py                      # defaults: data/tracker.db, config/config.json
    TRACKER_DB=/tmp/t.db TRACKER_CONFIG=/tmp/c.json python run.py
"""

import os
from pathlib import Path

import uvicorn

from app.main import create_app


def build():
    config_path = os.environ.get("TRACKER_CONFIG")
    return create_app(
        db_path=os.environ.get("TRACKER_DB"),
        config_path=Path(config_path) if config_path else None,
    )


if __name__ == "__main__":
    # Render and most PaaS platforms expose the public port via $PORT; keep TRACKER_PORT for local use.
    port = int(os.environ.get("PORT") or os.environ.get("TRACKER_PORT") or "8000")
    uvicorn.run(
        build(),
        host=os.environ.get("TRACKER_HOST", "0.0.0.0"),
        port=port,
        log_level="warning",
    )
