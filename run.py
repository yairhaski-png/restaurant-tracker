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
    uvicorn.run(
        build(),
        host=os.environ.get("TRACKER_HOST", "0.0.0.0"),
        port=int(os.environ.get("TRACKER_PORT", "8000")),
        log_level="warning",
    )
