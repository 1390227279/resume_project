# -*- coding: utf-8 -*-
"""S2 视觉引擎入口 — 供 start_engines.sh / start_all.sh 拉起。"""
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import uvicorn
from src.stage2_vision.router import app

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8002)
