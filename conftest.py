"""pytest 根配置：确保无论以 ``pytest`` 还是 ``python -m pytest`` 启动，
都能从仓库根目录导入 ``app`` 包。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
