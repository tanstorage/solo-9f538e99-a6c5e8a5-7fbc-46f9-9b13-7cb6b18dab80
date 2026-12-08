"""确保测试无论从哪个目录、用何种方式启动，都能导入仓库根的 ``app`` 包。"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
