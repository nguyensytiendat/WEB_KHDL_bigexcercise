import site
import sys
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
APP_PACKAGES = APP_DIR / ".venv" / "Lib" / "site-packages"

if not APP_PACKAGES.is_dir():
    raise SystemExit("Chưa cài thư viện. Hãy chạy pip install -r webapp/requirements.txt trước.")

site.addsitedir(str(APP_PACKAGES))
sys.argv = ["streamlit", "run", str(APP_DIR / "app.py"), *sys.argv[1:]]

from streamlit.web.cli import main

main()