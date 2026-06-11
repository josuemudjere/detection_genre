import os
import importlib.util
from pathlib import Path
import socket


BASE_DIR = Path(__file__).resolve().parent
APP_PATH = BASE_DIR / "app" / "app.py"

spec = importlib.util.spec_from_file_location("detect_genre_web_app", APP_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Impossible de charger l'application depuis {APP_PATH}")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
flask_app = module.app


def pick_port(preferred_port):
    port = preferred_port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
        port += 1


if __name__ == "__main__":
    preferred_port = int(os.environ.get("PORT", "5000"))
    port = pick_port(preferred_port)
    if port != preferred_port:
        print(f"Port {preferred_port} occupied, using {port} instead.")
    flask_app.run(debug=True, host="0.0.0.0", port=port, use_reloader=False)
