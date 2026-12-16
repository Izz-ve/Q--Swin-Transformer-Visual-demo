#!/usr/bin/env bash
# QuGEN: macOS / Linux launcher (on a Mac you can also double-click run.command).
#   ./run.sh              checkpoints from model_artifacts/ where present, random weights elsewhere
#   ./run.sh --trained    checkpoints only (error if one is missing)
#   ./run.sh --random     random weights everywhere
#   ./run.sh --lan        also reachable from other devices on the same network
set -e
cd "$(dirname "$0")"

OS="$(uname -s)"; ARCH="$(uname -m)"
# macOS uses port 5000 for AirPlay Receiver, so use 5050 there unless PORT is set
if [ "$OS" = "Darwin" ]; then export PORT="${PORT:-5050}"; else export PORT="${PORT:-5000}"; fi

if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 was not found. Install Python 3.12 from https://www.python.org/downloads/ and run this again."
  exit 1
fi
PYV="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PYOK="$(python3 -c 'import sys; print(int(sys.version_info >= (3, 9)))')"
if [ "$PYOK" != "1" ]; then
  echo "Python $PYV is too old (3.9 or newer needed). Install Python 3.12 from https://www.python.org/downloads/"
  exit 1
fi

if [ ! -d .venv ]; then
  echo "First run: creating .venv and installing dependencies (a few minutes)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  if [ "$OS" = "Darwin" ] && [ "$ARCH" = "x86_64" ]; then
    # Intel Macs: PyTorch's last release for them is 2.2.2 (Python 3.12 or older), built against NumPy 1.x
    if ! python3 -c 'import sys; sys.exit(0 if sys.version_info < (3, 13) else 1)'; then
      echo "On an Intel Mac PyTorch needs Python 3.12 or older (you have $PYV)."
      echo "Install Python 3.12 from https://www.python.org/downloads/ , delete the .venv folder and run again."
      rm -rf .venv; exit 1
    fi
    .venv/bin/pip install "torch==2.2.2" "numpy<2"
  fi
  .venv/bin/pip install -r backend/requirements.txt
fi
for a in "$@"; do
  case $a in
    --trained) export QSWIN_WEIGHTS=trained ;;
    --random) export QSWIN_WEIGHTS=random ;;
    --lan)     export HOST=0.0.0.0 ;;
  esac
done
URL="http://127.0.0.1:${PORT}"
echo "Open $URL"
[ "$HOST" = "0.0.0.0" ] && echo "Sharing on the local network: the address for other devices is printed below."
# open the browser once the server is answering
( for i in $(seq 1 60); do
    sleep 1
    if curl -s -o /dev/null "$URL/api/config"; then
      if [ "$OS" = "Darwin" ]; then open "$URL"; elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1; fi
      break
    fi
  done ) &
cd backend
if [ "$OS" = "Darwin" ]; then
  # keep the Mac awake while it serves the app (the display may still dim)
  exec caffeinate -is ../.venv/bin/python app.py
fi
exec ../.venv/bin/python app.py
