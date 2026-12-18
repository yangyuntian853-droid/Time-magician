#!/bin/zsh
set -e
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  if ! command -v python3.12 >/dev/null; then
    echo '请先安装 Python 3.12，再运行此脚本。'
    exit 1
  fi
  python3.12 -m venv .venv
fi
py=.venv/bin/python
if ! cmp -s requirements.txt .venv/installed.txt; then
  "$py" -m pip install -r requirements.txt
  cp requirements.txt .venv/installed.txt
fi
"$py" download_models.py
exec "$py" -B server.py
