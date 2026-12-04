#!/usr/bin/env bash
set -e

PY=${PYTHON:-python3}

echo "==> Creating virtual environment (.venv)"
$PY -m venv .venv

echo "==> Activating .venv"
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Upgrading pip"
python -m pip install --upgrade pip

echo "==> Installing dependencies from requirements.txt"
pip install -r requirements.txt

echo ""
echo "=========================================="
echo " Setup complete."
echo ""
echo " Start the app:"
echo "   source .venv/bin/activate"
echo "   streamlit run app.py"
echo "=========================================="