#!/usr/bin/env bash

set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="${PYTHON_BIN:-python3}"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="${PYTHON_BIN:-python}"
else
    echo "[ERROR] python3 or python was not found in PATH."
    exit 1
fi

echo "============================================================"
echo "Batch Extract Only Tooth"
echo "============================================================"
echo "OBJ directory : ${PROJECT_ROOT}/AlignedMeshes"
echo "JSON directory: ${PROJECT_ROOT}/ResultJson"
echo "STL output    : ${PROJECT_ROOT}/Only Tooth"
echo

"${PYTHON_BIN}" "${SCRIPT_DIR}/extract_only_tooth.py" \
    --mesh-dir "${PROJECT_ROOT}/AlignedMeshes" \
    --json-dir "${PROJECT_ROOT}/ResultJson" \
    --output-dir "${PROJECT_ROOT}/Only Tooth" \
    "$@"

EXIT_CODE=$?
echo
if [ "${EXIT_CODE}" -eq 0 ]; then
    echo "Batch extraction completed successfully."
else
    echo "Batch extraction finished with errors. Exit code: ${EXIT_CODE}"
fi

exit "${EXIT_CODE}"
