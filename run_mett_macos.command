#!/bin/bash

# macOS launcher for the METT local Streamlit application.

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

pause_before_exit() {
    printf "\nPress Return to close this window."
    read -r _
}

find_conda() {
    if command -v conda >/dev/null 2>&1; then
        command -v conda
        return 0
    fi

    for candidate in \
        "$HOME/miniforge3/bin/conda" \
        "$HOME/miniconda3/bin/conda" \
        "$HOME/anaconda3/bin/conda" \
        "/opt/homebrew/bin/conda" \
        "/usr/local/bin/conda"
    do
        if [ -x "$candidate" ]; then
            printf "%s\n" "$candidate"
            return 0
        fi
    done
    return 1
}

CONDA_BIN="$(find_conda)" || {
    printf '%s\n' "[ERROR] Miniforge was not found. Run setup_macos.command first."
    pause_before_exit
    exit 1
}

"$CONDA_BIN" run --name mett-app python python/check_install.py || {
    printf '%s\n' "[ERROR] The METT environment is not ready. Run setup_macos.command again."
    pause_before_exit
    exit 1
}

printf '\nStarting METT at http://localhost:8501\n'
printf 'Keep this Terminal window open while using the application.\n'
printf 'Press Ctrl+C in this window to stop the application.\n\n'

(sleep 2; open "http://localhost:8501") &
"$CONDA_BIN" run --name mett-app python -m streamlit run python/streamlit_app.py \
    --server.headless=true \
    --server.address=localhost \
    --server.port=8501

STATUS=$?
if [ "$STATUS" -ne 0 ] && [ "$STATUS" -ne 130 ]; then
    printf '\n[ERROR] METT stopped unexpectedly. Copy this window\047s messages when reporting the problem.\n'
    pause_before_exit
fi
exit "$STATUS"
