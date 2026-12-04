#!/bin/bash

# First-time macOS setup for the METT local application.
# Double-click this file in Finder after installing Miniforge.

set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

pause_before_exit() {
    printf "\nPress Return to close this window."
    read -r _
}

fail() {
    printf "\n[ERROR] %s\n" "$1"
    printf "Copy this window's messages when reporting the problem.\n"
    pause_before_exit
    exit 1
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

printf '%s\n' "============================================================"
printf '%s\n' "METT local application setup for macOS"
printf '%s\n' "============================================================"

CONDA_BIN="$(find_conda)" || fail "Miniforge was not found. Install it from https://github.com/conda-forge/miniforge and run this file again."
ARCHITECTURE="$(uname -m)"

case "$ARCHITECTURE" in
    arm64)
        TORCH_VERSION="2.11.0"
        MAC_LABEL="Apple Silicon"
        ;;
    x86_64)
        # PyTorch 2.2.x was the final official macOS x86 release series.
        TORCH_VERSION="2.2.1"
        MAC_LABEL="Intel"
        ;;
    *)
        fail "Unsupported Mac architecture: $ARCHITECTURE"
        ;;
esac

printf "Mac architecture: %s (%s)\n" "$MAC_LABEL" "$ARCHITECTURE"
printf "Conda: %s\n" "$CONDA_BIN"

printf '\n[1/3] Creating or updating the mett-app environment...\n'
if "$CONDA_BIN" env list | awk '{print $1}' | grep -qx "mett-app"; then
    "$CONDA_BIN" env update --name mett-app --file environment-macos.yml --prune || \
        fail "The mett-app environment could not be updated."
else
    "$CONDA_BIN" env create --file environment-macos.yml || \
        fail "The mett-app environment could not be created."
fi

printf '\n[2/3] Installing PyTorch %s for macOS...\n' "$TORCH_VERSION"
"$CONDA_BIN" run --name mett-app python -m pip install --upgrade "torch==$TORCH_VERSION" || \
    fail "PyTorch could not be installed on this Mac."

printf '\n[3/3] Checking the installation...\n'
"$CONDA_BIN" run --name mett-app python python/check_install.py || \
    fail "The installation check did not complete successfully."

printf '\nSetup completed successfully.\n'
printf 'Double-click run_mett_macos.command to start METT.\n'
printf 'The current macOS path uses the CPU.\n'
pause_before_exit
