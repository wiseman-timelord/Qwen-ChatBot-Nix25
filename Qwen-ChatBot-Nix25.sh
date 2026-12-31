#!/usr/bin/env bash
# ./Qwen-ChatBot-Nix25.sh
# Bash launcher menu for Qwen-ChatBot-Nix25 (converted from the Windows .bat).
# On Nix25 the /usr/bin/env shebang only exists when nix-ld is enabled, so the
# reliable way to start it from any terminal is:  bash Qwen-ChatBot-Nix25.sh

# ==== Static Configuration ====
TITLE="Qwen-ChatBot-Nix25"
printf '\033]0;%s\007' "$TITLE"                 # set terminal title
printf '\033[8;25;82t' 2>/dev/null              # resize terminal to 82x25 (best effort)

# ==== DP0 TO SCRIPT BLOCK ====
SCRIPT_DIRECTORY="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIRECTORY" || exit 1
echo "Dp0'd to Script."

# ==== Root Check (admin rights are never needed on Nix25) ====
if [[ $EUID -eq 0 ]]; then
    echo "Warning: Running as root is not required and not recommended."
    sleep 2
    echo "A per-project .venv needs no elevated privileges."
    sleep 2
else
    echo "Status: Standard User"
    sleep 1
fi

# ==== Function Definitions ====

DisplaySeparatorThick() {
    echo "==============================================================================="
}

DisplaySeparatorThin() {
    echo "-------------------------------------------------------------------------------"
}

# ============================================================
#  Detect Python 3.11-3.12 from common locations
# ============================================================
DetectPython() {
    PYTHON_EXE=""
    BEST_MAJOR=0
    BEST_MINOR=0

    # Check each candidate command separately (PATH order defines priority)
    local candidates=("python3.12" "python3.11" "python3" "python")
    for cmd in "${candidates[@]}"; do
        local py_path
        py_path="$(command -v "$cmd" 2>/dev/null)" || continue
        CheckPythonVersion "$py_path"
    done

    # Fallback: probe well-known interpreter locations
    if [[ -z "$PYTHON_EXE" ]]; then
        local roots=("/usr/bin" "/usr/local/bin" "/run/current-system/sw/bin" "$HOME/.nix-profile/bin")
        for root in "${roots[@]}"; do
            for p in "$root/python3.12" "$root/python3.11" "$root/python3"; do
                [[ -x "$p" ]] && CheckPythonVersion "$p"
            done
        done
    fi

    if [[ -z "$PYTHON_EXE" ]]; then
        echo "Error: No compatible Python 3.12 found."
        echo "Please install Python 3.12 (nixpkgs python312)"
        read -rp "Press Enter to continue..." _
        ExitScript
    fi
    echo "Selected Python: $PYTHON_EXE"
    sleep 1
}

CheckPythonVersion() {
    local pyexe="$1"
    [[ -x "$pyexe" ]] || return 0
    local ver maj min
    ver="$("$pyexe" --version 2>&1 | awk '{print $2}')"
    [[ "$ver" == 3.* ]] || return 0
    maj="${ver%%.*}"
    min="${ver#*.}"; min="${min%%.*}"
    if [[ "$maj" -eq 3 && "$min" -ge 11 && "$min" -le 12 ]]; then
        if [[ "$min" -gt "$BEST_MINOR" ]]; then
            BEST_MAJOR="$maj"
            BEST_MINOR="$min"
            PYTHON_EXE="$pyexe"
        fi
    fi
}

# ==== Main Menu ====
MainMenu() {
    while true; do
        clear
        echo -ne "\033[0;37;40m" 2>/dev/null   # color 0F: light text
        DisplaySeparatorThick
        echo "    $TITLE: Bash Menu"
        DisplaySeparatorThick
        echo
        echo
        echo
        echo
        echo
        echo
        echo
        echo
        echo "    1. Run Main Program"
        echo
        echo "    2. Run Installation"
        echo
        echo
        echo
        echo
        echo
        echo
        echo
        DisplaySeparatorThick
        read -rp "Selection; Menu Options = 1-2, Exit Bash = X: " choice

        case "$choice" in
            1) RunMainProgram ;;
            2) RunInstallation ;;
            [xX]) ExitScript ;;
            *)
                echo "Invalid selection. Please try again."
                sleep 2
                ;;
        esac
    done
}

# ==== Option 1: Run Main Program ====
RunMainProgram() {
    clear
    echo -ne "\033[0;33m" 2>/dev/null   # color 06: yellow
    DisplaySeparatorThick
    echo "    $TITLE: Launcher"
    DisplaySeparatorThick
    echo
    echo "Starting $TITLE..."
    export PYTHONUNBUFFERED=1

    # Call the venv Python directly - no activate/deactivate needed.
    # Python resolves its own site-packages relative to its executable location,
    # so the venv works correctly even when the project folder has been moved.
    if [[ -x "./.venv/bin/python" ]]; then
        # Nix runtime libraries are applied in a subshell, so they never leak
        # into the menu or the installer.
        (
            [[ -f ./data/nix-env.sh ]] && source ./data/nix-env.sh
            exec ./.venv/bin/python -u ./launcher.py
        )
        rc=$?
    else
        echo "Error: .venv/bin/python not found - run the installation first."
        rc=1
    fi
    if [[ $rc -ne 0 ]]; then
        echo "Error launching $TITLE"
        read -rp "Press Enter to continue..." _
    fi
    unset PYTHONUNBUFFERED
    echo -ne "\033[0m" 2>/dev/null
}

# ==== Option 2: Run Installation ====
RunInstallation() {
    clear
    echo -ne "\033[0;33m" 2>/dev/null   # color 06: yellow
    DisplaySeparatorThick
    echo "    $TITLE: Installer"
    DisplaySeparatorThick
    echo
    echo -ne "\033[0m" 2>/dev/null

    # Detect Python before installation
    DetectPython

    "$PYTHON_EXE" ./installer.py
    rc=$?
    echo -ne "\033[0;33m" 2>/dev/null
    if [[ $rc -ne 0 ]]; then
        echo "Error during installation"
    fi
    read -rp "Press Enter to continue..." _
    echo -ne "\033[0m" 2>/dev/null
}

ExitScript() {
    echo "Closing $TITLE..."
    sleep 2
    echo -ne "\033[0m" 2>/dev/null
    exit 0
}

# ==== Start at Main Menu ====
MainMenu
