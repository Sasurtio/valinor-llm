#!/usr/bin/env bash
# Valinor Linux Installer
# Supports:
#   1) Offline / self-extracting bundle: ./install.sh --from-dir /path/to/extracted
#   2) Online install from GitHub Releases (tracks main-latest by default):
#        curl -fsSL https://github.com/chaples55/valinor-llm/releases/download/main-latest/install.sh | bash
# Options:
#   --from-dir <dir>   Install from local extracted payload directory
#   --repo <org/repo>  GitHub repo (default: chaples55/valinor-llm)
#   --tag <tag>        Release tag to install (default: main-latest)
#   --systemd          Install & enable user systemd service for headless LAN launcher UI
#   --uninstall        Remove Valinor binaries and shortcuts (preserves ~/.config/valinor)

set -euo pipefail

REPO="chaples55/valinor-llm"
TAG="main-latest"
FROM_DIR=""
INSTALL_SYSTEMD=0
DO_UNINSTALL=0

while [ $# -gt 0 ]; do
    case "$1" in
        --from-dir) FROM_DIR="$2"; shift 2 ;;
        --repo)     REPO="$2"; shift 2 ;;
        --tag)      TAG="$2"; shift 2 ;;
        --systemd)  INSTALL_SYSTEMD=1; shift ;;
        --uninstall) DO_UNINSTALL=1; shift ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/valinor"
BIN_DIR="$HOME/.local/bin"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICON_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/scalable/apps"
SYSTEMD_USER_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if [ "$DO_UNINSTALL" -eq 1 ]; then
    echo "Removing Valinor installation from $DATA_DIR..."
    systemctl --user disable --now valinor-launcher.service 2>/dev/null || true
    rm -f "$SYSTEMD_USER_DIR/valinor-launcher.service"
    rm -f "$BIN_DIR/valinor-launcher" "$BIN_DIR/valinor" "$BIN_DIR/valinor-server"
    rm -f "$APP_DIR/valinor-launcher.desktop" "$ICON_DIR/valinor.svg"
    rm -rf "$DATA_DIR/releases" "$DATA_DIR/current" "$DATA_DIR/previous" "$DATA_DIR/updates"
    echo "Valinor binaries removed. Your config/profiles in ${XDG_CONFIG_HOME:-$HOME/.config}/valinor were preserved."
    exit 0
fi

TMP_WORK=""
cleanup() { [ -n "$TMP_WORK" ] && rm -rf "$TMP_WORK"; }
trap cleanup EXIT

VER_ID="local"
SRC_DIR=""

if [ -n "$FROM_DIR" ]; then
    SRC_DIR="$FROM_DIR"
    if [ -f "$SRC_DIR/VERSION.txt" ]; then
        VER_ID="$(head -n1 "$SRC_DIR/VERSION.txt" | tr -cd 'a-zA-Z0-9._-')"
    fi
else
    TMP_WORK="$(mktemp -d)"
    MANIFEST_URL="https://github.com/$REPO/releases/download/$TAG/manifest.json"
    echo "==> Fetching release manifest ($TAG) from $REPO..."
    curl -fSL "$MANIFEST_URL" -o "$TMP_WORK/manifest.json"

    read -r ASSET_URL ASSET_SHA VER_ID < <(python3 - "$TMP_WORK/manifest.json" << 'PYEOF'
import json, sys
m = json.load(open(sys.argv[1]))
a = m["assets"]["linux-x64-hip"]
print(a["url"], a.get("sha256", ""), m.get("short_commit", "latest"))
PYEOF
)
    echo "==> Downloading Valinor ($VER_ID)..."
    curl -fSL --progress-bar "$ASSET_URL" -o "$TMP_WORK/valinor.tar.gz"

    if [ -n "$ASSET_SHA" ]; then
        echo "==> Verifying SHA-256..."
        ACTUAL_SHA="$(sha256sum "$TMP_WORK/valinor.tar.gz" | awk '{print $1}')"
        if [ "$ACTUAL_SHA" != "$ASSET_SHA" ]; then
            echo "ERROR: SHA-256 mismatch! Expected $ASSET_SHA, got $ACTUAL_SHA" >&2
            exit 1
        fi
    fi

    mkdir -p "$TMP_WORK/extract"
    tar -xzf "$TMP_WORK/valinor.tar.gz" -C "$TMP_WORK/extract"
    SRC_DIR="$TMP_WORK/extract"
    if [ ! -f "$SRC_DIR/valinor-launcher" ]; then
        SUB="$(find "$SRC_DIR" -maxdepth 2 -name valinor-launcher -print -quit)"
        [ -n "$SUB" ] && SRC_DIR="$(dirname "$SUB")"
    fi
fi

if [ ! -f "$SRC_DIR/valinor-launcher" ]; then
    echo "ERROR: valinor-launcher binary not found in $SRC_DIR" >&2
    exit 1
fi

REL_DIR="$DATA_DIR/releases/$VER_ID"
mkdir -p "$DATA_DIR/releases" "$BIN_DIR" "$APP_DIR" "$ICON_DIR"
rm -rf "$REL_DIR"
mkdir -p "$REL_DIR"
cp -a "$SRC_DIR"/. "$REL_DIR"/
chmod +x "$REL_DIR/valinor-launcher"
[ -f "$REL_DIR/llama-server" ] && chmod +x "$REL_DIR/llama-server"
[ -f "$REL_DIR/valinor-memd" ] && chmod +x "$REL_DIR/valinor-memd"

# Record previous link if upgrading
if [ -L "$DATA_DIR/current" ]; then
    OLD_TGT="$(readlink "$DATA_DIR/current")"
    if [ -n "$OLD_TGT" ] && [ "$OLD_TGT" != "$REL_DIR" ]; then
        ln -sfn "$OLD_TGT" "$DATA_DIR/previous"
    fi
fi
ln -sfn "$REL_DIR" "$DATA_DIR/current"

# CLI wrappers in ~/.local/bin
cat > "$BIN_DIR/valinor-launcher" << EOF
#!/usr/bin/env bash
exec "$DATA_DIR/current/valinor-launcher" "\$@"
EOF
chmod +x "$BIN_DIR/valinor-launcher"

cat > "$BIN_DIR/valinor" << EOF
#!/usr/bin/env bash
exec "$DATA_DIR/current/valinor-launcher" "\$@"
EOF
chmod +x "$BIN_DIR/valinor"

cat > "$BIN_DIR/valinor-server" << EOF
#!/usr/bin/env bash
ROCM_LIB=""
for d in "$DATA_DIR/rocm-10.2/lib" "\${ROCM_PATH:-}/lib" /opt/rocm-10.2/lib /opt/rocm/lib; do
    if [ -d "\$d" ] && [ -e "\$d/libamdhip64.so.7" ]; then
        ROCM_LIB="\$d"
        break
    fi
done
export LD_LIBRARY_PATH="\${ROCM_LIB:+\$ROCM_LIB:}$DATA_DIR/current\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$DATA_DIR/current/llama-server" "\$@"
EOF
chmod +x "$BIN_DIR/valinor-server"

# Desktop entry & icon
if [ -f "$REL_DIR/valinor.svg" ]; then
    cp "$REL_DIR/valinor.svg" "$ICON_DIR/valinor.svg"
fi
cat > "$APP_DIR/valinor-launcher.desktop" << EOF
[Desktop Entry]
Type=Application
Name=Valinor Launcher
GenericName=Local AI Inference Engine
Comment=Configure, launch, monitor, and auto-update Valinor (AMD ROCm/HIP)
Exec=$BIN_DIR/valinor-launcher
Icon=valinor
Terminal=false
Categories=Development;Science;Utility;
Keywords=AI;LLM;ROCm;HIP;Valinor;llama;GGUF;
StartupWMClass=valinor-launcher
EOF
chmod 644 "$APP_DIR/valinor-launcher.desktop"

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APP_DIR" 2>/dev/null || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -q -t "${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor" 2>/dev/null || true

if [ "$INSTALL_SYSTEMD" -eq 1 ]; then
    mkdir -p "$SYSTEMD_USER_DIR"
    cat > "$SYSTEMD_USER_DIR/valinor-launcher.service" << EOF
[Unit]
Description=Valinor Launcher Web UI (Headless Mode)
After=network-online.target

[Service]
Type=simple
ExecStart=$BIN_DIR/valinor-launcher --headless --ui-host 0.0.0.0 --ui-port 18479
Restart=on-failure
RestartSec=3

[Install]
WantedBy=default.target
EOF
    systemctl --user daemon-reload 2>/dev/null || true
    systemctl --user enable --now valinor-launcher.service 2>/dev/null || true
    echo "==> Installed user systemd unit: valinor-launcher.service (port 18479)"
fi

echo ""
echo "Valinor ($VER_ID) installed successfully!"
echo "  Launcher GUI:  $BIN_DIR/valinor-launcher  (also in your application menu)"
echo "  Headless Web:  valinor-launcher --headless --ui-host 0.0.0.0 --ui-port 18479"
echo "  CLI Updater:   valinor --check-update | valinor --update | valinor --rollback"
echo "  Direct Server: valinor-server -m /path/to/model.gguf"
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    echo "  Note: Add '$BIN_DIR' to your PATH (e.g. export PATH=\"\$HOME/.local/bin:\$PATH\")"
fi
