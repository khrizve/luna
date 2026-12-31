#!/usr/bin/env bash
set -euo pipefail

# Build an installable .deb package for Luna — Mystical Assistant.
# Usage:
#   ./build_deb.sh [--version 2.0.0] [--arch amd64] [--bundle-venv] [--bundle-models]

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_NAME="luna-assistant"
VERSION="2.0.0"
ARCH="$(dpkg --print-architecture)"
BUNDLE_VENV=0
BUNDLE_MODELS=0
MAINTAINER="${LUNA_DEB_MAINTAINER:-Luna Maintainer <maintainer@example.com>}"

usage() {
    cat <<'EOF'
Usage: ./build_deb.sh [options]

Options:
  --version <ver>   Package version (default: 2.0.0)
  --arch <arch>     Debian architecture (default: host dpkg --print-architecture)
  --bundle-venv     Bundle .venv into /opt/luna/.venv for offline install
  --bundle-models   Bundle models/ and voices/ to seed ~/.local/share/luna on first run
  -h, --help        Show this help message

Output:
  dist/luna-assistant_<version>_<arch>.deb
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION="${2:?--version requires a value}"
            shift 2
            ;;
        --arch)
            ARCH="${2:?--arch requires a value}"
            shift 2
            ;;
        --bundle-venv)
            BUNDLE_VENV=1
            shift
            ;;
        --bundle-models)
            BUNDLE_MODELS=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if ! command -v dpkg-deb >/dev/null 2>&1; then
    echo "Error: dpkg-deb is required (install dpkg)." >&2
    exit 1
fi

OUT_DIR="$REPO_DIR/dist"
OUT_DEB="$OUT_DIR/${PKG_NAME}_${VERSION}_${ARCH}.deb"
mkdir -p "$OUT_DIR"

STAGE_DIR="$(mktemp -d -t luna-deb.XXXXXX)"
trap 'rm -rf "$STAGE_DIR"' EXIT

PKG_ROOT="$STAGE_DIR/pkg"
APP_DIR="$PKG_ROOT/opt/luna"
BIN_DIR="$PKG_ROOT/usr/bin"
DESKTOP_DIR="$PKG_ROOT/usr/share/applications"
ICON_DIR="$PKG_ROOT/usr/share/icons/hicolor/256x256/apps"
DEBIAN_DIR="$PKG_ROOT/DEBIAN"

mkdir -p "$APP_DIR" "$BIN_DIR" "$DESKTOP_DIR" "$ICON_DIR" "$DEBIAN_DIR"

echo "==> Copying application files..."
for f in luna_v2.py live2d_stage.py lunar_sigil.py requirements.txt LICENSE README.md; do
    if [[ -f "$REPO_DIR/$f" ]]; then
        install -m 0644 "$REPO_DIR/$f" "$APP_DIR/$f"
    fi
done

if [[ -d "$REPO_DIR/luna_core" ]]; then
    cp -a "$REPO_DIR/luna_core" "$APP_DIR/luna_core"
    find "$APP_DIR/luna_core" -name "__pycache__" -type d -exec rm -rf {} +
    find "$APP_DIR/luna_core" -name "*.pyc" -delete
    find "$APP_DIR/luna_core" -type d -exec chmod 0755 {} +
    find "$APP_DIR/luna_core" -type f -exec chmod 0644 {} +
fi

if [[ -d "$REPO_DIR/assets" ]]; then
    cp -a "$REPO_DIR/assets" "$APP_DIR/assets"
    find "$APP_DIR/assets" -type d -exec chmod 0755 {} +
    find "$APP_DIR/assets" -type f -exec chmod 0644 {} +
fi

# Optional: bundle .venv for fully offline installation
if [[ "$BUNDLE_VENV" -eq 1 ]]; then
    if [[ ! -d "$REPO_DIR/.venv" ]]; then
        echo "Error: --bundle-venv specified, but $REPO_DIR/.venv does not exist." >&2
        exit 1
    fi
    echo "==> Bundling .venv into /opt/luna/.venv..."
    cp -a "$REPO_DIR/.venv" "$APP_DIR/.venv"
    find "$APP_DIR/.venv" -name "__pycache__" -type d -exec rm -rf {} +
    find "$APP_DIR/.venv" -name "*.pyc" -delete

    # Rewrite virtualenv paths & console script shebangs to /opt/luna/.venv
    OLD_VENV="$REPO_DIR/.venv"
    NEW_VENV="/opt/luna/.venv"
    if [[ -f "$APP_DIR/.venv/pyvenv.cfg" ]]; then
        sed -i "s|$OLD_VENV|$NEW_VENV|g" "$APP_DIR/.venv/pyvenv.cfg"
    fi
    for script in "$APP_DIR/.venv/bin/"*; do
        if [[ -f "$script" && ! -L "$script" ]]; then
            if head -c 2 "$script" | grep -q '^#!'; then
                sed -i "1s|$OLD_VENV|$NEW_VENV|g" "$script"
            fi
        fi
    done
    if [[ -f "$APP_DIR/.venv/bin/activate" ]]; then
        sed -i "s|$OLD_VENV|$NEW_VENV|g" "$APP_DIR/.venv/bin/activate"
    fi
fi

# Optional: bundle models/ and voices/ to seed each user's data dir on first launch
if [[ "$BUNDLE_MODELS" -eq 1 ]]; then
    echo "==> Bundling models/ and voices/..."
    mkdir -p "$APP_DIR/bundled"
    if [[ -d "$REPO_DIR/models" ]]; then
        cp -a "$REPO_DIR/models" "$APP_DIR/bundled/models"
    fi
    if [[ -d "$REPO_DIR/voices" ]]; then
        cp -a "$REPO_DIR/voices" "$APP_DIR/bundled/voices"
    fi
    find "$APP_DIR/bundled" -type d -exec chmod 0755 {} +
    find "$APP_DIR/bundled" -type f -exec chmod 0644 {} +
fi

# Generate 256x256 PNG application icon
ICON_SRC=""
if [[ -f "$REPO_DIR/assets/luna_mascot.png" ]]; then
    ICON_SRC="$REPO_DIR/assets/luna_mascot.png"
elif [[ -f "$REPO_DIR/assets/luna_banner.png" ]]; then
    ICON_SRC="$REPO_DIR/assets/luna_banner.png"
fi

if [[ -n "$ICON_SRC" ]]; then
    PY_BIN="python3"
    if [[ -x "$REPO_DIR/.venv/bin/python" ]]; then
        PY_BIN="$REPO_DIR/.venv/bin/python"
    fi
    "$PY_BIN" - "$ICON_SRC" "$ICON_DIR/luna.png" <<'PY'
import sys
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
im = Image.open(src).convert("RGBA")
w, h = im.size
side = min(w, h)
left = (w - side) // 2
top = (h - side) // 2
im = im.crop((left, top, left + side, top + side)).resize((256, 256), Image.Resampling.LANCZOS)
im.save(dst, "PNG")
PY
    chmod 0644 "$ICON_DIR/luna.png"
fi

# Launcher script using per-user writable data directory
cat > "$BIN_DIR/luna" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/luna"
DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/luna"

mkdir -p "$DATA_DIR/data" "$DATA_DIR/faces" "$DATA_DIR/models" "$DATA_DIR/voices"

if [[ -d "$APP_DIR/assets" && ( ! -e "$DATA_DIR/assets" || ( -L "$DATA_DIR/assets" && ! -e "$(readlink -f "$DATA_DIR/assets")" ) ) ]]; then
    ln -sfn "$APP_DIR/assets" "$DATA_DIR/assets"
fi

if [[ -d "$APP_DIR/bundled/models" ]]; then
    cp -rn "$APP_DIR/bundled/models/." "$DATA_DIR/models/" 2>/dev/null || true
fi
if [[ -d "$APP_DIR/bundled/voices" ]]; then
    cp -rn "$APP_DIR/bundled/voices/." "$DATA_DIR/voices/" 2>/dev/null || true
fi

if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
    echo "Luna runtime environment is missing at $APP_DIR/.venv." >&2
    echo "Try reinstalling the package or checking the installation log." >&2
    exit 1
fi

export PYTHONDONTWRITEBYTECODE=1
cd "$DATA_DIR"
exec "$APP_DIR/.venv/bin/python" "$APP_DIR/luna_v2.py" "$@"
EOF
chmod 0755 "$BIN_DIR/luna"

# Desktop entry
cat > "$DESKTOP_DIR/luna.desktop" <<'EOF'
[Desktop Entry]
Type=Application
Name=Luna
GenericName=AI Desktop Assistant
Comment=Mystical AI desktop companion with Live2D and offline voice
Exec=/usr/bin/luna
Icon=luna
Terminal=false
Categories=Utility;AudioVideo;
StartupWMClass=luna_v2.py
EOF
chmod 0644 "$DESKTOP_DIR/luna.desktop"

# Compute Installed-Size in KiB
INSTALLED_SIZE="$(du -sk "$PKG_ROOT" | awk '{print $1}')"

if [[ "$BUNDLE_VENV" -eq 1 ]]; then
    DEPENDS="python3, libportaudio2, libgl1, libegl1, libxcb-cursor0, pulseaudio-utils | alsa-utils | ffmpeg"
else
    DEPENDS="python3, python3-venv, python3-pip, python3-dev, gcc, portaudio19-dev, libportaudio2, libgl1, libegl1, libxcb-cursor0, pulseaudio-utils | alsa-utils | ffmpeg"
fi

cat > "$DEBIAN_DIR/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_SIZE}
Maintainer: ${MAINTAINER}
Depends: ${DEPENDS}
Description: Luna - Mystical AI Desktop Assistant
 Fantasy-themed PyQt6 desktop companion featuring a Live2D character stage
 and Arcane Lunar Sigil centerpiece, offline Vosk wake-word detection,
 Piper neural TTS, Gemini Q&A, memories, tasks, and webcam face recognition.
EOF
chmod 0644 "$DEBIAN_DIR/control"

cat > "$DEBIAN_DIR/postinst" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "configure" ]; then
    if [ ! -x /opt/luna/.venv/bin/python ]; then
        echo "Setting up Python virtual environment for Luna..."
        python3 -m venv /opt/luna/.venv
        /opt/luna/.venv/bin/pip install --no-cache-dir --upgrade pip
        /opt/luna/.venv/bin/pip install --no-cache-dir -r /opt/luna/requirements.txt
    fi
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
    fi
fi

exit 0
EOF
chmod 0755 "$DEBIAN_DIR/postinst"

cat > "$DEBIAN_DIR/prerm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "upgrade" ]; then
    rm -rf /opt/luna/__pycache__
    find /opt/luna/luna_core -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
fi

exit 0
EOF
chmod 0755 "$DEBIAN_DIR/prerm"

cat > "$DEBIAN_DIR/postrm" <<'EOF'
#!/bin/sh
set -e

if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    rm -rf /opt/luna/.venv
    rmdir /opt/luna 2>/dev/null || true
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
    fi
fi

exit 0
EOF
chmod 0755 "$DEBIAN_DIR/postrm"

echo "==> Building $OUT_DEB..."
if dpkg-deb --help 2>&1 | grep -q -- "--root-owner-group"; then
    dpkg-deb --build --root-owner-group "$PKG_ROOT" "$OUT_DEB"
elif command -v fakeroot >/dev/null 2>&1; then
    fakeroot dpkg-deb --build "$PKG_ROOT" "$OUT_DEB"
else
    dpkg-deb --build "$PKG_ROOT" "$OUT_DEB"
fi

echo "==> Done: $OUT_DEB ($(du -h "$OUT_DEB" | awk '{print $1}'))"
