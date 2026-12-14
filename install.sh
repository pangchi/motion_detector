#!/usr/bin/env bash
# =============================================================================
# install.sh — set up motion_detector on a Raspberry Pi (Raspberry Pi OS)
#
# Usage (from inside the cloned repo):
#   sudo ./install.sh                         # install, prompt for Telegram details
#   sudo ./install.sh --token T --chat-id C   # install without prompts
#   sudo ./install.sh --with-hostname         # also set hostname to motiondetector-XXXX
#   sudo ./install.sh --uninstall             # remove the services (keeps files)
#
# Safe to run again: it never overwrites an existing config.ini and only
# rewrites the systemd unit files.
# =============================================================================
set -euo pipefail

APP_SERVICE="motion-detector"
HOST_SERVICE="hostname-manager"
INSTALL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_USER="${SUDO_USER:-}"

TOKEN=""
CHAT_ID=""
WITH_HOSTNAME=0
UNINSTALL=0
NO_PROMPT=0

info()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn()  { printf '\033[1;33m!!\033[0m  %s\n' "$*"; }
die()   { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

usage() {
    sed -n '3,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

# ---------------------------------------------------------------- arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --token)          TOKEN="${2:-}"; shift 2 ;;
        --chat-id)        CHAT_ID="${2:-}"; shift 2 ;;
        --user)           RUN_USER="${2:-}"; shift 2 ;;
        --with-hostname)  WITH_HOSTNAME=1; shift ;;
        --no-prompt|-y)   NO_PROMPT=1; shift ;;
        --uninstall)      UNINSTALL=1; shift ;;
        -h|--help)        usage ;;
        *)                die "Unknown option: $1 (try --help)" ;;
    esac
done

[[ $EUID -eq 0 ]] || die "Run with sudo:  sudo ./install.sh"
[[ -f "$INSTALL_DIR/app.py" ]] || die "app.py not found next to install.sh ($INSTALL_DIR)"

if [[ -z "$RUN_USER" || "$RUN_USER" == "root" ]]; then
    die "Could not tell which user should run the app. Run via sudo from your normal account, or pass --user NAME."
fi
id "$RUN_USER" >/dev/null 2>&1 || die "User '$RUN_USER' does not exist"

# ---------------------------------------------------------------- uninstall
if [[ $UNINSTALL -eq 1 ]]; then
    for svc in "$APP_SERVICE" "$HOST_SERVICE"; do
        if [[ -f "/etc/systemd/system/$svc.service" ]]; then
            info "Removing $svc.service"
            systemctl disable --now "$svc.service" 2>/dev/null || true
            rm -f "/etc/systemd/system/$svc.service"
        fi
    done
    systemctl daemon-reload
    info "Services removed. Code, config.ini and recordings/ were left in $INSTALL_DIR"
    exit 0
fi

# ---------------------------------------------------------------- packages
# Debian's packaged OpenCV is used instead of pip's opencv-python: it installs
# in seconds on a Pi (no wheel build) and avoids the "externally managed
# environment" pip error on Raspberry Pi OS Bookworm.
info "Installing system packages (this can take a few minutes)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
    python3 python3-opencv python3-numpy python3-flask python3-requests \
    v4l-utils >/dev/null

python3 -c "import cv2, flask, numpy, requests" \
    || die "Python packages did not import correctly after install"
info "OpenCV $(python3 -c 'import cv2; print(cv2.__version__)') ready"

# ---------------------------------------------------------------- camera access
if ! id -nG "$RUN_USER" | tr ' ' '\n' | grep -qx video; then
    info "Adding $RUN_USER to the 'video' group (camera access)"
    usermod -aG video "$RUN_USER"
fi

if ls /dev/video* >/dev/null 2>&1; then
    info "Video devices found: $(ls /dev/video* | tr '\n' ' ')"
else
    warn "No /dev/video* device found. Plug in a USB webcam (the app waits and resumes when one appears), or choose a VNC screen at /source in the web UI."
fi

# ---------------------------------------------------------------- config.ini
CONFIG="$INSTALL_DIR/config.ini"
TEMPLATE="$INSTALL_DIR/config.ini.example"

if [[ -f "$CONFIG" ]]; then
    info "Keeping existing config.ini"
else
    [[ -f "$TEMPLATE" ]] || die "config.ini.example is missing"
    rm -f "$CONFIG.tmp"

    if [[ -z "$TOKEN" && -z "$CHAT_ID" && $NO_PROMPT -eq 0 && -t 0 ]]; then
        echo
        echo "Telegram alerts (press Enter to skip; you can set these later at /telegram)"
        read -r -p "  Bot token: " TOKEN
        read -r -p "  Chat ID:   " CHAT_ID
        echo
    fi

    # Write values with Python's configparser so special characters are safe.
    # Built in a temp file and moved into place, so a failure never leaves
    # a half-written config.ini behind for the next run to "keep".
    python3 - "$TEMPLATE" "$CONFIG.tmp" "$TOKEN" "$CHAT_ID" <<'PY'
import configparser, sys
template, path, token, chat = sys.argv[1:5]
if "%" in token + chat:
    sys.exit("Bot token / chat ID must not contain '%'")
c = configparser.ConfigParser()
c.read(template)
if token:
    c["telegram"]["bot_token"] = token
if chat:
    c["telegram"]["chat_id"] = chat
if token and chat:
    c["telegram"]["alerts_enabled"] = "true"
with open(path, "w") as f:
    c.write(f)
PY
    mv "$CONFIG.tmp" "$CONFIG"
    info "Created config.ini from config.ini.example"
    if [[ -n "$TOKEN" && -n "$CHAT_ID" ]]; then
        info "Telegram alerts enabled"
    fi
fi

chmod 600 "$CONFIG"          # contains the bot token
mkdir -p "$INSTALL_DIR/recordings"
chown "$RUN_USER":"$RUN_USER" "$CONFIG" "$INSTALL_DIR/recordings"

# ---------------------------------------------------------------- app service
info "Installing $APP_SERVICE.service (runs as $RUN_USER)"
cat > "/etc/systemd/system/$APP_SERVICE.service" <<EOF
[Unit]
Description=Motion Detector (Flask/OpenCV/Telegram)
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=$RUN_USER
Group=$RUN_USER
SupplementaryGroups=video
WorkingDirectory=$INSTALL_DIR
ExecStart=/usr/bin/python3 $INSTALL_DIR/app.py
Environment=PYTHONUNBUFFERED=1
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

# ---------------------------------------------------------------- hostname (opt-in)
if [[ $WITH_HOSTNAME -eq 1 ]]; then
    info "Installing $HOST_SERVICE.service (hostname motiondetector-XXXX from wlan0 MAC)"
    cat > "/etc/systemd/system/$HOST_SERVICE.service" <<EOF
[Unit]
Description=Set hostname from WLAN MAC (motion_detector)
After=sys-subsystem-net-devices-wlan0.device
Wants=sys-subsystem-net-devices-wlan0.device
Before=$APP_SERVICE.service

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 $INSTALL_DIR/hostname_manager.py
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
fi

systemctl daemon-reload
systemctl enable "$APP_SERVICE.service" >/dev/null
systemctl restart "$APP_SERVICE.service"
if [[ $WITH_HOSTNAME -eq 1 ]]; then
    systemctl enable "$HOST_SERVICE.service" >/dev/null
    warn "Hostname is applied on next boot; the Pi reboots once by itself if the name changes."
fi

# ---------------------------------------------------------------- report
sleep 4
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
PORT="$(journalctl -u "$APP_SERVICE" -n 50 --no-pager 2>/dev/null \
        | grep -oE 'Running on http://[0-9.]+:[0-9]+' | tail -1 | grep -oE '[0-9]+$' || true)"

echo
if systemctl is-active --quiet "$APP_SERVICE.service"; then
    info "motion_detector is running"
    echo "    Web UI:  http://${IP:-<pi-ip>}:${PORT:-5000}"
else
    warn "Service did not start. Check:  journalctl -u $APP_SERVICE -e"
fi
cat <<EOF

    Status:   systemctl status $APP_SERVICE
    Logs:     journalctl -u $APP_SERVICE -f
    Restart:  sudo systemctl restart $APP_SERVICE
    Remove:   sudo ./install.sh --uninstall
EOF
