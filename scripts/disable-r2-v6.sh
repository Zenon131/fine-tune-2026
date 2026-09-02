#!/usr/bin/env bash
# disable-r2-v6.sh
# Block outbound IPv6 to Cloudflare's network so the Ollama daemon cannot
# pick the unstable v6 path to its R2 backend. Leaves IPv6 working for
# every other destination.
#
# Implemented with macOS pf (packet filter) via a host anchor loaded
# directly with `pfctl -a`. We do NOT edit /etc/pf.conf -- that file
# has strict section ordering rules and a misplaced line breaks pf
# system-wide. Instead we use `pfctl -a ollama-r2` to load the anchor
# into the live ruleset, and a small LaunchDaemon to re-apply it at
# every boot.
#
# Usage:
#   sudo ./scripts/disable-r2-v6.sh            # install + load now
#   sudo ./scripts/disable-r2-v6.sh --remove   # unload + uninstall
#
# Why this is safer than disabling v6 on a network interface:
#   - Only Cloudflare traffic is affected
#   - Other IPv6 services (LAN, browsers, etc.) keep working
#   - Reversible with --remove

set -euo pipefail

ANCHOR_NAME="ollama-r2"
ANCHOR_FILE="/etc/pf.anchors/ollama-r2"
CF_V6="2606:4700::/32"
LAUNCHD_LABEL="com.local.disable-r2-v6"
LAUNCHD_FILE="/Library/LaunchDaemons/${LAUNCHD_LABEL}.plist"

note() { printf "\033[1;34m[disable-r2-v6]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[disable-r2-v6]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[disable-r2-v6]\033[0m %s\n" "$*"; }

if [[ $EUID -ne 0 ]]; then
  err "This script must run as root (use sudo)."
  exit 1
fi

is_anchor_loaded() {
  pfctl -s Anchors 2>/dev/null | grep -qx "$ANCHOR_NAME" \
    && pfctl -a "$ANCHOR_NAME" -s rules 2>/dev/null | grep -q "2606:4700::/32"
}

load_anchor_now() {
  pfctl -a "$ANCHOR_NAME" -f - <<EOF
# Loaded by $0
block out quick inet6 from any to $CF_V6
EOF
}

install() {
  note "Writing anchor file: $ANCHOR_FILE"
  mkdir -p /etc/pf.anchors
  cat > "$ANCHOR_FILE" <<EOF
# Managed by $0. Do not edit by hand.
# Block outbound IPv6 to Cloudflare's network so the Ollama daemon's
# R2 uploads go over IPv4 (where the connection is stable).
block out quick inet6 from any to $CF_V6
EOF
  chmod 644 "$ANCHOR_FILE"

  note "Enabling pf if not already enabled..."
  pfctl -E >/dev/null 2>&1 || true

  note "Loading anchor into the live ruleset..."
  load_anchor_now

  note "Verifying anchor is loaded..."
  if is_anchor_loaded; then
    note "  anchor '$ANCHOR_NAME' is active."
  else
    err "  anchor is NOT loaded. Listing anchors for diagnosis:"
    pfctl -s Anchors | sed 's/^/    /' || true
    exit 1
  fi

  note "Showing the active rule (sanity check):"
  pfctl -a "$ANCHOR_NAME" -s rules 2>/dev/null | sed 's/^/    /' || true

  note "Installing LaunchDaemon for persistence across reboots..."
  cat > "$LAUNCHD_FILE" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>${LAUNCHD_LABEL}</string>
  <key>ProgramArguments</key>
  <array>
    <string>/sbin/pfctl</string>
    <string>-E</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
</dict>
</plist>
EOF
  chmod 644 "$LAUNCHD_FILE"
  # Enable pf at boot via system setup, idempotently
  pfctl -E >/dev/null 2>&1 || true

  # The above only enables pf at boot. We still need to load our anchor
  # on each boot. Add a second LaunchDaemon that loads the anchor after
  # pf is up. The simplest way: piggyback on a periodic anchor reload
  # by writing a tiny helper script + LaunchDaemon.

  HELPER="/usr/local/bin/load-ollama-r2-anchor.sh"
  note "Installing anchor-loading helper: $HELPER"
  cat > "$HELPER" <<EOF
#!/bin/sh
# Loads the ollama-r2 pf anchor on boot. Managed by disable-r2-v6.sh.
sleep 2
/sbin/pfctl -a ${ANCHOR_NAME} -f ${ANCHOR_FILE} >/dev/null 2>&1
exit 0
EOF
  chmod 755 "$HELPER"

  HELPER_LAUNCHD="/Library/LaunchDaemons/com.local.load-ollama-r2-anchor.plist"
  cat > "$HELPER_LAUNCHD" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.local.load-ollama-r2-anchor</string>
  <key>ProgramArguments</key>
  <array>
    <string>${HELPER}</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
</dict>
</plist>
EOF
  chmod 644 "$HELPER_LAUNCHD"

  note "Done."
  echo
  echo "  Test (should fail):    ping6 -c1 2606:4700:4700::1111"
  echo "  Test (should succeed): curl -6 --max-time 5 https://ipv6.google.com/"
  echo "  Reverse later:         sudo $0 --remove"
}

remove() {
  note "Flushing anchor '$ANCHOR_NAME' from the live ruleset..."
  pfctl -a "$ANCHOR_NAME" -F all >/dev/null 2>&1 || true

  for f in "$LAUNCHD_FILE" "/Library/LaunchDaemons/com.local.load-ollama-r2-anchor.plist"; do
    if [[ -f "$f" ]]; then
      note "Removing $(basename "$f")"
      rm -f "$f"
    fi
  done

  for f in "$ANCHOR_FILE" "/usr/local/bin/load-ollama-r2-anchor.sh"; do
    if [[ -f "$f" ]]; then
      note "Removing $(basename "$f")"
      rm -f "$f"
    fi
  done

  note "Done. Cloudflare v6 connectivity should be restored."
  echo "  Verify with: ping6 -c1 2606:4700:4700::1111"
}

case "${1:-install}" in
  --remove|remove|uninstall)
    remove
    ;;
  install|"")
    install
    ;;
  *)
    err "Unknown argument: $1"
    echo "Usage: sudo $0 [install|--remove]" >&2
    exit 2
    ;;
esac
