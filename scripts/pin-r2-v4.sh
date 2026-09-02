#!/usr/bin/env bash
# pin-r2-v4.sh
# Pin a Cloudflare R2 host to an IPv4 address in /etc/hosts so that
# ollama push (which makes its upload through the Ollama daemon) avoids
# an unstable IPv6 path.
#
# This is surgical and reversible: only one line is added under a
# dedicated, recognizable marker block. Re-run with --unpin to remove it.
#
# Usage:
#   ./scripts/pin-r2-v4.sh                # pin the default Ollama R2 host
#   ./scripts/pin-r2-v4.sh my-bucket.r2.cloudflarestorage.com
#   ./scripts/pin-r2-v4.sh --unpin        # remove pin(s) for default host
#   ./scripts/pin-r2-v4.sh --unpin <host>
#
# Notes:
#   - Requires sudo (modifies /etc/hosts).
#   - Cloudflare rotates R2 IPs occasionally; if ollama push eventually
#     fails with a 403/redirect, re-run this script to pick a fresh IP.
#   - macOS: the Ollama app's daemon reads /etc/hosts. If a push still
#     uses v6 after pinning, restart the Ollama app from the menu bar.

set -euo pipefail

R2_HOST_DEFAULT="dd20bb891979d25aebc8bec07b2b3bbc.r2.cloudflarestorage.com"
MARKER_BEGIN="# >>> r2-v4 pin (managed by pin-r2-v4.sh) >>>"
MARKER_END="# <<< r2-v4 pin (managed by pin-r2-v4.sh) <<<"

unpin=0
if [[ "${1:-}" == "--unpin" ]]; then
  unpin=1
  host="${2:-$R2_HOST_DEFAULT}"
else
  host="${1:-$R2_HOST_DEFAULT}"
fi

note() { printf "\033[1;34m[pin-r2-v4]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[pin-r2-v4]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[pin-r2-v4]\033[0m %s\n" "$*"; }

if ! command -v dig >/dev/null 2>&1; then
  err "dig not found. Install with: brew install bind"
  exit 1
fi

block_has_pin_for_host() {
  awk -v host="$host" '
    $0 == "'"$MARKER_BEGIN"'" { inside = 1; next }
    $0 == "'"$MARKER_END"'"   { inside = 0; next }
    inside && $2 == host      { found = 1 }
    END { exit !found }
  ' /etc/hosts
}

remove_block() {
  sudo /usr/bin/sed -i.bak -E "/$MARKER_BEGIN/,/$MARKER_END/d" /etc/hosts
  note "Removed pin block. Backup at /etc/hosts.bak"
}

if [[ "$unpin" -eq 1 ]]; then
  note "Unpinning $host"
  if block_has_pin_for_host; then
    remove_block
  else
    warn "No managed pin found for $host. Nothing to do."
  fi
  exit 0
fi

if block_has_pin_for_host; then
  warn "$host is already pinned in /etc/hosts:"
  awk -v begin="$MARKER_BEGIN" -v end="$MARKER_END" '
    $0 == begin { show = 1 }
    show { print "    " $0 }
    $0 == end  { show = 0 }
  ' /etc/hosts
  exit 0
fi

note "Resolving an IPv4 address for $host..."
ip="$(dig +short A "$host" | grep -E '^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$' | head -n1 || true)"
if [[ -z "${ip:-}" ]]; then
  err "No A record found for $host. Aborting."
  exit 1
fi
note "Picked IPv4: $ip"

note "Verifying that IP answers TLS for $host (SNI check)..."
http_code="$(curl -4 --silent --output /dev/null --max-time 10 --connect-timeout 5 \
  -w "%{http_code}" "https://$host/")"
note "TLS probe got HTTP $http_code from $ip (expected 400/403/404/etc., not 000)."

note "Backing up /etc/hosts -> /etc/hosts.bak.pin-r2-v4"
sudo cp /etc/hosts /etc/hosts.bak.pin-r2-v4

# Append a clearly-marked block. If a block already exists, replace it.
tmp="$(mktemp)"
awk -v begin="$MARKER_BEGIN" -v end="$MARKER_END" '
  $0 == begin { skip = 1; next }
  $0 == end   { skip = 0; next }
  !skip { print }
' /etc/hosts > "$tmp"
{
  echo "$MARKER_BEGIN"
  echo "$ip $host"
  echo "$MARKER_END"
} >> "$tmp"
sudo cp "$tmp" /etc/hosts
rm -f "$tmp"

note "Done. Confirming:"
grep -E "$MARKER_BEGIN|$MARKER_END|$host" /etc/hosts | sed 's/^/    /' || true
note "Re-run ./scripts/check-r2.sh to confirm v4 is now used."
note "To undo later: sudo ./scripts/pin-r2-v4.sh --unpin"
