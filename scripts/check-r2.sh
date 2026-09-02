#!/usr/bin/env bash
# check-r2.sh
# Diagnose Cloudflare R2 reachability for the Ollama registry endpoint.
# - Compares IPv4 vs IPv6 reachability/latency to the R2 host
# - Reports current /etc/hosts pinning (if any)
# - Prints resolved A and AAAA records
# Non-destructive. Safe to re-run.
#
# Usage:
#   ./scripts/check-r2.sh                # uses the default Ollama R2 host
#   ./scripts/check-r2.sh some.r2.cloudflarestorage.com
#
# Requirements: dig, curl. Install with: brew install bind

set -u

R2_HOST="${1:-dd20bb891979d25aebc8bec07b2b3bbc.r2.cloudflarestorage.com}"

note() { printf "\033[1;34m[check-r2]\033[0m %s\n" "$*"; }
warn() { printf "\033[1;33m[check-r2]\033[0m %s\n" "$*"; }
err()  { printf "\033[1;31m[check-r2]\033[0m %s\n" "$*"; }

if ! command -v dig >/dev/null 2>&1; then
  err "dig not found. Install with: brew install bind"
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  err "curl not found."
  exit 1
fi

note "Target host: $R2_HOST"
note "Current date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"

note "DNS records:"
join_lines() { tr '\n' ' ' | sed 's/ $//; s/ /, /g'; }
echo "  A     : $(dig +short A     "$R2_HOST" | join_lines)"
echo "  AAAA  : $(dig +short AAAA  "$R2_HOST" | join_lines)"
echo "  CNAME : $(dig +short CNAME "$R2_HOST" | join_lines)"

if grep -qE "^[^#]*\b${R2_HOST//./\\.}\b" /etc/hosts 2>/dev/null; then
  warn "/etc/hosts has a pin for this host:"
  grep -E "^[^#]*\b${R2_HOST//./\\.}\b" /etc/hosts | sed 's/^/    /'
else
  note "No /etc/hosts pin for this host."
fi

probe() {
  local fam="$1"; local flag="$2"
  note "Probing $fam (curl -$flag https://$R2_HOST/)..."
  curl -$flag --silent --show-error --output /dev/null \
    --max-time 10 --connect-timeout 5 \
    -w "  result: http=%{http_code} time=%{time_total}s remote=%{remote_ip}\n" \
    "https://$R2_HOST/" || true
}

probe "IPv4" 4
probe "IPv6" 6

note "Verdict hints:"
echo "  - v4 succeeds + v6 fails/hangs  -> pin v4 in /etc/hosts (see pin-r2-v4.sh)"
echo "  - both fail                       -> check VPN/firewall, or try a different network"
echo "  - both succeed                    -> transient; retry ollama push"
