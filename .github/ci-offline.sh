#!/usr/bin/env bash
# Dependency installation happens before this step. Tests get loopback only,
# no external NIC, no inherited cloud credentials and no privileged execution.
# A hung test is interrupted after 5 minutes (normal: well under 2), so pytest still prints its summary.
set -euo pipefail
tool="$(command -v "$1")"
shift
sudo unshare --net -- bash -c '
  set -euo pipefail
  ip link set lo up
  test "$(ip -o link show | wc -l)" -eq 1
  test -z "$(ip route show default)"
  test -z "$(ip -6 route show default)"
  home="$(mktemp -d)"
  trap '"'"'rm -rf "$home"'"'"' EXIT
  chown "$SUDO_UID:$SUDO_GID" "$home"
  setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --clear-groups --no-new-privs \
    env -i HOME="$home" PATH="$(dirname "$1"):/usr/local/bin:/usr/bin:/bin" LANG=C.UTF-8 COLUMNS=300 \
    MODAL_SERVER_URL=http://127.0.0.1:9 MODAL_CONFIG_PATH=/dev/null \
    MODAL_TOKEN_ID=ak-test-no-network MODAL_TOKEN_SECRET=as-test-no-network \
    timeout --signal=INT --kill-after=20 300 "$@"
' _ "$tool" "$@"
