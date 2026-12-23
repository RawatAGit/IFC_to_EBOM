#!/usr/bin/env bash
# Set up MEP E-BOM AI on an Ubuntu VM (written for Ubuntu 24.04 on Azure). Safe to run again.
#
#   sudo git clone <repository-url> /opt/mep/mep-ebom-ai
#   sudo /opt/mep/mep-ebom-ai/deploy/azure-vm-setup.sh
#
# Variables: MEP_HOME (/opt/mep), MEP_USER (mep), PYTHON (python3).
# It writes no key, calls no model and does not start the app.
set -euo pipefail

MEP_HOME="${MEP_HOME:-/opt/mep}"
MEP_USER="${MEP_USER:-mep}"
PYTHON="${PYTHON:-python3}"
VENV="$MEP_HOME/venv"
APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPARMOR_PROFILE=/etc/apparmor.d/bwrap

say() { printf '\n== %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || die "run this script with sudo"
command -v apt-get >/dev/null || die "this script needs apt (Ubuntu or Debian)"

say "System packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q bubblewrap git git-lfs python3 python3-venv
git lfs install --system

"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || die "$PYTHON is older than Python 3.11"
"$PYTHON" -c 'import sys
if sys.version_info[:2] != (3, 14):
    print("note: requirements.txt is tested on Python 3.14; this is %d.%d. Set PYTHON=... to use another." % sys.version_info[:2])'

say "Service user $MEP_USER"
id -u "$MEP_USER" >/dev/null 2>&1 ||
  useradd --system --create-home --home-dir "/var/lib/$MEP_USER" --shell /usr/sbin/nologin "$MEP_USER"

as_mep() { runuser -u "$MEP_USER" -- "$@"; }

# What the agent sandbox needs: new user, mount and network namespaces for an unprivileged user.
probe_bwrap() {
  as_mep bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --unshare-net --die-with-parent -- /bin/true
}

say "bubblewrap sandbox"
if probe_bwrap 2>/dev/null; then
  echo "bwrap starts for $MEP_USER"
else
  restricted="$(sysctl -n kernel.apparmor_restrict_unprivileged_userns 2>/dev/null || echo 0)"
  echo "bwrap does not start yet (kernel.apparmor_restrict_unprivileged_userns=$restricted)"
  if [ "$restricted" = 1 ]; then
    # Ubuntu 23.10+ lets only programs with an AppArmor profile create user namespaces. This profile allows it for
    # bwrap alone; the restriction remains in force for every other program.
    command -v apparmor_parser >/dev/null || apt-get install -y -q apparmor
    if [ -e "$APPARMOR_PROFILE" ]; then
      echo "$APPARMOR_PROFILE exists: left as it is, loaded again"
    else
      cat > "$APPARMOR_PROFILE" <<'PROFILE'
abi <abi/4.0>,
include <tunables/global>

profile bwrap /usr/bin/bwrap flags=(unconfined) {
  userns,

  include if exists <local/bwrap>
}
PROFILE
      echo "wrote $APPARMOR_PROFILE"
    fi
    apparmor_parser -r "$APPARMOR_PROFILE"
  fi
  probe_bwrap || die "bwrap still does not start for $MEP_USER: see 'bwrap and AppArmor' in deploy/README.md"
  echo "bwrap starts for $MEP_USER"
fi

say "Python environment $VENV"
mkdir -p "$MEP_HOME"
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet -r "$APP_DIR/requirements.txt"

say "Folders the app writes to"
install -d -o "$MEP_USER" -g "$MEP_USER" -m 750 "$APP_DIR/runs" "$APP_DIR/data"
chown -R "$MEP_USER:$MEP_USER" "$APP_DIR/ifc_lca/mep/projects"
if [ ! -e "$APP_DIR/.env" ]; then
  install -o "$MEP_USER" -g "$MEP_USER" -m 600 "$APP_DIR/.env.example" "$APP_DIR/.env"
  echo "created $APP_DIR/.env from the template: fill in your endpoint and key"
fi

say "Bootstrap"
cd "$APP_DIR"
as_mep env PYTHONPATH="$APP_DIR" PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" tools/bootstrap.py

cat <<DONE

Done. Next:
  1. edit $APP_DIR/.env (endpoint and key)
  2. cp $APP_DIR/deploy/mep-app.service.example /etc/systemd/system/mep-app.service   # check user and paths
  3. systemctl daemon-reload && systemctl enable --now mep-app
  4. make a company login: see deploy/README.md
DONE
