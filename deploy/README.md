# Deploy on an Azure VM

The app is one Streamlit process on a Linux VM. Takeoffs run on the same VM as background processes; the language model
is called over HTTPS at your own Azure AI Foundry endpoint.

## 1. Prerequisites

- **VM**: Ubuntu 24.04 LTS. Plan about 1 GB of RAM per agent running at once (the default is 8), plus several GB while a
  large IFC file is converted; 8 vCPU / 32 GB is a comfortable start. Disk: the IFC files, databases and runs remain on
  the VM, so attach a data disk if you expect many projects.
- **Python**: `requirements.txt` is tested on Python 3.14. Ubuntu 24.04 brings 3.12; to use another interpreter, install it
  and pass `PYTHON=/path/to/python3.14` to the setup script.
- **Model**: an Azure AI Foundry deployment of the model named by the row `azure_ds_v4_flash_thinking` in
  `ifc_lca/config/providers.yaml`. If your deployment has another name, change `model:` in that row.
- **Network**: open 443 (and 80 for certificates) in the network security group, and SSH from your own addresses only. Do
  **not** open 8765: the app listens on localhost, behind the proxy.

## 2. Install

```bash
sudo mkdir -p /opt/mep
sudo git clone <repository-url> /opt/mep/mep-ebom-ai
sudo /opt/mep/mep-ebom-ai/deploy/azure-vm-setup.sh
```

The script can be run again at any time. It installs `bubblewrap` and `git-lfs`, checks that `bwrap` starts for the
service user (and adds an AppArmor profile when Ubuntu blocks it), creates the user `mep` and `/opt/mep/venv`, installs
`requirements.txt`, creates `.env` from the template when there is none, and runs `tools/bootstrap.py`.

## 3. Configure `.env`

```bash
sudo -u mep nano /opt/mep/mep-ebom-ai/.env
```

Set at least `AZURE_FOUNDRY_BASE_URL` (`https://<your-resource>.services.ai.azure.com/openai/v1/`) and
`AZURE_FOUNDRY_API_KEY`. The file belongs to `mep` with mode 600 and is ignored by git: **never commit a key**. Keep
comments on their own lines, because systemd does not strip trailing ones. Without an endpoint and key the app still
opens: Full Mode disables the buttons that need the model, and in Tester Mode a started project stops with the reason in
its log.

## 4. Start the service

```bash
sudo cp /opt/mep/mep-ebom-ai/deploy/mep-app.service.example /etc/systemd/system/mep-app.service
sudo systemctl daemon-reload
sudo systemctl enable --now mep-app
curl -fsS http://localhost:8765/_stcore/health      # ok
journalctl -u mep-app -f                            # the log
```

`KillMode=process` lets running takeoffs finish when the app restarts. After a reboot, a run that was cut off is shown as
stopped midway and can be resumed from its checkpoint.

## 5. Tester Mode or Full Mode

| | Tester Mode (default) | Full Mode (`MEP_FULL_APP=1`) |
|---|---|---|
| Pages | Projects, E-BOM, Company settings, Feedback | New project & run, E-BOM & Results, Interactive Workspace, Company settings, Feedback |
| Login | company login on every page but Feedback | **none** (Company settings asks for one) |
| Shows | the runs granted to the company | every project and run, agent reports, costs |
| For | partners and testers | your own team |

Never put Full Mode on a public address without a sign-in in front of it (for example Microsoft Entra ID through
oauth2-proxy). To offer both, run two services on different ports. `MEP_DEV_PAGES=1` adds the tester pages to Full Mode.

## 6. Company accounts

Run the tools as the service user, so they use the same login database (`/var/lib/mep/.config/mep_demo/logins.db`, or
`MEP_LOGINS_DB`):

```bash
cd /opt/mep/mep-ebom-ai
mep() { sudo -u mep -H env PYTHONPATH=$PWD /opt/mep/venv/bin/python "$@"; }

mep tools/logins.py add-company acme
mep tools/logins.py add-login anna acme          # prints the password once
mep tools/projects.py setup acme                 # settings from the starter pack (or: --from PACK)
mep tools/logins.py list
mep tools/logins.py reset anna                   # a new password
mep tools/logins.py remove anna
mep tools/logins.py grant acme PACK TAG          # show a run to a company; revoke takes it back
```

A run that a company starts is granted to it automatically. Back up the login database, `data/`, `runs/` and
`ifc_lca/mep/projects/`; they are not in git.

## 7. HTTPS

Streamlit needs WebSockets and large uploads (IFC files, up to 2 GB by `.streamlit/config.toml`).

**Caddy** gets the certificate by itself:

```
mep.example.com {
    reverse_proxy localhost:8765
}
```

**nginx** (certificate for example from certbot):

```nginx
server {
    listen 443 ssl;
    server_name mep.example.com;
    ssl_certificate     /etc/letsencrypt/live/mep.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/mep.example.com/privkey.pem;

    client_max_body_size 2000m;

    location / {
        proxy_pass http://127.0.0.1:8765;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 1h;
    }
}
```

## 8. bwrap and AppArmor

Every agent runs in a `bwrap` sandbox, which needs unprivileged user namespaces. Test it as the service user:

```bash
sudo -u mep bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --unshare-net -- /bin/true && echo ok
```

| message | cause | fix |
|---|---|---|
| `setting up uid map: Permission denied` or `loopback: Failed RTM_NEWADDR: Operation not permitted` | Ubuntu 23.10+ allows user namespaces only to programs with an AppArmor profile (`sysctl kernel.apparmor_restrict_unprivileged_userns` is 1) | run the setup script again: it adds `/etc/apparmor.d/bwrap` for `bwrap` alone. By hand: `sudo apparmor_parser -r /etc/apparmor.d/bwrap` |
| `No permissions to create new namespace` | user namespaces are switched off (`kernel.unprivileged_userns_clone` or `user.max_user_namespaces` is 0), or the app runs in a container | switch them on; run on the VM itself, not in an unprivileged container |
| `bwrap: command not found` | bubblewrap is missing | `sudo apt-get install bubblewrap` |
| `kernel did not start` in a run's log | see `kernel_stderr.log` in the agent's folder under `runs/mep_harness/<pack>/<tag>/` | usually one of the above, or a Python package missing from the venv |

Avoid turning the restriction off for the whole machine (`kernel.apparmor_restrict_unprivileged_userns=0`): the profile is
narrower. Hardening options in the service file such as `NoNewPrivileges`, `PrivateUsers` or `RestrictNamespaces` can stop
`bwrap` from starting.

## 9. Update

```bash
cd /opt/mep/mep-ebom-ai && sudo git pull && sudo deploy/azure-vm-setup.sh && sudo systemctl restart mep-app
```
