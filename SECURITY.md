# Security

## Report a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on this repository (**Security →
Report a vulnerability**) and include the version or commit, what happens, and the steps to reproduce it on synthetic
data. Never attach real building models, company catalogues, `.env` files or keys.

Only the latest version of the main branch receives fixes.

## How the sandbox works

Agents write Python, and that code runs in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox
(`ifc_lca/scout/scout.py: sandbox_args`, `ifc_lca/mep/run.py: MepKernel`):

- **No network** inside the sandbox (`--unshare-net`). Model calls are made by the harness outside it.
- **No keys**: the sandbox gets a short list of environment variables (`kernel_env`); `.env` is hidden.
- **Read-only file system** except the agent's own working folder, with a memory limit per session.
- **Hidden paths**: `.env`, `runs/`, `docs/`, every `data/<project>/model/` and `data/<project>/expert/`, `examples/`,
  and, when the repository lies below the home folder, everything next to it. Add paths with `MEP_BOM_SANDBOX_HIDE`
  (separated by `:`).

Limits to know about: `/` is mounted read-only, so **a file that is not hidden and that the service user may read is
readable by agent code**. Run the app as its own user on a machine that holds nothing else, and hide what remains.
The sandbox is not a virtual machine: keep the kernel and bubblewrap up to date.

## Where data goes

- The IFC file, the converted database and all results are kept on the machine that runs the app.
- What an agent reads or prints from the model, the rules and the documents becomes part of its prompt and **is sent to
  the model provider you configure**. Choose the row in `ifc_lca/config/providers.yaml` accordingly: a Data Zone
  deployment keeps processing in its zone, a GlobalStandard deployment does not. Check your provider's terms on
  retention.
- Project packs, models and runs are ignored by git (`.gitignore`). Do not force-add them.

## Access to the app

- **Tester Mode** (the default) asks for a company login; passwords are stored as Argon2 hashes outside the repository
  (`tools/logins.py`), and a company sees only the runs granted to it. The feedback form is open without a login.
- **Full Mode** (`MEP_FULL_APP=1`) has **no login** and shows every project. Use it on your own computer, or behind a
  proxy that signs people in.
- Streamlit listens on localhost only (`.streamlit/config.toml`).

## Testing rule

All sandbox and security tests run **offline, in `pytest`, with mocked models and synthetic data**. Do not send
adversarial prompts to live cloud model endpoints from this project: it can break the provider's terms, it bills the
account, and it proves nothing about the sandbox, which is enforced by the operating system and not by the model.
