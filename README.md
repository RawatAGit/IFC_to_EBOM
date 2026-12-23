# MEP E-BOM AI Takeoff

Turns the MEP model of a building (IFC: ventilation, plumbing, heating) into an **engineering bill of materials
(E-BOM)** in the contractor's own product names, per floor and block, the way an estimator writes it for procurement.

Language-model agents read the model data and decide what each element is called and where it is counted. Python runs
the agents, checks their answers, adds up the lines and writes the Excel workbooks. What an agent cannot settle goes to a
person as a review item, never to a silent default.

> A draft for a person to check, not a finished bill. Verify the lines and the review items before you order from them.

## Python orchestrates, agents interpret

- **Agents interpret.** Each agent explores the data by writing Python in a persistent, sandboxed session, then submits
  rules: which elements a rule covers, their name from your catalogue, their quantity, their block.
- **Python orchestrates.** It applies the rules to every element and checks them: every element has exactly one outcome,
  billed names exist in the catalogue, pieces are whole numbers, metres are not rounded before the join. It then rounds to
  stock lengths and joins the lines.
- **No project words in code.** Names, blocks, rules and conventions come from the project's *pack*.
- **A geometry engine** (`ifc_lca/mep/geometry.py`) measures lengths, sections, ports and joints from the shapes alone, so
  a takeoff does not depend on the property sets being filled in.

```
IFC ─► convert ─► four-table DuckDB + measured facts (geometry, rooms, storeys)
        plan        optional: one agent reads the architectural IFC (levels, what bounds a room)
        location    one agent: which block each element belongs to
        classes     one agent per IFC class: scope, name from the catalogue, quantity
        reconcile   a second look where two classes disagree
        relocate    block moves found by the class agents go into the location rules
        join        Python: lines per block, rounding, review list, Excel workbooks
```

## Quickstart

Linux only: the agents run in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox. Built and tested on
Python 3.14.

```bash
sudo apt install bubblewrap          # or: sudo dnf install bubblewrap
git clone <repository-url> mep-ebom-ai && cd mep-ebom-ai
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env && chmod 600 .env     # then set AZURE_FOUNDRY_BASE_URL and AZURE_FOUNDRY_API_KEY
python tools/bootstrap.py
MEP_FULL_APP=1 streamlit run app/Home.py --server.port 8765     # http://localhost:8765
```

Then, on **New project & run**: name the project, upload the MEP IFC, add your rules in plain language and press **Start
takeoff**. No model or example project is included; use an IFC file you have the right to process. A takeoff makes many
model calls, billed by your provider: the page shows an estimate first.

On Ubuntu 23.10 or newer, `bwrap` may need an AppArmor profile: see [deploy/README.md](deploy/README.md#8-bwrap-and-apparmor).

### From the command line

```bash
export PYTHONPATH=$PWD; set -a; . ./.env; set +a
python tools/pack_tools.py new my_project                     # a pack from the starter
# in ifc_lca/mep/projects/my_project/: write your rules, and set the blocks in template.json
# or add "template_mode: whole_building" (or auto: one section per storey) to project.yaml
mkdir -p data/my_project/model && cp MODEL.ifc data/my_project/model/
python tools/app_run.py my_project --tag run_1                # convert, agents, join
python tools/app_run.py my_project --tag run_1 --stage join   # only join again (no model calls)
python tools/geometry_trial.py MODEL.ifc --name my_project    # try the geometry engine (no model calls)
```

Results are in `runs/mep_harness/<pack>/<tag>/join/`: the workbooks, `building_lines.csv`, `element_blocks.csv` and
`review.json`. Every agent leaves its report, transcript and cost next to them.

## The app

| | started with | pages |
|---|---|---|
| **Tester Mode** (default) | `streamlit run app/Home.py` | Projects, E-BOM, Company settings, Feedback; behind a company login (`tools/logins.py`), and a company sees only its own runs |
| **Full Mode** | `MEP_FULL_APP=1 streamlit run app/Home.py` | New project & run, E-BOM & Results, Interactive Workspace, Company settings, Feedback; **no login**, for your own computer or behind a sign-in |

- **Fix in plain words**: describe what is wrong; the app plans which agents run again, shows the plan and starts a new
  revision. The earlier one is kept.
- **Interactive Workspace**: a chat with the project's data next to the draft E-BOM and a map. It works on a private copy
  until you keep the changes.
- The app uses one provider row, `azure_ds_v4_flash_thinking` (`RUN_ROW` in `app/common.py`).

## Project packs and the starter vocabulary

A pack is a folder `ifc_lca/mep/projects/<pack>/`, copied from `pack_template/`:

| file | what it holds |
|---|---|
| `project.yaml` | model key, inputs, which input wins where two disagree, stock lengths |
| `vocabulary.yaml` | your catalogue: product names with unit, kind and discipline |
| `PROJECT_RULES.md` | the estimator's rules; each top-level bullet is one rule the agents cite |
| `CONVENTIONS.md` | naming and counting conventions of the company |
| `template.json` | floors and blocks; or let the app make them from the storeys or from your description |
| `documents/` | work descriptions and equipment lists as text |

The starter vocabulary is generic: **57 families with 517 product names** in neutral English, after the IFC4 classes and
common EN / ISO size series. Replace it with your own names (CSV or Excel with the columns `name, unit, kind,
discipline`). Two terms you will meet: the unit `kpl` means pieces, and the starter's disciplines are `IV` (ventilation) and
`LVV` (plumbing, heating, fire protection).

Packs, models and runs are ignored by git, because they usually hold company data.

## Models and providers

`ifc_lca/config/providers.yaml` lists the model rows; `EI_PROVIDER` picks one for command-line runs. Endpoints and keys come
from the environment ([.env.example](.env.example)). Rows other than the two Azure ones ask for `ALLOW_PAID_API=1` (or their
own flag), so nothing is billed by accident. What the agents read from your model is sent to the provider you choose:
see [SECURITY.md](SECURITY.md).

## Deploy

[deploy/README.md](deploy/README.md) covers an Azure VM: the setup script, a systemd service, company accounts, HTTPS and
AppArmor.

## Tests

```bash
pytest
```

The suite runs offline: no model calls, no keys, synthetic data. One test needs `bwrap` and a finished run on the machine
and is skipped without them.

## Layout

```
app/              Streamlit front end
ifc_lca/mep/      the takeoff: stages, agent briefs (BRIEF_*.md), geometry, join, packs (projects/)
ifc_lca/scout/    the agent loop, the sandbox and the class kit
ifc_lca/base/     DuckDB access, model transport, providers
ifc_lca/engine/   evidence and rule engine;  ifc_lca/core/  shared models;  ifc_lca/ingest/  IFC conversion
pack_template/    the starter pack
tools/            command-line tools
deploy/           Azure VM kit
```

## Citation

If you use this software in your work, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub shows it
under *Cite this repository*).

## License

[MIT](LICENSE), Copyright (c) 2026 Tampere University.
