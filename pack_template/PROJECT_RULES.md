# Project rules (written by the estimator)

Project: one paragraph on the building and the model. Deliverable: the engineering bill of materials (E-BOM) for
procurement: for every block of the template, every product line with its quantity, in metres (`m`) for straight
runs and other run-length items, in pieces (`kpl`) for everything else.

Every top-level bullet below is one rule; agents cite it as rules:<n> (counted from the top of the file).

## Disciplines

- Say which disciplines are counted separately and which template each goes to.

## Contract boundaries (what we buy and install on site; everything else is excluded)

- Say which deliveries are not ours (prefabricated modules, shafts, equipment packages) and how the model marks them.

## Principles

- The physical location where an item is installed decides its block, not the system name.

## Parameters (adjustable)

- P1. Duct connectors (predicted): per block and duct size, connectors = straight-duct metres / stick length,
  rounded up, minus the connectors modelled there (at least 0). Bill them as derived lines with this rule as basis.
- P2. Stick length of straight ducts and pipes: 3 m (applied after the agents, project.yaml rounding); insulation
  lines are not rounded.
