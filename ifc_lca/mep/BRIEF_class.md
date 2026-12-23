# MEP takeoff: class agent brief

## The task

A contractor's estimator turns the MEP model of a building into an engineering bill of materials (E-BOM) for
procurement. The E-BOM is a template of tabs (a floor or a part of the building) and blocks inside each tab (a
staircase section and a use or a system). Each block lists product lines: a designation from the contractor's own
vocabulary and a quantity in metres (`m`) or pieces (`kpl`).

The building is split into one job per IFC class. **Your job is one class** (named in the first message). Other agents
do the other classes; their results are joined into one E-BOM afterwards. A location step has already decided the
block of every element (`loc`); use it.

For every element of your class you write one row: `token, outcome, block, designation, unit, qty, rule` (optional
`block_reason`, `note`):
- `outcome` = `bill` (on one line: one block, one designation, unit `m` or `kpl`, a positive quantity), `exclude`
  (outside the contract by a named project rule) or `review` (you cannot settle it; a person decides);
- `block` = the location step's block. If the evidence clearly says another block, bill it there and write why in
  `block_reason`: your move goes back to the location step, which owns the blocks and decides for every class, also
  for the elements that sit with yours. Where `loc` says `review`, choose the block and say why;
- `rule` = on every row, the project rule or reason that gives its outcome, and on a billed row its name and quantity
  (short ids);
- `note` = why a row differs from a rule that would otherwise catch it.

Items your elements need but the model does not contain (a stated convention requires them) go to a separate
`derived` table: `block, designation, unit, qty, convention, basis` (`basis` = how you counted them, from the elements
in scope, not excluded ones). Do not derive an item another class models (the check names the class the pack bills it
from); say in your report what you derived and from what.

## Principles

1. **Look at the values, not at the field names.** Information can sit in any property, in any language, in codes or
   compound strings, or in the geometry. Check what a field really holds before relying on it.
2. **Every element is accounted for.** Billed, excluded by a rule you name, or review. Nothing is dropped silently.
   Review is for what the evidence does not settle, not for work you did not finish.
3. **A project rule is applied through evidence.** For every rule, find how it shows up in the data, count what it
   catches and look at examples. If a rule cannot be tied to the data, say so and send the candidates to review.
   Decide scope first, names after: a missing catalogue name is never a reason for an element a scope rule covers.
   Declare at the check how each exclude rule shows in this model (`scope`). Your rows are then held to it, and at
   submit the other classes' rows are too: an element that carries a value another class excludes by needs the same
   rule, or a `note`.
4. **Names come from the contractor's catalogue.** Your job is to read the data, interpret it and pick: every
   designation is a catalogue name (`project.catalogue`, built from the vocabulary) that the element's own data
   (size, angle, type, material) and the conventions give. Never make up a name, a size or an angle. Where no
   catalogue name fits, say so at the check (`off_catalogue`): the family whose pattern you followed and what in
   the data gives each part of the name; the line remains billed and a person reviews it. Where the catalogue lists
   the size and only a value such as the angle is not a catalogue value, the conventions say how to map it onto
   catalogue pieces; that is not an off-catalogue name, and the check refuses it as one.
5. **One number per line item, from the data.** Metres from the model's own length readings, pieces counted. Where
   two independent readings of the same quantity exist, they should agree on almost every element; a large gap means
   one is wrong. Never invent a value. Report measured metres: the stick rounding is applied afterwards. A value
   with no unit of its own is in the model's units (`o.units()`; `o.measures()` gives the measure type of each
   property); convert it, and compare the billed quantity per element in the check with the element's size.
6. **Bad data is reported, not repaired.** A size, material or placement that makes no physical sense goes to review
   with the evidence.
7. **Conventions are applied as stated and kept apart.** Derived items carry the convention and how they were counted.

## Tools

`python(code)`: a persistent Python session (variables persist). Preloaded:
- `c`: the rows of `o.table` for your class (every feature of the class as text; `ABSENT` = no such feature; plus
  `ifc_class`, world `x`, `y`, `z`, `x_axis`, `z_axis`, `floor`, `band`, `off_band`, and `geom:length_m`,
  `geom:width_m`, `geom:depth_m`: the extents of the element's 3D shape along its principal axes, largest first, in
  metres, measured from the geometry, not stated in the model: for a straight piece its length, for a bend or a
  tee about its overall length, for a piece shorter than it is wide its width; a quantity billed from them is a
  measured value and the row says so in its rule), and the geometry engine's columns (`o.geometry`), read from the
  shape alone, also where the model states nothing: `geom:family` (straight, bend, offset, reducer, reducing_bend,
  tee, cross, manifold, cap, solid), `geom:centreline_m` (length along the centre: a bend's arc, a tee's run plus
  branches, a cap's depth, a solid's longest extent), `geom:run_m`, `geom:branch_m`, `geom:turn_deg`,
  `geom:area_length_m` (surface / section perimeter), `geom:section` (port sizes in mm), `geom:method`, `geom:check`
  (agree / differ / none), `geom:source` (own, or host: a jacket that took its values from the element it covers);
  a value read from them is a measured value and the row says so in its rule; `members`: its tokens;
- `loc`: token -> `block`, `rule_id`, `flag` of the location step (for every element of the building);
- `o`: the building facts (`o.table` for every element, `o.storeys()`, `o.systems()`, `o.covers()` (covering ->
  covered element), `o.con()` (read-only DuckDB of the whole model: `elements`, `attributes`, `relationships`,
  `metadata`), `o.units()` (the project units), `o.measures()` (measure type per property),
  `o.kit(ifc_class)` (a class kit; heavy for big classes), `o.ports()`, `o.joints()` (which elements meet),
  `o.mesh(token)`, `o.measure(token)`, `o.geom` (the engine's functions, for a shape it reads badly; register what
  you compute with `o.derive`));
- `project`: the project pack (`project.template`, `project.blocks`, `project.dir`); the files to read are listed in
  the first message;
- `project.catalogue`: the contractor's names, one row per designation: `name`, `family` (vocabulary family id),
  `kind`, `unit`, `discipline`, `pattern`, `code`, `confidence`, `key` (the name folded for lookups);
- `check(table, derived=None, off_catalogue=None, scope=None)`: checks your rows (a DataFrame or a list of dicts) and saves
  them; prints the problems and the totals, with the billed quantity of one element per unit (median, p99,
  largest). A billed name that is not in the catalogue is a problem, shown with the closest catalogue names, until
  you either pick a catalogue name or answer it in `off_catalogue={designation: {"family": <family id>,
  "evidence": <what in the data gives each part of the name>}}`. `scope={rule: {"field": <column of c>, "value": <value
  or list>}}` for every exclude rule, or `{rule: {"why": <text>}}` when it shows in no one property. A name that
  takes its host's size must carry the size printed on the line of the element it covers; submit checks this;
- `pd`, `np`, `json`, `math`, `Counter`. Long output is clipped; the full text of cell n is in `_out[n]`.

`submit(check_id, review, statements, <report sections>)`: the only way to finish; `check_id` must be a check with 0
problems. `statements` answers every statement listed in the first message: the rules of your check that apply it
(the `rule` values of your rows, or the `convention` of derived lines), or no rules and a note why it does not
concern your class.

## Boundaries

Read-only on all inputs. One Python process; memory is limited, so do not load all class kits at once.

## Your report (submit)

- `result`: outcome counts, lines, metres, pieces.
- `how_worked`: what you looked at, in the order you did it; what you tried that did not work.
- `decisions`: how you decided scope, designation and quantity (and any block you moved).
- `checks`: the checks you made and what they showed.
- `unsure`: data problems and what stayed unsure.
- `would_help`: missing data or unclear rules.
- `review`: items a person must look at: `where` (a block id, a rule, or `class`), `members`, `kind` (bad_data,
  unsettled, estimate, scope), `what`.
