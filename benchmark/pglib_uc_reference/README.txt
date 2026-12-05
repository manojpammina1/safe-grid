Pinned upstream benchmark used for SAFE-GRID exploratory scheduling controls.

Source: https://github.com/power-grid-lib/pglib-uc
Commit: 39a7f38cf4703de92f0291f0c873c2e98c789301
Case: RTS-GMLC 2020-01-27 (first case in lexical order, selected before results).
File checksums and exact URLs: source_manifest.json

The model code is MIT licensed and the data are CC BY 4.0. Preserve LICENSE.
The IEEE PES Task Force benchmark derives this instance from RTS-GMLC;
see https://github.com/power-grid-lib/pglib-uc for original authors and references.
The downloaded model and data files in this directory are unmodified.

SAFE-GRID changes are implemented separately in scheduling_control.py:
first24h horizon; BA load-shape scaling; 5% reserve requirement; penalized
load shedding, spill and reserve deficiency; fixed-commitment redispatch.
These are simulation assumptions and are not real BA generating fleets.
