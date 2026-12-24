---
name: locating-tabletop-targets
description: Measure a named object or an open container on a table from the fixed RGB-D cameras alone, by its colours and size, with its box, surface points, neighbours, top and rim height. Use before a pick or a place when no pose is given, again after a failed grasp, and after a release to see where the object ended up.
license: Apache-2.0
compatibility: requires gap>=0.1, numpy, scipy
metadata:
  category: perception
  tags: [rgb-d, point-cloud, segmentation, tabletop, container, yam]
  hub:
    stage: perceive
    embodiments: [yam_captured]
    version: 0.1.0
    tasks: [pick-place]
    provenance:
      authors: [runtime-si]
gap:
  allowed_tools:
    - robot.get_observation
  required_inputs:
    appearance_json: string
  produces_outputs:
    target_obb: OrientedBoundingBox
    points_json: string
    obstacles_json: string
    top_z: float
    low_z: float
    support_z: float
    opening_center: Vec3
    rim_z: float
    place: string
    below_rim: float
    table_json: string
    hidden_fraction: float
    score: float
    reason: string
  exit_conditions:
    located: One segment fits the description, and the outputs measure it.
    ambiguous: A second segment elsewhere fits about as well. The outputs measure the better one and reason names both.
    not_found: No segment fits. reason gives the closest one and what it measures.
  canonical_scripts:
    - locate_target: scripts/locate_target.py
  examples:
    - title: Measure one object from its appearance
      path: examples/canonical_subgraph.json
---

# Locate a tabletop target from RGB-D

The script takes one observation, puts the depth of every fixed camera into
one set of world points, finds the table, and looks for the piece standing on
it that has the target's colours and size. Wrist cameras are skipped. Nothing
comes from the simulator. Lengths are world metres with Z up, rotations wxyz.

## The description

`appearance_json` describes one target:

```json
{"name": "banana", "kind": "object",
 "colors": [{"h": [42, 63], "s": [0.43, 1.0], "v": [0.28, 1.0], "share": 0.98}],
 "size_m": [[0.16, 0.22], [0.06, 0.09], [0.03, 0.05]]}
```

- `colors` are HSV ranges, hue in degrees and wrapping past 360, the rest from
  0 to 1. A range without `h` takes any hue, for black, grey and white.
  `share` is how much of the object the range covers, as a number or as
  `[least, most]` where the sides differ.
- `size_m` holds the ranges of the three side lengths, longest first, so they
  also fit the object lying on another side.
- `kind` is `object` or `container`. A container may add `shape`, `round` or
  `rectangular`, and `height_m`, the range of its rim's height over the table.
- `near: {"x", "y"}` with `radius_m` (0.15) limits the search to one part of
  the table. Leave it out when the object can be anywhere.

`scripts/derive_appearance.py` writes it from one reference observation and a
point on the object. It widens the colours as far as the rest of that scene
allows, and leaves out a colour that the scene mostly has elsewhere when
another one sets the object apart. For something that touches a
similar colour, `--radius` takes what stands within that distance of the point.
Repeat `--frames` and `--at` to give more views of the same object.

One view was enough for the apples, bananas and ring below. A pen that stands
upright shows the cameras only its cap, not its label and pale body, and four
more views of it lying down helped. Simulation, found and placed correctly,
exact depth then station depth:

| pen | one upright view | with four views lying down |
| --- | --- | --- |
| in the bowl, train | 18/20, 18/20 | 20/20, 20/20 |
| in the bowl, holdout | 12/12, 11/12 | 12/12, 12/12 |
| on the table, train | 45/47, 39/47 | 46/47, 45/47 |
| on the table, holdout | 46/46, 36/46 | 46/46, 43/46 |

`eval/looks_one_view.json` holds the descriptions from one view of each scene,
and `eval/looks_pen_five_views.json` the same with the pen's five views.

## The answer

- `target_obb` is the whole object's box, `points_json` up to 400 measured
  points on its visible surface, and `obstacles_json` up to 400 points of
  whatever else stands within 12 cm. `points_json` holds only seen surface.
- `top_z` and `low_z` are the highest and lowest height seen on the target.
  `support_z` is the table under it.
- For a container, `opening_center` is the middle of the opening at `rim_z`,
  and `target_obb` gives the opening's half lengths and heading.
- `hidden_fraction` is how much of the outline, or of the rim, something else
  cuts off. `score` runs from 0 to 1.
- `table_json` is the outline of the table as far as the cameras see it, corners
  `[[x, y], ...]` in world metres.

## Is it in the container?

Give the container's description as `container_json`, and the script finds the
container first. It measures the container's own surface as a profile from the
rim inwards, takes that surface out, and looks for the target in what is left.
So a shadow or the container's rim line does not join the target. `place` then
says where the target lies:

- `in`: its middle is over the opening and at least 5 mm below the rim.
- `rim`: its middle is over the opening but higher, on the rim or on top of
  something else in the container.
- `tilted`: its middle is over the opening and below the rim, but the rim is more
  than 5 degrees off level, so something is jammed under or through the container.
- `beside`: within 3 cm of the container's outside.
- `away`: further off.

`place` is empty when no container was asked for or found. `below_rim` is how
far the target's middle lies below the rim, negative above it. An answer of
`not_found` says nothing about the container's contents: the target may lie
under them.

## How the hidden part is estimated

The cameras look from above and see the top and part of the sides.

- **Height.** An object with nothing beside it stands on the table, so its box
  goes from the table to its measured top. With something beside it that can hold it
  up, and no part seen near the table, it is taken to be as thick as it is wide,
  and to reach at least the lowest point seen.
- **Centre.** Surface points alone lean towards the camera by several
  millimetres. The middle of the object's outline in the image does not, for
  a body with a centre of symmetry. The script puts that middle at half the
  object's height. An object leaning on something gets a sloping middle, and
  keeps the centre of its points along its length. Something tall and slim
  keeps the centre of its points.
- **Length.** When the end of a slim object goes under something higher, its box
  goes on in that direction up to the middle of its known length.
- **Rim.** A circle and a rectangle are fitted to the highest band, from its
  outermost points inwards, so contents of the rim's height and colour do not pull
  it. The floor, the wall and the known size hold a side in place where the band
  is hidden or has no depth.

Pixels without depth beside the target count for its outline when they have its
colour. They are not in `points_json`.

## What was measured

2026-12-23, simulation, descriptions from one view of `train/0`. Holdout starts
were not used for tuning. Station depth is a model of the station's own overhead
camera, with its grain and holes.

On 20 holdout starts each, every scene's own target was located in 20 of 20.
Error of the centre in plan, median and 95th percentile in mm:

| target | exact depth | station depth |
| --- | --- | --- |
| apple | 1.4, 2.0 | 3.6, 4.8 |
| apple, other scene | 1.8, 2.3 | 3.2, 4.8 |
| banana on the table | 1.9, 2.5 | 2.4, 4.4 |
| banana in a bowl | 2.7, 3.3 | 1.0, 1.6 |
| pen, upright | 0.6, 1.1 | 3.2, 3.8 |
| ring | 0.5, 0.8 | 0.8, 1.4 |
| bowls and box | 0.9, 1.2 | 2.0, 2.4 |

The last row is the worst of the six. At the 95th percentile the banana's heading was
within 1 degree. Tops were within 1 mm for the box, the bowls and the banana on
the table, 2 mm for the ring, 3 mm for the apples, 5 mm for the banana in a bowl
and 6 mm for the pen.

With the target dropped into, onto or beside its container, `place` was `in` for
55 of the 59 that truly lay in it with exact depth and 52 of 59 with station
depth. It was never `in` for the other 421: empty container, other things in it,
target on the rim, beside it, on the table or gone. Of the seven misses with
station depth, three had the target's middle less than 8 mm below the rim, two
were not located, one was called `beside`, and for one the bowl was not found.

The rim fit was changed after these holdout runs, for a bowl that was lost when an
apple lay at its wall. On `train` alone, over 687 frames for each depth, the
container was found in 668 before and 687 after with station depth, and in all 687
both times with exact depth. In 120 frames without the container it was found in
none. A box that something under it had tipped over is still up to 30 mm off.

On recorded depth and photos of a real station, with an earlier version and no
ground truth: a pale cup was found in 21 of 23 recordings at a steady spot, a pale
plush toy in 9, and shiny keys could not be used. Colours taken from the simulated
banana and box matched the photos, those of the ring and one apple mostly did
not. Descriptions for a real station need a view from that station. Placement
inside a container was not checked on real images.
