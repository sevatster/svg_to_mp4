# Reference layout, contacts and layered motion

## 1. Match identity, then stage placement

Start with the selected SVG artwork and its independent reference checks. For placement, choose a complete reference with identifiable anchors. Note image version, shot/view, horizon or plan projection, and which elements are fixed or invented. If the intended film has a wider aspect, record whether the edges are extended or the reference is cropped. Prefer reference-like ordering, spacing, size ratios and occlusions of landmarks to exact pixels when adapting the camera or subject pose.

Render a real candidate still; label the same landmarks on both images using each frame's own `[left, top, right, bottom]` normalized bounds, with the origin at upper left. The top-level `version: 1` and `anchors` map are required. A missing subject has only a `reference` box; an added subject has only a `candidate` box. Optionally add named allowed rectangles as `zones` and assign one by name per candidate anchor. `frame_sizes` can verify the inputs' native dimensions. The [complete JSON format](../scripts/layout.py) includes a worked sidecar.

```sh
python paperclip.py layout reference.png candidate.png anchors.json --out layout-round-01
```

`side-by-side.png` shows the marks. `report.json` records center and size deltas, pairwise screen-placement vectors, missing/extra labels, out-of-zone extents and edge warnings. Use new directories and repeat after corrections. All results are screen fractions. They are **not** automated likeness, scene segmentation, or a collision check; camera, aspect, and projection changes affect residuals. Treat the pairwise results as diagnostics rather than a pass score.

For a printed terrain sheet, derive the map from Blender stage units to SVG coordinates, then project footprints to the correct plane and subtract a safety margin from the allowed zones. Use the authored river/road path or an aligned semantic matte instead of just judging colors. In perspective, look from a different viewpoint and check if the bottom edge, support tab, or modeled contact touches its intended surface. Verify the widest footprint or swept envelope across poses (including moving doors, wings, props near banks and crossing edges). Keep an exception list for intentionally floating or partly occluded landmarks.

## 2. Make the set move in layers

For each shot, use motion motivated by the actual set: one foreground action, a separate moving mechanism or flexing paper part, slower motion in another depth layer, and small airborne or surface detail. A water scene can pair a rotating millwheel with downstream paper glints and canopy sway; a courtyard can pair flags and birds with slower cloud cards; an encounter can pair staged action with idle breathing, wings settling, and wind at depth. Test the camera locked for a beat when pan or dolly obscures whether parts actually move. Offset phases and speeds, limit particles near identity marks, and keep a quiet spatial region in dense scenes.

Cards are bottom-centered by default. For an off-center hinge, measure its local pivot from the **prepared mesh**, not the untrimmed SVG. The pure-Python helper `motion.pinned_pose(anchor, pivot, rotation)` returns the compensated origin and Blender XYZ Euler degrees for an ordinary manifest keyframe. A stationary anchor makes a rotor turn in place; an anchor moving with the body makes an attached wing follow it. Sample across the timeline (or at each exposed frame for stop motion), use unwrapped angles, and check intermediate pin drift when using sparse keys. Do not rotate a wheel around its bottom tip or a wing around the corner of its print rectangle.

### Double-check moving neighbors

Use the [clearance sidecar schema](../scripts/clearance.py) to name actual mesh objects, their shot intervals, and a small physical spacing goal where needed. For example, audit adjacent cloth cards and each flag against the yard, not just one flag against another at the hero pose.

```sh
python paperclip.py clearance scene.blend pairs.json --out overlap-round-01 --dense --include-unexposed
```

1. **Physical check:** Sweep evaluated world-space mesh surfaces across the move and pauses. Review intersection/contact and near-miss frames. Move or shorten the part, change its pivot or swing, or stagger timing without eliminating animation. Use a grazing or side view to confirm attachment and depth. `--include-unexposed` disregards exposure stride (e.g. an on-twos timeline) and interprets seconds as timeline time. The CLI samples integer frames; inspect subframes at fast arcs where relevant. It does not certify solid containment or continuous motion, and uses the active viewport dependency graph rather than render-only geometry.
2. **Screen check:** Inspect actual-camera projected intersections reported by the tool (triangle mode is the default) and then actual frames at each relevant flagged beat and distinct pose. Clean depth separation can still hide a neighboring flag, landmark or ink symbol in projection; matching screen shapes does not imply physical contact. For critical printed marks, check the visible print region explicitly because the ink is not an independent mesh. Record intentional overlap (e.g. pole against its own cloth, background tent visible behind foreground flags). Disable only the inapplicable check per pair. Repeat both checks after fixes and compare the same beats before and after.

## 3. Verify lighting by shot

For high oblique or overhead sets, start with a low lateral area key that produces a visible soft penumbra, a dimmer broad fill, and enough rim or local bounce to read the brown core and liner. Compare one matched frame under the stock look and your new setup. Observe the shaded side of a freestanding prop, the separation where two papers meet, and clean unshadowed ink. Fix geometry and ratios before buying more samples. In an upright shot, a larger key can be gentler without flattening the whole image. Optional Cycles contact occlusion is a short-range finishing accent, not a substitute for direct shadows or diffuse bounce.

On large blank surfaces, gently vary the stock at a larger scale than the existing paper fibers. Use `board_finish` selectively, compare on/off at identical lighting and framing, and check that the texture stays attached as the prop moves. Let the texture recede on broad sky behind fine silhouettes. Leave sharp artwork, small text and critical marks clean.
