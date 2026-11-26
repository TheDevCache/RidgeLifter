# Dune prototypes (2026-10-05, Opus): reference for `5u-terrain-v6.1-dunes.md`

Throwaway research code, written in the cloud workspace while designing v6.1 dunes. **Not engine code:** fixed 3 km test grids, no metres-based settings, no caching, no tests. Read it for the method; build the real thing in `ridgelifter/` per the spec.

Run any script from this folder with plain Python (numpy, scipy, matplotlib). Each writes a PNG next to itself.

| File | What it shows | Keep / avoid |
|---|---|---|
| `proto_crest_profile.py` | The crest profile: a traced polyline (Catmull-Rom smoothed, tangents smoothed) sheds a slip face downwind (32°) and a gentle windward back (11°) up-wind, measured **exactly** from the line (KD-tree to densified points). Crests along the wind get two steep sides. End caps fall along the line. Crests combine by max; windward backs smoothed, slip faces kept sharp; talus limiter. | **Keep**: this is the 5u §3.3 profile. |
| `proto_a_traced.py` | Prototype A: 8 hand-traced crests (sinuous ridges, crescents with horns). `dunes_A_traced.png`. | Shows tracing works. |
| `proto_b_generated.py` | Prototype B: crest lines generated from the wind and distance to the shore (contours of a warped phase field, broken by a gap noise, short crests bent downwind into crescents, height capped by length / 7). `dunes_B_generated.png`. | **Keep** the generator idea (5u §3.5). Crests are not yet linked. |
| `proto_c_sandbody.py`, `proto_c_run.py` | Prototype C: one sand body over a test terrain (rising coast, rocky hill, rock to the east), thin over high ground, with a linked crest network (edges of a stretched, warped Voronoi pattern) and bowls between crests. `dunes_C_sandsea*.png`. | **Keep** the sand body (5u §3.2) and the linked-network idea. **Avoid** its `propagate()`: an 8/16-direction chamfer that leaves hatched fans and flat facets. Use the exact profile instead. |
| `proto_sim_werner.py`, `proto_sim_run.py`, `proto_sim_render.py` | A Werner-style slab simulation (wind moves slabs, 15° shadow zone, 33° avalanching), with beach feed or periodic edges. `dune_sim_*.png`. ~11 min for 40,000 steps on a 2-core box. | **Reference only.** Shows linked crests with Y-junctions emerge, fields coarsen with time, a foredune forms behind a beach, sand banks against obstacles and leaves their lee bare. Its windward slopes (~30°) and grid-aligned faces are artefacts of the coarse grid: don't take proportions from it. |

Gotcha: the beach feed in the simulation must stay below its transport capacity (about `frac x hop length / (1 - p)` slabs per row per step), or the feed piles into a wall at the upwind edge.
