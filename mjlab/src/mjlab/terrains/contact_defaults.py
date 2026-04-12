"""Default contact parameters for programmatic terrain geoms.

Matches gswheel ``gs.xml`` floor: condim=3, sliding friction 1.0 (rolling /
torsional 5e-3 / 1e-4), and symmetric contype/conaffinity bitmasks.

**Margin:** MJWarp's ``put_model`` rejects non-zero margin only for collision
pairs where **both** geoms are BOX or MESH (with NATIVECCD / multiccd rules).
Plane and heightfield contacts with robot boxes are outside that check, so we
use a small positive margin on ``mjGEOM_PLANE`` / ``mjGEOM_HFIELD`` to reduce
ground penetration. Box-shaped procedural patches (``make_plane``) keep
margin 0 so robot box feet/body vs terrain box stays MJWarp-legal.
"""

from __future__ import annotations

import mujoco

TERRAIN_GEOM_CONTYPE: int = 1
TERRAIN_GEOM_CONAFFINITY: int = 1
TERRAIN_GEOM_CONDIM: int = 3
# Sliding 1.0 matches MuJoCo geom defaults when friction was omitted in MJCF; 0.6
# (TRON-style) felt noticeably slipperier under GSWheel + MJWarp.
TERRAIN_GEOM_FRICTION: tuple[float, float, float] = (1.0, 0.005, 0.0001)
# Contact pre-thickness for plane/hfield only (see module docstring).
TERRAIN_SOFT_MARGIN: float = 0.002


def apply_terrain_geom_contact(geom: mujoco.MjsGeom) -> None:
  """Set contact fields on a terrain surface geom (plane, box, hfield, etc.)."""
  geom.contype = TERRAIN_GEOM_CONTYPE
  geom.conaffinity = TERRAIN_GEOM_CONAFFINITY
  geom.condim = TERRAIN_GEOM_CONDIM
  gt = int(geom.type)
  if gt in (
    int(mujoco.mjtGeom.mjGEOM_PLANE),
    int(mujoco.mjtGeom.mjGEOM_HFIELD),
  ):
    geom.margin = TERRAIN_SOFT_MARGIN
  else:
    geom.margin = 0.0
  fr = geom.friction.ravel()
  for i, v in enumerate(TERRAIN_GEOM_FRICTION):
    fr[i] = v
