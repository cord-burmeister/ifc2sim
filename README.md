# IFC to Gazebo Converter

Create a Gazebo static world from an IFC model:

```bash
python3 convert_ifc_to_gazebo.py
```

The defaults are:

- IFC input: `samples/willow-garage.ifc`
- ROS package output: `x3plus_ws\src\willowgarage_maps\willowgarage_maps`
- Level of detail: `WallsOnly`
- Material mode: `TX` (embedded IFC textures)

The output uses a Gazebo model layout below the ROS package directory:

- `worlds/<model_name>.world`
- `worlds/<model_name>_storey_<storey_id>.world` for each IFC storey
- `worlds/<model_name>_site_<site_id>.world` for each IFC site
- `worlds/<model_name>_scopes.json` mapping generated site/storey worlds to IFC names and IDs
- `maps/<model_name>.pgm` and `maps/<model_name>.yaml` Nav2 occupancy grid for the full project world
- `maps/<model_name>_storey_<storey_id>.pgm` and `.yaml` Nav2 occupancy grids per IFC storey
- `maps/<model_name>_site_<site_id>.pgm` and `.yaml` Nav2 occupancy grids per IFC site
- `models/<model_name>_walls/model.sdf`
- `models/<model_name>_walls/model.config`
- `models/<model_name>_walls/meshes/<mesh_name>.obj` for collision geometry
- `models/<model_name>_walls/meshes/<mesh_name>.glb` for self-contained visual geometry
- `models/<model_name>_slabs/model.sdf` and `model.config` for converted IFC slabs
- `models/<model_name>_slabs/meshes/<mesh_name>.obj` and `.glb` for slab collision and visual geometry
- `models/<model_name>_windows/model.sdf` and `model.config` for converted IFC windows
- `models/<model_name>_windows/meshes/<mesh_name>.obj` and `.glb` for window collision and visual geometry
- `models/<model_name>_door_*/model.sdf` and `model.config` for each IFC door instance (when doors are enabled)
- `models/<model_name>_door_*/meshes/frame.*` and `leaf.*` for each door instance's frame/leaf collision and visual geometry
- `models/<model_name>_storey_*/model.sdf` and `model.config` with merged structure geometry per storey
- `models/<model_name>_site_*/model.sdf` and `model.config` with merged structure geometry per site

The model uses the relative URI `meshes/<mesh_name>.obj` for collision geometry and
`meshes/<mesh_name>.glb` for visual geometry. The GLB embeds positions, normals,
indices, and material definitions without an external `.bin` resource.
IFC rendering properties are also imported where available: surface colors,
transparency, roughness, reflectance, and blob or local image textures. Texture
images are embedded into the GLB, and wall UV coordinates are generated for them.
UV coordinates are projected per face using metre coordinates and the material's
IFC `textureSize` / texture-transform scale, so textures repeat at their intended
physical size instead of being stretched once across the whole building.

For visual rendering, the converter evaluates wall materials (including
`IfcMaterialLayerSet` / `IfcMaterialLayer` associations from wall types) and writes
separate glTF submeshes per resolved wall material so Gazebo can render different
wall material colors. Generated wall geometry material IDs are used first, because
they preserve the IFC exporter’s correct inside/outside layer orientation. The
wall thickness and `IfcMaterialLayerSetUsage.LayerSetDirection` / `DirectionSense`
are retained as a fallback for geometries that do not expose material IDs.

The generated world also includes a Gazebo `GridConfig` plugin sized from the IFC
wall bounding box. The grid cell length, horizontal and vertical cell counts, and
grid position are derived automatically. Storey/site world files include metadata
comments with their IFC site/storey names and IDs. Grouped IFC members (for
example grouped doors and windows) are traversed when determining site/storey
ownership for scoped exports.

Options can also be supplied positionally or by name:

```bash
python3 convert_ifc_to_gazebo.py -i samples/willow-garage.ifc \
  -o x3plus_ws/src/willowgarage_maps/willowgarage_maps \
  --level-of-detail WallsOnly \
  --material-mode TX
```

Nav2 occupancy map generation is enabled by default and can be tuned with:

- `--nav2-map-resolution` (metres/pixel, default `0.05`)
- `--nav2-map-padding` (metres around geometry, default `0.5`)
- `--nav2-floor-clearance` (metres above local floor ignored for occupancy, default `0.05`; useful to ignore door thresholds)
- `--nav2-scan-height` (metres above local floor used as lidar sampling plane, default `0.2`; useful to keep door openings free when only lintels are above scan height)
- `--nav2-fill-wall-areas` (optional: fill enclosed wall-cross-section regions; disabled by default)
- `--no-nav2-maps` to disable map generation

Material mode is included in generated output names in addition to the level of
detail:

- `TX`: embed IFC textures into GLB materials
- `CO`: use IFC material colors and omit embedded texture images

For example:

```bash
python3 convert_ifc_to_gazebo.py -l WallsAndOpenDoors --material-mode CO
```

This produces names such as
`willow-garage_WallsAndOpenDoors_CO`.

To include IFC doors as reusable Gazebo models:

```bash
python3 convert_ifc_to_gazebo.py -i samples/willow-garage.ifc \
  -o x3plus_ws/src/willowgarage_maps/willowgarage_maps \
  --open-doors --door-angle 90
```

`--include-doors` exports one SDF model per `IfcDoor` instance with:

- a `frame_link` (visual + collision)
- a `leaf_link` (visual + collision)
- a `hinge_joint` between frame and leaf

`WallsAndDoors` exports dynamic door models whose frame is fixed to the world
and whose hinge joints can be controlled. `WallsAndOpenDoors` exports static
door models with the leaf geometry pre-positioned at the open angle and fixed
joints, so the door state cannot be changed at runtime.

Door leaf materials such as handles and hardware are assigned to `leaf_link`.
Separate hardware elements are also added when IFC aggregation, nesting, or
element-connection relationships associate them with the door. In open-door
mode, this attached geometry is pre-positioned and fixed with the leaf.

Hinge placement accounts for left/right IFC definitions and reflected door
transformations. When hinge material geometry is available, its position is
used to anchor the revolute joint; otherwise the detected leaf edge is used.

Double doors are split into independent leaf links and hinge joints. IFC panel
operations are used to determine each leaf's hinge side; per-panel `angle`,
`openingAngle`, or `swingAngle` properties are respected. If those properties
are absent, both leaves use the configured open angle and hinge at opposite
outside edges. Leaf faces are separated into dominant connected components, so
small fixed meeting components between the panes remain with the frame. Only
recognized hardware components are attached to their nearest leaf.
For glass doors, glass submeshes are treated as part of the rotating leaf set,
and two-leaf doors fall back to an axis-based face rebalance when component
clustering is heavily skewed.
When available, native IFC `IfcDoorPanelProperties` from the door type are used
first to derive panel side and operation semantics before JSON-style panel
metadata is considered.
Lapin-style 3D door states are respected in `WallsAndDoors`: `Open in 3D` uses
the resolved opening angle, while `Closed in 3D` and `Default` force a 0° leaf
rotation.

`--open-doors` (and `WallsAndOpenDoors`) creates a static open-door model.
Each leaf/hardware mesh is pre-positioned using the IFC panel angle (or 90°
when the panel does not define an angle) and is fixed to the frame. In this
mode, door state flags such as `Closed in 3D`/`Default` are ignored so every
door leaf is exported in the open state; doors already marked `Open in 3D` keep
their IFC-open geometry and are not rotated a second time. Opening rotation is
calculated in the door instance's own XY plane, so rotated IFC door instances
remain aligned with their wall and opening direction. The state cannot be
changed at runtime.
Sliding doors are opened by lateral translation (sideways) instead of rotation.

Prepare environment 

On modern Ubuntu versions, installing Python packages directly into the system environment is restricted.

Navigate to your project directory containing requirements.txt, then run:

```bash
# Create a virtual environment
python3 -m venv .venv
 
# Activate it
source .venv/bin/activate
 
# Install dependencies
python3 -m pip install -r requirements.txt
```

