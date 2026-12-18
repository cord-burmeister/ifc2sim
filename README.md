# IFC to Gazebo Converter

Create a Gazebo static world from an IFC model:

```bash
python3 convert_ifc_to_gazebo.py
```

The defaults are:

- IFC input: `samples/willow-garage.ifc`
- ROS package output: `x3plus_ws\src\willowgarage_maps\willowgarage_maps`
- Level of detail: `WallsOnly`

The output uses a Gazebo model layout below the ROS package directory:

- `worlds/<model_name>.world`
- `models/<model_name>/model.sdf`
- `models/<model_name>/model.config`
- `models/<model_name>/meshes/<mesh_name>.obj` for collision geometry
- `models/<model_name>/meshes/<mesh_name>.glb` for self-contained visual geometry

The model uses the relative URI `meshes/<mesh_name>.obj` for collision geometry and
`meshes/<mesh_name>.glb` for visual geometry. The GLB embeds positions, normals,
indices, and material definitions without an external `.bin` resource.
IFC rendering properties are also imported where available: surface colors,
transparency, roughness, reflectance, and blob or local image textures. Texture
images are embedded into the GLB, and wall UV coordinates are generated for them.

For visual rendering, the converter evaluates wall materials (including
`IfcMaterialLayerSet` / `IfcMaterialLayer` associations from wall types) and writes
separate glTF submeshes per resolved wall material so Gazebo can render different
wall material colors. Generated wall geometry material IDs are used first, because
they preserve the IFC exporter’s correct inside/outside layer orientation. The
wall thickness and `IfcMaterialLayerSetUsage.LayerSetDirection` / `DirectionSense`
are retained as a fallback for geometries that do not expose material IDs.

The generated world also includes a Gazebo `GridConfig` plugin sized from the IFC
wall bounding box. The grid cell length, horizontal and vertical cell counts, and
grid position are derived automatically.

Options can also be supplied positionally or by name:

```bash
python3 convert_ifc_to_gazebo.py -i samples/willow-garage.ifc \
  -o x3plus_ws/src/willowgarage_maps/willowgarage_maps \
  --level-of-detail WallsOnly
```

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

