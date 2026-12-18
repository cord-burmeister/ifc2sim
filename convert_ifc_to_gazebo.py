#!/usr/bin/python3
"""Convert an IFC building model to a Gazebo world containing walls only."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import math
import re
import struct
import sys
from urllib.parse import unquote, urlparse
from pathlib import Path
from typing import Iterable


DEFAULT_IFC = "samples/willow-garage.ifc"
DEFAULT_OUTPUT_PACKAGE = r"\home\marvin\x3plus_ws\src\willowgarage_maps\willowgarage_maps"


class ConversionError(RuntimeError):
    """An expected, user-actionable conversion failure."""


DEFAULT_WALL_COLOR = (0.7, 0.7, 0.7, 1.0)
MATERIAL_APPEARANCE_PRESETS: tuple[tuple[str, tuple[float, float, float, float], float, float], ...] = (
    ("concrete", (0.64, 0.64, 0.64, 1.0), 0.9, 0.0),
    ("cement", (0.64, 0.64, 0.64, 1.0), 0.9, 0.0),
    ("brick", (0.68, 0.36, 0.27, 1.0), 0.85, 0.0),
    ("clay", (0.68, 0.36, 0.27, 1.0), 0.85, 0.0),
    ("wood", (0.61, 0.47, 0.31, 1.0), 0.75, 0.0),
    ("timber", (0.61, 0.47, 0.31, 1.0), 0.75, 0.0),
    ("glass", (0.75, 0.85, 0.94, 0.65), 0.05, 0.0),
    ("steel", (0.58, 0.61, 0.64, 1.0), 0.3, 0.85),
    ("metal", (0.58, 0.61, 0.64, 1.0), 0.3, 0.85),
    ("gypsum", (0.9, 0.9, 0.85, 1.0), 0.9, 0.0),
    ("plaster", (0.9, 0.9, 0.85, 1.0), 0.9, 0.0),
    ("insulation", (0.97, 0.91, 0.56, 1.0), 0.8, 0.0),
)


def xml_escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def normalize_output_path(value: str) -> Path:
    # Accept Windows-style package paths even when the converter runs on Linux.
    return Path(value.replace("\\", "/"))


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    return value or "ifc_model"


def get_unit_scale(ifc_file) -> float:
    """Return the factor needed to convert IFC coordinates to metres."""
    try:
        from ifcopenshell.util import unit

        scale = unit.calculate_unit_scale(ifc_file)
        if scale and scale > 0:
            return float(scale)
    except (AttributeError, ImportError, TypeError, ValueError):
        pass

    # IFC project lengths are commonly millimetres.
    return 0.001


def _matrix_transform(matrix, x: float, y: float, z: float) -> tuple[float, float, float]:
    try:
        values = matrix(x, y, z)
        if values is not None:
            return float(values[0]), float(values[1]), float(values[2])
    except (TypeError, AttributeError):
        pass

    try:
        values = matrix @ (x, y, z, 1.0)
        return float(values[0]), float(values[1]), float(values[2])
    except (TypeError, ValueError):
        return x, y, z


def collect_walls(ifc_file) -> list[object]:
    wall_types = ("IfcWall", "IfcWallStandardCase")
    walls: list[object] = []
    seen_ids: set[int] = set()
    for wall_type in wall_types:
        for wall in ifc_file.by_type(wall_type):
            if id(wall) not in seen_ids:
                seen_ids.add(id(wall))
                walls.append(wall)
    return walls


def _iter_material_associations(entity) -> Iterable[object]:
    for association in getattr(entity, "HasAssociations", ()) or ():
        if association is None:
            continue
        is_a = getattr(association, "is_a", None)
        if callable(is_a) and association.is_a("IfcRelAssociatesMaterial"):
            material = getattr(association, "RelatingMaterial", None)
            if material is not None:
                yield material


def _iter_wall_types(wall) -> Iterable[object]:
    for relation in getattr(wall, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            yield relating_type

    for relation in getattr(wall, "IsDefinedBy", ()) or ():
        is_a = getattr(relation, "is_a", None)
        if callable(is_a) and relation.is_a("IfcRelDefinesByType"):
            relating_type = getattr(relation, "RelatingType", None)
            if relating_type is not None:
                yield relating_type


def _extract_weighted_materials(material, seen: set[int] | None = None) -> list[tuple[str, float]]:
    if material is None:
        return []

    if seen is None:
        seen = set()

    material_id = id(material)
    if material_id in seen:
        return []
    seen.add(material_id)

    is_a = getattr(material, "is_a", None)
    type_name = is_a() if callable(is_a) else ""

    if type_name == "IfcMaterial":
        name = (getattr(material, "Name", "") or "").strip()
        return [(name, 1.0)] if name else []

    if type_name == "IfcMaterialLayer":
        layer_material = getattr(material, "Material", None)
        thickness = float(getattr(material, "LayerThickness", 0.0) or 0.0)
        base_weight = thickness if thickness > 0 else 1.0
        weighted: list[tuple[str, float]] = []
        for name, weight in _extract_weighted_materials(layer_material, seen):
            weighted.append((name, weight * base_weight))
        return weighted

    if type_name == "IfcMaterialLayerSet":
        weighted: list[tuple[str, float]] = []
        for layer in getattr(material, "MaterialLayers", ()) or ():
            weighted.extend(_extract_weighted_materials(layer, seen))
        return weighted

    if type_name == "IfcMaterialLayerSetUsage":
        return _extract_weighted_materials(getattr(material, "ForLayerSet", None), seen)

    if type_name == "IfcMaterialList":
        weighted: list[tuple[str, float]] = []
        for list_item in getattr(material, "Materials", ()) or ():
            weighted.extend(_extract_weighted_materials(list_item, seen))
        return weighted

    if type_name == "IfcMaterialConstituentSet":
        weighted: list[tuple[str, float]] = []
        for constituent in getattr(material, "MaterialConstituents", ()) or ():
            weighted.extend(_extract_weighted_materials(constituent, seen))
        return weighted

    if type_name == "IfcMaterialConstituent":
        return _extract_weighted_materials(getattr(material, "Material", None), seen)

    if type_name == "IfcMaterialProfileSet":
        weighted: list[tuple[str, float]] = []
        for profile in getattr(material, "MaterialProfiles", ()) or ():
            weighted.extend(_extract_weighted_materials(profile, seen))
        return weighted

    if type_name == "IfcMaterialProfileSetUsage":
        return _extract_weighted_materials(getattr(material, "ForProfileSet", None), seen)

    if type_name == "IfcMaterialProfile":
        return _extract_weighted_materials(getattr(material, "Material", None), seen)

    return []


def _extract_material_layers(material) -> tuple[list[tuple[str, float]], int | None, bool]:
    if material is None:
        return [], None, False

    is_a = getattr(material, "is_a", None)
    type_name = is_a() if callable(is_a) else ""

    if type_name == "IfcMaterialLayerSetUsage":
        layers, _, _ = _extract_material_layers(getattr(material, "ForLayerSet", None))
        direction = (getattr(material, "LayerSetDirection", "") or "").upper()
        axis_index = {"AXIS1": 0, "AXIS2": 1, "AXIS3": 2}.get(direction, 1)
        return layers, axis_index, True

    if type_name == "IfcMaterialLayerSet":
        layers: list[tuple[str, float]] = []
        for layer in getattr(material, "MaterialLayers", ()) or ():
            layer_material = getattr(layer, "Material", None)
            layer_name = (getattr(layer_material, "Name", "") or "").strip() if layer_material is not None else ""
            if not layer_name:
                layer_name = (getattr(layer, "Name", "") or "").strip()
            thickness = float(getattr(layer, "LayerThickness", 0.0) or 0.0)
            if layer_name:
                layers.append((layer_name, thickness))
        return layers, None, False

    if type_name == "IfcMaterialLayer":
        layer_material = getattr(material, "Material", None)
        layer_name = (getattr(layer_material, "Name", "") or "").strip() if layer_material is not None else ""
        if not layer_name:
            layer_name = (getattr(material, "Name", "") or "").strip()
        thickness = float(getattr(material, "LayerThickness", 0.0) or 0.0)
        if not layer_name:
                return [], None, False
        return [(layer_name, thickness)], None, False

    return [], None, False


def resolve_wall_weighted_materials(wall) -> list[tuple[str, float]]:
    weighted_materials: list[tuple[str, float]] = []

    for material in _iter_material_associations(wall):
        weighted_materials.extend(_extract_weighted_materials(material))

    if not weighted_materials:
        for wall_type in _iter_wall_types(wall):
            for material in _iter_material_associations(wall_type):
                weighted_materials.extend(_extract_weighted_materials(material))

    return weighted_materials


def resolve_wall_material_layers(wall) -> tuple[list[tuple[str, float]], int]:
    for material in _iter_material_associations(wall):
        layers, axis_index, from_usage = _extract_material_layers(material)
        if layers:
            return layers, axis_index if axis_index is not None else 1
        if from_usage:
            return [], 1

    for wall_type in _iter_wall_types(wall):
        for material in _iter_material_associations(wall_type):
            layers, axis_index, from_usage = _extract_material_layers(material)
            if layers:
                return layers, axis_index if axis_index is not None else 1
            if from_usage:
                return [], 1

    return [], 1


def determine_dominant_material(weighted_materials: Iterable[tuple[str, float]]) -> str | None:
    weighted_counts: Counter[str] = Counter()
    for name, weight in weighted_materials:
        normalized = name.strip()
        if normalized:
            weighted_counts[normalized] += max(weight, 0.01)
    if not weighted_counts:
        return None
    return weighted_counts.most_common(1)[0][0]


def _geometry_material_names(geometry) -> dict[int, str]:
    names: dict[int, str] = {}
    materials = getattr(geometry, "materials", ()) or ()
    for material_id, style in enumerate(materials):
        instance = getattr(style, "instance", None)
        name = (getattr(instance, "Name", "") or "").strip() if instance is not None else ""
        if not name:
            name = (getattr(style, "name", "") or "").strip()
            name = re.sub(r"^IfcSurfaceStyle(?:Rendering|Shading)-\d+$", "", name).strip()
        if name:
            names[material_id] = name
    return names


def _classify_faces_by_material_layers(
    raw_vertices: list[float],
    raw_faces: list[int],
    material_layers: list[tuple[str, float]],
    axis_index: int,
) -> list[str] | None:
    if len(material_layers) < 2:
        return None

    if axis_index not in (0, 1, 2):
        return None

    coordinates = [float(raw_vertices[index + axis_index]) for index in range(0, len(raw_vertices), 3)]
    if not coordinates:
        return None
    min_coordinate = min(coordinates)
    max_coordinate = max(coordinates)
    total_span = max_coordinate - min_coordinate
    if total_span <= 1e-9:
        return None

    thickness_values = [max(float(thickness), 0.0) for _, thickness in material_layers]
    thickness_sum = sum(thickness_values)
    if thickness_sum <= 1e-9:
        return None

    boundaries: list[float] = []
    cumulative = min_coordinate
    for thickness in thickness_values:
        cumulative += total_span * (thickness / thickness_sum)
        boundaries.append(cumulative)
    boundaries[-1] = max_coordinate

    per_face_materials: list[str] = []
    for index in range(0, len(raw_faces), 3):
        a = int(raw_faces[index])
        b = int(raw_faces[index + 1])
        c = int(raw_faces[index + 2])
        a_value = float(raw_vertices[a * 3 + axis_index])
        b_value = float(raw_vertices[b * 3 + axis_index])
        c_value = float(raw_vertices[c * 3 + axis_index])
        centroid_coordinate = (a_value + b_value + c_value) / 3.0
        layer_index = 0
        while layer_index < len(boundaries) - 1 and centroid_coordinate > boundaries[layer_index]:
            layer_index += 1
        per_face_materials.append(material_layers[layer_index][0])

    return per_face_materials


def material_appearance(material_name: str | None) -> tuple[str, tuple[float, float, float, float], float, float]:
    if not material_name:
        return "IFC walls", DEFAULT_WALL_COLOR, 0.8, 0.0

    lower_name = material_name.lower()
    for key, color, roughness, metallic in MATERIAL_APPEARANCE_PRESETS:
        if key in lower_name:
            return material_name, color, roughness, metallic

    return material_name, DEFAULT_WALL_COLOR, 0.8, 0.0


def _surface_colour_values(colour) -> tuple[float, float, float] | None:
    if colour is None:
        return None
    try:
        return (
            float(colour.Red),
            float(colour.Green),
            float(colour.Blue),
        )
    except (AttributeError, TypeError, ValueError):
        return None


def _resolve_texture_source(texture, ifc_path: Path) -> tuple[bytes, str] | None:
    is_a = getattr(texture, "is_a", None)
    type_name = is_a() if callable(is_a) else ""

    if type_name == "IfcBlobTexture":
        raster_format = (getattr(texture, "RasterFormat", "") or "").lower()
        raster_code = getattr(texture, "RasterCode", "") or ""
        if isinstance(raster_code, str):
            compact = "".join(raster_code.split())
            if compact and set(compact) <= {"0", "1"} and len(compact) % 8 == 0:
                data = bytes(
                    int(compact[index:index + 8], 2)
                    for index in range(0, len(compact), 8)
                )
            else:
                try:
                    data = bytes.fromhex(compact)
                except Exception:
                    try:
                        data = base64.b64decode(compact, validate=True)
                    except Exception:
                        data = b""
        elif isinstance(raster_code, (bytes, bytearray)):
            data = bytes(raster_code)
        else:
            data = b""
        if not data:
            return None
        if data.startswith(b"\xff\xd8\xff"):
            mime_type = "image/jpeg"
        elif data.startswith(b"\x89PNG\r\n\x1a\n"):
            mime_type = "image/png"
        elif data.startswith((b"GIF87a", b"GIF89a")):
            mime_type = "image/gif"
        elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            mime_type = "image/webp"
        elif data.startswith(b"BM"):
            mime_type = "image/bmp"
        else:
            mime_type = f"image/{raster_format}" if raster_format in ("png", "jpeg", "jpg", "gif", "bmp", "webp") else "application/octet-stream"
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        return data, mime_type

    if type_name == "IfcImageTexture":
        url = getattr(texture, "URLReference", None) or getattr(texture, "UrlReference", None)
        if not url:
            return None
        parsed = urlparse(str(url))
        if parsed.scheme == "file":
            source_path = Path(unquote(parsed.path))
        elif parsed.scheme:
            return None
        else:
            source_path = Path(unquote(str(url)))
            if not source_path.is_absolute():
                source_path = ifc_path.parent / source_path
        try:
            data = source_path.read_bytes()
        except (OSError, ValueError):
            return None
        suffix = source_path.suffix.lower()
        mime_types = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
            ".webp": "image/webp",
        }
        return data, mime_types.get(suffix, "application/octet-stream")

    return None


def extract_ifc_material_properties(ifc_file, ifc_path: Path, material_name: str | None) -> dict:
    if not material_name:
        return {}

    surface_style = None
    for style in ifc_file.by_type("IfcSurfaceStyle"):
        style_name = getattr(style, "Name", None)
        if style_name and str(style_name).strip().lower() == material_name.strip().lower():
            surface_style = style
            break

    if surface_style is None:
        for material in ifc_file.by_type("IfcMaterial"):
            name = (getattr(material, "Name", "") or "").strip()
            if name.lower() != material_name.strip().lower():
                continue
            for association in getattr(material, "HasAssociations", ()) or ():
                relating = getattr(association, "RelatingMaterial", None)
                if relating is not None:
                    is_a = getattr(relating, "is_a", None)
                    if callable(is_a) and relating.is_a("IfcSurfaceStyle"):
                        surface_style = relating
                        break
            if surface_style is not None:
                break

    if surface_style is None:
        return {}

    result: dict = {}
    textures: list[tuple[bytes, str]] = []
    for component in getattr(surface_style, "Styles", ()) or ():
        if component.is_a("IfcSurfaceStyleRendering") or component.is_a("IfcSurfaceStyleShading"):
            colour = getattr(component, "SurfaceColour", None)
            rgb = _surface_colour_values(colour)
            if rgb is not None:
                result["base_color"] = (*rgb, 1.0)

            transparency = getattr(component, "Transparency", None)
            if transparency is not None:
                try:
                    alpha = 1.0 - max(0.0, min(1.0, float(transparency)))
                    current = result.get("base_color")
                    if current is not None:
                        result["base_color"] = (*current[:3], alpha)
                except (TypeError, ValueError):
                    pass

            diffuse_colour = getattr(component, "DiffuseColour", None)
            diffuse_rgb = _surface_colour_values(diffuse_colour)
            if diffuse_rgb is not None:
                result["base_color"] = (*diffuse_rgb, result.get("base_color", (1.0, 1.0, 1.0, 1.0))[3])

            roughness = getattr(component, "SpecularRoughness", None)
            if roughness is not None:
                try:
                    result["roughness"] = max(0.0, min(1.0, float(roughness)))
                except (TypeError, ValueError):
                    pass

            reflectance = getattr(component, "ReflectanceMethod", None)
            if reflectance == "METAL":
                result["metallic"] = 0.85

        if component.is_a("IfcSurfaceStyleWithTextures"):
            for texture in getattr(component, "Textures", ()) or ():
                resolved = _resolve_texture_source(texture, ifc_path)
                if resolved is not None:
                    textures.append(resolved)

    if textures:
        result["texture"] = textures[0]
    return result


def extract_wall_triangles(
    ifc_file,
    walls: Iterable[object],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
    int,
]:
    from ifcopenshell import geom

    settings = geom.settings()
    try:
        settings.set(settings.USE_WORLD_COORDS, False)
    except AttributeError:
        pass

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    faces_by_material: dict[str, list[tuple[int, int, int]]] = {}
    wall_count = 0
    unit_scale = get_unit_scale(ifc_file)

    for wall in walls:
        wall_count += 1
        dominant_material = determine_dominant_material(resolve_wall_weighted_materials(wall)) or "IFC walls"
        material_layers, layer_axis_index = resolve_wall_material_layers(wall)
        try:
            shape = geom.create_shape(settings, wall)
            geometry = shape.geometry
            raw_vertices = geometry.verts
            raw_faces = geometry.faces
        except Exception:
            continue

        transform = getattr(shape, "transformation", None)
        matrix = getattr(transform, "matrix", None) if transform is not None else None
        face_materials = _classify_faces_by_material_layers(
            raw_vertices,
            raw_faces,
            material_layers,
            layer_axis_index,
        )
        geometry_material_names = _geometry_material_names(geometry)
        geometry_material_ids = tuple(getattr(geometry, "material_ids", ()) or ())

        wall_vertex_start = len(vertices)
        for index in range(0, len(raw_vertices), 3):
            x, y, z = (
                float(raw_vertices[index]),
                float(raw_vertices[index + 1]),
                float(raw_vertices[index + 2]),
            )
            if matrix is not None:
                x, y, z = _matrix_transform(matrix, x, y, z)
            vertices.append((x * unit_scale, y * unit_scale, z * unit_scale))

        for index in range(0, len(raw_faces), 3):
            face_index = index // 3
            face = (
                wall_vertex_start + int(raw_faces[index]),
                wall_vertex_start + int(raw_faces[index + 1]),
                wall_vertex_start + int(raw_faces[index + 2]),
            )
            faces.append(face)
            face_material = dominant_material
            if face_index < len(geometry_material_ids):
                geometry_material_id = int(geometry_material_ids[face_index])
                geometry_material_name = geometry_material_names.get(geometry_material_id)
                if geometry_material_name:
                    face_material = geometry_material_name
            elif face_materials is not None and face_index < len(face_materials):
                candidate_name = face_materials[face_index].strip()
                if candidate_name:
                    face_material = candidate_name
            faces_by_material.setdefault(face_material, []).append(face)

    return vertices, faces, faces_by_material, wall_count


def write_obj(path: Path, vertices: Iterable[tuple[float, float, float]], faces: Iterable[tuple[int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = list(vertices)
    faces = list(faces)

    normals = [[0.0, 0.0, 0.0] for _ in vertices]
    for a, b, c in faces:
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        ab = (bx - ax, by - ay, bz - az)
        ac = (cx - ax, cy - ay, cz - az)
        normal = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        for vertex_index in (a, b, c):
            normals[vertex_index][0] += normal[0]
            normals[vertex_index][1] += normal[1]
            normals[vertex_index][2] += normal[2]

    for normal in normals:
        length = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
        if length > 0:
            normal[0] /= length
            normal[1] /= length
            normal[2] /= length
        else:
            normal[:] = (0.0, 0.0, 1.0)

    with path.open("w", encoding="utf-8", newline="\n") as output:
        output.write("# Generated by convert_ifc_to_gazebo.py\n")
        for x, y, z in vertices:
            output.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for nx, ny, nz in normals:
            output.write(f"vn {nx:.6f} {ny:.6f} {nz:.6f}\n")
        for a, b, c in faces:
            output.write(f"f {a + 1}//{a + 1} {b + 1}//{b + 1} {c + 1}//{c + 1}\n")


def calculate_normals(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
) -> list[tuple[float, float, float]]:
    normals = [[0.0, 0.0, 0.0] for _ in vertices]
    for a, b, c in faces:
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        ab = (bx - ax, by - ay, bz - az)
        ac = (cx - ax, cy - ay, cz - az)
        normal = (
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        )
        for vertex_index in (a, b, c):
            normals[vertex_index][0] += normal[0]
            normals[vertex_index][1] += normal[1]
            normals[vertex_index][2] += normal[2]

    result: list[tuple[float, float, float]] = []
    for normal in normals:
        length = math.sqrt(normal[0] ** 2 + normal[1] ** 2 + normal[2] ** 2)
        if length > 0:
            result.append((normal[0] / length, normal[1] / length, normal[2] / length))
        else:
            result.append((0.0, 0.0, 1.0))
    return result


def write_glb(
    path: Path,
    vertices: Iterable[tuple[float, float, float]],
    faces_by_material: dict[str, list[tuple[int, int, int]]],
    ifc_file,
    ifc_path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = list(vertices)
    material_faces: list[tuple[str, list[tuple[int, int, int]]]] = [
        (name, faces) for name, faces in faces_by_material.items() if faces
    ]
    all_faces = [face for _, grouped_faces in material_faces for face in grouped_faces]
    if not vertices or not all_faces:
        raise ConversionError("No wall geometry was produced by the IFC conversion")
    normals = calculate_normals(vertices, all_faces)

    position_data = bytearray()
    for x, y, z in vertices:
        position_data.extend(struct.pack("<fff", x, y, z))

    normal_data = bytearray()
    for nx, ny, nz in normals:
        normal_data.extend(struct.pack("<fff", nx, ny, nz))

    xs = [vertex[0] for vertex in vertices]
    ys = [vertex[1] for vertex in vertices]
    zs = [vertex[2] for vertex in vertices]
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    z_span = max(zs) - min(zs)
    if x_span >= y_span:
        u_axis, v_axis = 0, 2
    else:
        u_axis, v_axis = 1, 2
    u_values = (xs if u_axis == 0 else ys if u_axis == 1 else zs)
    v_values = (xs if v_axis == 0 else ys if v_axis == 1 else zs)
    u_min, u_max = min(u_values), max(u_values)
    v_min, v_max = min(v_values), max(v_values)
    u_span = u_max - u_min
    v_span = v_max - v_min
    uv_data = bytearray()
    for vertex in vertices:
        u = (vertex[u_axis] - u_min) / u_span if u_span > 1e-9 else 0.0
        v = (vertex[v_axis] - v_min) / v_span if v_span > 1e-9 else 0.0
        uv_data.extend(struct.pack("<ff", u, v))

    position_offset = 0
    normal_offset = len(position_data)
    uv_offset = normal_offset + len(normal_data)
    binary = position_data + normal_data + uv_data
    binary += b"\x00" * ((-len(binary)) % 4)
    buffer_views = [
        {"buffer": 0, "byteOffset": position_offset, "byteLength": len(position_data), "target": 34962},
        {"buffer": 0, "byteOffset": normal_offset, "byteLength": len(normal_data), "target": 34962},
        {"buffer": 0, "byteOffset": uv_offset, "byteLength": len(uv_data), "target": 34962},
    ]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": len(vertices),
            "type": "VEC3",
        },
        {
            "bufferView": 1,
            "componentType": 5126,
            "count": len(vertices),
            "type": "VEC3",
        },
        {
            "bufferView": 2,
            "componentType": 5126,
            "count": len(vertices),
            "type": "VEC2",
        },
    ]
    primitives = []
    materials = []
    images = []
    textures = []
    samplers = []

    for material_index, (material_name, grouped_faces) in enumerate(material_faces):
        resolved_name, base_color, roughness, metallic = material_appearance(material_name)
        properties = extract_ifc_material_properties(ifc_file, ifc_path, material_name)
        ifc_base_color = properties.get("base_color")
        if ifc_base_color is not None:
            base_color = tuple(float(value) for value in ifc_base_color)
        roughness = float(properties.get("roughness", roughness))
        metallic = float(properties.get("metallic", metallic))

        pbr = {
            "baseColorFactor": list(base_color),
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        }
        texture_info = properties.get("texture")
        if texture_info is not None:
            texture_data, mime_type = texture_info
            binary += b"\x00" * ((-len(binary)) % 4)
            image_offset = len(binary)
            binary += texture_data
            binary += b"\x00" * ((-len(binary)) % 4)
            image_buffer_view = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteOffset": image_offset,
                "byteLength": len(texture_data),
            })
            image_index = len(images)
            images.append({
                "name": f"{resolved_name}_texture",
                "mimeType": mime_type,
                "bufferView": image_buffer_view,
            })
            texture_index = len(textures)
            if not samplers:
                samplers.append({
                    "magFilter": 9729,
                    "minFilter": 9987,
                    "wrapS": 10497,
                    "wrapT": 10497,
                })
            textures.append({
                "sampler": 0,
                "source": image_index,
            })
            pbr["baseColorTexture"] = {"index": texture_index}

        materials.append({
            "name": resolved_name,
            "pbrMetallicRoughness": pbr,
            "doubleSided": True,
        })

        index_data = bytearray()
        for a, b, c in grouped_faces:
            index_data.extend(struct.pack("<III", a, b, c))

        index_offset = len(binary)
        binary += index_data
        binary += b"\x00" * ((-len(binary)) % 4)

        buffer_view_index = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": index_offset, "byteLength": len(index_data), "target": 34963}
        )
        accessor_index = len(accessors)
        accessors.append(
            {
                "bufferView": buffer_view_index,
                "componentType": 5125,
                "count": len(grouped_faces) * 3,
                "type": "SCALAR",
            }
        )
        primitives.append(
            {
                "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                "indices": accessor_index,
                "mode": 4,
                "material": material_index,
            }
        )

    position_values = [value for vertex in vertices for value in vertex]
    min_position = [
        min(position_values[0::3]),
        min(position_values[1::3]),
        min(position_values[2::3]),
    ]
    max_position = [
        max(position_values[0::3]),
        max(position_values[1::3]),
        max(position_values[2::3]),
    ]

    gltf = {
        "asset": {"version": "2.0", "generator": "convert_ifc_to_gazebo.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": primitives}],
        "materials": materials,
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = samplers
    gltf["accessors"][0]["min"] = min_position
    gltf["accessors"][0]["max"] = max_position

    json_data = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_data += b" " * ((-len(json_data)) % 4)
    bin_data = bytes(binary)
    bin_data += b"\x00" * ((-len(bin_data)) % 4)

    glb_header = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(json_data) + 8 + len(bin_data))
    json_chunk_header = struct.pack("<I4s", len(json_data), b"JSON")
    bin_chunk_header = struct.pack("<I4s", len(bin_data), b"BIN\x00")
    path.write_bytes(glb_header + json_chunk_header + json_data + bin_chunk_header + bin_data)


def write_model(
    path: Path,
    model_name: str,
    collision_mesh_name: str,
    visual_mesh_name: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    collision_mesh_uri = xml_escape(f"meshes/{collision_mesh_name}")
    visual_mesh_uri = xml_escape(f"meshes/{visual_mesh_name}")
    model_name = xml_escape(model_name)

    content = f"""<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="{model_name}">
    <static>true</static>
    <link name="walls">
      <collision name="walls_collision">
        <geometry>
          <mesh>
            <uri>{collision_mesh_uri}</uri>
          </mesh>
        </geometry>
      </collision>
      <visual name="walls_visual">
        <geometry>
          <mesh>
            <uri>{visual_mesh_uri}</uri>
          </mesh>
        </geometry>
      </visual>
    </link>
  </model>
</sdf>
"""
    path.write_text(content, encoding="utf-8")


def write_model_config(path: Path, model_name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_name = xml_escape(model_name)
    content = f"""<?xml version="1.0" ?>
<model>
  <name>{model_name}</name>
  <version>1.0</version>
  <sdf version="1.7">model.sdf</sdf>
</model>
"""
    path.write_text(content, encoding="utf-8")


def nice_grid_length(max_extent: float) -> float:
    target = max_extent / 20.0
    if target <= 0:
        return 1.0
    magnitude = 10.0 ** math.floor(math.log10(target))
    normalized = target / magnitude
    for multiplier in (1.0, 2.0, 5.0, 10.0):
        if normalized <= multiplier:
            return multiplier * magnitude
    return magnitude * 10.0


def write_world(
    path: Path,
    model_name: str,
    vertices: Iterable[tuple[float, float, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_name = xml_escape(model_name)

    vertices = list(vertices)
    if vertices:
        xs = [vertex[0] for vertex in vertices]
        ys = [vertex[1] for vertex in vertices]
        zs = [vertex[2] for vertex in vertices]
        center_x = (min(xs) + max(xs)) / 2.0
        center_y = (min(ys) + max(ys)) / 2.0
        grid_z = min(zs)
        width = max(xs) - min(xs)
        depth = max(ys) - min(ys)
    else:
        center_x = center_y = grid_z = 0.0
        width = depth = 1.0

    max_extent = max(width, depth)
    cell_length = nice_grid_length(max_extent)
    horizontal_count = max(2, math.ceil(width / cell_length) + 4)
    vertical_count = max(2, math.ceil(depth / cell_length) + 4)
    camera_distance = max(max_extent * 1.25, cell_length * 10.0)
    camera_x = center_x - camera_distance
    camera_y = center_y - camera_distance
    camera_z = max(grid_z + camera_distance * 0.45, camera_distance * 0.45)

    content = f"""<?xml version="1.0" ?>
<sdf version="1.7">
  <world name="{model_name}">
    <physics name="10ms" type="ode">
      <max_step_size>0.01</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="libgz-sim-physics-system.so" name="gz::sim::systems::Physics"/>
    <plugin filename="libgz-sim-user-commands-system.so" name="gz::sim::systems::UserCommands"/>
    <plugin filename="libgz-sim-scene-broadcaster-system.so" name="gz::sim::systems::SceneBroadcaster"/>
    <scene>
      <ambient>1 1 1</ambient>
      <background>0.8 0.8 0.8</background>
      <grid>false</grid>
    </scene>
    <gui fullscreen="0">
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui>
          <title>3D View</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
        <engine>ogre2</engine>
        <scene>scene</scene>
        <ambient_light>0.4 0.4 0.4</ambient_light>
        <background_color>0.8 0.8 0.8</background_color>
        <camera_pose>{camera_x:.6f} {camera_y:.6f} {camera_z:.6f} 0 0.785398 0.785398</camera_pose>
      </plugin>
      <plugin filename="EntityContextMenuPlugin" name="Entity context menu">
        <gz-gui>
          <property key="state" type="string">floating</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="GzSceneManager" name="Scene Manager">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="InteractiveViewControl" name="Interactive view control">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="CameraTracking" name="Camera Tracking">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="MarkerManager" name="Marker manager">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="SelectEntities" name="Select Entities">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="Spawn" name="Spawn Entities">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="VisualizationCapabilities" name="Visualization Capabilities">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="width" type="double">5</property>
          <property key="height" type="double">5</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
        </gz-gui>
      </plugin>
      <plugin filename="WorldControl" name="World control">
        <gz-gui>
          <title>World control</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property>
          <property type="double" key="height">72</property>
          <property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View">
            <line own="left" target="left"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <play_pause>true</play_pause>
        <step>true</step>
        <start_paused>true</start_paused>
        <use_event>true</use_event>
      </plugin>
      <plugin filename="WorldStats" name="World stats">
        <gz-gui>
          <title>World stats</title>
          <property type="bool" key="showTitleBar">false</property>
          <property type="bool" key="resizable">false</property>
          <property type="double" key="height">110</property>
          <property type="double" key="width">290</property>
          <property type="double" key="z">1</property>
          <property type="string" key="state">floating</property>
          <anchors target="3D View">
            <line own="right" target="right"/>
            <line own="bottom" target="bottom"/>
          </anchors>
        </gz-gui>
        <sim_time>true</sim_time>
        <real_time>true</real_time>
        <real_time_factor>true</real_time_factor>
        <iterations>true</iterations>
      </plugin>
      <plugin filename="Shapes" name="Shapes">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="x" type="double">0</property>
          <property key="y" type="double">0</property>
          <property key="width" type="double">250</property>
          <property key="height" type="double">50</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
          <property key="cardBackground" type="string">#666666</property>
        </gz-gui>
      </plugin>
      <plugin filename="Lights" name="Lights">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="x" type="double">250</property>
          <property key="y" type="double">0</property>
          <property key="width" type="double">150</property>
          <property key="height" type="double">50</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
          <property key="cardBackground" type="string">#666666</property>
        </gz-gui>
      </plugin>
      <plugin filename="TransformControl" name="Transform control">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="x" type="double">0</property>
          <property key="y" type="double">50</property>
          <property key="width" type="double">250</property>
          <property key="height" type="double">50</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
          <property key="cardBackground" type="string">#777777</property>
        </gz-gui>
      </plugin>
      <plugin filename="Screenshot" name="Screenshot">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="x" type="double">250</property>
          <property key="y" type="double">50</property>
          <property key="width" type="double">50</property>
          <property key="height" type="double">50</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
          <property key="cardBackground" type="string">#777777</property>
        </gz-gui>
      </plugin>
      <plugin filename="CopyPaste" name="CopyPaste">
        <gz-gui>
          <property key="resizable" type="bool">false</property>
          <property key="x" type="double">300</property>
          <property key="y" type="double">50</property>
          <property key="width" type="double">100</property>
          <property key="height" type="double">50</property>
          <property key="state" type="string">floating</property>
          <property key="showTitleBar" type="bool">false</property>
          <property key="cardBackground" type="string">#777777</property>
        </gz-gui>
      </plugin>
      <plugin filename="GridConfig" name="Grid config">
        <gz-gui>
          <title>Grid Config</title>
        </gz-gui>
        <horizontal_cell_count>{horizontal_count}</horizontal_cell_count>
        <vertical_cell_count>{vertical_count}</vertical_cell_count>
        <cell_length>{cell_length:.6f}</cell_length>
        <pose>{center_x:.6f} {center_y:.6f} {grid_z:.6f} 0 0 0</pose>
      </plugin>
      <plugin filename="ComponentInspector" name="Component inspector">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
      </plugin>
      <plugin filename="EntityTree" name="Entity tree">
        <gz-gui>
          <property type="bool" key="showTitleBar">false</property>
          <property type="string" key="state">docked</property>
        </gz-gui>
      </plugin>
    </gui>
    <include>
      <uri>../models/{model_name}</uri>
    </include>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>1 1 1 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <attenuation>
        <range>1000</range>
        <constant>0.09</constant>
        <linear>0.001</linear>
        <quadratic>0.001</quadratic>
      </attenuation>
      <direction>-0.5 0.1 -0.9</direction>
    </light>
  </world>
</sdf>
"""
    path.write_text(content, encoding="utf-8")


def convert(ifc_path: Path, output_package: Path, level_of_detail: str) -> tuple[Path, Path, int]:
    if not ifc_path.is_file():
        raise ConversionError(f"IFC input file not found: {ifc_path}")

    level_of_detail = level_of_detail.strip()
    normalized_level = re.sub(r"[^A-Za-z0-9]+", "", level_of_detail).lower()
    if normalized_level != "wallsonly":
        raise ConversionError(
            f"Unsupported level of detail '{level_of_detail}'. Supported levels: WallsOnly"
        )

    try:
        import ifcopenshell
    except ImportError as exc:
        raise ConversionError(
            "IfcOpenShell is required. Install it with: python3 -m pip install ifcopenshell"
        ) from exc

    try:
        ifc_file = ifcopenshell.open(str(ifc_path))
    except Exception as exc:
        raise ConversionError(f"Could not open IFC file '{ifc_path}': {exc}") from exc

    walls = collect_walls(ifc_file)
    vertices, faces, faces_by_material, wall_count = extract_wall_triangles(ifc_file, walls)

    base_name = safe_name(ifc_path.stem)
    lod_name = "WallsOnly"
    collision_mesh_name = f"{base_name}_{lod_name}.obj"
    visual_mesh_name = f"{base_name}_{lod_name}.glb"
    world_name = f"{base_name}_{lod_name}"

    model_dir = output_package / "models" / world_name
    meshes_dir = model_dir / "meshes"
    worlds_dir = output_package / "worlds"
    collision_mesh_path = meshes_dir / collision_mesh_name
    visual_mesh_path = meshes_dir / visual_mesh_name
    world_path = worlds_dir / f"{world_name}.world"

    write_obj(collision_mesh_path, vertices, faces)
    write_glb(visual_mesh_path, vertices, faces_by_material, ifc_file, ifc_path)
    write_model(
        model_dir / "model.sdf",
        world_name,
        collision_mesh_name,
        visual_mesh_name,
    )
    write_model_config(model_dir / "model.config", world_name)
    write_world(world_path, world_name, vertices)

    return world_path, visual_mesh_path, wall_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert an IFC model into a Gazebo static world (WallsOnly level of detail)."
    )
    parser.add_argument(
        "ifc_file",
        nargs="?",
        help=f"Input IFC file (default: {DEFAULT_IFC})",
    )
    parser.add_argument(
        "output_package",
        nargs="?",
        help=f"Output ROS package directory (default: {DEFAULT_OUTPUT_PACKAGE})",
    )
    parser.add_argument(
        "-i",
        "--ifc",
        "--input",
        dest="ifc_option",
        help="Input IFC file",
    )
    parser.add_argument(
        "-o",
        "--output",
        "--package",
        dest="output_option",
        help="Output ROS package directory",
    )
    parser.add_argument(
        "-l",
        "--lod",
        "--level",
        "--level-of-detail",
        dest="level_of_detail",
        default="WallsOnly",
        help="Level of detail (currently only WallsOnly)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ifc_value = args.ifc_option or args.ifc_file or DEFAULT_IFC
    output_value = args.output_option or args.output_package or DEFAULT_OUTPUT_PACKAGE

    ifc_path = Path(ifc_value)
    output_package = normalize_output_path(output_value)

    try:
        world_path, mesh_path, wall_count = convert(
            ifc_path,
            output_package,
            args.level_of_detail,
        )
    except ConversionError as exc:
        parser.error(str(exc))

    print(f"Converted {wall_count} wall element(s)")
    print(f"World: {world_path}")
    print(f"Visual glTF: {mesh_path}")
    print(f"Collision OBJ: {mesh_path.with_suffix('.obj')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
