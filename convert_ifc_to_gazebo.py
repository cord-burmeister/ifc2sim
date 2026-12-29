#!/usr/bin/python3
"""Convert an IFC building model to a Gazebo world containing walls and slabs."""

from __future__ import annotations

import argparse
import base64
from collections import Counter, deque
import json
import math
import re
import struct
import sys
from urllib.parse import unquote, urlparse
from pathlib import Path
from typing import Iterable


DEFAULT_IFC = "samples/willow_garage.ifc"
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
    value = value.replace("-", "_")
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
        pass

    try:
        rows = [list(row) for row in matrix]
    except TypeError:
        rows = []

    if len(rows) == 4 and all(len(row) >= 4 for row in rows):
        return (
            float(rows[0][0]) * x + float(rows[0][1]) * y + float(rows[0][2]) * z + float(rows[0][3]),
            float(rows[1][0]) * x + float(rows[1][1]) * y + float(rows[1][2]) * z + float(rows[1][3]),
            float(rows[2][0]) * x + float(rows[2][1]) * y + float(rows[2][2]) * z + float(rows[2][3]),
        )

    try:
        flat = list(getattr(matrix, "data", matrix))
    except TypeError:
        flat = []

    if len(flat) >= 16:
        return (
            float(flat[0]) * x + float(flat[1]) * y + float(flat[2]) * z + float(flat[3]),
            float(flat[4]) * x + float(flat[5]) * y + float(flat[6]) * z + float(flat[7]),
            float(flat[8]) * x + float(flat[9]) * y + float(flat[10]) * z + float(flat[11]),
        )

    if len(flat) >= 12:
        return (
            float(flat[0]) * x + float(flat[1]) * y + float(flat[2]) * z + float(flat[3]),
            float(flat[4]) * x + float(flat[5]) * y + float(flat[6]) * z + float(flat[7]),
            float(flat[8]) * x + float(flat[9]) * y + float(flat[10]) * z + float(flat[11]),
        )

    return x, y, z


def _object_placement_matrix(entity):
    placement = getattr(entity, "ObjectPlacement", None)
    if placement is None:
        return None

    try:
        from ifcopenshell.util import placement as placement_util

        matrix = placement_util.get_local_placement(placement)
    except Exception:
        return None

    return matrix


def _is_near_identity_matrix(matrix, tolerance: float = 1e-9) -> bool:
    if matrix is None:
        return True

    origin = _matrix_transform(matrix, 0.0, 0.0, 0.0)
    x_axis = _matrix_transform(matrix, 1.0, 0.0, 0.0)
    y_axis = _matrix_transform(matrix, 0.0, 1.0, 0.0)
    z_axis = _matrix_transform(matrix, 0.0, 0.0, 1.0)

    basis = (
        (x_axis[0] - origin[0], x_axis[1] - origin[1], x_axis[2] - origin[2]),
        (y_axis[0] - origin[0], y_axis[1] - origin[1], y_axis[2] - origin[2]),
        (z_axis[0] - origin[0], z_axis[1] - origin[1], z_axis[2] - origin[2]),
    )
    identity_basis = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )

    if any(abs(value) > tolerance for value in origin):
        return False
    for axis, identity_axis in zip(basis, identity_basis):
        for component, identity_component in zip(axis, identity_axis):
            if abs(component - identity_component) > tolerance:
                return False
    return True


def _resolve_shape_matrix(entity, shape_matrix):
    placement_matrix = _object_placement_matrix(entity)
    if shape_matrix is None:
        return placement_matrix
    if placement_matrix is None:
        return shape_matrix
    if _is_near_identity_matrix(shape_matrix) and not _is_near_identity_matrix(placement_matrix):
        return placement_matrix
    return shape_matrix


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


def collect_slabs(ifc_file) -> list[object]:
    slabs: list[object] = []
    seen_ids: set[int] = set()
    for slab in ifc_file.by_type("IfcSlab"):
        if id(slab) not in seen_ids:
            seen_ids.add(id(slab))
            slabs.append(slab)
    return slabs


def collect_doors(ifc_file) -> list[object]:
    doors: list[object] = []
    seen_ids: set[int] = set()
    for door in ifc_file.by_type("IfcDoor"):
        if id(door) not in seen_ids:
            seen_ids.add(id(door))
            doors.append(door)
    return doors


def collect_windows(ifc_file) -> list[object]:
    windows: list[object] = []
    seen_ids: set[int] = set()
    for window in ifc_file.by_type("IfcWindow"):
        if id(window) not in seen_ids:
            seen_ids.add(id(window))
            windows.append(window)
    return windows


def _entity_identifier(entity, fallback_prefix: str) -> str:
    if entity is None:
        return fallback_prefix
    value = (
        getattr(entity, "GlobalId", "")
        or getattr(entity, "Name", "")
        or getattr(entity, "LongName", "")
        or getattr(entity, "Tag", "")
    )
    if value:
        return safe_name(str(value))
    entity_id = getattr(entity, "id", None)
    if callable(entity_id):
        try:
            return f"{fallback_prefix}_{entity_id()}"
        except Exception:
            pass
    return fallback_prefix


def _spatial_containers(entity) -> list[object]:
    containers: list[object] = []
    for relation in getattr(entity, "ContainedInStructure", ()) or ():
        relating = getattr(relation, "RelatingStructure", None)
        if relating is not None:
            containers.append(relating)
    for relation in getattr(entity, "Decomposes", ()) or ():
        relating = getattr(relation, "RelatingObject", None)
        if relating is not None:
            containers.append(relating)
    for relation in getattr(entity, "HasAssignments", ()) or ():
        is_a = getattr(relation, "is_a", None)
        if callable(is_a) and relation.is_a("IfcRelAssignsToGroup"):
            relating = getattr(relation, "RelatingGroup", None)
            if relating is not None:
                containers.append(relating)
    for relation in getattr(entity, "IsGroupedBy", ()) or ():
        for related in getattr(relation, "RelatedObjects", ()) or ():
            if related is not None:
                containers.append(related)
    return containers


def _spatial_ancestor(entity, target_type: str):
    pending = [entity]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if current is None:
            continue
        current_id = id(current)
        if current_id in visited:
            continue
        visited.add(current_id)
        is_a = getattr(current, "is_a", None)
        if callable(is_a) and current.is_a(target_type):
            return current
        pending.extend(_spatial_containers(current))
    return None


def _merge_geometry(
    first_vertices: list[tuple[float, float, float]],
    first_faces: list[tuple[int, int, int]],
    first_faces_by_material: dict[str, list[tuple[int, int, int]]],
    second_vertices: list[tuple[float, float, float]],
    second_faces: list[tuple[int, int, int]],
    second_faces_by_material: dict[str, list[tuple[int, int, int]]],
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], dict[str, list[tuple[int, int, int]]]]:
    vertices = list(first_vertices)
    faces = list(first_faces)
    faces_by_material: dict[str, list[tuple[int, int, int]]] = {
        material: list(material_faces)
        for material, material_faces in first_faces_by_material.items()
    }

    vertex_offset = len(vertices)
    vertices.extend(second_vertices)
    shifted_faces = [
        (a + vertex_offset, b + vertex_offset, c + vertex_offset)
        for a, b, c in second_faces
    ]
    faces.extend(shifted_faces)

    shifted_faces_lookup = {
        original_face: shifted_face
        for original_face, shifted_face in zip(second_faces, shifted_faces)
    }
    for material, material_faces in second_faces_by_material.items():
        target_faces = faces_by_material.setdefault(material, [])
        target_faces.extend(shifted_faces_lookup[face] for face in material_faces)

    return vertices, faces, faces_by_material


def _door_type_key(door) -> tuple[str, str]:
    for relation in getattr(door, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            type_id = getattr(relating_type, "GlobalId", "") or str(getattr(relating_type, "id", lambda: "")())
            type_name = (
                getattr(relating_type, "Name", "")
                or getattr(relating_type, "Tag", "")
                or getattr(relating_type, "ObjectType", "")
                or f"type_{type_id}"
            )
            return str(type_id or type_name), str(type_name)
    door_id = getattr(door, "GlobalId", "") or getattr(door, "id", lambda: "")()
    door_name = (
        getattr(door, "Name", "")
        or getattr(door, "Tag", "")
        or getattr(door, "ObjectType", "")
        or f"door_{door_id}"
    )
    return f"instance_{door_id or door_name}", str(door_name)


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


def _iter_element_types(element) -> Iterable[object]:
    yield from _iter_wall_types(element)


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


def resolve_slab_weighted_materials(slab) -> list[tuple[str, float]]:
    weighted_materials: list[tuple[str, float]] = []

    for material in _iter_material_associations(slab):
        weighted_materials.extend(_extract_weighted_materials(material))

    if not weighted_materials:
        for slab_type in _iter_element_types(slab):
            for material in _iter_material_associations(slab_type):
                weighted_materials.extend(_extract_weighted_materials(material))

    return weighted_materials


def resolve_slab_material_layers(slab) -> tuple[list[tuple[str, float]], int]:
    for material in _iter_material_associations(slab):
        layers, axis_index, from_usage = _extract_material_layers(material)
        if layers:
            return layers, axis_index if axis_index is not None else 1
        if from_usage:
            return [], 1

    for slab_type in _iter_element_types(slab):
        for material in _iter_material_associations(slab_type):
            layers, axis_index, from_usage = _extract_material_layers(material)
            if layers:
                return layers, axis_index if axis_index is not None else 1
            if from_usage:
                return [], 1

    return [], 1


def resolve_window_weighted_materials(window) -> list[tuple[str, float]]:
    weighted_materials: list[tuple[str, float]] = []

    for material in _iter_material_associations(window):
        weighted_materials.extend(_extract_weighted_materials(material))

    if not weighted_materials:
        for window_type in _iter_element_types(window):
            for material in _iter_material_associations(window_type):
                weighted_materials.extend(_extract_weighted_materials(material))

    return weighted_materials


def resolve_window_material_layers(window) -> tuple[list[tuple[str, float]], int]:
    for material in _iter_material_associations(window):
        layers, axis_index, from_usage = _extract_material_layers(material)
        if layers:
            return layers, axis_index if axis_index is not None else 1
        if from_usage:
            return [], 1

    for window_type in _iter_element_types(window):
        for material in _iter_material_associations(window_type):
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


def _door_hinge_side(door) -> str:
    type_names: list[str] = []
    for relation in getattr(door, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            for attribute in ("Name", "Description", "LongName", "ObjectType"):
                value = getattr(relating_type, attribute, "") or ""
                if value:
                    type_names.append(str(value).strip())

    names = [
        getattr(door, "Name", "") or "",
        getattr(door, "Description", "") or "",
        getattr(door, "LongName", "") or "",
        getattr(door, "ObjectType", "") or "",
        *type_names,
    ]
    name = " ".join(str(value) for value in names).upper()
    if re.search(r"\bR(?:IGHT)?\b", name) or re.search(r"(^|[^A-Z])R([^A-Z]|$)", name):
        return "RIGHT"
    if re.search(r"\bL(?:EFT)?\b", name) or re.search(r"(^|[^A-Z])L([^A-Z]|$)", name):
        return "LEFT"

    operation_types = [getattr(door, "OperationType", None)]
    for relation in getattr(door, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            operation_types.append(getattr(relating_type, "OperationType", None))
    operation_name = " ".join(str(value or "") for value in operation_types).upper()
    if "RIGHT" in operation_name:
        return "RIGHT"
    return "LEFT"


def _matrix_xy_determinant(matrix) -> float:
    if matrix is None:
        return 1.0
    origin = _matrix_transform(matrix, 0.0, 0.0, 0.0)
    x_axis = _matrix_transform(matrix, 1.0, 0.0, 0.0)
    y_axis = _matrix_transform(matrix, 0.0, 1.0, 0.0)
    x_axis = (x_axis[0] - origin[0], x_axis[1] - origin[1])
    y_axis = (y_axis[0] - origin[0], y_axis[1] - origin[1])
    determinant = x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0]
    return determinant if abs(determinant) > 1e-12 else 1.0


def _matrix_xy_basis(matrix) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if matrix is None:
        return (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    origin = _matrix_transform(matrix, 0.0, 0.0, 0.0)
    x_world = _matrix_transform(matrix, 1.0, 0.0, 0.0)
    y_world = _matrix_transform(matrix, 0.0, 1.0, 0.0)
    x_axis = tuple(x_world[index] - origin[index] for index in range(3))
    y_axis = tuple(y_world[index] - origin[index] for index in range(3))

    def unit(axis: tuple[float, float, float]) -> tuple[float, float, float]:
        magnitude = math.sqrt(sum(value * value for value in axis))
        if magnitude > 1e-12:
            return tuple(value / magnitude for value in axis)
        return (1.0, 0.0, 0.0)

    x_unit = unit(x_axis)
    y_unit = unit(y_axis)
    return x_unit, y_unit


def _rotate_point_in_door_plane(
    point: tuple[float, float, float],
    hinge: tuple[float, float, float],
    angle: float,
    x_axis: tuple[float, float, float],
    y_axis: tuple[float, float, float],
) -> tuple[float, float, float]:
    z_axis = (
        x_axis[1] * y_axis[2] - x_axis[2] * y_axis[1],
        x_axis[2] * y_axis[0] - x_axis[0] * y_axis[2],
        x_axis[0] * y_axis[1] - x_axis[1] * y_axis[0],
    )
    z_magnitude = math.sqrt(sum(value * value for value in z_axis))
    if z_magnitude > 1e-12:
        z_axis = tuple(value / z_magnitude for value in z_axis)
    else:
        z_axis = (0.0, 0.0, 1.0)

    offset = tuple(point[index] - hinge[index] for index in range(3))
    along_x = sum(offset[index] * x_axis[index] for index in range(3))
    along_y = sum(offset[index] * y_axis[index] for index in range(3))
    along_z = sum(offset[index] * z_axis[index] for index in range(3))
    cos_angle = math.cos(angle)
    sin_angle = math.sin(angle)
    rotated_x = cos_angle * along_x - sin_angle * along_y
    rotated_y = sin_angle * along_x + cos_angle * along_y
    return tuple(
        hinge[index]
        + rotated_x * x_axis[index]
        + rotated_y * y_axis[index]
        + along_z * z_axis[index]
        for index in range(3)
    )


def _opposite_door_hinge_side(side: str) -> str:
    return "RIGHT" if side == "LEFT" else "LEFT"


def _iter_property_values(entity) -> Iterable[tuple[str, object]]:
    for relation in getattr(entity, "IsDefinedBy", ()) or ():
        definition = getattr(relation, "RelatingPropertyDefinition", None)
        if definition is None:
            continue
        for property_definition in getattr(definition, "HasProperties", ()) or ():
            name = str(getattr(property_definition, "Name", "") or "")
            value = getattr(property_definition, "NominalValue", None)
            yield name, getattr(value, "wrappedValue", value)
        for quantity in getattr(definition, "Quantities", ()) or ():
            name = str(getattr(quantity, "Name", "") or "")
            for attribute in ("LengthValue", "AreaValue", "VolumeValue", "WeightValue"):
                value = getattr(quantity, attribute, None)
                if value is not None:
                    yield name, value
                    break


def _door_operation_name(door) -> str:
    values = [str(getattr(door, "OperationType", "") or "")]
    for relation in getattr(door, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            values.append(str(getattr(relating_type, "OperationType", "") or ""))
    for name, value in _iter_door_property_values(door):
        if "operation" in name.lower():
            values.append(str(value or ""))
    return " ".join(values).upper()


def _iter_door_property_values(door) -> Iterable[tuple[str, object]]:
    yield from _iter_property_values(door)
    for relation in getattr(door, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            yield from _iter_property_values(relating_type)


def _normalize_door_3d_state(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower().replace("_", " ")
    normalized = re.sub(r"\s+", " ", normalized)
    if "open" in normalized and "3d" in normalized:
        return "OPEN"
    if "closed" in normalized and "3d" in normalized:
        return "CLOSED"
    if "default" in normalized:
        return "DEFAULT"
    return None


def _door_3d_state(door) -> str | None:
    for name, value in _iter_door_property_values(door):
        state = _normalize_door_3d_state(value)
        if state is not None:
            return state
        lower_name = name.lower().replace(" ", "")
        normalized_value = str(value).strip().lower().replace("_", " ")
        normalized_value = re.sub(r"\s+", " ", normalized_value)
        if lower_name in {"openmode", "openmodetype"}:
            if normalized_value in {"open", "opened"}:
                return "OPEN"
            if normalized_value in {"closed", "close"}:
                return "CLOSED"
            if normalized_value in {"default"}:
                return "DEFAULT"
        if "state" in lower_name and "3d" in lower_name:
            state = _normalize_door_3d_state(value)
            if state is not None:
                return state
    return None


def _default_slide_distance(door, panel_count: int) -> float:
    panel_count = max(panel_count, 1)
    overall_width = float(getattr(door, "OverallWidth", 0.0) or 0.0)
    if overall_width > 0.0:
        return overall_width / panel_count
    return 0.9


def _ifc_door_panel_specs(
    door,
    default_state: str | None,
    effective_default_angle: float,
    force_open: bool,
) -> list[dict[str, float | str | bool]]:
    panel_properties: list[object] = []
    for relation in getattr(door, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is None:
            continue
        for definition in getattr(relating_type, "HasPropertySets", ()) or ():
            if definition is not None and definition.is_a("IfcDoorPanelProperties"):
                panel_properties.append(definition)
    if not panel_properties:
        return []

    ordered_panels = sorted(
        panel_properties,
        key=lambda panel: {"LEFT": 0, "MIDDLE": 1, "RIGHT": 2}.get(
            str(getattr(panel, "PanelPosition", "") or "").upper(),
            3,
        ),
    )
    panel_count = len(ordered_panels)
    default_slide_distance = _default_slide_distance(door, panel_count)
    specs: list[dict[str, float | str | bool]] = []
    for panel in ordered_panels:
        panel_position = str(getattr(panel, "PanelPosition", "") or "").upper()
        panel_side = panel_position if panel_position in {"LEFT", "RIGHT"} else _door_hinge_side(door)
        panel_operation = str(getattr(panel, "PanelOperation", "") or "").upper()
        is_sliding = "SLID" in panel_operation
        try:
            panel_width_ratio = float(getattr(panel, "PanelWidth", 0.0) or 0.0)
        except (TypeError, ValueError):
            panel_width_ratio = 0.0
        panel_state = default_state
        already_open_in_3d = panel_state == "OPEN"
        if is_sliding:
            slide_distance = default_slide_distance
            if panel_width_ratio > 0.0:
                slide_distance *= panel_width_ratio * panel_count
            if not force_open and panel_state in ("DEFAULT", "CLOSED"):
                slide_distance = 0.0
            specs.append(
                {
                    "side": panel_side,
                    "angle_degrees": 0.0,
                    "motion": "SLIDING",
                    "slide_distance": slide_distance,
                    "already_open_in_3d": already_open_in_3d,
                }
            )
            continue

        angle_degrees = effective_default_angle
        if not force_open and panel_state in ("DEFAULT", "CLOSED"):
            angle_degrees = 0.0
        specs.append(
            {
                "side": panel_side,
                "angle_degrees": angle_degrees,
                "motion": "SWING",
                "slide_distance": 0.0,
                "already_open_in_3d": already_open_in_3d,
            }
        )
    return specs


def _door_panel_specs(
    door, default_angle_degrees: float, force_open: bool = False
) -> list[dict[str, float | str | bool]]:
    default_state = _door_3d_state(door)
    effective_default_angle = default_angle_degrees
    if not force_open and default_state in ("DEFAULT", "CLOSED"):
        effective_default_angle = 0.0
    semantic_specs = _ifc_door_panel_specs(
        door,
        default_state=default_state,
        effective_default_angle=effective_default_angle,
        force_open=force_open,
    )
    if semantic_specs:
        return semantic_specs
    operation_specs: list[dict[str, float | str | bool]] = []
    for _, value in _iter_door_property_values(door):
        if not isinstance(value, str) or "\"panels\"" not in value:
            continue
        try:
            panel_values = json.loads(value).get("panels", [])
        except (TypeError, ValueError):
            panel_values = []
        for panel in panel_values:
            if not isinstance(panel, dict):
                continue
            operation = str(panel.get("operation", "")).lower()
            is_swing = "swing" in operation
            is_sliding = "sliding" in operation
            if not is_swing and not is_sliding:
                continue
            side = "RIGHT" if "right" in operation else "LEFT" if "left" in operation else ""
            if not side:
                side = "RIGHT" if float(panel.get("col", 0) or 0) > 0 else "LEFT"
            panel_state = (
                _normalize_door_3d_state(panel.get("state"))
                or _normalize_door_3d_state(panel.get("doorState"))
                or _normalize_door_3d_state(panel.get("state3d"))
                or default_state
            )
            already_open_in_3d = panel_state == "OPEN"
            if is_sliding:
                slide_value = panel.get(
                    "offset",
                    panel.get(
                        "openingWidth",
                        panel.get("slideDistance", panel.get("distance", None)),
                    ),
                )
                default_slide_distance = _default_slide_distance(door, len(panel_values) or 1)
                try:
                    slide_distance = abs(float(slide_value))
                except (TypeError, ValueError):
                    slide_distance = default_slide_distance
                if not force_open and panel_state in ("DEFAULT", "CLOSED"):
                    slide_distance = 0.0
                operation_specs.append(
                    {
                        "side": side,
                        "angle_degrees": 0.0,
                        "motion": "SLIDING",
                        "slide_distance": slide_distance,
                        "already_open_in_3d": already_open_in_3d,
                    }
                )
                continue

            angle_value = panel.get("angle", panel.get("openingAngle", panel.get("swingAngle", effective_default_angle)))
            try:
                angle_degrees = float(angle_value)
            except (TypeError, ValueError):
                angle_degrees = effective_default_angle
            if not force_open and panel_state in ("DEFAULT", "CLOSED"):
                angle_degrees = 0.0
            operation_specs.append(
                {
                    "side": side,
                    "angle_degrees": angle_degrees,
                    "motion": "SWING",
                    "slide_distance": 0.0,
                    "already_open_in_3d": already_open_in_3d,
                }
            )
        if operation_specs:
            break

    if operation_specs:
        return operation_specs
    operation_name = _door_operation_name(door)
    is_sliding = "SLIDING" in operation_name
    if "DOUBLE" in operation_name:
        if is_sliding:
            slide_distance = _default_slide_distance(door, 2)
            return [
                {
                    "side": "LEFT",
                    "angle_degrees": 0.0,
                    "motion": "SLIDING",
                    "slide_distance": slide_distance,
                    "already_open_in_3d": default_state == "OPEN",
                },
                {
                    "side": "RIGHT",
                    "angle_degrees": 0.0,
                    "motion": "SLIDING",
                    "slide_distance": slide_distance,
                    "already_open_in_3d": default_state == "OPEN",
                },
            ]
        return [
            {
                "side": "LEFT",
                "angle_degrees": effective_default_angle,
                "motion": "SWING",
                "slide_distance": 0.0,
                "already_open_in_3d": default_state == "OPEN",
            },
            {
                "side": "RIGHT",
                "angle_degrees": effective_default_angle,
                "motion": "SWING",
                "slide_distance": 0.0,
                "already_open_in_3d": default_state == "OPEN",
            },
        ]
    if is_sliding:
        return [
            {
                "side": _door_hinge_side(door),
                "angle_degrees": 0.0,
                "motion": "SLIDING",
                "slide_distance": _default_slide_distance(door, 1),
                "already_open_in_3d": default_state == "OPEN",
            }
        ]
    return [
        {
            "side": _door_hinge_side(door),
            "angle_degrees": effective_default_angle,
            "motion": "SWING",
            "slide_distance": 0.0,
            "already_open_in_3d": default_state == "OPEN",
        }
    ]


def _door_rotating_material_ids(geometry, door) -> set[int]:
    material_names = _geometry_material_names(geometry)
    rotating_ids: set[int] = set()
    for material_id, name in material_names.items():
        lower_name = name.lower()
        if "door leaf" in lower_name or "leaf" in lower_name or "door panel" in lower_name:
            rotating_ids.add(material_id)
        elif "glass" in lower_name:
            rotating_ids.add(material_id)
        elif "hardware" in lower_name or "handle" in lower_name or "hinge" in lower_name:
            rotating_ids.add(material_id)

    if not rotating_ids:
        material_ids = tuple(getattr(geometry, "material_ids", ()) or ())
        face_counts: Counter[int] = Counter(int(material_id) for material_id in material_ids)
        door_width = float(getattr(door, "OverallWidth", 0.0) or 0.0)
        for material_id, face_count in face_counts.most_common():
            if face_count >= 12 and material_id not in rotating_ids:
                rotating_ids.add(material_id)
                if len(rotating_ids) == 1:
                    continue
                break

    return rotating_ids


DOOR_LEAF_ATTACHMENT_KEYWORDS = (
    "handle",
    "hardware",
    "lever",
    "knob",
    "latch",
    "lock",
    "escutcheon",
    "closer",
    "push bar",
    "panic bar",
    "pull bar",
    "strike plate",
)


def _entity_label(entity) -> str:
    values: list[str] = []
    for attribute in ("Name", "Description", "LongName", "ObjectType", "Tag"):
        value = getattr(entity, attribute, None)
        if value:
            values.append(str(value))
    for relation in getattr(entity, "IsTypedBy", ()) or ():
        relating_type = getattr(relation, "RelatingType", None)
        if relating_type is not None:
            for attribute in ("Name", "Description", "ElementType"):
                value = getattr(relating_type, attribute, None)
                if value:
                    values.append(str(value))
    return " ".join(values).lower()


def _is_door_leaf_attachment(entity) -> bool:
    label = _entity_label(entity)
    return any(keyword in label for keyword in DOOR_LEAF_ATTACHMENT_KEYWORDS)


def _iter_door_leaf_attachments(ifc_file, door) -> Iterable[object]:
    """Yield explicitly related/decomposed hardware that moves with the leaf."""
    candidates: dict[int, object] = {}

    def add_related_object(element) -> None:
        if element is not None and element.id() != door.id():
            candidates[element.id()] = element

    for relation_attribute in ("IsDecomposedBy", "IsNestedBy"):
        for relation in getattr(door, relation_attribute, ()) or ():
            for related in getattr(relation, "RelatedObjects", ()) or ():
                add_related_object(related)

    for relation_type in ("IfcRelAggregates", "IfcRelNests"):
        try:
            relations = ifc_file.by_type(relation_type)
        except Exception:
            continue
        for relation in relations:
            relating_object = getattr(relation, "RelatingObject", None)
            if relating_object is not None and relating_object.id() == door.id():
                for related in getattr(relation, "RelatedObjects", ()) or ():
                    add_related_object(related)

    try:
        connected_relations = ifc_file.by_type("IfcRelConnectsElements")
    except Exception:
        connected_relations = ()
    for relation in connected_relations:
        endpoints = (
            getattr(relation, "RelatingElement", None),
            getattr(relation, "RelatedElement", None),
        )
        if any(endpoint is not None and endpoint.id() == door.id() for endpoint in endpoints):
            for endpoint in endpoints:
                if endpoint is not None and endpoint.id() != door.id():
                    add_related_object(endpoint)

    for element in candidates.values():
        if _is_door_leaf_attachment(element):
            yield element


def _door_leaf_vertex_ids(geometry) -> set[int]:
    leaf_ids: set[int] = set()
    for material_id, name in _geometry_material_names(geometry).items():
        lower_name = name.lower()
        if "door leaf" in lower_name or "leaf" in lower_name or "door panel" in lower_name:
            leaf_ids.add(material_id)

    rotating_vertex_ids: set[int] = set()
    material_ids = tuple(getattr(geometry, "material_ids", ()) or ())
    raw_faces = tuple(getattr(geometry, "faces", ()) or ())
    for face_index, material_id in enumerate(material_ids):
        if int(material_id) not in leaf_ids:
            continue
        face_offset = face_index * 3
        if face_offset + 2 >= len(raw_faces):
            continue
        rotating_vertex_ids.update(
            (
                int(raw_faces[face_offset]),
                int(raw_faces[face_offset + 1]),
                int(raw_faces[face_offset + 2]),
            )
        )
    return rotating_vertex_ids


def _door_hinge_vertex_ids(geometry) -> set[int]:
    hinge_ids = {
        material_id
        for material_id, name in _geometry_material_names(geometry).items()
        if "hinge" in name.lower()
    }
    vertices: set[int] = set()
    material_ids = tuple(getattr(geometry, "material_ids", ()) or ())
    raw_faces = tuple(getattr(geometry, "faces", ()) or ())
    for face_index, material_id in enumerate(material_ids):
        if int(material_id) not in hinge_ids:
            continue
        face_offset = face_index * 3
        if face_offset + 2 < len(raw_faces):
            vertices.update(
                (
                    int(raw_faces[face_offset]),
                    int(raw_faces[face_offset + 1]),
                    int(raw_faces[face_offset + 2]),
                )
            )
    return vertices


def _split_leaf_faces(
    raw_vertices,
    raw_faces,
    leaf_face_indexes: set[int],
    panel_count: int,
    face_material_names: list[str],
) -> tuple[list[set[int]], set[int]]:
    if panel_count <= 1 or not leaf_face_indexes:
        return [set(leaf_face_indexes)], set()

    faces_by_vertex: dict[int, set[int]] = {}
    for face_index in leaf_face_indexes:
        face_offset = face_index * 3
        if face_offset + 2 >= len(raw_faces):
            continue
        for vertex_id in raw_faces[face_offset:face_offset + 3]:
            faces_by_vertex.setdefault(int(vertex_id), set()).add(face_index)

    unvisited = set(leaf_face_indexes)
    components: list[set[int]] = []
    while unvisited:
        pending = [unvisited.pop()]
        component: set[int] = set()
        while pending:
            face_index = pending.pop()
            if face_index in component:
                continue
            component.add(face_index)
            face_offset = face_index * 3
            if face_offset + 2 >= len(raw_faces):
                continue
            for vertex_id in raw_faces[face_offset:face_offset + 3]:
                for neighbour in faces_by_vertex.get(int(vertex_id), ()):
                    if neighbour in unvisited:
                        unvisited.remove(neighbour)
                        pending.append(neighbour)
        components.append(component)

    hardware_keywords = ("hardware", "handle", "hinge", "knob", "lever", "latch", "lock")

    def component_material_names(component: set[int]) -> list[str]:
        return [
            face_material_names[face_index].lower()
            for face_index in component
            if face_index < len(face_material_names)
        ]

    def is_hardware_component(component: set[int]) -> bool:
        material_names = component_material_names(component)
        return bool(material_names) and all(
            any(keyword in material_name for keyword in hardware_keywords)
            for material_name in material_names
        )

    def component_metrics(component: set[int]) -> tuple[float, float, float]:
        vertex_ids = {
            int(raw_faces[face_index * 3 + vertex_offset])
            for face_index in component
            for vertex_offset in range(3)
        }
        xs = [float(raw_vertices[vertex_id * 3]) for vertex_id in vertex_ids]
        ys = [float(raw_vertices[vertex_id * 3 + 1]) for vertex_id in vertex_ids]
        zs = [float(raw_vertices[vertex_id * 3 + 2]) for vertex_id in vertex_ids]
        width_x = max(xs) - min(xs)
        width_y = max(ys) - min(ys)
        extent_score = max(width_x, width_y) * (max(zs) - min(zs)) * len(component)
        return sum(xs) / len(xs), sum(ys) / len(ys), extent_score

    def component_width_axis(component: set[int]) -> int:
        vertex_ids = {
            int(raw_faces[face_index * 3 + vertex_offset])
            for face_index in component
            for vertex_offset in range(3)
        }
        xs = [float(raw_vertices[vertex_id * 3]) for vertex_id in vertex_ids]
        ys = [float(raw_vertices[vertex_id * 3 + 1]) for vertex_id in vertex_ids]
        return 0 if max(xs) - min(xs) >= max(ys) - min(ys) else 1

    def assign_component_to_nearest_group(component: set[int], groups: list[set[int]]) -> None:
        width_axis = component_width_axis(set().union(*groups))
        center = component_metrics(component)[width_axis]
        nearest_group = min(
            range(panel_count),
            key=lambda index: abs(
                center
                - sum(
                    float(
                        raw_vertices[
                            int(raw_faces[face_index * 3]) * 3 + width_axis
                        ]
                    )
                    for face_index in groups[index]
                )
                / len(groups[index])
            ),
        )
        groups[nearest_group].update(component)

    structural_components = [
        component for component in components if not is_hardware_component(component)
    ]
    dominant_components = sorted(
        structural_components,
        key=lambda component: component_metrics(component)[2],
        reverse=True,
    )[:panel_count]
    if len(dominant_components) < panel_count:
        dominant_source = dominant_components[0] if dominant_components else set()
        width_axis = component_width_axis(dominant_source)
        if len(dominant_source) < 2:
            return [set(leaf_face_indexes)], set()

        axis_values = [
            float(
                raw_vertices[
                    int(raw_faces[face_index * 3 + vertex_offset]) * 3
                    + width_axis
                ]
            )
            for face_index in dominant_source
            for vertex_offset in range(3)
        ]
        separator = (min(axis_values) + max(axis_values)) / 2.0
        groups = [set(), set()]
        ambiguous_faces: set[int] = set()
        for face_index in dominant_source:
            face_values = [
                float(
                    raw_vertices[
                        int(raw_faces[face_index * 3 + vertex_offset]) * 3
                        + width_axis
                    ]
                )
                for vertex_offset in range(3)
            ]
            face_min, face_max = min(face_values), max(face_values)
            if face_max <= separator:
                groups[0].add(face_index)
            elif face_min >= separator:
                groups[1].add(face_index)
            else:
                ambiguous_faces.add(face_index)

        if not groups[0] or not groups[1]:
            return [set(leaf_face_indexes)], set()

        for face_index in ambiguous_faces:
            face_offset = face_index * 3
            vertex_ids = {
                int(raw_faces[face_offset + vertex_offset])
                for vertex_offset in range(3)
            }
            left_neighbours = sum(
                1
                for vertex_id in vertex_ids
                for neighbour in faces_by_vertex.get(vertex_id, ())
                if neighbour in groups[0]
            )
            right_neighbours = sum(
                1
                for vertex_id in vertex_ids
                for neighbour in faces_by_vertex.get(vertex_id, ())
                if neighbour in groups[1]
            )
            if left_neighbours > right_neighbours:
                groups[0].add(face_index)
            elif right_neighbours > left_neighbours:
                groups[1].add(face_index)
            else:
                centroid = sum(
                    float(
                        raw_vertices[
                            int(raw_faces[face_offset + vertex_offset]) * 3
                            + width_axis
                        ]
                    )
                    for vertex_offset in range(3)
                ) / 3.0
                groups[0 if centroid <= separator else 1].add(face_index)
    else:
        width_axis = component_width_axis(set().union(*dominant_components))
        dominant_components.sort(
            key=lambda component: component_metrics(component)[width_axis]
        )
        groups = [set(component) for component in dominant_components]

    assigned = set().union(*groups)
    fixed_faces: set[int] = set()
    group_extent_scores = [component_metrics(group)[2] for group in groups if group]
    reference_extent_score = min(group_extent_scores) if group_extent_scores else 0.0
    fixed_component_extent_threshold = reference_extent_score * 0.15
    for component in components:
        if component <= assigned:
            continue
        if not is_hardware_component(component):
            material_names = component_material_names(component)
            if any("glass" in material_name for material_name in material_names):
                assign_component_to_nearest_group(component, groups)
                continue
            component_extent_score = component_metrics(component)[2]
            if (
                fixed_component_extent_threshold > 0.0
                and component_extent_score <= fixed_component_extent_threshold
            ):
                fixed_faces.update(component)
                continue
            assign_component_to_nearest_group(component, groups)
            continue
        assign_component_to_nearest_group(component, groups)

    return groups, fixed_faces


def _order_panel_specs_for_groups(
    raw_vertices,
    raw_faces,
    groups: list[set[int]],
    panel_specs: list[dict[str, float | str]],
    reflected: bool,
) -> list[dict[str, float | str]]:
    if len(groups) != len(panel_specs) or len(groups) < 2:
        return panel_specs

    all_faces = set().union(*groups)
    vertex_ids = {
        int(raw_faces[face_index * 3 + vertex_offset])
        for face_index in all_faces
        for vertex_offset in range(3)
    }
    xs = [float(raw_vertices[vertex_id * 3]) for vertex_id in vertex_ids]
    ys = [float(raw_vertices[vertex_id * 3 + 1]) for vertex_id in vertex_ids]
    width_axis = 0 if max(xs) - min(xs) >= max(ys) - min(ys) else 1

    ordered_group_indexes = sorted(
        range(len(groups)),
        key=lambda group_index: sum(
            float(
                raw_vertices[
                    int(raw_faces[face_index * 3 + vertex_offset]) * 3
                    + width_axis
                ]
            )
            for face_index in groups[group_index]
            for vertex_offset in range(3)
        )
        / (3 * len(groups[group_index])),
    )
    specs_by_local_side: dict[str, list[dict[str, float | str]]] = {"LEFT": [], "RIGHT": []}
    for panel_spec in panel_specs:
        panel_side = str(panel_spec.get("side", "LEFT"))
        local_side = _opposite_door_hinge_side(panel_side) if reflected else panel_side
        specs_by_local_side[local_side].append(panel_spec)

    ordered_specs: list[dict[str, float | str] | None] = [None] * len(groups)
    left_groups = ordered_group_indexes[: len(specs_by_local_side["LEFT"])]
    right_groups = ordered_group_indexes[-len(specs_by_local_side["RIGHT"]):]
    for group_index, panel_spec in zip(left_groups, specs_by_local_side["LEFT"]):
        ordered_specs[group_index] = panel_spec
    for group_index, panel_spec in zip(right_groups, specs_by_local_side["RIGHT"]):
        ordered_specs[group_index] = panel_spec

    if all(panel_spec is not None for panel_spec in ordered_specs):
        return [panel_spec for panel_spec in ordered_specs if panel_spec is not None]
    return panel_specs


def _rebalance_two_leaf_groups_by_axis(
    raw_vertices,
    raw_faces,
    groups: list[set[int]],
) -> list[set[int]] | None:
    if len(groups) != 2 or not groups[0] or not groups[1]:
        return None

    all_faces = set().union(*groups)
    if not all_faces:
        return None

    vertex_ids = {
        int(raw_faces[face_index * 3 + vertex_offset])
        for face_index in all_faces
        for vertex_offset in range(3)
    }
    if not vertex_ids:
        return None

    xs = [float(raw_vertices[vertex_id * 3]) for vertex_id in vertex_ids]
    ys = [float(raw_vertices[vertex_id * 3 + 1]) for vertex_id in vertex_ids]
    width_axis = 0 if max(xs) - min(xs) >= max(ys) - min(ys) else 1

    face_centroids: list[tuple[int, float]] = []
    for face_index in all_faces:
        face_offset = face_index * 3
        centroid = sum(
            float(raw_vertices[int(raw_faces[face_offset + vertex_offset]) * 3 + width_axis])
            for vertex_offset in range(3)
        ) / 3.0
        face_centroids.append((face_index, centroid))

    if not face_centroids:
        return None

    separator = (min(value for _, value in face_centroids) + max(value for _, value in face_centroids)) / 2.0
    rebalanced_groups = [set(), set()]
    for face_index, centroid in face_centroids:
        rebalanced_groups[0 if centroid <= separator else 1].add(face_index)

    if not rebalanced_groups[0] or not rebalanced_groups[1]:
        return None

    old_ratio = max(len(groups[0]), len(groups[1])) / max(1, min(len(groups[0]), len(groups[1])))
    new_ratio = max(len(rebalanced_groups[0]), len(rebalanced_groups[1])) / max(
        1, min(len(rebalanced_groups[0]), len(rebalanced_groups[1]))
    )
    if new_ratio <= old_ratio * 0.7:
        return rebalanced_groups
    return None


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


def _parse_texture_size(value) -> tuple[float, float] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        width, height = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if width <= 0.0 or height <= 0.0:
        return None
    return width, height


def _iter_material_texture_properties(ifc_file, material_name: str):
    for material in ifc_file.by_type("IfcMaterial"):
        if str(getattr(material, "Name", "") or "").strip().lower() != material_name.strip().lower():
            continue
        for association in getattr(material, "HasProperties", ()) or ():
            for property_definition in getattr(association, "Properties", ()) or ():
                nominal_value = getattr(property_definition, "NominalValue", None)
                yield str(getattr(property_definition, "Name", "") or ""), getattr(
                    nominal_value, "wrappedValue", nominal_value
                )
        for property_set in ifc_file.by_type("IfcMaterialProperties"):
            if getattr(property_set, "Material", None) is not material:
                continue
            for property_definition in getattr(property_set, "Properties", ()) or ():
                nominal_value = getattr(property_definition, "NominalValue", None)
                yield str(getattr(property_definition, "Name", "") or ""), getattr(
                    nominal_value, "wrappedValue", nominal_value
                )


def _texture_mapping_properties(texture) -> dict:
    result: dict = {}
    repeat_s = getattr(texture, "RepeatS", None)
    repeat_t = getattr(texture, "RepeatT", None)
    if repeat_s is not None:
        result["repeat_s"] = bool(repeat_s)
    if repeat_t is not None:
        result["repeat_t"] = bool(repeat_t)

    transform = getattr(texture, "TextureTransform", None)
    if transform is not None:
        try:
            scale_u = float(getattr(transform, "Scale", 1.0) or 1.0)
        except (TypeError, ValueError):
            scale_u = 1.0
        try:
            scale_v = float(getattr(transform, "Scale2", scale_u) or scale_u)
        except (TypeError, ValueError):
            scale_v = scale_u
        if scale_u > 0.0 and scale_v > 0.0:
            result["texture_size"] = (scale_u, scale_v)
    return result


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

    result: dict = {}
    textures: list[tuple[bytes, str]] = []
    for property_name, property_value in _iter_material_texture_properties(ifc_file, material_name):
        if property_name.strip().lower() in ("texturesize", "texture size", "texturescale", "texture scale"):
            parsed_size = _parse_texture_size(property_value)
            if parsed_size is not None:
                result["texture_size"] = parsed_size

    for component in getattr(surface_style, "Styles", ()) or () if surface_style is not None else ():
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
                    result.update(_texture_mapping_properties(texture))
                    break

    if textures:
        result["texture"] = textures[0]
    return result


def _extract_element_triangles(
    ifc_file,
    elements: Iterable[object],
    default_material: str,
    resolve_weighted_materials,
    resolve_material_layers,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
    int,
]:
    from ifcopenshell import geom

    settings = geom.settings()
    world_coords_enabled = False
    try:
        settings.set(settings.USE_WORLD_COORDS, True)
        world_coords_enabled = True
    except AttributeError:
        pass

    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    faces_by_material: dict[str, list[tuple[int, int, int]]] = {}
    element_count = 0
    unit_scale = get_unit_scale(ifc_file)

    for element in elements:
        element_count += 1
        dominant_material = determine_dominant_material(resolve_weighted_materials(element)) or default_material
        material_layers, layer_axis_index = resolve_material_layers(element)
        try:
            shape = geom.create_shape(settings, element)
            geometry = shape.geometry
            raw_vertices = geometry.verts
            raw_faces = geometry.faces
        except Exception:
            continue

        matrix = None
        if not world_coords_enabled:
            transform = getattr(shape, "transformation", None)
            shape_matrix = getattr(transform, "matrix", None) if transform is not None else None
            matrix = _resolve_shape_matrix(element, shape_matrix)
        face_materials = _classify_faces_by_material_layers(
            raw_vertices,
            raw_faces,
            material_layers,
            layer_axis_index,
        )
        geometry_material_names = _geometry_material_names(geometry)
        geometry_material_ids = tuple(getattr(geometry, "material_ids", ()) or ())

        element_vertex_start = len(vertices)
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
                element_vertex_start + int(raw_faces[index]),
                element_vertex_start + int(raw_faces[index + 1]),
                element_vertex_start + int(raw_faces[index + 2]),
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

    return vertices, faces, faces_by_material, element_count


def extract_wall_triangles(
    ifc_file,
    walls: Iterable[object],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
    int,
]:
    return _extract_element_triangles(
        ifc_file,
        walls,
        "IFC walls",
        resolve_wall_weighted_materials,
        resolve_wall_material_layers,
    )


def extract_slab_triangles(
    ifc_file,
    slabs: Iterable[object],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
    int,
]:
    return _extract_element_triangles(
        ifc_file,
        slabs,
        "IFC slabs",
        resolve_slab_weighted_materials,
        resolve_slab_material_layers,
    )


def extract_window_triangles(
    ifc_file,
    windows: Iterable[object],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
    int,
]:
    return _extract_element_triangles(
        ifc_file,
        windows,
        "IFC windows",
        resolve_window_weighted_materials,
        resolve_window_material_layers,
    )


def _extract_face_subset(
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    face_material_names: list[str],
    selected_face_indexes: set[int],
    default_material_name: str,
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
]:
    selected_faces = [
        (face_index, face)
        for face_index, face in enumerate(faces)
        if face_index in selected_face_indexes
    ]
    if not selected_faces:
        return [], [], {}

    used_vertex_ids: set[int] = set()
    for _, (a, b, c) in selected_faces:
        used_vertex_ids.update((a, b, c))
    ordered_vertex_ids = sorted(used_vertex_ids)
    vertex_mapping = {
        source_vertex_id: remapped_vertex_id
        for remapped_vertex_id, source_vertex_id in enumerate(ordered_vertex_ids)
    }

    subset_vertices = [vertices[source_vertex_id] for source_vertex_id in ordered_vertex_ids]
    subset_faces: list[tuple[int, int, int]] = []
    subset_faces_by_material: dict[str, list[tuple[int, int, int]]] = {}
    for face_index, (a, b, c) in selected_faces:
        remapped_face = (
            vertex_mapping[a],
            vertex_mapping[b],
            vertex_mapping[c],
        )
        subset_faces.append(remapped_face)
        material_name = default_material_name
        if face_index < len(face_material_names):
            candidate_name = face_material_names[face_index].strip()
            if candidate_name:
                material_name = candidate_name
        subset_faces_by_material.setdefault(material_name, []).append(remapped_face)

    return subset_vertices, subset_faces, subset_faces_by_material


def _placeholder_frame_from_hinge(
    hinge_local: tuple[float, float, float],
) -> tuple[
    list[tuple[float, float, float]],
    list[tuple[int, int, int]],
    dict[str, list[tuple[int, int, int]]],
]:
    x, y, z = hinge_local
    half_size = 0.005
    height = 0.02
    vertices = [
        (x - half_size, y - half_size, z),
        (x + half_size, y - half_size, z),
        (x + half_size, y + half_size, z),
        (x - half_size, y + half_size, z),
        (x - half_size, y - half_size, z + height),
        (x + half_size, y - half_size, z + height),
        (x + half_size, y + half_size, z + height),
        (x - half_size, y + half_size, z + height),
    ]
    faces = [
        (0, 1, 2), (0, 2, 3),
        (4, 6, 5), (4, 7, 6),
        (0, 4, 5), (0, 5, 1),
        (1, 5, 6), (1, 6, 2),
        (2, 6, 7), (2, 7, 3),
        (3, 7, 4), (3, 4, 0),
    ]
    return vertices, faces, {"Door frame": faces}


def extract_door_models(
    ifc_file,
    doors: Iterable[object],
    open_doors: bool,
    door_angle_degrees: float,
) -> tuple[list[dict], int]:
    from ifcopenshell import geom

    settings = geom.settings()
    try:
        settings.set(settings.USE_WORLD_COORDS, False)
    except AttributeError:
        pass

    extracted_models: list[dict] = []
    door_count = 0
    unit_scale = get_unit_scale(ifc_file)
    angle = math.radians(max(-180.0, min(180.0, door_angle_degrees)))

    for door in doors:
        door_count += 1
        try:
            shape = geom.create_shape(settings, door)
            geometry = shape.geometry
            raw_vertices = geometry.verts
            raw_faces = geometry.faces
        except Exception:
            continue

        transform = getattr(shape, "transformation", None)
        shape_matrix = getattr(transform, "matrix", None) if transform is not None else None
        placement_matrix = _object_placement_matrix(door)
        matrix = shape_matrix
        if matrix is None and placement_matrix is not None:
            matrix = placement_matrix
        elif matrix is not None and placement_matrix is not None:
            shape_origin = _matrix_transform(matrix, 0.0, 0.0, 0.0)
            placement_origin = _matrix_transform(placement_matrix, 0.0, 0.0, 0.0)
            if (
                abs(shape_origin[0]) < 1e-9
                and abs(shape_origin[1]) < 1e-9
                and abs(shape_origin[2]) < 1e-9
                and (
                    abs(placement_origin[0]) > 1e-9
                    or abs(placement_origin[1]) > 1e-9
                    or abs(placement_origin[2]) > 1e-9
                )
            ):
                matrix = placement_matrix
        model_origin_world = (0.0, 0.0, 0.0)
        if matrix is not None:
            model_origin_world = _matrix_transform(matrix, 0.0, 0.0, 0.0)
        material_names = _geometry_material_names(geometry)
        material_ids = tuple(getattr(geometry, "material_ids", ()) or ())
        rotating_ids = _door_rotating_material_ids(geometry, door)
        leaf_vertex_ids = _door_leaf_vertex_ids(geometry)
        hinge_vertex_ids_from_geometry = _door_hinge_vertex_ids(geometry)
        attachment_vertex_ids: set[int] = set()
        if rotating_ids:
            for face_index, material_id in enumerate(material_ids):
                if int(material_id) not in rotating_ids:
                    continue
                face_offset = face_index * 3
                if face_offset + 2 < len(raw_faces):
                    attachment_vertex_ids.update(
                        (
                            int(raw_faces[face_offset]),
                            int(raw_faces[face_offset + 1]),
                            int(raw_faces[face_offset + 2]),
                        )
                    )
        faces: list[tuple[int, int, int]] = []
        face_material_names: list[str] = []
        leaf_face_indexes: set[int] = set()
        for index in range(0, len(raw_faces), 3):
            face_index = index // 3
            a = int(raw_faces[index])
            b = int(raw_faces[index + 1])
            c = int(raw_faces[index + 2])
            faces.append((a, b, c))

            resolved_name = ""
            if face_index < len(material_ids):
                material_id = int(material_ids[face_index])
                resolved_name = material_names.get(material_id, "")
                if material_id in rotating_ids:
                    leaf_face_indexes.add(face_index)
            face_material_names.append(resolved_name or "Door frame")
            if (
                a in attachment_vertex_ids
                or b in attachment_vertex_ids
                or c in attachment_vertex_ids
                or a in leaf_vertex_ids
                or b in leaf_vertex_ids
                or c in leaf_vertex_ids
            ):
                leaf_face_indexes.add(face_index)
        if not leaf_face_indexes and faces:
            leaf_face_indexes = set(range(len(faces)))

        panel_specs = _door_panel_specs(
            door,
            math.degrees(angle),
            force_open=open_doors,
        )
        leaf_face_groups, fixed_leaf_material_faces = _split_leaf_faces(
            raw_vertices,
            raw_faces,
            leaf_face_indexes,
            len(panel_specs),
            face_material_names,
        )
        rebalanced_leaf_groups = _rebalance_two_leaf_groups_by_axis(
            raw_vertices,
            raw_faces,
            leaf_face_groups,
        )
        if rebalanced_leaf_groups is not None:
            leaf_face_groups = rebalanced_leaf_groups
        if fixed_leaf_material_faces:
            leaf_face_indexes.difference_update(fixed_leaf_material_faces)
        if len(leaf_face_groups) != len(panel_specs):
            panel_specs = panel_specs[: len(leaf_face_groups)]
        reflected = _matrix_xy_determinant(matrix) < 0.0
        panel_specs = _order_panel_specs_for_groups(
            raw_vertices,
            raw_faces,
            leaf_face_groups,
            panel_specs,
            reflected,
        )
        motion_by_vertex: dict[int, dict] = {}
        leaf_motions: list[dict] = []
        for group_index, panel_spec in enumerate(panel_specs):
            panel_side = str(panel_spec.get("side", "LEFT"))
            panel_angle_degrees = float(panel_spec.get("angle_degrees", 0.0) or 0.0)
            motion_kind = str(panel_spec.get("motion", "SWING"))
            slide_distance = float(panel_spec.get("slide_distance", 0.0) or 0.0)
            already_open_in_3d = bool(panel_spec.get("already_open_in_3d", False))
            group_faces = leaf_face_groups[group_index]
            group_vertices = {
                vertex_id
                for face_index in group_faces
                for vertex_id in faces[face_index]
            }
            if not group_vertices:
                continue
            xs = [float(raw_vertices[vertex_id * 3]) for vertex_id in group_vertices]
            ys = [float(raw_vertices[vertex_id * 3 + 1]) for vertex_id in group_vertices]
            zs = [float(raw_vertices[vertex_id * 3 + 2]) for vertex_id in group_vertices]
            width_axis = 0 if (max(xs) - min(xs)) >= (max(ys) - min(ys)) else 1
            secondary_axis = 1 - width_axis
            primary_values = xs if width_axis == 0 else ys
            secondary_values = ys if width_axis == 0 else xs
            local_side = (
                _opposite_door_hinge_side(panel_side) if reflected else panel_side
            )
            primary_min = min(primary_values)
            primary_max = max(primary_values)
            secondary_min = min(secondary_values)
            secondary_max = max(secondary_values)
            primary_span = max(primary_max - primary_min, 0.0)
            primary_tolerance = max(primary_span * 0.05, 1e-6)
            secondary_tolerance = max((secondary_max - secondary_min) * 0.05, 1e-6)
            group_hinge_vertices = [
                vertex_id
                for vertex_id in hinge_vertex_ids_from_geometry
                if (
                    primary_min - primary_tolerance
                    <= float(raw_vertices[vertex_id * 3 + width_axis])
                    <= primary_max + primary_tolerance
                    and secondary_min - secondary_tolerance
                    <= float(raw_vertices[vertex_id * 3 + secondary_axis])
                    <= secondary_max + secondary_tolerance
                )
            ]
            if group_hinge_vertices:
                near_min_side = [
                    vertex_id
                    for vertex_id in group_hinge_vertices
                    if abs(float(raw_vertices[vertex_id * 3 + width_axis]) - primary_min)
                    <= primary_tolerance
                ]
                near_max_side = [
                    vertex_id
                    for vertex_id in group_hinge_vertices
                    if abs(float(raw_vertices[vertex_id * 3 + width_axis]) - primary_max)
                    <= primary_tolerance
                ]
                if len(near_min_side) > len(near_max_side):
                    chosen_hinge_vertices = near_min_side
                elif len(near_max_side) > len(near_min_side):
                    chosen_hinge_vertices = near_max_side
                else:
                    chosen_hinge_vertices = (
                        near_min_side if local_side == "LEFT" else near_max_side
                    )
                if chosen_hinge_vertices:
                    hinge_primary = sum(
                        float(raw_vertices[vertex_id * 3 + width_axis])
                        for vertex_id in chosen_hinge_vertices
                    ) / len(chosen_hinge_vertices)
                    hinge_secondary = sum(
                        float(raw_vertices[vertex_id * 3 + secondary_axis])
                        for vertex_id in chosen_hinge_vertices
                    ) / len(chosen_hinge_vertices)
                else:
                    hinge_primary = (
                        primary_min if local_side == "LEFT" else primary_max
                    )
                    hinge_secondary = sum(
                        float(raw_vertices[vertex_id * 3 + secondary_axis])
                        for vertex_id in group_hinge_vertices
                    ) / len(group_hinge_vertices)
            else:
                hinge_primary = (
                    min(primary_values) if local_side == "LEFT" else max(primary_values)
                )
                hinge_secondary = (min(secondary_values) + max(secondary_values)) / 2.0
            if width_axis == 0:
                hinge_x, hinge_y = hinge_primary, hinge_secondary
            else:
                hinge_x, hinge_y = hinge_secondary, hinge_primary
            hinge_z = (min(zs) + max(zs)) / 2.0
            panel_angle = math.radians(max(-180.0, min(180.0, panel_angle_degrees)))
            signed_angle = panel_angle if local_side == "LEFT" else -panel_angle
            joint_angle = -signed_angle if reflected else signed_angle
            slide_delta_primary = 0.0
            if motion_kind == "SLIDING":
                slide_delta_primary = -slide_distance if local_side == "LEFT" else slide_distance
            slide_dx = slide_delta_primary if width_axis == 0 else 0.0
            slide_dy = slide_delta_primary if width_axis == 1 else 0.0
            if matrix is not None:
                world_hinge = _matrix_transform(matrix, hinge_x, hinge_y, hinge_z)
                world_center = _matrix_transform(
                    matrix,
                    (min(xs) + max(xs)) / 2.0,
                    (min(ys) + max(ys)) / 2.0,
                    hinge_z,
                )
                world_slide_end = _matrix_transform(
                    matrix,
                    hinge_x + slide_dx,
                    hinge_y + slide_dy,
                    hinge_z,
                )
            else:
                world_hinge = (hinge_x, hinge_y, hinge_z)
                world_center = (
                    (min(xs) + max(xs)) / 2.0,
                    (min(ys) + max(ys)) / 2.0,
                    hinge_z,
                )
                world_slide_end = (hinge_x + slide_dx, hinge_y + slide_dy, hinge_z)
            slide_vector_world = (
                (world_slide_end[0] - world_hinge[0]) * unit_scale,
                (world_slide_end[1] - world_hinge[1]) * unit_scale,
                (world_slide_end[2] - world_hinge[2]) * unit_scale,
            )
            motion = {
                "face_indexes": group_faces,
                "vertex_ids": group_vertices,
                "hinge_raw": (hinge_x, hinge_y, hinge_z),
                "hinge_world": tuple(value * unit_scale for value in world_hinge),
                "center_world": tuple(value * unit_scale for value in world_center),
                "signed_angle": signed_angle,
                "joint_angle": joint_angle,
                "side": panel_side,
                "motion_kind": motion_kind,
                "slide_vector_world": slide_vector_world,
                "already_open_in_3d": already_open_in_3d,
            }
            leaf_motions.append(motion)
            for vertex_id in group_vertices:
                motion_by_vertex[vertex_id] = motion

        if not leaf_motions:
            continue

        raw_vertices = list(raw_vertices)
        motion_by_vertex = {}
        for motion in leaf_motions:
            vertex_mapping: dict[int, int] = {}
            for vertex_id in sorted(motion["vertex_ids"]):
                source_offset = vertex_id * 3
                duplicate_vertex_id = len(raw_vertices) // 3
                raw_vertices.extend(raw_vertices[source_offset:source_offset + 3])
                vertex_mapping[vertex_id] = duplicate_vertex_id
                motion_by_vertex[duplicate_vertex_id] = motion
            remapped_faces: list[tuple[int, int, int]] = []
            for face_index in sorted(motion["face_indexes"]):
                a, b, c = faces[face_index]
                faces[face_index] = (
                    vertex_mapping.get(a, a),
                    vertex_mapping.get(b, b),
                    vertex_mapping.get(c, c),
                )
                remapped_faces.append(faces[face_index])
            motion["vertex_ids"] = {
                vertex_id
                for face in remapped_faces
                for vertex_id in face
            }

        transformed_vertices: list[tuple[float, float, float]] = []
        for index in range(0, len(raw_vertices), 3):
            vertex_id = index // 3
            x = float(raw_vertices[index])
            y = float(raw_vertices[index + 1])
            z = float(raw_vertices[index + 2])
            if matrix is not None:
                x, y, z = _matrix_transform(matrix, x, y, z)
            transformed_vertices.append((x * unit_scale, y * unit_scale, z * unit_scale))

        model_pose = tuple(value * unit_scale for value in model_origin_world)
        local_vertices = [
            (
                x - model_pose[0],
                y - model_pose[1],
                z - model_pose[2],
            )
            for x, y, z in transformed_vertices
        ]

        for attachment in _iter_door_leaf_attachments(ifc_file, door):
            try:
                attachment_shape = geom.create_shape(settings, attachment)
                attachment_geometry = attachment_shape.geometry
                attachment_raw_vertices = attachment_geometry.verts
                attachment_raw_faces = attachment_geometry.faces
            except Exception:
                continue

            attachment_transform = getattr(attachment_shape, "transformation", None)
            attachment_shape_matrix = (
                getattr(attachment_transform, "matrix", None)
                if attachment_transform is not None
                else None
            )
            attachment_matrix = attachment_shape_matrix
            if attachment_matrix is None:
                attachment_matrix = _object_placement_matrix(attachment)
            attachment_material_names = _geometry_material_names(attachment_geometry)
            attachment_material_ids = tuple(
                getattr(attachment_geometry, "material_ids", ()) or ()
            )
            attachment_vertex_offset = len(local_vertices)
            attachment_world_vertices: list[tuple[float, float, float]] = []

            for index in range(0, len(attachment_raw_vertices), 3):
                x = float(attachment_raw_vertices[index])
                y = float(attachment_raw_vertices[index + 1])
                z = float(attachment_raw_vertices[index + 2])
                if attachment_matrix is not None:
                    x, y, z = _matrix_transform(attachment_matrix, x, y, z)
                x *= unit_scale
                y *= unit_scale
                z *= unit_scale
                attachment_world_vertices.append((x, y, z))

            if not attachment_world_vertices:
                continue

            attachment_center = tuple(
                sum(vertex[axis] for vertex in attachment_world_vertices)
                / len(attachment_world_vertices)
                for axis in range(3)
            )
            nearest_motion = min(
                leaf_motions,
                key=lambda motion: math.dist(
                    attachment_center[:2],
                    motion["center_world"][:2],
                ),
            )
            local_vertices.extend(
                (
                    x - model_pose[0],
                    y - model_pose[1],
                    z - model_pose[2],
                )
                for x, y, z in attachment_world_vertices
            )

            for index in range(0, len(attachment_raw_faces), 3):
                face_index = len(faces)
                faces.append(
                    (
                        attachment_vertex_offset + int(attachment_raw_faces[index]),
                        attachment_vertex_offset + int(attachment_raw_faces[index + 1]),
                        attachment_vertex_offset + int(attachment_raw_faces[index + 2]),
                    )
                )
                material_name = "Door hardware"
                attachment_face_index = index // 3
                if attachment_face_index < len(attachment_material_ids):
                    material_id = int(attachment_material_ids[attachment_face_index])
                    material_name = attachment_material_names.get(material_id, material_name)
                face_material_names.append(material_name)
                leaf_face_indexes.add(face_index)
                nearest_motion["face_indexes"].add(face_index)

        if not faces or not leaf_face_indexes:
            continue

        frame_face_indexes = set(range(len(faces))) - leaf_face_indexes
        frame_vertices, frame_faces, frame_faces_by_material = _extract_face_subset(
            local_vertices,
            faces,
            face_material_names,
            frame_face_indexes,
            "Door frame",
        )
        leaves: list[dict] = []
        for motion_index, motion in enumerate(leaf_motions, start=1):
            leaf_vertices, leaf_faces, leaf_faces_by_material = _extract_face_subset(
                local_vertices,
                faces,
                face_material_names,
                motion["face_indexes"],
                "Door leaf",
            )
            if not leaf_faces:
                continue
            hinge_x, hinge_y, hinge_z = motion["hinge_world"]
            hinge_local = (
                hinge_x - model_pose[0],
                hinge_y - model_pose[1],
                hinge_z - model_pose[2],
            )
            joint_angle = motion["joint_angle"]
            if open_doors and not motion.get("already_open_in_3d", False):
                if motion["motion_kind"] == "SLIDING":
                    sx, sy, sz = motion["slide_vector_world"]
                    leaf_vertices = [
                        (x + sx, y + sy, z + sz)
                        for x, y, z in leaf_vertices
                    ]
                else:
                    door_x_axis, door_y_axis = _matrix_xy_basis(matrix)
                    hinge_world = motion["hinge_world"]
                    leaf_vertices = [
                        _rotate_point_in_door_plane(
                            (
                                x + model_pose[0],
                                y + model_pose[1],
                                z + model_pose[2],
                            ),
                            hinge_world,
                            joint_angle,
                            door_x_axis,
                            door_y_axis,
                        )
                        for x, y, z in leaf_vertices
                    ]
                    leaf_vertices = [
                        (
                            x - model_pose[0],
                            y - model_pose[1],
                            z - model_pose[2],
                        )
                        for x, y, z in leaf_vertices
                    ]
            leaves.append(
                {
                    "name": f"leaf_{motion_index}",
                    "side": motion["side"],
                    "hinge_position": hinge_local,
                    "open_angle_radians": joint_angle if motion["motion_kind"] != "SLIDING" else 0.0,
                    "vertices": leaf_vertices,
                    "faces": leaf_faces,
                    "faces_by_material": leaf_faces_by_material,
                }
            )
        if not leaves:
            continue
        if not frame_faces:
            frame_vertices, frame_faces, frame_faces_by_material = _placeholder_frame_from_hinge(
                leaves[0]["hinge_position"]
            )

        extracted_models.append(
            {
                "door": door,
                "model_pose": model_pose,
                "frame_vertices": frame_vertices,
                "frame_faces": frame_faces,
                "frame_faces_by_material": frame_faces_by_material,
                "leaves": leaves,
            }
        )

    return extracted_models, door_count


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


def calculate_face_normal(
    vertices: list[tuple[float, float, float]],
    face: tuple[int, int, int],
) -> tuple[float, float, float]:
    a, b, c = face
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
    length = math.sqrt(sum(value * value for value in normal))
    if length <= 1e-12:
        return (0.0, 0.0, 1.0)
    return tuple(value / length for value in normal)


def write_glb(
    path: Path,
    vertices: Iterable[tuple[float, float, float]],
    faces_by_material: dict[str, list[tuple[int, int, int]]],
    ifc_file,
    ifc_path: Path,
    material_mode: str = "TX",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = list(vertices)
    material_faces: list[tuple[str, list[tuple[int, int, int]]]] = [
        (name, faces) for name, faces in faces_by_material.items() if faces
    ]
    all_faces = [face for _, grouped_faces in material_faces for face in grouped_faces]
    if not vertices or not all_faces:
        raise ConversionError("No wall or slab geometry was produced by the IFC conversion")
    unit_scale = get_unit_scale(ifc_file)
    properties_by_material = {
        material_name: extract_ifc_material_properties(ifc_file, ifc_path, material_name)
        for material_name, _ in material_faces
    }
    expanded_vertices: list[tuple[float, float, float]] = []
    expanded_normals: list[tuple[float, float, float]] = []
    expanded_uvs: list[tuple[float, float]] = []
    expanded_faces_by_material: list[tuple[str, list[tuple[int, int, int]]]] = []

    for material_name, grouped_faces in material_faces:
        properties = properties_by_material[material_name]
        texture_size = properties.get("texture_size", (1.0, 1.0))
        texture_width = float(texture_size[0]) * unit_scale
        texture_height = float(texture_size[1]) * unit_scale
        expanded_grouped_faces: list[tuple[int, int, int]] = []
        for a, b, c in grouped_faces:
            normal = calculate_face_normal(vertices, (a, b, c))
            absolute_normal = tuple(abs(value) for value in normal)
            dominant_axis = max(range(3), key=absolute_normal.__getitem__)
            if dominant_axis == 0:
                u_axis, v_axis = 1, 2
            elif dominant_axis == 1:
                u_axis, v_axis = 0, 2
            else:
                u_axis, v_axis = 0, 1

            expanded_face: list[int] = []
            for source_vertex_id in (a, b, c):
                vertex = vertices[source_vertex_id]
                expanded_face.append(len(expanded_vertices))
                expanded_vertices.append(vertex)
                expanded_normals.append(normal)
                expanded_uvs.append(
                    (
                        vertex[u_axis] / texture_width if texture_width > 1e-9 else 0.0,
                        vertex[v_axis] / texture_height if texture_height > 1e-9 else 0.0,
                    )
                )
            expanded_grouped_faces.append(
                (expanded_face[0], expanded_face[1], expanded_face[2])
            )
        expanded_faces_by_material.append((material_name, expanded_grouped_faces))

    position_data = bytearray()
    for x, y, z in expanded_vertices:
        position_data.extend(struct.pack("<fff", x, y, z))

    normal_data = bytearray()
    for nx, ny, nz in expanded_normals:
        normal_data.extend(struct.pack("<fff", nx, ny, nz))

    uv_data = bytearray()
    for u, v in expanded_uvs:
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
            "count": len(expanded_vertices),
            "type": "VEC3",
        },
        {
            "bufferView": 1,
            "componentType": 5126,
            "count": len(expanded_vertices),
            "type": "VEC3",
        },
        {
            "bufferView": 2,
            "componentType": 5126,
            "count": len(expanded_vertices),
            "type": "VEC2",
        },
    ]
    primitives = []
    materials = []
    images = []
    textures = []
    samplers = []

    for material_index, (material_name, grouped_faces) in enumerate(expanded_faces_by_material):
        resolved_name, base_color, roughness, metallic = material_appearance(material_name)
        properties = properties_by_material[material_name]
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
        texture_info = properties.get("texture") if material_mode == "TX" else None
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
            samplers.append({
                "magFilter": 9729,
                "minFilter": 9987,
                "wrapS": 10497 if properties.get("repeat_s", True) else 33071,
                "wrapT": 10497 if properties.get("repeat_t", True) else 33071,
            })
            textures.append({
                "sampler": len(samplers) - 1,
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

    position_values = [value for vertex in expanded_vertices for value in vertex]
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
    link_name: str = "walls",
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    collision_mesh_uri = xml_escape(f"meshes/{collision_mesh_name}")
    visual_mesh_uri = xml_escape(f"meshes/{visual_mesh_name}")
    model_name = xml_escape(model_name)
    link_name = xml_escape(link_name)
    collision_name = f"{link_name}_collision"
    visual_name = f"{link_name}_visual"

    content = f"""<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="{model_name}">
    <static>true</static>
    <link name="{link_name}">
      <collision name="{collision_name}">
        <geometry>
          <mesh>
            <uri>{collision_mesh_uri}</uri>
          </mesh>
        </geometry>
      </collision>
      <visual name="{visual_name}">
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


def write_door_model(
    path: Path,
    model_name: str,
    frame_collision_mesh_name: str,
    frame_visual_mesh_name: str,
    leaves: list[dict],
    open_doors: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    model_name = xml_escape(model_name)
    frame_collision_mesh_uri = xml_escape(f"meshes/{frame_collision_mesh_name}")
    frame_visual_mesh_uri = xml_escape(f"meshes/{frame_visual_mesh_name}")

    content = f"""<?xml version="1.0" ?>
<sdf version="1.7">
  <model name="{model_name}">
    <static>{'true' if open_doors else 'false'}</static>
    <link name="frame_link">
      <collision name="frame_collision">
        <geometry>
          <mesh>
            <uri>{frame_collision_mesh_uri}</uri>
          </mesh>
        </geometry>
      </collision>
      <visual name="frame_visual">
        <geometry>
          <mesh>
            <uri>{frame_visual_mesh_uri}</uri>
          </mesh>
        </geometry>
      </visual>
    </link>
"""
    if not open_doors:
        content += """    <joint name="frame_fixed_joint" type="fixed">
      <parent>world</parent>
      <child>frame_link</child>
    </joint>
"""
    for leaf_index, leaf in enumerate(leaves, start=1):
        link_name = xml_escape(leaf["link_name"])
        joint_name = xml_escape(leaf["joint_name"])
        leaf_collision_mesh_uri = xml_escape(f"meshes/{leaf['collision_mesh_name']}")
        leaf_visual_mesh_uri = xml_escape(f"meshes/{leaf['visual_mesh_name']}")
        hinge_x, hinge_y, hinge_z = leaf["hinge_position"]
        open_angle = max(-math.pi, min(math.pi, float(leaf["open_angle_radians"])))
        if open_angle < 0.0:
            lower_angle = open_angle
            upper_angle = 0.0
        else:
            lower_angle = 0.0
            upper_angle = open_angle
        content += f"""    <link name="{link_name}">
      <collision name="{link_name}_collision">
        <geometry>
          <mesh>
            <uri>{leaf_collision_mesh_uri}</uri>
          </mesh>
        </geometry>
      </collision>
      <visual name="{link_name}_visual">
        <geometry>
          <mesh>
            <uri>{leaf_visual_mesh_uri}</uri>
          </mesh>
        </geometry>
      </visual>
    </link>
"""
        if open_doors:
            content += f"""    <joint name="{joint_name}_fixed" type="fixed">
      <parent>frame_link</parent>
      <child>{link_name}</child>
    </joint>
"""
        else:
            content += f"""    <joint name="{joint_name}" type="revolute">
      <parent>frame_link</parent>
      <child>{link_name}</child>
      <pose>{hinge_x:.6f} {hinge_y:.6f} {hinge_z:.6f} 0 0 0</pose>
      <axis>
        <xyz>0 0 1</xyz>
        <limit>
          <lower>{lower_angle:.6f}</lower>
          <upper>{upper_angle:.6f}</upper>
        </limit>
      </axis>
    </joint>
"""
    content += """  </model>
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
    world_name: str,
    vertices: Iterable[tuple[float, float, float]],
    include_models: list[tuple],
    metadata: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    world_name = xml_escape(world_name)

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

    metadata_comment = ""
    if metadata:
        for key, value in metadata.items():
            metadata_comment += f"    <!-- {xml_escape(str(key))}: {xml_escape(str(value))} -->\n"

    content = f"""<?xml version="1.0" ?>
<sdf version="1.7">
  <world name="{world_name}">
{metadata_comment}

    <!-- Core simulation systems -->
    <plugin filename="gz-sim-physics-system"
            name="gz::sim::systems::Physics"/>

    <plugin filename="gz-sim-sensors-system"
            name="gz::sim::systems::Sensors"/>

    <plugin filename="gz-sim-scene-broadcaster-system"
            name="gz::sim::systems::SceneBroadcaster"/>

    <plugin filename="gz-sim-user-commands-system"
            name="gz::sim::systems::UserCommands"/>

    <plugin filename="gz-sim-imu-system"
            name="gz::sim::systems::Imu"/>

        <scene>
        <grid>false</grid>
        </scene>
      
    <physics name='default_physics' default='0' type='ode'>
        <max_step_size>0.001</max_step_size>
        <!-- <max_step_size>0.0005</max_step_size> -->
        <real_time_factor>1</real_time_factor>
        <!-- 
        To make your simulation run at a normal speed and ensure your ROS 2 topics publish at a reliable, 
        steady frequency, you need to sync the math.
        The calculation is: max_step_size × real_time_update_rate = real_time_factor.
        If you want a target Real Time Factor (RTF) of 1 (real life speed) with a step size of 0.001, 
        your rate must be 1000-->
        <real_time_update_rate>1000</real_time_update_rate>
        <ode>
            <solver>
              <thread_position_correction>1</thread_position_correction>
              <island_threads>3</island_threads>
            </solver>
          </ode>
     </physics>
"""
    for include_entry in include_models:
        include_model_name = include_entry[0]
        include_pose = include_entry[1]
        include_instance_name = include_entry[2] if len(include_entry) > 2 else None
        escaped_include_name = xml_escape(include_model_name)
        pose_x, pose_y, pose_z = include_pose
        name_element = (
            f"      <name>{xml_escape(include_instance_name)}</name>\n"
            if include_instance_name is not None
            else ""
        )
        content += f"""    <include>
{name_element}"""
        content += f"""      <uri>../models/{escaped_include_name}</uri>
      <pose>{pose_x:.6f} {pose_y:.6f} {pose_z:.6f} 0 0 0</pose>
    </include>
"""

    content += f"""    <light type="directional" name="sun">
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


def _point_in_triangle_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    tolerance: float = 1e-12,
) -> bool:
    denominator = ((by - cy) * (ax - cx)) + ((cx - bx) * (ay - cy))
    if abs(denominator) <= tolerance:
        return False
    alpha = (((by - cy) * (px - cx)) + ((cx - bx) * (py - cy))) / denominator
    beta = (((cy - ay) * (px - cx)) + ((ax - cx) * (py - cy))) / denominator
    gamma = 1.0 - alpha - beta
    return (
        alpha >= -tolerance
        and beta >= -tolerance
        and gamma >= -tolerance
    )


def _mark_segment_on_grid(
    occupied: list[list[bool]],
    min_x: float,
    min_y: float,
    resolution: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> int:
    height_px = len(occupied)
    if height_px == 0:
        return 0
    width_px = len(occupied[0])
    if width_px == 0:
        return 0

    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    steps = max(1, int(math.ceil(length / max(resolution * 0.5, 1e-9))))
    newly_marked = 0
    for step in range(steps + 1):
        t = step / steps
        x = x1 + dx * t
        y = y1 + dy * t
        col = int(math.floor((x - min_x) / resolution))
        row_cart = int(math.floor((y - min_y) / resolution))
        if not (0 <= col < width_px and 0 <= row_cart < height_px):
            continue
        image_row = (height_px - 1) - row_cart
        if not occupied[image_row][col]:
            occupied[image_row][col] = True
            newly_marked += 1
    return newly_marked


def _fill_enclosed_free_regions(occupied: list[list[bool]]) -> None:
    height_px = len(occupied)
    if height_px == 0:
        return
    width_px = len(occupied[0])
    if width_px == 0:
        return

    reachable = [[False] * width_px for _ in range(height_px)]
    queue: deque[tuple[int, int]] = deque()

    def enqueue_if_free(row: int, col: int) -> None:
        if not (0 <= row < height_px and 0 <= col < width_px):
            return
        if occupied[row][col] or reachable[row][col]:
            return
        reachable[row][col] = True
        queue.append((row, col))

    for col in range(width_px):
        enqueue_if_free(0, col)
        enqueue_if_free(height_px - 1, col)
    for row in range(height_px):
        enqueue_if_free(row, 0)
        enqueue_if_free(row, width_px - 1)

    while queue:
        row, col = queue.popleft()
        enqueue_if_free(row - 1, col)
        enqueue_if_free(row + 1, col)
        enqueue_if_free(row, col - 1)
        enqueue_if_free(row, col + 1)

    for row in range(height_px):
        for col in range(width_px):
            if not occupied[row][col] and not reachable[row][col]:
                occupied[row][col] = True


def write_nav2_occupancy_map(
    maps_dir: Path,
    map_name: str,
    vertices: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    resolution: float,
    padding: float,
    floor_clearance: float,
    scan_height: float,
    fill_wall_areas: bool,
) -> tuple[Path, Path] | None:
    if not vertices or not faces:
        return None

    xs = [vertex[0] for vertex in vertices]
    ys = [vertex[1] for vertex in vertices]
    min_x = min(xs) - padding
    max_x = max(xs) + padding
    min_y = min(ys) - padding
    max_y = max(ys) + padding

    width_m = max_x - min_x
    height_m = max_y - min_y
    if width_m <= 0.0 or height_m <= 0.0:
        return None

    width_px = max(1, int(math.ceil(width_m / resolution)))
    height_px = max(1, int(math.ceil(height_m / resolution)))
    occupied = [[False] * width_px for _ in range(height_px)]
    occupied_cells_count = 0

    min_z = min(vertex[2] for vertex in vertices)
    z_clearance_cutoff = min_z + floor_clearance
    z_scan_plane = min_z + scan_height
    z_tolerance = 1e-9

    for face in faces:
        a, b, c = face
        ax, ay, az = vertices[a]
        bx, by, bz = vertices[b]
        cx, cy, cz = vertices[c]
        if max(az, bz, cz) <= z_clearance_cutoff:
            continue
        if z_scan_plane < min(az, bz, cz) or z_scan_plane > max(az, bz, cz):
            continue

        edge_points: list[tuple[float, float]] = []
        triangle_points = (
            (ax, ay, az),
            (bx, by, bz),
            (cx, cy, cz),
        )
        for start_index, end_index in ((0, 1), (1, 2), (2, 0)):
            sx, sy, sz = triangle_points[start_index]
            ex, ey, ez = triangle_points[end_index]
            start_delta = sz - z_scan_plane
            end_delta = ez - z_scan_plane
            if abs(start_delta) <= z_tolerance and abs(end_delta) <= z_tolerance:
                edge_points.append((sx, sy))
                edge_points.append((ex, ey))
                continue
            if abs(start_delta) <= z_tolerance:
                edge_points.append((sx, sy))
                continue
            if abs(end_delta) <= z_tolerance:
                edge_points.append((ex, ey))
                continue
            if start_delta * end_delta < 0.0:
                ratio = (z_scan_plane - sz) / (ez - sz)
                edge_points.append((sx + (ex - sx) * ratio, sy + (ey - sy) * ratio))

        deduped_points: list[tuple[float, float]] = []
        for point in edge_points:
            if any(
                abs(point[0] - candidate[0]) <= 1e-9
                and abs(point[1] - candidate[1]) <= 1e-9
                for candidate in deduped_points
            ):
                continue
            deduped_points.append(point)
        if len(deduped_points) >= 2:
            start_point = deduped_points[0]
            end_point = deduped_points[1]
            if len(deduped_points) > 2:
                max_distance = -1.0
                for start_candidate in range(len(deduped_points)):
                    for end_candidate in range(start_candidate + 1, len(deduped_points)):
                        current_distance = math.dist(
                            deduped_points[start_candidate],
                            deduped_points[end_candidate],
                        )
                        if current_distance > max_distance:
                            max_distance = current_distance
                            start_point = deduped_points[start_candidate]
                            end_point = deduped_points[end_candidate]
            occupied_cells_count += _mark_segment_on_grid(
                occupied,
                min_x,
                min_y,
                resolution,
                start_point[0],
                start_point[1],
                end_point[0],
                end_point[1],
            )

        projected_area = abs(
            (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        )
        if projected_area <= 1e-12:
            continue

        tri_min_x = min(ax, bx, cx)
        tri_max_x = max(ax, bx, cx)
        tri_min_y = min(ay, by, cy)
        tri_max_y = max(ay, by, cy)

        min_col = max(0, int(math.floor((tri_min_x - min_x) / resolution)))
        max_col = min(width_px - 1, int(math.floor((tri_max_x - min_x) / resolution)))
        min_row_cart = max(0, int(math.floor((tri_min_y - min_y) / resolution)))
        max_row_cart = min(height_px - 1, int(math.floor((tri_max_y - min_y) / resolution)))
        if min_col > max_col or min_row_cart > max_row_cart:
            continue

        for row_cart in range(min_row_cart, max_row_cart + 1):
            sample_y = min_y + (row_cart + 0.5) * resolution
            image_row = (height_px - 1) - row_cart
            for col in range(min_col, max_col + 1):
                sample_x = min_x + (col + 0.5) * resolution
                if _point_in_triangle_2d(
                    sample_x,
                    sample_y,
                    ax,
                    ay,
                    bx,
                    by,
                    cx,
                    cy,
                ):
                    if not occupied[image_row][col]:
                        occupied[image_row][col] = True
                        occupied_cells_count += 1

    if occupied_cells_count == 0:
        for face in faces:
            a, b, c = face
            ax, ay, az = vertices[a]
            bx, by, bz = vertices[b]
            cx, cy, cz = vertices[c]
            if max(az, bz, cz) <= z_clearance_cutoff:
                continue
            projected_area = abs(
                (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            )
            if projected_area <= 1e-12:
                continue

            tri_min_x = min(ax, bx, cx)
            tri_max_x = max(ax, bx, cx)
            tri_min_y = min(ay, by, cy)
            tri_max_y = max(ay, by, cy)

            min_col = max(0, int(math.floor((tri_min_x - min_x) / resolution)))
            max_col = min(width_px - 1, int(math.floor((tri_max_x - min_x) / resolution)))
            min_row_cart = max(0, int(math.floor((tri_min_y - min_y) / resolution)))
            max_row_cart = min(height_px - 1, int(math.floor((tri_max_y - min_y) / resolution)))
            if min_col > max_col or min_row_cart > max_row_cart:
                continue

            for row_cart in range(min_row_cart, max_row_cart + 1):
                sample_y = min_y + (row_cart + 0.5) * resolution
                image_row = (height_px - 1) - row_cart
                for col in range(min_col, max_col + 1):
                    sample_x = min_x + (col + 0.5) * resolution
                    if _point_in_triangle_2d(
                        sample_x,
                        sample_y,
                        ax,
                        ay,
                        bx,
                        by,
                        cx,
                        cy,
                    ):
                        occupied[image_row][col] = True

    if fill_wall_areas:
        _fill_enclosed_free_regions(occupied)

    maps_dir.mkdir(parents=True, exist_ok=True)
    map_basename = safe_name(map_name)
    pgm_path = maps_dir / f"{map_basename}.pgm"
    yaml_path = maps_dir / f"{map_basename}.yaml"

    with pgm_path.open("wb") as pgm_output:
        pgm_output.write(f"P5\n{width_px} {height_px}\n255\n".encode("ascii"))
        for row in occupied:
            pgm_output.write(bytes(0 if cell else 254 for cell in row))

    yaml_path.write_text(
        "\n".join(
            (
                f"image: {pgm_path.name}",
                "mode: trinary",
                f"resolution: {resolution:.6f}",
                f"origin: [{min_x:.6f}, {min_y:.6f}, 0.0]",
                "negate: 0",
                "occupied_thresh: 0.65",
                "free_thresh: 0.25",
            )
        )
        + "\n",
        encoding="utf-8",
    )

    return pgm_path, yaml_path


def _append_transformed_mesh(
    target_vertices: list[tuple[float, float, float]],
    target_faces: list[tuple[int, int, int]],
    source_vertices: list[tuple[float, float, float]],
    source_faces: list[tuple[int, int, int]],
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    offset = len(target_vertices)
    tx, ty, tz = translation
    target_vertices.extend(
        (x + tx, y + ty, z + tz)
        for x, y, z in source_vertices
    )
    target_faces.extend(
        (a + offset, b + offset, c + offset)
        for a, b, c in source_faces
    )


def export_scoped_world(
    ifc_file,
    ifc_path: Path,
    output_package: Path,
    world_name: str,
    material_mode: str,
    include_doors: bool,
    open_doors: bool,
    door_angle: float,
    walls: list[object],
    slabs: list[object],
    windows: list[object],
    doors: list[object],
    scope_label: str,
    metadata: dict[str, str] | None = None,
    generate_nav2_maps: bool = True,
    nav2_map_resolution: float = 0.05,
    nav2_map_padding: float = 0.5,
    nav2_floor_clearance: float = 0.05,
    nav2_scan_height: float = 0.2,
    nav2_fill_wall_areas: bool = False,
) -> tuple[Path | None, Path | None, int]:
    wall_vertices, wall_faces, wall_faces_by_material, _ = extract_wall_triangles(ifc_file, walls)
    slab_vertices, slab_faces, slab_faces_by_material, _ = extract_slab_triangles(ifc_file, slabs)
    window_vertices, window_faces, window_faces_by_material, _ = extract_window_triangles(ifc_file, windows)

    models_dir = output_package / "models"
    worlds_dir = output_package / "worlds"
    include_models: list[tuple[str, tuple[float, float, float], str]] = []
    all_vertices: list[tuple[float, float, float]] = []
    occupancy_vertices: list[tuple[float, float, float]] = list(wall_vertices)
    occupancy_faces: list[tuple[int, int, int]] = list(wall_faces)
    visual_mesh_path: Path | None = None

    structure_vertices, structure_faces, structure_faces_by_material = _merge_geometry(
        wall_vertices,
        wall_faces,
        wall_faces_by_material,
        slab_vertices,
        slab_faces,
        slab_faces_by_material,
    )
    structure_vertices, structure_faces, structure_faces_by_material = _merge_geometry(
        structure_vertices,
        structure_faces,
        structure_faces_by_material,
        window_vertices,
        window_faces,
        window_faces_by_material,
    )
    if structure_vertices and structure_faces:
        structure_model_name = f"{world_name}_{scope_label}"
        structure_model_dir = models_dir / structure_model_name
        structure_meshes_dir = structure_model_dir / "meshes"
        structure_collision_mesh_name = "structure.obj"
        structure_visual_mesh_name = "structure.glb"
        write_obj(
            structure_meshes_dir / structure_collision_mesh_name,
            structure_vertices,
            structure_faces,
        )
        visual_mesh_path = structure_meshes_dir / structure_visual_mesh_name
        write_glb(
            visual_mesh_path,
            structure_vertices,
            structure_faces_by_material,
            ifc_file,
            ifc_path,
            material_mode,
        )
        write_model(
            structure_model_dir / "model.sdf",
            structure_model_name,
            structure_collision_mesh_name,
            structure_visual_mesh_name,
            "structure",
        )
        write_model_config(structure_model_dir / "model.config", structure_model_name)
        include_models.append((structure_model_name, (0.0, 0.0, 0.0), f"{structure_model_name}_instance"))
        all_vertices.extend(structure_vertices)

    converted_door_count = 0
    if include_doors and doors:
        resolved_door_angle = 90.0 if open_doors else door_angle
        extracted_door_models, converted_door_count = extract_door_models(
            ifc_file,
            doors,
            open_doors=open_doors,
            door_angle_degrees=resolved_door_angle,
        )
        used_door_model_names: set[str] = set()
        used_instance_names: set[str] = set()
        for model_index, door_model in enumerate(extracted_door_models, start=1):
            door = door_model["door"]
            type_key, type_name = _door_type_key(door)
            instance_id = safe_name(
                getattr(door, "GlobalId", "")
                or getattr(door, "Tag", "")
                or f"door_{model_index}"
            )
            type_id = safe_name(type_name or type_key or f"door_type_{model_index}")
            door_model_name = f"{world_name}_door_{type_id}_{instance_id}"
            suffix_index = 2
            while door_model_name in used_door_model_names:
                door_model_name = f"{world_name}_door_{type_id}_{instance_id}_{suffix_index}"
                suffix_index += 1
            used_door_model_names.add(door_model_name)

            door_model_dir = models_dir / door_model_name
            door_meshes_dir = door_model_dir / "meshes"
            frame_collision_mesh_name = "frame.obj"
            frame_visual_mesh_name = "frame.glb"

            write_obj(
                door_meshes_dir / frame_collision_mesh_name,
                door_model["frame_vertices"],
                door_model["frame_faces"],
            )
            write_glb(
                door_meshes_dir / frame_visual_mesh_name,
                door_model["frame_vertices"],
                door_model["frame_faces_by_material"],
                ifc_file,
                ifc_path,
                material_mode,
            )
            sdf_leaves: list[dict] = []
            for leaf_index, leaf in enumerate(door_model["leaves"], start=1):
                leaf_collision_mesh_name = f"leaf_{leaf_index}.obj"
                leaf_visual_mesh_name = f"leaf_{leaf_index}.glb"
                write_obj(
                    door_meshes_dir / leaf_collision_mesh_name,
                    leaf["vertices"],
                    leaf["faces"],
                )
                write_glb(
                    door_meshes_dir / leaf_visual_mesh_name,
                    leaf["vertices"],
                    leaf["faces_by_material"],
                    ifc_file,
                    ifc_path,
                    material_mode,
                )
                sdf_leaves.append(
                    {
                        **leaf,
                        "link_name": "leaf_link" if len(door_model["leaves"]) == 1 else f"leaf_link_{leaf_index}",
                        "joint_name": "hinge_joint" if len(door_model["leaves"]) == 1 else f"hinge_joint_{leaf_index}",
                        "collision_mesh_name": leaf_collision_mesh_name,
                        "visual_mesh_name": leaf_visual_mesh_name,
                    }
                )
                all_vertices.extend(leaf["vertices"])
            write_door_model(
                door_model_dir / "model.sdf",
                door_model_name,
                frame_collision_mesh_name,
                frame_visual_mesh_name,
                sdf_leaves,
                open_doors=open_doors,
            )
            write_model_config(door_model_dir / "model.config", door_model_name)
            all_vertices.extend(door_model["frame_vertices"])
            for leaf in door_model["leaves"]:
                _append_transformed_mesh(
                    occupancy_vertices,
                    occupancy_faces,
                    leaf["vertices"],
                    leaf["faces"],
                    door_model["model_pose"],
                )
            instance_name = f"{door_model_name}_instance"
            suffix_index = 2
            while instance_name in used_instance_names:
                instance_name = f"{door_model_name}_instance_{suffix_index}"
                suffix_index += 1
            used_instance_names.add(instance_name)
            include_models.append(
                (door_model_name, door_model["model_pose"], instance_name)
            )

    if not all_vertices:
        return None, visual_mesh_path, converted_door_count

    world_path = worlds_dir / f"{world_name}.world"
    write_world(world_path, world_name, all_vertices, include_models, metadata=metadata)
    if generate_nav2_maps:
        write_nav2_occupancy_map(
            output_package / "maps",
            world_name,
            occupancy_vertices,
            occupancy_faces,
            nav2_map_resolution,
            nav2_map_padding,
            nav2_floor_clearance,
            nav2_scan_height,
            nav2_fill_wall_areas,
        )
    return world_path, visual_mesh_path, converted_door_count


def convert(
    ifc_path: Path,
    output_package: Path,
    level_of_detail: str,
    include_doors: bool = False,
    open_doors: bool = False,
    door_angle: float = 90.0,
    material_mode: str = "TX",
    generate_nav2_maps: bool = True,
    nav2_map_resolution: float = 0.05,
    nav2_map_padding: float = 0.5,
    nav2_floor_clearance: float = 0.05,
    nav2_scan_height: float = 0.2,
    nav2_fill_wall_areas: bool = False,
) -> tuple[Path, Path, int, int]:
    if not ifc_path.is_file():
        raise ConversionError(f"IFC input file not found: {ifc_path}")

    level_of_detail = level_of_detail.strip()
    normalized_level = re.sub(r"[^A-Za-z0-9]+", "", level_of_detail).lower()
    allowed_levels = {"wallsonly", "wallsanddoors", "wallsandopendoors"}
    if normalized_level not in allowed_levels:
        raise ConversionError(
            f"Unsupported level of detail '{level_of_detail}'. Supported levels: WallsOnly, WallsAndDoors, WallsAndOpenDoors"
        )

    material_mode = material_mode.strip().upper()
    if material_mode not in {"TX", "CO"}:
        raise ConversionError(
            f"Unsupported material mode '{material_mode}'. Supported modes: TX (textures), CO (colors)"
        )
    if nav2_map_resolution <= 0.0:
        raise ConversionError("Nav2 map resolution must be greater than 0")
    if nav2_map_padding < 0.0:
        raise ConversionError("Nav2 map padding must be greater than or equal to 0")
    if nav2_floor_clearance < 0.0:
        raise ConversionError("Nav2 floor clearance must be greater than or equal to 0")
    if nav2_scan_height < 0.0:
        raise ConversionError("Nav2 scan height must be greater than or equal to 0")

    include_doors = include_doors or normalized_level in ("wallsanddoors", "wallsandopendoors") or open_doors
    open_doors = open_doors or normalized_level == "wallsandopendoors"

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
    wall_vertices, wall_faces, wall_faces_by_material, wall_count = extract_wall_triangles(ifc_file, walls)
    slabs = collect_slabs(ifc_file)
    slab_vertices, slab_faces, slab_faces_by_material, slab_count = extract_slab_triangles(ifc_file, slabs)
    windows = collect_windows(ifc_file)
    window_vertices, window_faces, window_faces_by_material, _window_count = extract_window_triangles(ifc_file, windows)
    door_count = 0

    base_name = safe_name(ifc_path.stem)
    if open_doors:
        lod_name = "WallsAndOpenDoors"
    elif include_doors:
        lod_name = "WallsAndDoors"
    else:
        lod_name = "WallsOnly"

    world_name = f"{base_name}_{lod_name}_{material_mode}"
    walls_model_name = f"{world_name}_walls"
    walls_collision_mesh_name = f"{base_name}_{lod_name}_{material_mode}_walls.obj"
    walls_visual_mesh_name = f"{base_name}_{lod_name}_{material_mode}_walls.glb"

    models_dir = output_package / "models"
    model_dir = models_dir / walls_model_name
    meshes_dir = model_dir / "meshes"
    worlds_dir = output_package / "worlds"
    collision_mesh_path = meshes_dir / walls_collision_mesh_name
    visual_mesh_path = meshes_dir / walls_visual_mesh_name
    world_path = worlds_dir / f"{world_name}.world"

    include_models: list[tuple[str, tuple[float, float, float]]] = []
    all_vertices = list(wall_vertices)
    occupancy_vertices: list[tuple[float, float, float]] = list(wall_vertices)
    occupancy_faces: list[tuple[int, int, int]] = list(wall_faces)

    if wall_vertices and wall_faces:
        write_obj(collision_mesh_path, wall_vertices, wall_faces)
        write_glb(
            visual_mesh_path,
            wall_vertices,
            wall_faces_by_material,
            ifc_file,
            ifc_path,
            material_mode,
        )
        write_model(
            model_dir / "model.sdf",
            walls_model_name,
            walls_collision_mesh_name,
            walls_visual_mesh_name,
        )
        write_model_config(model_dir / "model.config", walls_model_name)
        include_models.append((walls_model_name, (0.0, 0.0, 0.0)))

    if slab_vertices and slab_faces:
        slabs_model_name = f"{world_name}_slabs"
        slabs_collision_mesh_name = f"{base_name}_{lod_name}_{material_mode}_slabs.obj"
        slabs_visual_mesh_name = f"{base_name}_{lod_name}_{material_mode}_slabs.glb"
        slabs_model_dir = models_dir / slabs_model_name
        slabs_meshes_dir = slabs_model_dir / "meshes"
        write_obj(slabs_meshes_dir / slabs_collision_mesh_name, slab_vertices, slab_faces)
        write_glb(
            slabs_meshes_dir / slabs_visual_mesh_name,
            slab_vertices,
            slab_faces_by_material,
            ifc_file,
            ifc_path,
            material_mode,
        )
        write_model(
            slabs_model_dir / "model.sdf",
            slabs_model_name,
            slabs_collision_mesh_name,
            slabs_visual_mesh_name,
            "slabs",
        )
        write_model_config(slabs_model_dir / "model.config", slabs_model_name)
        include_models.append((slabs_model_name, (0.0, 0.0, 0.0)))
        all_vertices.extend(slab_vertices)

    if window_vertices and window_faces:
        windows_model_name = f"{world_name}_windows"
        windows_collision_mesh_name = f"{base_name}_{lod_name}_{material_mode}_windows.obj"
        windows_visual_mesh_name = f"{base_name}_{lod_name}_{material_mode}_windows.glb"
        windows_model_dir = models_dir / windows_model_name
        windows_meshes_dir = windows_model_dir / "meshes"
        write_obj(windows_meshes_dir / windows_collision_mesh_name, window_vertices, window_faces)
        write_glb(
            windows_meshes_dir / windows_visual_mesh_name,
            window_vertices,
            window_faces_by_material,
            ifc_file,
            ifc_path,
            material_mode,
        )
        write_model(
            windows_model_dir / "model.sdf",
            windows_model_name,
            windows_collision_mesh_name,
            windows_visual_mesh_name,
            "windows",
        )
        write_model_config(windows_model_dir / "model.config", windows_model_name)
        include_models.append((windows_model_name, (0.0, 0.0, 0.0)))
        all_vertices.extend(window_vertices)

    if include_doors:
        doors = collect_doors(ifc_file)
        resolved_door_angle = 90.0 if open_doors else door_angle
        extracted_door_models, door_count = extract_door_models(
            ifc_file,
            doors,
            open_doors=open_doors,
            door_angle_degrees=resolved_door_angle,
        )
        used_door_model_names: set[str] = set()
        used_instance_names: set[str] = set()
        for model_index, door_model in enumerate(extracted_door_models, start=1):
            door = door_model["door"]
            type_key, type_name = _door_type_key(door)
            instance_id = safe_name(
                getattr(door, "GlobalId", "")
                or getattr(door, "Tag", "")
                or f"door_{model_index}"
            )
            type_id = safe_name(type_name or type_key or f"door_type_{model_index}")
            door_model_name = f"{world_name}_door_{type_id}_{instance_id}"
            suffix_index = 2
            while door_model_name in used_door_model_names:
                door_model_name = f"{world_name}_door_{type_id}_{instance_id}_{suffix_index}"
                suffix_index += 1
            used_door_model_names.add(door_model_name)

            door_model_dir = models_dir / door_model_name
            door_meshes_dir = door_model_dir / "meshes"
            frame_collision_mesh_name = "frame.obj"
            frame_visual_mesh_name = "frame.glb"

            write_obj(
                door_meshes_dir / frame_collision_mesh_name,
                door_model["frame_vertices"],
                door_model["frame_faces"],
            )
            write_glb(
                door_meshes_dir / frame_visual_mesh_name,
                door_model["frame_vertices"],
                door_model["frame_faces_by_material"],
                ifc_file,
                ifc_path,
                material_mode,
            )
            sdf_leaves: list[dict] = []
            for leaf_index, leaf in enumerate(door_model["leaves"], start=1):
                leaf_collision_mesh_name = f"leaf_{leaf_index}.obj"
                leaf_visual_mesh_name = f"leaf_{leaf_index}.glb"
                write_obj(
                    door_meshes_dir / leaf_collision_mesh_name,
                    leaf["vertices"],
                    leaf["faces"],
                )
                write_glb(
                    door_meshes_dir / leaf_visual_mesh_name,
                    leaf["vertices"],
                    leaf["faces_by_material"],
                    ifc_file,
                    ifc_path,
                    material_mode,
                )
                sdf_leaves.append(
                    {
                        **leaf,
                        "link_name": "leaf_link" if len(door_model["leaves"]) == 1 else f"leaf_link_{leaf_index}",
                        "joint_name": "hinge_joint" if len(door_model["leaves"]) == 1 else f"hinge_joint_{leaf_index}",
                        "collision_mesh_name": leaf_collision_mesh_name,
                        "visual_mesh_name": leaf_visual_mesh_name,
                    }
                )
                all_vertices.extend(leaf["vertices"])
            write_door_model(
                door_model_dir / "model.sdf",
                door_model_name,
                frame_collision_mesh_name,
                frame_visual_mesh_name,
                sdf_leaves,
                open_doors=open_doors,
            )
            write_model_config(door_model_dir / "model.config", door_model_name)
            all_vertices.extend(door_model["frame_vertices"])
            for leaf in door_model["leaves"]:
                _append_transformed_mesh(
                    occupancy_vertices,
                    occupancy_faces,
                    leaf["vertices"],
                    leaf["faces"],
                    door_model["model_pose"],
                )
            instance_name = f"{door_model_name}_instance"
            suffix_index = 2
            while instance_name in used_instance_names:
                instance_name = f"{door_model_name}_instance_{suffix_index}"
                suffix_index += 1
            used_instance_names.add(instance_name)
            include_models.append(
                (door_model_name, door_model["model_pose"], instance_name)
            )

    if not all_vertices:
        raise ConversionError("No wall, slab, or door geometry was produced by the IFC conversion")

    write_world(world_path, world_name, all_vertices, include_models)
    if generate_nav2_maps:
        write_nav2_occupancy_map(
            output_package / "maps",
            world_name,
            occupancy_vertices,
            occupancy_faces,
            nav2_map_resolution,
            nav2_map_padding,
            nav2_floor_clearance,
            nav2_scan_height,
            nav2_fill_wall_areas,
        )

    doors_for_scopes = doors if include_doors else []
    windows_for_scopes = windows
    storey_groups: dict[str, dict[str, object]] = {}
    site_groups: dict[str, dict[str, object]] = {}

    def add_scoped_element(element, element_key: str) -> None:
        storey = _spatial_ancestor(element, "IfcBuildingStorey")
        site_source = storey if storey is not None else element
        site = _spatial_ancestor(site_source, "IfcSite")
        storey_key = _entity_identifier(storey, "unassigned_storey")
        site_key = _entity_identifier(site, "unassigned_site")

        storey_group = storey_groups.setdefault(
            storey_key,
            {
                "storey": storey,
                "site": site,
                "site_key": site_key,
                "walls": [],
                "slabs": [],
                "windows": [],
                "doors": [],
            },
        )
        storey_group[element_key].append(element)

        site_group = site_groups.setdefault(
            site_key,
            {
                "site": site,
                "walls": [],
                "slabs": [],
                "windows": [],
                "doors": [],
            },
        )
        site_group[element_key].append(element)

    for wall in walls:
        add_scoped_element(wall, "walls")
    for slab in slabs:
        add_scoped_element(slab, "slabs")
    for window in windows_for_scopes:
        add_scoped_element(window, "windows")
    for door in doors_for_scopes:
        add_scoped_element(door, "doors")

    scoped_manifest: dict[str, list[dict[str, str]]] = {
        "storeys": [],
        "sites": [],
    }

    for storey_key in sorted(storey_groups):
        group = storey_groups[storey_key]
        if not group["walls"] and not group["slabs"] and not group["windows"] and not group["doors"]:
            continue
        storey = group["storey"]
        site = group["site"]
        site_key = str(group["site_key"])
        storey_name = (
            str(getattr(storey, "Name", "") or getattr(storey, "LongName", "") or storey_key)
            if storey is not None
            else "unassigned_storey"
        )
        site_name = (
            str(getattr(site, "Name", "") or getattr(site, "LongName", "") or site_key)
            if site is not None
            else "unassigned_site"
        )
        storey_world_name = f"{world_name}_storey_{storey_key}"
        scoped_world_path, _, _ = export_scoped_world(
            ifc_file,
            ifc_path,
            output_package,
            storey_world_name,
            material_mode,
            include_doors,
            open_doors,
            door_angle,
            group["walls"],
            group["slabs"],
            group["windows"],
            group["doors"],
            scope_label="storey",
            metadata={
                "scope": "storey",
                "storey_name": storey_name,
                "storey_id": storey_key,
                "site_name": site_name,
                "site_id": site_key,
            },
            generate_nav2_maps=generate_nav2_maps,
            nav2_map_resolution=nav2_map_resolution,
            nav2_map_padding=nav2_map_padding,
            nav2_floor_clearance=nav2_floor_clearance,
            nav2_scan_height=nav2_scan_height,
            nav2_fill_wall_areas=nav2_fill_wall_areas,
        )
        if scoped_world_path is not None:
            scoped_manifest["storeys"].append(
                {
                    "world": str(scoped_world_path),
                    "storey_name": storey_name,
                    "storey_id": storey_key,
                    "site_name": site_name,
                    "site_id": site_key,
                }
            )

    for site_key in sorted(site_groups):
        group = site_groups[site_key]
        if not group["walls"] and not group["slabs"] and not group["windows"] and not group["doors"]:
            continue
        site = group["site"]
        site_name = (
            str(getattr(site, "Name", "") or getattr(site, "LongName", "") or site_key)
            if site is not None
            else "unassigned_site"
        )
        site_world_name = f"{world_name}_site_{site_key}"
        scoped_world_path, _, _ = export_scoped_world(
            ifc_file,
            ifc_path,
            output_package,
            site_world_name,
            material_mode,
            include_doors,
            open_doors,
            door_angle,
            group["walls"],
            group["slabs"],
            group["windows"],
            group["doors"],
            scope_label="site",
            metadata={
                "scope": "site",
                "site_name": site_name,
                "site_id": site_key,
            },
            generate_nav2_maps=generate_nav2_maps,
            nav2_map_resolution=nav2_map_resolution,
            nav2_map_padding=nav2_map_padding,
            nav2_floor_clearance=nav2_floor_clearance,
            nav2_scan_height=nav2_scan_height,
            nav2_fill_wall_areas=nav2_fill_wall_areas,
        )
        if scoped_world_path is not None:
            scoped_manifest["sites"].append(
                {
                    "world": str(scoped_world_path),
                    "site_name": site_name,
                    "site_id": site_key,
                }
            )

    if scoped_manifest["storeys"] or scoped_manifest["sites"]:
        worlds_dir.mkdir(parents=True, exist_ok=True)
        scoped_manifest_path = worlds_dir / f"{world_name}_scopes.json"
        scoped_manifest_path.write_text(
            json.dumps(scoped_manifest, indent=2),
            encoding="utf-8",
        )

    return world_path, visual_mesh_path, wall_count, door_count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert an IFC model into a Gazebo static world."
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
        help="Level of detail: WallsOnly, WallsAndDoors, or WallsAndOpenDoors",
    )
    parser.add_argument(
        "--include-doors",
        action="store_true",
        help="Export IFC doors as separate models with frame, independent leaf links, and hinge joints",
    )
    parser.add_argument(
        "--open-doors",
        action="store_true",
        help="Export doors with each leaf at its IFC panel angle (90° by default)",
    )
    parser.add_argument(
        "--door-angle",
        type=float,
        default=90.0,
        help="Door opening angle in degrees for non-open-door exports (default: 90)",
    )
    parser.add_argument(
        "-m",
        "--material-mode",
        choices=("TX", "CO"),
        default="TX",
        type=str.upper,
        help="glTF material mode: TX uses textures, CO uses IFC material colors (default: TX)",
    )
    parser.add_argument(
        "--no-nav2-maps",
        action="store_true",
        help="Disable generation of Nav2 occupancy maps in output_package/maps",
    )
    parser.add_argument(
        "--nav2-map-resolution",
        type=float,
        default=0.05,
        help="Resolution in metres/pixel for generated Nav2 occupancy maps (default: 0.05)",
    )
    parser.add_argument(
        "--nav2-map-padding",
        type=float,
        default=0.5,
        help="Padding in metres added around generated Nav2 occupancy maps (default: 0.5)",
    )
    parser.add_argument(
        "--nav2-floor-clearance",
        type=float,
        default=0.05,
        help="Ignore occupied geometry up to this height above the local floor when generating Nav2 maps (default: 0.05)",
    )
    parser.add_argument(
        "--nav2-scan-height",
        type=float,
        default=0.2,
        help="Lidar scan height above local floor used to sample occupied geometry for Nav2 maps (default: 0.2)",
    )
    parser.add_argument(
        "--nav2-fill-wall-areas",
        action="store_true",
        help="Fill enclosed wall-cross-section regions as occupied in Nav2 maps (disabled by default)",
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
        world_path, mesh_path, wall_count, door_count = convert(
            ifc_path,
            output_package,
            args.level_of_detail,
            include_doors=args.include_doors,
            open_doors=args.open_doors,
            door_angle=args.door_angle,
            material_mode=args.material_mode,
            generate_nav2_maps=not args.no_nav2_maps,
            nav2_map_resolution=args.nav2_map_resolution,
            nav2_map_padding=args.nav2_map_padding,
            nav2_floor_clearance=args.nav2_floor_clearance,
            nav2_scan_height=args.nav2_scan_height,
            nav2_fill_wall_areas=args.nav2_fill_wall_areas,
        )
    except ConversionError as exc:
        parser.error(str(exc))

    print(f"Converted {wall_count} wall element(s)")
    if door_count:
        print(f"Converted {door_count} door element(s)")
    print(f"World: {world_path}")
    print(f"Visual glTF: {mesh_path}")
    print(f"Collision OBJ: {mesh_path.with_suffix('.obj')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
