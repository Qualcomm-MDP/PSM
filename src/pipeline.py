"""The street-map pipeline, shared by the CLI (main.py) and the web API.

Stage labels and details are what the web UI shows on its progress timeline,
so adding, removing or renaming a stage here is reflected there automatically.
"""

import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from common import PipelineChain, export_to_glb
from common.MeshUtils import _get_utm_transformer
from common.overlays import build_overlays
from common.reporter import get_reporter
from data_ingest.ingest import ingest_data
from evaluation import (
    TEXTURE_MASK_SUFFIX,
    evaluate_geometry_stage,
    evaluate_texture_stage,
)
from lidar import lidar_stage
from mesh_builder.extrude import build_mesh
from naip import naip_stage
from pose_alignment.align_poses import align_poses
from terrain import terrain_stage
from texturing.tex_projection import tex_projection


def export_mesh(value, state):
    bbox = state.require_metadata("bbox")
    center_lon = (bbox.min_lon + bbox.max_lon) / 2
    center_lat = (bbox.min_lat + bbox.max_lat) / 2
    transformer = _get_utm_transformer(center_lon, center_lat)
    ox, oy = transformer.transform(center_lon, center_lat)

    # Texturing produces one building Trimesh. Keep it as such through the
    # pipeline; a Scene is only needed at export time when terrain is present.
    if isinstance(value, trimesh.Trimesh):
        building_parts = [value]
    else:  # compatibility with older saved/intermediate pipeline values
        building_parts = [
            geometry
            for geometry in value.geometry.values()
            if isinstance(geometry, trimesh.Trimesh)
        ]

    for p in building_parts:
        p.vertices -= np.array([ox, oy, 0.0])
        p.vertices[:, 2] *= -1

    parts = list(building_parts)
    ground = None
    terrain = state.get_metadata("terrain", None)
    if terrain is not None:
        ground = terrain.to_mesh()
        naip = state.get_metadata("naip", None)
        if naip is not None:
            ground.visual = naip.drape(ground.vertices)
        ground.vertices -= np.array([ox, oy, 0.0])
        parts.append(ground)

    bounds = np.vstack([p.bounds for p in parts])
    center = (bounds.min(axis=0) + bounds.max(axis=0)) / 2
    rotation = trimesh.transformations.rotation_matrix(
        angle=np.radians(-90.0),
        direction=[1.0, 0.0, 0.0],
        point=[0.0, 0.0, 0.0],
    )
    for p in parts:
        p.apply_translation(-center)
        p.apply_transform(rotation)

    export_value = value
    if ground is not None:
        # A GLB with terrain legitimately needs two geometries, but do not make
        # the pipeline's textured building mesh itself a Scene.
        export_value = trimesh.Scene()
        if isinstance(value, trimesh.Trimesh):
            export_value.add_geometry(
                value, node_name="buildings", geom_name="buildings"
            )
        else:
            for name, geometry in value.geometry.items():
                export_value.add_geometry(geometry, node_name=name, geom_name=name)
        export_value.add_geometry(ground, node_name="terrain", geom_name="terrain")

    # The CLI may pass a callable that asks the user (e.g. a save dialog).
    path = state.get_metadata("output_path", None)
    if path is None:
        ask = state.get_metadata("ask_output_path", None)
        path = ask() if ask else None
    if path is not None:
        state.set_metadata("output_path", path)  # the chosen file, for later stages
        export_to_glb(export_value, path)
        get_reporter(state).info(f"Saved mesh to {path}")
        # which atlas texels hold photo texture (texturing), for the texture evaluation
        photo_mask = state.get_metadata("texture_photo_mask", None)
        if photo_mask is not None:
            Image.fromarray(photo_mask).save(
                Path(path).with_name(Path(path).stem + TEXTURE_MASK_SUFFIX)
            )
        # the cameras and the alignment's point cloud on the model, for viewers
        overlays = build_overlays(
            state.get_metadata("camera_poses", None),
            state.get_metadata("alignment_points", None),
            transformer,
            (ox, oy),
            center,
            terrain,
        )
        overlays_path = Path(path).with_suffix(".overlays.json")
        overlays_path.write_text(json.dumps(overlays, separators=(",", ":")))
        get_reporter(state).info(
            f"Saved {len(overlays['cameras'])} cameras"
            + (
                f" and {len(overlays['points']['rgb']) // 3} points"
                if "points" in overlays
                else ""
            )
            + f" to {overlays_path}"
        )

    state.require_metadata("progress_monitor").next()
    return value


def build_pipeline() -> PipelineChain:
    pipeline = PipelineChain("photorealistic-street-maps")
    pipeline.add_stage(
        "fetch", ingest_data, label="Fetch data", detail="OSM + Mapillary"
    )
    pipeline.add_stage(
        "align_poses",
        align_poses,
        label="Align poses",
        detail="Optional COLMAP / Mapillary computed poses",
    )
    pipeline.add_stage(
        "terrain",
        terrain_stage,
        label="Terrain",
        detail="Ground heights (when enabled)",
    )
    pipeline.add_stage(
        "lidar",
        lidar_stage,
        label="LiDAR heights",
        detail="Building heights from USGS 3DEP LiDAR (when enabled)",
    )
    pipeline.add_stage(
        "build_mesh", build_mesh, label="Build mesh", detail="Extrude footprints"
    )
    pipeline.add_stage(
        "naip",
        naip_stage,
        label="Aerial photo",
        detail="NAIP ground and roofs (when enabled)",
    )
    pipeline.add_stage(
        "texturing", tex_projection, label="Texture", detail="Project street photos"
    )
    pipeline.add_stage("export", export_mesh, label="Export", detail="Write .glb")
    pipeline.add_stage(
        "evaluate_geometry",
        evaluate_geometry_stage,
        label="Evaluate geometry",
        detail="Compare with USGS LiDAR (when enabled)",
    )
    pipeline.add_stage(
        "evaluate_texture",
        evaluate_texture_stage,
        label="Evaluating texture",
        detail="UV texture quality score (when enabled)",
    )
    return pipeline
