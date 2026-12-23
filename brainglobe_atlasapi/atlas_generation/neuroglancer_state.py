"""Build Neuroglancer viewer states for packaged BrainGlobe atlases.

The state streams every atlas component from the BrainGlobe S3 bucket, so it
can be opened directly once the atlas is uploaded.
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypeAlias
from urllib.parse import quote

import dask.array as da
import ngff_zarr as nz
import s3fs

from brainglobe_atlasapi import descriptors
from brainglobe_atlasapi.atlas_generation.atlas_packaging_data import (
    AtlasPackagingData,
    TemplateInfo,
)
from brainglobe_atlasapi.utils import get_latest_version

# Assumed cross-section panel size in pixels, used to fit the atlas in the
# 2D views.
PANEL_PIXELS = 600

# How many region meshes are shown when the state is first opened.
DEFAULT_MESHES = 40

ImageRange: TypeAlias = Tuple[float, float]


def _s3_http_url(relative: str) -> str:
    """Return the public HTTP URL of a path in the BrainGlobe atlas bucket."""
    return descriptors.remote_url_s3_http.format(
        quote(relative.lstrip("/"), safe="/")
    )


def _component_relative(component: dict, filename: str = "") -> str:
    directory = component["location"].strip("/")
    return f"{directory}/{filename}".rstrip("/")


def _zarr_source(relative: str) -> str:
    return f"{_s3_http_url(relative)}/|zarr3:"


def _component_range(
    component_info: TemplateInfo, working_dir: Path
) -> Optional[ImageRange]:
    """Return the intensity range of a locally packaged image component.

    Returns None for reused components, which are not available locally.
    """
    if component_info.use_existing or component_info.stub is None:
        return None
    return _zarr_range(working_dir / component_info.stub)


def _zarr_range(zarr_path: Path) -> Optional[ImageRange]:
    """Return the (min, max) of the coarsest scale of an OME-Zarr image.

    Returns None if the image does not exist locally.
    """
    if not zarr_path.exists():
        return None
    coarsest = nz.from_ngff_zarr(zarr_path).images[-1].data
    low, high = da.compute(coarsest.min(), coarsest.max())
    return float(low), float(high)


def _default_segments(
    structures_list: List[Dict], limit: int = DEFAULT_MESHES
) -> set[int]:
    """Pick up to `limit` structure ids to show, filling the tree top down.

    Whole levels are taken while they fit; the level that would overflow
    contributes a random sample of the remaining budget, and deeper levels
    are left out. The sample is seeded so the state is reproducible.
    """
    levels: Dict[int, List[int]] = {}
    for structure in structures_list:
        depth = len(structure["structure_id_path"])
        levels.setdefault(depth, []).append(int(structure["id"]))

    chosen: set[int] = set()
    generator = random.Random(0)
    for depth in sorted(levels):
        ids = sorted(levels[depth])
        remaining = limit - len(chosen)
        if remaining <= 0:
            break
        if len(ids) <= remaining:
            chosen.update(ids)
        else:
            chosen.update(generator.sample(ids, remaining))
            break
    return chosen


def _build_state(
    manifest: dict,
    structures_list: List[Dict],
    template_range: Optional[ImageRange],
    reference_ranges: Sequence[Optional[ImageRange]] = (),
    mesh_ids: Optional[set[int]] = None,
) -> dict:
    """Build a Neuroglancer state that streams an atlas from BrainGlobe S3.

    Parameters
    ----------
    manifest : dict
        The atlas manifest, as written to the atlas directory.
    structures_list : List[Dict]
        The atlas structures, each with "id", "rgb_triplet" and
        "structure_id_path".
    template_range : tuple of float, optional
        Intensity range for the template layer.
    reference_ranges : sequence of tuple of float, optional
        Intensity range for each of the manifest's additional references.
    mesh_ids : set of int, optional
        IDs with packaged mesh files. If omitted, assume all structures
        have meshes.

    Returns
    -------
    dict
        The Neuroglancer state.
    """
    values = [int(structure["id"]) for structure in structures_list]
    colors = {
        str(int(structure["id"])): "#"
        + "".join(f"{channel:02x}" for channel in structure["rgb_triplet"])
        for structure in structures_list
    }

    annotation_dir = _component_relative(manifest["annotation_set"])
    template = _component_relative(manifest["template"])
    precomputed = "precomputed://" + _s3_http_url(
        f"{annotation_dir}/"
        f"{Path(descriptors.V3_MESHES_DIRECTORY).parent.as_posix()}"
    )

    def image_layer(
        source: str, image_range: Optional[ImageRange], name: str, **extra
    ) -> dict:
        layer: dict[str, Any] = {"type": "image", "source": source}
        if image_range is not None:
            low, high = image_range
            if low == high:
                if low > 0:
                    low -= 1
                else:
                    high += 1
            layer["shaderControls"] = {"normalized": {"range": [low, high]}}
        return {**layer, **extra, "name": name}

    references = manifest.get("additional_references") or []
    reference_ranges = list(reference_ranges) or [None] * len(references)

    shape = list(reversed(manifest["shape"]))
    resolution = list(reversed(manifest["resolution"]))
    canonical_extent = max(
        size * spacing / min(resolution)
        for size, spacing in zip(shape, resolution)
    )
    mesh_structures = [
        structure
        for structure in structures_list
        if mesh_ids is None or int(structure["id"]) in mesh_ids
    ]
    meshed = _default_segments(mesh_structures)

    return {
        "dimensions": {
            axis: [value * 1e-6, "m"] for axis, value in zip("xyz", resolution)
        },
        "position": [value / 2 for value in shape],
        "crossSectionScale": canonical_extent / PANEL_PIXELS,
        # Packaged atlases use asr (zyx). Look down the dorsoventral axis
        # with anterior up and the right hemisphere on the right.
        "projectionOrientation": [0.0, 0.5**0.5, 0.5**0.5, 0.0],
        "projectionScale": canonical_extent * 1.25,
        "layers": [
            image_layer(
                _zarr_source(f"{template}/{descriptors.V3_TEMPLATE_NAME}"),
                template_range,
                "template",
                volumeRendering="off",
            ),
            *(
                image_layer(
                    _zarr_source(
                        _component_relative(
                            reference, descriptors.V3_TEMPLATE_NAME
                        )
                    ),
                    image_range,
                    reference["name"].removesuffix("-template"),
                    visible=False,
                )
                for reference, image_range in zip(references, reference_ranges)
            ),
            # The annotation layer carries the volume only, so every
            # region is painted in the cross sections without any mesh
            # being fetched for it.
            {
                "type": "segmentation",
                "source": [
                    _zarr_source(
                        f"{annotation_dir}/{descriptors.V3_ANNOTATION_NAME}"
                    ),
                    {
                        "url": precomputed,
                        "enableDefaultSubsources": False,
                        "subsources": {"properties": True},
                    },
                ],
                "segments": [str(value) for value in values],
                "segmentColors": colors,
                "objectAlpha": 0.55,
                "tab": "segments",
                "name": "annotation",
            },
            # A second layer holds the meshes alone - it has no volume,
            # so it only shows in 3D. "!" lists a segment without
            # showing it, keeping the region one tick away in the
            # segments tab.
            {
                "type": "segmentation",
                "source": {
                    "url": precomputed,
                    "enableDefaultSubsources": False,
                    "subsources": {"properties": True, "mesh": True},
                },
                "segments": [
                    str(value) if value in meshed else f"!{value}"
                    for value in values
                    if mesh_ids is None or value in mesh_ids
                ],
                "segmentColors": colors,
                "objectAlpha": 0.55,
                "tab": "segments",
                "name": "region meshes",
            },
            {
                "type": "segmentation",
                "source": _zarr_source(
                    f"{annotation_dir}/{descriptors.V3_HEMISPHERES_NAME}"
                ),
                "segments": ["1", "2"],
                "segmentColors": {"1": "#4c78a8", "2": "#f58518"},
                "visible": False,
                "name": "hemisphere mask",
            },
        ],
        "showSlices": False,
        "selectedLayer": {"visible": True, "layer": "annotation"},
        "layout": "4panel-alt",
    }


def write_neuroglancer_state(
    manifest: dict,
    packaging_data: AtlasPackagingData,
) -> Path:
    """Write versioned and latest states to the sibling ng_state_files folder.

    Intensity ranges are read from locally packaged template and reference
    images. For reused components, only metadata may be available locally.

    Parameters
    ----------
    manifest : dict
        The atlas manifest, as written to the atlas directory.
    packaging_data : AtlasPackagingData
        The atlas packaging data, including component paths and structures.

    Returns
    -------
    Path
        The path of the versioned state file.
    """
    working_dir = packaging_data.working_dir
    template_info = packaging_data.template_info
    template_range = _component_range(template_info, working_dir)
    reference_ranges = [
        _component_range(ref_info, working_dir)
        for ref_info, _ in packaging_data.volumes.additional_references
    ]
    annotation_info = packaging_data.annotation_info
    mesh_stub = descriptors.format_meshes_stub(
        annotation_info.name, annotation_info.version
    )
    if annotation_info.use_existing:
        fs = s3fs.S3FileSystem(anon=True)
        mesh_files = {
            Path(path).name
            for path in fs.ls(
                descriptors.remote_url_s3.format(mesh_stub), detail=False
            )
        }
    else:
        mesh_dir = working_dir / mesh_stub
        mesh_files = (
            {path.name for path in mesh_dir.iterdir() if path.is_file()}
            if mesh_dir.exists()
            else set()
        )
    structures_list = packaging_data.structures_list
    mesh_ids = {
        int(structure["id"])
        for structure in structures_list
        if str(structure["id"]) in mesh_files
        and f"{structure['id']}.index" in mesh_files
    }
    state = _build_state(
        manifest, structures_list, template_range, reference_ranges, mesh_ids
    )
    output_dir = working_dir.parent / "ng_state_files"
    output_dir.mkdir(exist_ok=True)
    atlas_name = manifest["name"]
    version = manifest["version"]
    versioned_path = output_dir / f"{atlas_name}_v{version}.json"
    state_json = json.dumps(state, indent=2) + "\n"
    versioned_path.write_text(state_json)
    prefix = f"{atlas_name}_v"
    versions = [
        path.stem.removeprefix(prefix).replace(".", "_")
        for path in output_dir.glob(f"{prefix}*.json")
        if path.stem.removeprefix(prefix).replace(".", "").isdigit()
    ]
    latest_version = get_latest_version(versions).replace("_", ".")
    latest_state = output_dir / f"{prefix}{latest_version}.json"
    (output_dir / f"{atlas_name}.json").write_text(latest_state.read_text())
    return versioned_path
