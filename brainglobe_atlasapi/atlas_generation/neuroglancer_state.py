"""Build Neuroglancer viewer states for packaged BrainGlobe atlases.

The state streams every atlas component from the BrainGlobe S3 bucket, so it
can be opened directly once the atlas is uploaded.
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

import ngff_zarr as nz

from brainglobe_atlasapi import descriptors

# File name of the state, written next to the atlas manifest.
STATE_FILE_NAME = "neuroglancer_state.json"

# Assumed cross-section panel size in pixels, used to fit the atlas in the
# 2D views.
PANEL_PIXELS = 600

# How many region meshes are shown when the state is first opened.
DEFAULT_MESHES = 40

# BrainGlobe orientation letters name where an axis starts, so increasing
# indexes travel towards the opposite pole.
AXIS_DIRECTIONS = {
    "a": "posterior",
    "p": "anterior",
    "s": "inferior",
    "i": "superior",
    "r": "left",
    "l": "right",
}
OPPOSITE = {
    "posterior": "anterior",
    "anterior": "posterior",
    "inferior": "superior",
    "superior": "inferior",
    "left": "right",
    "right": "left",
}

ImageRange = Tuple[float, float]


def s3_http_url(relative: str) -> str:
    """Return the public HTTP URL of a path in the BrainGlobe atlas bucket."""
    return descriptors.remote_url_s3_http.format(
        quote(relative.lstrip("/"), safe="/")
    )


def _component_relative(component: dict, filename: str = "") -> str:
    directory = component["location"].strip("/")
    return f"{directory}/{filename}".rstrip("/")


def _zarr_source(relative: str) -> str:
    return f"{s3_http_url(relative)}/|zarr3:"


def reference_name(reference: dict) -> str:
    """Layer name for an additional reference, without the "-template"."""
    return reference["name"].removesuffix("-template")


def zarr_range(zarr_path: Path) -> Optional[ImageRange]:
    """Return the (min, max) of the coarsest scale of an OME-Zarr image.

    Returns None if the image does not exist locally.
    """
    if not Path(zarr_path).exists():
        return None
    coarsest = nz.from_ngff_zarr(zarr_path).images[-1].data
    return float(coarsest.min().compute()), float(coarsest.max().compute())


def anatomical_directions(orientation: str) -> Optional[Dict[str, list]]:
    """Map anatomical directions to unit vectors in Neuroglancer xyz."""
    if len(orientation) != 3 or not set(orientation) <= set(AXIS_DIRECTIONS):
        return None
    vectors: Dict[str, list] = {}
    # Neuroglancer xyz is the reverse of the BrainGlobe axis order.
    for index, letter in enumerate(reversed(orientation.lower())):
        axis = [0.0, 0.0, 0.0]
        axis[index] = 1.0
        towards = AXIS_DIRECTIONS[letter]
        vectors[towards] = axis
        vectors[OPPOSITE[towards]] = [-value for value in axis]
    return vectors if len(vectors) == 6 else None


def matrix_quaternion(right, down, forward) -> List[float]:
    """Quaternion (x, y, z, w) of the rotation whose columns are given."""
    m = list(zip(right, down, forward))
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        scale = (trace + 1.0) ** 0.5 * 2
        return [
            (m[2][1] - m[1][2]) / scale,
            (m[0][2] - m[2][0]) / scale,
            (m[1][0] - m[0][1]) / scale,
            scale / 4,
        ]
    i = max(range(3), key=lambda axis: m[axis][axis])
    j, k = (i + 1) % 3, (i + 2) % 3
    scale = (1.0 + m[i][i] - m[j][j] - m[k][k]) ** 0.5 * 2
    q = [0.0, 0.0, 0.0, (m[k][j] - m[j][k]) / scale]
    q[i] = scale / 4
    q[j] = (m[j][i] + m[i][j]) / scale
    q[k] = (m[k][i] + m[i][k]) / scale
    return q


def top_down_orientation(orientation: str) -> Optional[List[float]]:
    """Look down the dorsoventral axis, anterior up, right hemisphere right."""
    directions = anatomical_directions(orientation)
    if directions is None:
        return None
    forward = directions["inferior"]  # into the screen
    down = directions["posterior"]
    right = [
        down[1] * forward[2] - down[2] * forward[1],
        down[2] * forward[0] - down[0] * forward[2],
        down[0] * forward[1] - down[1] * forward[0],
    ]
    return matrix_quaternion(right, down, forward)


def default_segments(
    structures_list: List[Dict], limit: int = DEFAULT_MESHES
) -> set:
    """Pick up to `limit` structure ids to show, filling the tree top down.

    Whole levels are taken while they fit; the level that would overflow
    contributes a random sample of the remaining budget, and deeper levels
    are left out. The sample is seeded so the state is reproducible.
    """
    levels: Dict[int, List[int]] = {}
    for structure in structures_list:
        depth = max(len(structure["structure_id_path"]) - 1, 0)
        levels.setdefault(depth, []).append(int(structure["id"]))

    chosen: set = set()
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


def build_state(
    manifest: dict,
    structures_list: List[Dict],
    template_range: Optional[ImageRange],
    reference_ranges: Sequence[Optional[ImageRange]] = (),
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

    Returns
    -------
    dict
        The Neuroglancer state.
    """
    values = [int(structure["id"]) for structure in structures_list]
    colors = {
        str(int(structure["id"])): "#{:02x}{:02x}{:02x}".format(
            *structure["rgb_triplet"]
        )
        for structure in structures_list
    }

    annotation_dir = _component_relative(manifest["annotation_set"])
    template = _component_relative(manifest["template"])
    precomputed = "precomputed://" + s3_http_url(
        f"{annotation_dir}/"
        f"{Path(descriptors.V3_MESHES_DIRECTORY).parent.as_posix()}"
    )

    def image_layer(source: str, image_range, name: str, **extra) -> dict:
        layer = {"type": "image", "source": source}
        if image_range is not None:
            layer["shaderControls"] = {
                "normalized": {"range": list(image_range)}
            }
        return {**layer, **extra, "name": name}

    references = manifest.get("additional_references") or []
    reference_ranges = list(reference_ranges) or [None] * len(references)

    shape = list(reversed(manifest["shape"]))
    resolution = list(reversed(manifest["resolution"]))
    projection_orientation = top_down_orientation(
        manifest.get("orientation", "")
    )
    meshed = default_segments(structures_list)

    state = {
        "dimensions": {
            axis: [value * 1e-6, "m"] for axis, value in zip("xyz", resolution)
        },
        "position": [value / 2 for value in shape],
        "crossSectionScale": max(shape) / PANEL_PIXELS,
    }
    if projection_orientation:
        state["projectionOrientation"] = projection_orientation
    state.update(
        {
            "projectionScale": max(shape) * 1.25,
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
                        reference_name(reference),
                        visible=False,
                    )
                    for reference, image_range in zip(
                        references, reference_ranges
                    )
                ),
                # The annotation layer carries the volume only, so every
                # region is painted in the cross sections without any mesh
                # being fetched for it.
                {
                    "type": "segmentation",
                    "source": [
                        _zarr_source(
                            f"{annotation_dir}/"
                            f"{descriptors.V3_ANNOTATION_NAME}"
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
    )
    return state


def write_neuroglancer_state(
    manifest: dict,
    structures_list: List[Dict],
    working_dir: Path,
    output_path: Path,
) -> Path:
    """Write the Neuroglancer state of a packaged atlas.

    Intensity ranges are read from the template and additional reference
    images under ``working_dir``.

    Parameters
    ----------
    manifest : dict
        The atlas manifest, as written to the atlas directory.
    structures_list : List[Dict]
        The atlas structures.
    working_dir : Path
        The brainglobe-atlasapi directory the atlas was packaged into.
    output_path : Path
        Where to write the state.

    Returns
    -------
    Path
        The path the state was written to.
    """
    working_dir = Path(working_dir)
    template_range = zarr_range(
        working_dir
        / _component_relative(
            manifest["template"], descriptors.V3_TEMPLATE_NAME
        )
    )
    reference_ranges = [
        zarr_range(
            working_dir
            / _component_relative(reference, descriptors.V3_TEMPLATE_NAME)
        )
        for reference in manifest.get("additional_references") or []
    ]
    state = build_state(
        manifest, structures_list, template_range, reference_ranges
    )
    output_path = Path(output_path)
    output_path.write_text(json.dumps(state, indent=2) + "\n")
    return output_path
