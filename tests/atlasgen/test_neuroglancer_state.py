"""Tests for the Neuroglancer state written when packaging an atlas."""

import json
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest

from brainglobe_atlasapi import descriptors
from brainglobe_atlasapi.atlas_generation import neuroglancer_state as ng
from brainglobe_atlasapi.atlas_generation.atlas_packaging_data import (
    AnnotationInfo,
    TemplateInfo,
    TerminologyInfo,
)

ROOT = descriptors.remote_url_s3_http.format("")


@pytest.fixture
def manifest():
    """Provide a minimal atlas manifest."""
    return {
        "name": "example_mouse",
        "version": "3.0",
        "shape": [10, 20, 30],
        "resolution": [25.0, 20.0, 10.0],
        "orientation": "asr",
        "template": {"location": "/templates/example/1_0"},
        "annotation_set": {"location": "/annotation-sets/example/3_0"},
        "terminology": {"location": "/terminologies/example/3_0"},
        "coordinate_space": {"location": "/coordinate-spaces/example/1_0"},
        "additional_references": [],
    }


def hierarchy(counts):
    """Structures with `counts[depth]` regions at each depth of the tree."""
    structures, value = [], 0
    for depth, count in enumerate(counts):
        for _ in range(count):
            value += 1
            structures.append(
                {
                    "id": value,
                    "rgb_triplet": [0, 0, 0],
                    "structure_id_path": list(range(depth + 1)),
                }
            )
    return structures


@pytest.fixture
def structures():
    """Provide three structures with distinct colours."""
    return [
        {"id": 1, "rgb_triplet": [17, 34, 51], "structure_id_path": [1]},
        {"id": 2, "rgb_triplet": [171, 205, 239], "structure_id_path": [1, 2]},
        {"id": 3, "rgb_triplet": [254, 220, 186], "structure_id_path": [1, 3]},
    ]


def test_build_state_layers_colours_and_sources(manifest, structures):
    """Check layer sources, display settings and anisotropic coordinates."""
    manifest["additional_references"] = [
        {
            "name": "example-nissl-template",
            "location": "/templates/ref #1? 100% µm/3_1",
        }
    ]
    state = ng._build_state(manifest, structures, (2.0, 42.0), [(1.0, 7.0)])

    template, nissl, annotation, meshes, hemisphere = state["layers"]
    assert [layer["name"] for layer in state["layers"]] == [
        "template",
        "example-nissl",
        "annotation",
        "region meshes",
        "hemisphere mask",
    ]
    assert nissl["source"] == (
        f"{ROOT}templates/ref%20%231%3F%20100%25%20%C2%B5m/3_1/template.ome.zarr/|zarr3:"
    )
    assert nissl["visible"] is False
    assert nissl["shaderControls"]["normalized"]["range"] == [1.0, 7.0]
    assert template["source"] == (
        f"{ROOT}templates/example/1_0/template.ome.zarr/|zarr3:"
    )
    assert template["shaderControls"]["normalized"]["range"] == [2.0, 42.0]
    assert template["volumeRendering"] == "off"

    precomputed = (
        f"precomputed://{ROOT}annotation-sets/example/3_0/"
        "annotations.precomputed"
    )
    assert annotation["source"][0] == (
        f"{ROOT}annotation-sets/example/3_0/"
        "annotations_compressed.ome.zarr/|zarr3:"
    )
    assert annotation["source"][1]["url"] == precomputed
    assert annotation["source"][1]["subsources"] == {"properties": True}
    assert annotation["segments"] == ["1", "2", "3"]
    assert annotation["segmentColors"]["2"] == "#abcdef"

    assert meshes["segments"] == ["1", "2", "3"]
    assert meshes["source"]["url"] == precomputed
    assert meshes["source"]["subsources"] == {
        "properties": True,
        "mesh": True,
    }
    assert hemisphere["source"].endswith("hemispheres.ome.zarr/|zarr3:")
    assert hemisphere["visible"] is False

    assert [state["dimensions"][axis][0] for axis in "xyz"] == pytest.approx(
        [10e-6, 20e-6, 25e-6]
    )
    assert state["position"] == [15.0, 10.0, 5.0]
    assert state["crossSectionScale"] == pytest.approx(40 / ng.PANEL_PIXELS)
    assert state["projectionScale"] == pytest.approx(40 * 1.25)
    assert state["projectionOrientation"] == pytest.approx(
        [0.0, np.sqrt(0.5), np.sqrt(0.5), 0.0]
    )


def test_build_state_limits_visible_meshes_by_hierarchy(manifest):
    """Show every annotation but select a reproducible top-down mesh subset."""
    structures = hierarchy([1, 10, 50, 200])
    state = ng._build_state(manifest, structures, None)
    _, annotation, meshes, _ = state["layers"]

    assert annotation["segments"] == [str(s["id"]) for s in structures]
    assert len(meshes["segments"]) == len(structures)
    selected = {int(s) for s in meshes["segments"] if not s.startswith("!")}
    depths = {s["id"]: len(s["structure_id_path"]) - 1 for s in structures}
    assert [
        sum(depths[s] == depth for s in selected) for depth in range(4)
    ] == [1, 10, 29, 0]
    assert ng._build_state(manifest, structures, None) == state


@pytest.mark.parametrize("value, expected", [(0, [0, 1]), (200, [199, 200])])
def test_build_state_expands_constant_ranges(
    manifest, structures, value, expected
):
    """Constant images have a nonzero normalization interval."""
    state = ng._build_state(manifest, structures, (value, value))
    assert (
        state["layers"][0]["shaderControls"]["normalized"]["range"] == expected
    )


def test_zarr_range_reads_coarsest_scale(tmp_path, mocker):
    """Read the coarsest image instead of the full-resolution volume."""
    stack = np.arange(8**3, dtype=np.uint16).reshape(8, 8, 8)
    coarsest = stack[::2, ::2, ::2]
    dest = tmp_path / descriptors.V3_TEMPLATE_NAME
    dest.mkdir()
    mocker.patch.object(
        ng.nz,
        "from_ngff_zarr",
        return_value=SimpleNamespace(
            images=[
                SimpleNamespace(data=da.from_array(stack)),
                SimpleNamespace(data=da.from_array(coarsest)),
            ]
        ),
    )
    assert ng._zarr_range(dest) == (
        float(coarsest.min()),
        float(coarsest.max()),
    )


@pytest.fixture
def packaging_data(tmp_path, structures):
    """Provide component information without running the packaging pipeline."""
    template = TemplateInfo(name="example", version="1.0")
    annotation = AnnotationInfo(
        name="example",
        version="3.0",
        template=template,
        terminology=TerminologyInfo(name="example", version="3.0"),
    )
    return SimpleNamespace(
        working_dir=tmp_path / "brainglobe-atlasapi",
        structures_list=structures,
        template_info=template,
        annotation_info=annotation,
        volumes=SimpleNamespace(additional_references=[]),
    )


def test_write_state_selects_only_packaged_meshes(
    tmp_path, manifest, packaging_data
):
    """Missing and incomplete meshes do not consume the selection budget."""
    mesh_dir = (
        packaging_data.working_dir
        / "annotation-sets/example/3_0"
        / descriptors.V3_MESHES_DIRECTORY
    )
    mesh_dir.mkdir(parents=True)
    (mesh_dir / "2").touch()
    (mesh_dir / "2.index").touch()
    (mesh_dir / "3.index").touch()
    output = ng.write_neuroglancer_state(manifest, packaging_data)
    assert output == tmp_path / "ng_state_files/example_mouse_v3.0.json"
    latest = output.parent / "example_mouse.json"
    assert latest.read_text() == output.read_text()
    template, annotation, meshes, _ = json.loads(output.read_text())["layers"]
    assert "shaderControls" not in template
    assert annotation["segments"] == ["1", "2", "3"]
    assert meshes["segments"] == ["2"]
    manifest["version"] = "2.0"
    manifest["shape"] = [20, 20, 30]
    older = ng.write_neuroglancer_state(manifest, packaging_data)
    assert older.name == "example_mouse_v2.0.json"
    assert older.read_text() != output.read_text()
    assert latest.read_text() == output.read_text()


def test_write_state_reuses_remote_components(
    manifest, packaging_data, mocker
):
    """Reused images have no local range and meshes are listed remotely."""
    packaging_data.template_info.use_existing = True
    packaging_data.annotation_info.use_existing = True
    zarr_range = mocker.patch.object(ng, "_zarr_range")
    fs = mocker.patch.object(ng.s3fs, "S3FileSystem").return_value
    fs.ls.return_value = [
        "bucket/mesh/2",
        "bucket/mesh/2.index",
        "bucket/mesh/3.index",
    ]
    output = ng.write_neuroglancer_state(manifest, packaging_data)
    template, annotation, meshes, _ = json.loads(output.read_text())["layers"]
    zarr_range.assert_not_called()
    fs.ls.assert_called_once_with(
        descriptors.remote_url_s3.format(
            "annotation-sets/example/3_0/annotations.precomputed/mesh"
        ),
        detail=False,
    )
    assert "shaderControls" not in template
    assert annotation["segments"] == ["1", "2", "3"]
    assert meshes["segments"] == ["2"]
