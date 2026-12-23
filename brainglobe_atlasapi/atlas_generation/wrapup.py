"""Tools to finalise the atlas creation process."""

import json
import shutil
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import brainglobe_space as bgs
import dask.array as da
import meshio as mio
import ngff_zarr as nz
import numpy as np
import numpy.typing as npt
import pandas as pd
import treelib
import zarr
from cloudvolume import CloudVolume
from numba.core import types
from numba.typed import Dict as TypedDict
from tqdm import tqdm

from brainglobe_atlasapi import atlas_generation, descriptors
from brainglobe_atlasapi.atlas_generation.atlas_packaging_data import (
    AnnotationInfo,
    AtlasPackagingData,
    ComponentInfoDict,
    CoordinateSpaceInfo,
    TemplateInfo,
    TerminologyInfo,
    sanitise_volumetric_data,
)
from brainglobe_atlasapi.atlas_generation.mesh_utils import (
    _label_bounding_boxes,
    write_mesh,
    write_mesh_info,
)
from brainglobe_atlasapi.atlas_generation.metadata_utils import (
    generate_metadata_dict,
)
from brainglobe_atlasapi.atlas_generation.neuroglancer_state import (
    write_neuroglancer_state,
)
from brainglobe_atlasapi.atlas_generation.stacks import (
    BG_OME_ZARR_AXES,
    save_annotation,
    save_annotation_masks,
    save_hemispheres,
    save_template,
    write_multiscale_ome_zarr,
)
from brainglobe_atlasapi.atlas_generation.validate_atlases import (
    get_all_validation_functions,
    report_validation_results,
)
from brainglobe_atlasapi.atlas_generation.volume_utils import (
    create_masked_array_numba,
)
from brainglobe_atlasapi.bg_atlas import BrainGlobeAtlas
from brainglobe_atlasapi.descriptors import (
    ANNOTATION_DTYPE,
    V3_ANNOTATION_MAP_NAME,
    Resolution,
    ResolutionList,
    ValidComponentData,
)
from brainglobe_atlasapi.structure_tree_util import (
    get_structures_tree,
    postorder_depth_first_search,
)
from brainglobe_atlasapi.utils import atlas_name_from_repr

# This should be changed every time we make changes in the atlas
# structure:
ATLAS_VERSION = atlas_generation.__version__


def _stub_path(working_dir: Path, stub: str | None) -> Path:
    """Return the local path of a component stub inside working_dir."""
    if stub is None:
        raise ValueError("Component stub has not been set.")
    return working_dir / stub


def _save_if_not_exists(
    stacks: List[npt.NDArray],
    dest_dir: Path,
    label: str,
    transformations: List[List[dict]],
    save_fn: Callable[[npt.NDArray, Path, List[List[dict]]], None],
) -> None:
    if dest_dir.exists():
        print(f"{label} directory already exists, skipping: {dest_dir}")
        return

    save_fn(stacks, dest_dir, transformations)


def _merge_resolutions_list(
    existing_resolutions: ResolutionList,
    new_resolutions: ResolutionList,
) -> ResolutionList:
    merged_resolutions = sorted(set(existing_resolutions + new_resolutions))

    return merged_resolutions


def _insert_into_multiscale(
    multiscale: nz.Multiscales,
    transformations: List[List[dict]],
    new_data: List[npt.NDArray],
    working_dir: Path,
    axes: List[dict] = BG_OME_ZARR_AXES,
) -> None:
    requested_resolutions = [
        tuple(transform[0]["scale"]) for transform in transformations
    ]
    # Merge existing multiscale transformations with new ones
    merged_resolutions = _merge_resolutions_list(
        [tuple(im.scale.values()) for im in multiscale.images],
        requested_resolutions,
    )

    # Create a mapping from resolution to new_data
    resolution_to_data = dict(zip(requested_resolutions, new_data))

    # Extract existing data into the map
    for image in multiscale.images:
        res_tuple = tuple(image.scale.values())
        if res_tuple not in resolution_to_data:
            resolution_to_data[res_tuple] = image.data.compute()

    dtype = multiscale.images[0].data.dtype

    # Create new images list with merged resolutions
    stack_list = [
        resolution_to_data[res].astype(dtype) for res in merged_resolutions
    ]
    new_transformations = _transformations_from_scales(merged_resolutions)

    write_multiscale_ome_zarr(
        images=stack_list,
        output_path=working_dir,
        transformations=new_transformations,
        axes=axes,
    )


def _transformations_from_scales(
    scales: Sequence[Sequence[float]],
) -> List[List[dict]]:
    """Build OME-Zarr coordinate transformations from per-level scales.

    Parameters
    ----------
    scales : sequence of sequences of float
        Scale (voxel size) per axis for each pyramid level, ordered from
        highest to lowest resolution.
    """
    scales = [list(level) for level in scales]
    if not scales:
        raise ValueError(
            "scales must be a non-empty sequence of per-level scales"
        )

    ndim = len(scales[0])
    if any(len(level) != ndim for level in scales):
        raise ValueError(f"All scale levels must have {ndim} axes: {scales}")

    if any(
        any(curr < prev for curr, prev in zip(scales[i], scales[i - 1]))
        for i in range(1, len(scales))
    ):
        raise ValueError(
            f"Resolutions must be ordered from highest to lowest: {scales}"
        )

    base = scales[0]
    return [
        [
            {"type": "scale", "scale": list(level)},
            {
                "type": "translation",
                "translation": [
                    round((scale - reference) / 2, 9)
                    for scale, reference in zip(level, base)
                ],
            },
        ]
        for level in scales
    ]


def _save_terminology_csv(
    structures_list: List[Dict],
    terminology_path: Path,
) -> None:
    structures_df = pd.DataFrame(structures_list)
    terminology_df = pd.DataFrame()

    terminology_df["identifier"] = structures_df["id"].astype(np.uint32)
    terminology_df["parent_identifier"] = (
        structures_df["structure_id_path"]
        .apply(lambda x: x[-2] if len(x) > 1 else None)
        .astype(pd.UInt32Dtype())
    )
    terminology_df["annotation_value"] = structures_df["id"].astype(np.uint32)
    terminology_df["name"] = structures_df["name"].astype(pd.StringDtype())
    terminology_df["abbreviation"] = structures_df["acronym"].astype(
        pd.StringDtype()
    )
    terminology_df["color_hex_triplet"] = structures_df["rgb_triplet"].apply(
        lambda x: "".join(f"{c:02X}" for c in x)
    )
    terminology_df["color_hex_triplet"] = "#" + terminology_df[
        "color_hex_triplet"
    ].astype(pd.StringDtype())
    terminology_df["root_identifier_path"] = structures_df["structure_id_path"]

    terminology_df.to_csv(terminology_path, index=False)


def _save_coordinate_space_manifest(
    coordinate_space_metadata: dict,
    coordinate_space_path: Path,
) -> None:
    with open(coordinate_space_path, "w") as f:
        json.dump(coordinate_space_metadata, f, indent=4)


def _save_precomputed_directory(
    packaging_data: AtlasPackagingData,
    mesh_dest_dir: Path,
    scale_meshes: bool,
    resolution_mapping: List[int] | None,
):
    _save_meshes(
        packaging_data.meshes_dict,
        mesh_dest_dir,
        packaging_data.volumes.space_convention,
        scale_meshes,
        packaging_data.volumes.resolution,
        resolution_mapping,
    )

    output_dir = mesh_dest_dir.parent

    _write_precomputed_annotations(packaging_data, output_dir)


def _write_precomputed_annotations(
    packaging_data: AtlasPackagingData,
    output_dir: Path,
):
    cloudpath = f"file://{output_dir.resolve()}"
    annotations = packaging_data.volumes.annotation_stack[0]
    resolution_nm = np.array(packaging_data.volumes.resolution[0]) * 1000

    # All values in XYZ
    resolution_nm = resolution_nm[[2, 1, 0]]
    annotations = annotations.transpose(2, 1, 0).astype(
        descriptors.ANNOTATION_DTYPE
    )  # ZYX -> XYZ
    voxel_offset = (0, 0, 0)
    chunk_size = (256, 256, 64)
    cseg_block_size = (8, 8, 8)

    info = CloudVolume.create_new_info(
        num_channels=1,
        layer_type="segmentation",
        data_type=str(annotations.dtype),
        encoding="compressed_segmentation",
        resolution=list(resolution_nm),
        voxel_offset=list(voxel_offset),
        chunk_size=list(chunk_size),
        compressed_segmentation_block_size=list(cseg_block_size),
        volume_size=list(annotations.shape),
        mesh="mesh",
    )

    info["segment_properties"] = "segment_properties"

    vol = CloudVolume(cloudpath, info=info, compress=False, progress=True)
    vol.commit_info()
    vol[:] = annotations

    prop_out = output_dir / "segment_properties"
    prop_out.mkdir()

    terminology_path = _stub_path(
        packaging_data.working_dir, packaging_data.terminology_info.stub
    )
    ontology = pd.read_csv(terminology_path)

    formatted_ontology = ontology.apply(
        lambda row: (
            str(row["identifier"]),
            f"{row['abbreviation']}: ({row['name']})",
        ),
        axis=1,
    ).to_list()

    segment_properties = {
        "@type": "neuroglancer_segment_properties",
        "inline": {
            "ids": [id for id, _ in formatted_ontology],
            "properties": [
                {
                    "id": "abbreviation",
                    "type": "label",
                    "values": [abbr for _, abbr in formatted_ontology],
                }
            ],
        },
    }

    with open(prop_out / "info", "w") as f:
        json.dump(segment_properties, f, indent=4)


def _save_meshes(
    meshes_dict: Mapping[int, str | Path] | Mapping[str, str | Path],
    mesh_dest_dir: Path,
    space_convention: bgs.AnatomicalSpace,
    scale_meshes: bool,
    resolution_standard: ResolutionList,
    resolution_mapping: List[int] | None,
) -> None:
    if mesh_dest_dir.exists():
        print(f"Mesh directory already exists, skipping: {mesh_dest_dir}")
        return

    mesh_dest_dir.mkdir(parents=True)

    for mesh_id, meshfile in meshes_dict.items():
        mesh = mio.read(meshfile)

        if len(mesh.points) == 0:
            continue

        # Scale from voxel to physical units (um) if requested
        if scale_meshes:
            if not resolution_mapping:
                mesh.points *= np.array(resolution_standard[0])
            else:
                original_resolution = (
                    resolution_standard[0][resolution_mapping[0]],
                    resolution_standard[0][resolution_mapping[1]],
                    resolution_standard[0][resolution_mapping[2]],
                )
                mesh.points *= np.array(original_resolution)

        # Reorient to the atlas space convention
        mesh.points = space_convention.map_points_to(
            descriptors.ATLAS_ORIENTATION, mesh.points
        )

        # Reorient from ZYX to XYZ for Neuroglancer and scale from um to nm
        mesh.points = mesh.points[:, [2, 1, 0]] * 1000  # um -> nm
        mesh.cells[0].data = mesh.cells[0].data[:, [2, 1, 0]]

        # TODO: parallelise and copy if not scaling or reorienting
        write_mesh(mesh, mesh_dest_dir, int(mesh_id))

    write_mesh_info(mesh_dest_dir)


def _save_template_data(
    packaging_data: AtlasPackagingData,
    transformations: List[List[dict]],
) -> nz.Multiscales:
    template_info = packaging_data.template_info
    if not (template_info.use_existing or template_info.update_existing):
        dest_dir = packaging_data.working_dir / template_info.metadata[
            "location"
        ].lstrip("/")
        _save_if_not_exists(
            packaging_data.volumes.reference_stack,
            dest_dir,
            template_info.metadata["name"],
            transformations,
            save_template,
        )
        template_multiscale = nz.from_ngff_zarr(
            _stub_path(packaging_data.working_dir, template_info.stub)
        )
    elif template_info.update_existing:
        local_existing_path = _stub_path(
            packaging_data.working_dir, template_info.existing_stub
        )
        multiscale = nz.from_ngff_zarr(local_existing_path)
        local_target_path = _stub_path(
            packaging_data.working_dir, template_info.stub
        )
        _insert_into_multiscale(
            multiscale,
            transformations=transformations,
            new_data=packaging_data.volumes.reference_stack,
            working_dir=local_target_path,
        )
        template_multiscale = nz.from_ngff_zarr(local_target_path)
    else:
        template_multiscale = nz.from_ngff_zarr(
            _stub_path(packaging_data.working_dir, template_info.stub)
        )

    return template_multiscale


def _save_annotation_data(
    packaging_data: AtlasPackagingData,
    transformations: List[List[dict]],
    scale_meshes: bool,
    resolution_mapping: Optional[List[int]],
) -> Tuple[nz.Multiscales, nz.Multiscales]:
    annotation_info = packaging_data.annotation_info

    if not (annotation_info.use_existing or annotation_info.update_existing):
        dest_dir = packaging_data.working_dir / annotation_info.metadata[
            "location"
        ].lstrip("/")

        _save_if_not_exists(
            packaging_data.volumes.annotation_stack,
            dest_dir,
            annotation_info.metadata["name"],
            transformations,
            save_annotation,
        )

        hemispheres_stub = descriptors.format_hemispheres_stub(
            annotation_info.name, annotation_info.version
        )
        dest_dir_hemi = packaging_data.working_dir / hemispheres_stub

        if not dest_dir_hemi.exists():
            save_hemispheres(
                packaging_data.volumes.hemispheres_stack,
                dest_dir,
                transformations,
            )
        else:
            print(
                f"{annotation_info.metadata['name']} directory already exists,"
                f" skipping: {dest_dir_hemi}"
            )
        annotation_multiscale = nz.from_ngff_zarr(
            _stub_path(packaging_data.working_dir, annotation_info.stub)
        )
        hemispheres_multiscale = nz.from_ngff_zarr(dest_dir_hemi)
    elif annotation_info.update_existing:
        assert annotation_info.existing_version is not None
        local_existing_path = _stub_path(
            packaging_data.working_dir, annotation_info.existing_stub
        )
        annotation_multiscale = nz.from_ngff_zarr(local_existing_path)
        local_target_path = _stub_path(
            packaging_data.working_dir, annotation_info.stub
        )
        _insert_into_multiscale(
            annotation_multiscale,
            transformations=transformations,
            new_data=packaging_data.volumes.annotation_stack,
            working_dir=local_target_path,
        )

        existing_hemispheres_stub = descriptors.format_hemispheres_stub(
            annotation_info.name, annotation_info.existing_version
        )
        local_existing_hemispheres = (
            packaging_data.working_dir / existing_hemispheres_stub
        )
        hemispheres_multiscale = nz.from_ngff_zarr(local_existing_hemispheres)
        hemispheres_stub = descriptors.format_hemispheres_stub(
            annotation_info.name, annotation_info.version
        )
        local_target_hemispheres = (
            packaging_data.working_dir / hemispheres_stub
        )

        _insert_into_multiscale(
            hemispheres_multiscale,
            transformations=transformations,
            new_data=packaging_data.volumes.hemispheres_stack,
            working_dir=local_target_hemispheres,
        )

        annotation_multiscale = nz.from_ngff_zarr(local_target_path)
        hemispheres_multiscale = nz.from_ngff_zarr(local_target_hemispheres)
    else:
        hemispheres_stub = descriptors.format_hemispheres_stub(
            annotation_info.name, annotation_info.version
        )
        annotation_multiscale = nz.from_ngff_zarr(
            _stub_path(packaging_data.working_dir, annotation_info.stub)
        )
        hemispheres_multiscale = nz.from_ngff_zarr(
            packaging_data.working_dir / hemispheres_stub
        )

    if not annotation_info.use_existing:
        meshes_stub = descriptors.format_meshes_stub(
            annotation_info.name, annotation_info.version
        )
        mesh_dest_dir = packaging_data.working_dir / meshes_stub
        _save_precomputed_directory(
            packaging_data,
            mesh_dest_dir,
            scale_meshes,
            resolution_mapping,
        )

    return annotation_multiscale, hemispheres_multiscale


def _generate_annotation_mapping(tree: treelib.Tree) -> Dict[int, int]:
    """Return {structure_id: index} in post-order (leaves first)."""
    return {
        node.identifier: i
        for i, node in enumerate(postorder_depth_first_search(tree))
    }


def _compute_4d_masks_for_scale(
    annotation_scale: npt.NDArray,
    structures_tree: treelib.Tree,
    mapping: Dict[int, int],
    scratch_path: Path,
) -> da.Array:
    """Compute (N, Z, Y, X) uint8 mask array for one annotation scale level.

    Masks are streamed into an on-disk scratch zarr (one structure per chunk)
    rather than held in memory. During the post-order walk each structure's
    children are read back from the scratch store, so peak memory is a few
    (Z, Y, X) masks regardless of the number of structures. Returns a lazy
    dask handle backed by ``scratch_path``; the caller owns that path and must
    keep it alive until the handle has been computed.
    """
    n_structures = len(mapping)
    typed_dict = TypedDict.empty(
        key_type=types.uint32,
        value_type=types.uint32,
    )
    for k, v in mapping.items():
        typed_dict[types.uint32(k)] = types.uint32(v)

    z, y, x = annotation_scale.shape
    masks = zarr.open_array(
        scratch_path,
        mode="w",
        shape=(n_structures, z, y, x),
        chunks=(1, 128, 128, 128),
        dtype=descriptors.ANNOTATION_MASKS_DTYPE,
        fill_value=0,
    )

    # Each mask is only computed and written inside the bounding box of its
    # structure's voxels; chunks outside it keep the zero fill value.
    labels = np.array(sorted(mapping))
    label_lo, label_hi = _label_bounding_boxes(annotation_scale, labels)
    label_index = {int(label): i for i, label in enumerate(labels)}

    for annotation_id, index in tqdm(
        mapping.items(), desc="Processing annotations"
    ):
        # Get labels for region and it's children
        stree = structures_tree.subtree(annotation_id)
        ids = np.asarray(list(stree.nodes.keys()))
        mapped_ids = np.array([mapping[id_] for id_ in ids])

        present = [
            label_index[id_]
            for id_ in ids
            if label_hi[label_index[id_], 0] >= 0
        ]
        if not present:
            continue
        bbox = tuple(
            slice(int(a), int(b) + 1)
            for a, b in zip(
                label_lo[present].min(axis=0), label_hi[present].max(axis=0)
            )
        )
        crop = annotation_scale[bbox]

        lut = np.zeros(int(mapped_ids.max()) + 1, dtype=np.uint8)
        lut[mapped_ids] = 1

        mask = np.empty(crop.size, dtype=np.uint8)

        create_masked_array_numba(crop.ravel(), lut, mask, typed_dict)

        masks[(index, *bbox)] = mask.reshape(crop.shape)

    return da.from_zarr(scratch_path)


def _save_4d_annotation_data(
    packaging_data: AtlasPackagingData,
    transformations: List[List[dict]],
) -> None:
    """Write the 4D annotation masks array alongside annotations_compressed."""
    annotation_info = packaging_data.annotation_info

    if annotation_info.use_existing:
        return

    if annotation_info.update_existing:
        _insert_into_4d_masks(packaging_data, transformations)
        return

    dest_dir = packaging_data.working_dir / annotation_info.metadata[
        "location"
    ].lstrip("/")

    structures_tree = get_structures_tree(packaging_data.structures_list)
    mapping = _generate_annotation_mapping(structures_tree)

    transformations_4d = _transformations_from_scales(
        [[1.0] + t[0]["scale"] for t in transformations]
    )

    masks_path = dest_dir / descriptors.V3_ANNOTATION_MASKS_NAME
    scratch_dir = dest_dir / ".mask_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    try:
        masks_per_scale = [
            _compute_4d_masks_for_scale(
                ann_scale,
                structures_tree,
                mapping,
                scratch_dir / f"scale_{i}.zarr",
            )
            for i, ann_scale in enumerate(
                packaging_data.volumes.annotation_stack
            )
        ]
        save_annotation_masks(masks_per_scale, dest_dir, transformations_4d)

        root = zarr.open_group(masks_path, mode="r+")

        sorted_mapping_list = np.zeros(len(mapping), dtype=ANNOTATION_DTYPE)

        for annotation_id, array_ind in mapping.items():
            sorted_mapping_list[array_ind] = annotation_id

        root[V3_ANNOTATION_MAP_NAME] = sorted_mapping_list
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _insert_into_4d_masks(
    packaging_data: AtlasPackagingData,
    transformations: List[List[dict]],
) -> None:
    """Insert new resolution levels into an existing annotations.ome.zarr.

    Reads the existing zarr from the previous version's directory, validates
    that the annotation_mapping is unchanged, computes 4D masks for the new
    scales, merges all scale levels, and writes to the new versioned directory.
    """
    annotation_info = packaging_data.annotation_info
    existing_masks_path = (
        _stub_path(
            packaging_data.working_dir, annotation_info.existing_stub
        ).parent
        / descriptors.V3_ANNOTATION_MASKS_NAME
    )
    target_dir = _stub_path(
        packaging_data.working_dir, annotation_info.stub
    ).parent
    target_masks_path = target_dir / descriptors.V3_ANNOTATION_MASKS_NAME

    if not existing_masks_path.exists():
        raise ValueError(
            f"No existing 4D masks zarr found at {existing_masks_path}. "
            "This atlas may predate the 4D masks feature — "
            "re-run without update_existing to build from scratch."
        )

    existing_root = zarr.open_group(existing_masks_path, mode="r")
    raw_mapping = existing_root[V3_ANNOTATION_MAP_NAME][:]
    stored_mapping = {
        int(annotation_id): array_ind
        for array_ind, annotation_id in enumerate(raw_mapping)
    }

    structures_tree = get_structures_tree(packaging_data.structures_list)
    expected_mapping = _generate_annotation_mapping(structures_tree)

    if stored_mapping != expected_mapping:
        raise ValueError(
            "The annotation_mapping in the existing 4D masks zarr does not "
            "match the structures_list for this atlas version. "
            "Re-run without update_existing to rebuild from scratch."
        )

    existing_multiscale = nz.from_ngff_zarr(existing_masks_path)
    resolution_to_data: Dict[tuple, da.Array] = {
        tuple(im.scale.values())[1:]: im.data
        for im in existing_multiscale.images
    }

    new_resolutions = [tuple(t[0]["scale"]) for t in transformations]
    target_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = target_dir / ".mask_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    try:
        for i, (res, annotation_scale) in enumerate(
            zip(new_resolutions, packaging_data.volumes.annotation_stack)
        ):
            resolution_to_data[res] = _compute_4d_masks_for_scale(
                annotation_scale,
                structures_tree,
                expected_mapping,
                scratch_dir / f"scale_{i}.zarr",
            )

        existing_resolutions = [
            tuple(im.scale.values())[1:] for im in existing_multiscale.images
        ]
        merged_resolutions = _merge_resolutions_list(
            existing_resolutions, new_resolutions
        )

        merged_stack = [resolution_to_data[res] for res in merged_resolutions]
        transformations_4d = _transformations_from_scales(
            [[1.0] + list(res) for res in merged_resolutions]
        )

        save_annotation_masks(merged_stack, target_dir, transformations_4d)

        new_root = zarr.open_group(target_masks_path, mode="r+")

        sorted_mapping_list = np.zeros(
            len(expected_mapping), dtype=ANNOTATION_DTYPE
        )
        for annotation_id, array_ind in expected_mapping.items():
            sorted_mapping_list[array_ind] = annotation_id

        new_root[V3_ANNOTATION_MAP_NAME] = sorted_mapping_list
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _save_additional_references(
    packaging_data: AtlasPackagingData,
    transformations: List[List[dict]],
) -> None:
    for ref_tuple in packaging_data.volumes.additional_references:
        ref_info, additional_template = ref_tuple

        if not ref_info.use_existing and not ref_info.update_existing:
            dest_dir = packaging_data.working_dir / ref_info.metadata[
                "location"
            ].lstrip("/")
            _save_if_not_exists(
                additional_template,
                dest_dir,
                ref_info.metadata["name"],
                transformations,
                save_template,
            )
        elif ref_info.update_existing:
            local_existing_path = _stub_path(
                packaging_data.working_dir, ref_info.existing_stub
            )
            multiscale = nz.from_ngff_zarr(local_existing_path)
            local_target_path = _stub_path(
                packaging_data.working_dir, ref_info.stub
            )
            _insert_into_multiscale(
                multiscale,
                transformations=transformations,
                new_data=additional_template,
                working_dir=local_target_path,
            )


def _finalize_atlas_at_resolution(
    resolution: Resolution,
    shape: tuple,
    packaging_data: AtlasPackagingData,
    overwrite: bool,
) -> Path:
    atlas_version = packaging_data.atlas_version
    atlas_version_underscore = atlas_version.replace(".", "_")
    symmetric = packaging_data.volumes.symmetric
    atlas_name = packaging_data.atlas_name

    atlas_name_with_res = f"{atlas_name}_{resolution[0]}um"
    atlas_location = (
        f"/{descriptors.V3_ATLAS_ROOTDIR}/"
        f"{atlas_name_with_res}/{atlas_version_underscore}"
    )
    atlas_dir = packaging_data.working_dir / atlas_location.strip("/")

    if atlas_dir.exists():
        if overwrite:
            print(f"Atlas directory already exists, overwriting: {atlas_dir}")
            shutil.rmtree(atlas_dir)
        else:
            raise FileExistsError(
                f"Atlas output already exists at {atlas_dir}. "
                "Try setting overwrite=True"
            )

    # exist_ok would be more permissive but error-prone here as there might
    # be old files
    atlas_dir.mkdir(parents=True)

    additional_references = [
        ref_info
        for ref_info, _ in packaging_data.volumes.additional_references
    ]

    metadata_dict = generate_metadata_dict(
        name=atlas_name,
        location=atlas_location,
        citation=packaging_data.citation,
        atlas_link=packaging_data.atlas_link,
        species=packaging_data.species,
        symmetric=symmetric,
        resolution=resolution,
        orientation=descriptors.ATLAS_ORIENTATION,
        version=atlas_version,
        shape=shape,
        additional_references=additional_references,
        atlas_packager=packaging_data.atlas_packager,
        coordinate_space=packaging_data.coordinate_space_info,
        terminology=packaging_data.terminology_info,
        annotation_set=packaging_data.annotation_info,
        template=packaging_data.template_info,
    )

    metadata_dict.update(packaging_data.additional_metadata)

    with open(atlas_dir / "manifest.json", "w") as f:
        json.dump(metadata_dict, f, indent=4)

    if resolution == min(
        packaging_data.volumes.resolution, key=lambda res: res[0]
    ):
        write_neuroglancer_state(metadata_dict, packaging_data)

    atlas_name_for_validation = atlas_name_from_repr(atlas_name, resolution[0])

    atlas_to_validate = BrainGlobeAtlas(
        atlas_name=atlas_name_for_validation,
        brainglobe_dir=packaging_data.working_dir.parent,
        check_latest=False,
    )

    print(f"Running atlas validation on {atlas_location}")

    validation_results = {}

    for func in get_all_validation_functions():
        try:
            func(atlas_to_validate)
            validation_results[func.__name__] = "Pass"
        except AssertionError as e:
            validation_results[func.__name__] = f"Fail: {str(e)}"
        except Exception as e:
            validation_results[func.__name__] = f"Error: {str(e)}"

    report_validation_results(validation_results)

    return atlas_dir


def wrapup_atlas_from_data(
    atlas_name: str,
    atlas_minor_version: int | str,
    citation: str,
    atlas_link: str,
    species: str,
    resolution: Resolution | ResolutionList,
    orientation: str,
    root_id: int,
    reference_stack: ValidComponentData,
    annotation_stack: ValidComponentData,
    structures_list: List[Dict],
    meshes_dict: Mapping[int, str | Path] | Mapping[str, str | Path],
    working_dir: str | Path,
    atlas_packager: str | None = None,
    hemispheres_stack: ValidComponentData | None = None,
    template_info: ComponentInfoDict | Mapping[str, Any] | None = None,
    annotation_info: ComponentInfoDict | Mapping[str, Any] | None = None,
    terminology_info: ComponentInfoDict | Mapping[str, Any] | None = None,
    coordinate_space_info: (
        ComponentInfoDict | Mapping[str, Any] | None
    ) = None,
    scale_meshes=False,
    resolution_mapping=None,
    additional_references: (
        Sequence[
            tuple[
                ComponentInfoDict | Mapping[str, Any] | str,
                ValidComponentData,
            ]
        ]
        | dict[str, ValidComponentData]
        | None
    ) = None,
    additional_metadata: dict | None = None,
    overwrite=True,
    cleanup_files=None,
    compress=None,
) -> Path:
    """
    Finalise an atlas with truly consistent format from all the data.

    Parameters
    ----------
    atlas_name : str
        Atlas name in the form author_species.
    atlas_minor_version : int | str
        Minor version number for this particular atlas.
    citation : str
        Citation for the atlas, if unpublished specify "unpublished".
    atlas_link : str
        Valid URL for the atlas.
    species : str
        Species name formatted as "CommonName (Genus species)".
    resolution : Resolution | ResolutionList
        Three elements tuple, resolution on three axes or a list of such tuples
        for each scale, ordered from highest to lowest resolution.
    orientation : str
        Orientation of the original atlas
        (tuple describing origin for BGSpace).
    root_id : int
        Id of the root element of the atlas.
    reference_stack : ValidComponentData
        Reference stack for the atlas.
        If str or Path, will be read with tifffile.
        If list, should be list of stacks for each scale, ordered from highest
        to lowest resolution.
    annotation_stack : ValidComponentData
        Annotation stack for the atlas.
        If str or Path, will be read with tifffile.
        If list, should be list of stacks for each scale, ordered from highest
        to lowest resolution.
    structures_list : List[Dict]
        List of valid dictionaries for structures.
    meshes_dict : Mapping[int | str, str | Path]
        dict of meshio-compatible mesh file paths in the form
        {struct_id: meshpath}
    working_dir : str | Path
        Path where the atlas will be generated.
    atlas_packager : str or None
        Credit for those responsible for converting the atlas
        into the BrainGlobe format.
    hemispheres_stack : ValidComponentData | None, optional
        Hemisphere stack for the atlas.
        If str or Path, will be read with tifffile.
        If list, should be list of stacks for each scale, ordered from highest
        to lowest resolution.
        If none is provided, atlas is assumed to be symmetric.
    scale_meshes: bool, optional
        (Default value = False).
        If True the meshes points are scaled by the resolution
        to ensure that they are specified in microns,
        regardless of the atlas resolution.
    resolution_mapping: List[int], optional
        a list of three mapping the target space axes to the source axes
        only needed for mesh scaling of anisotropic atlases
    additional_references: List[Tuple[Dict | str, ValidComponentData]] | Dict[str, ValidComponentData] | None
        List of tuples containing metadata and arrays for secondary templates.
    additional_metadata: dict, optional
        (Default value = empty dict).
        Additional metadata to write to manifest.json
    overwrite : bool, optional
        (Default value = True).
        If True, will overwrite existing atlas directory.
        If False and atlas directory exists, raises FileExistsError.
    cleanup_files : deprecated, optional
        (Default value = None).
        Deprecated and has no effect.
    compress : deprecated, optional
        (Default value = None).
        Deprecated and has no effect.

    Returns
    -------
    Path
        Path to the finalised atlas directory.
    """  # noqa: E501
    if cleanup_files is not None:
        print(
            "Warning: `cleanup_files` argument is deprecated and has no effect"
        )

    if compress is not None:
        print("Warning: `compress` argument is deprecated and has no effect")

    working_dir = Path(working_dir) / "brainglobe-atlasapi"
    atlas_version = f"{ATLAS_VERSION}.{atlas_minor_version}"
    atlas_version_underscore = atlas_version.replace(".", "_")

    # Normalise resolution to list form for the early overwrite check.
    resolution_list = (
        [resolution] if isinstance(resolution, tuple) else list(resolution)
    )
    for res in resolution_list:
        atlas_name_with_res = f"{atlas_name}_{res[0]}um"
        atlas_dir = (
            working_dir
            / descriptors.V3_ATLAS_ROOTDIR
            / atlas_name_with_res
            / atlas_version_underscore
        )
        if atlas_dir.exists():
            if overwrite:
                print(
                    f"Atlas directory already exists, overwriting: {atlas_dir}"
                )
                shutil.rmtree(atlas_dir)
            else:
                raise FileExistsError(
                    f"Atlas output already exists at {atlas_dir}. "
                    "Try setting overwrite=True"
                )

    if template_info is None:
        template_info = {
            "name": f"{atlas_name}-template",
            "version": atlas_version,
        }

    if terminology_info is None:
        terminology_info = {
            "name": f"{atlas_name}-terminology",
            "version": atlas_version,
        }

    if annotation_info is None:
        annotation_info = {
            "name": f"{atlas_name}-annotation",
            "version": atlas_version,
        }

    if coordinate_space_info is None:
        coordinate_space_info = {
            "name": f"{atlas_name}-space",
            "version": atlas_version,
        }

    additional_template_list = []
    if additional_references is not None:
        if isinstance(additional_references, dict):
            additional_references = list(additional_references.items())

        for ref_tuple in additional_references:
            ref_metadata, _ = ref_tuple
            if isinstance(ref_metadata, str):
                if not ref_metadata.endswith("-template"):
                    ref_metadata = f"{atlas_name}-{ref_metadata}-template"

                ref_dict: ComponentInfoDict | Mapping[str, Any] = {
                    "name": ref_metadata,
                    "version": atlas_version,
                }
            else:
                ref_dict = ref_metadata

            ref_info = TemplateInfo(**ref_dict)
            additional_template_list.append((ref_info, ref_tuple[1]))

    template_component = TemplateInfo(**template_info)
    terminology_component = TerminologyInfo(**terminology_info)
    annotation_component = AnnotationInfo(
        template=template_component,
        terminology=terminology_component,
        **annotation_info,
    )
    coordinate_space_component = CoordinateSpaceInfo(
        template=template_component, **coordinate_space_info
    )

    additional_metadata = additional_metadata or {}

    for component_info in [
        template_component,
        annotation_component,
        terminology_component,
        coordinate_space_component,
        *[ref_info for ref_info, _ in additional_template_list],
    ]:
        component_dir = (
            working_dir
            / component_info.root_dir
            / component_info.name
            / component_info.version
        )
        if component_dir.exists() and overwrite:
            print(
                f"Component directory already exists, "
                f"deleting: {component_dir}"
            )
            shutil.rmtree(component_dir)
        elif component_dir.exists():
            raise FileExistsError(
                f"Component directory already exists at {component_dir}. "
                "Try setting overwrite=True"
            )

    volumes = sanitise_volumetric_data(
        resolution=resolution,
        orientation=orientation,
        reference_stack=reference_stack,
        annotation_stack=annotation_stack,
        hemispheres_stack=hemispheres_stack,
        additional_references=additional_template_list,
    )

    packaging_data = AtlasPackagingData(
        atlas_name=atlas_name,
        atlas_version=atlas_version,
        citation=citation,
        atlas_link=atlas_link,
        species=species,
        orientation=orientation,
        root_id=root_id,
        working_dir=working_dir,
        volumes=volumes,
        template_info=template_component,
        annotation_info=annotation_component,
        terminology_info=terminology_component,
        coordinate_space_info=coordinate_space_component,
        structures_list=structures_list,
        meshes_dict=meshes_dict,
        atlas_packager=atlas_packager,
        additional_metadata=additional_metadata,
    )

    resolutions = volumes.resolution
    transformations = _transformations_from_scales(
        [[res / 1000 for res in t] for t in resolutions]
    )

    template_multiscale = _save_template_data(
        packaging_data,
        transformations,
    )

    shapes = {}

    for scale_resolution in resolutions:
        # Find the closest matching resolution in the template multiscale
        template_resolutions = [
            tuple(im.scale.values()) for im in template_multiscale.images
        ]
        closest_template_idx = np.argmin(
            [
                np.linalg.norm(
                    np.array(res) * 1000 - np.array(scale_resolution)
                )
                for res in template_resolutions
            ]
        )
        closest_template_shape = template_multiscale.images[
            closest_template_idx
        ].data.shape
        shapes[scale_resolution] = closest_template_shape

    _save_additional_references(
        packaging_data,
        transformations,
    )

    if not terminology_component.use_existing:
        terminology_dir = _stub_path(working_dir, terminology_component.stub)

        terminology_dir.parent.mkdir(parents=True, exist_ok=True)
        _save_terminology_csv(
            packaging_data.structures_list,
            terminology_dir,
        )

    if not coordinate_space_component.use_existing:
        coordinate_space_path = _stub_path(
            working_dir, coordinate_space_component.stub
        )

        coordinate_space_path.parent.mkdir(parents=True, exist_ok=True)
        _save_coordinate_space_manifest(
            coordinate_space_component.metadata, coordinate_space_path
        )

    _save_annotation_data(
        packaging_data,
        transformations,
        scale_meshes,
        resolution_mapping,
    )

    _save_4d_annotation_data(
        packaging_data,
        transformations,
    )

    for scale_resolution in resolutions:
        shape = shapes[scale_resolution]
        _finalize_atlas_at_resolution(
            resolution=scale_resolution,
            shape=shape,
            packaging_data=packaging_data,
            overwrite=overwrite,
        )

    return atlas_dir
