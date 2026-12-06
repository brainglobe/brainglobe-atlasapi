"""Package the Williams et al Sheep Brain Atlas.

This script generates the sheep brain atlas,
based on data published by Williams et al. It downloads the necessary
annotation and structure data, processes it to create an atlas,
and then wraps it up into the BrainGlobe atlas format.
"""

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pooch

from brainglobe_atlasapi import utils
from brainglobe_utils.IO.image import load_any
from brainglobe_atlasapi.atlas_generation.mesh_utils import (
    construct_meshes_from_annotation,
)
from brainglobe_atlasapi.atlas_generation.wrapup import wrapup_atlas_from_data
from brainglobe_atlasapi.utils import atlas_name_from_repr

__version__ = 0
ATLAS_NAME = "williams_sheep"
CITATION = "https://doi.org/10.1021/acschemneuro.4c00561"
SPECIES = "Ovis orientalis aries"
ATLAS_LINK = "https://brainmapping.matrikel2001.de/sheep/"
ATLAS_PACKAGER = "Jung Woo Kim"
ORIENTATION = "rai"
ROOT_ID = 999
RESOLUTION = 500

SKIP_DOWNLOADS_IF_PRESENT = True

REFERENCE_URL = "https://uc8e1f605eaa7b92c86e8e2d98c8.dl.dropboxusercontent.com/cd/0/get/DNT2BZjsRYgeJ4X2oovN24O8al1Y6kQhhknb4C8etprDjXb4SSQ5Byv_D2RT7XSqY0OBlVnVwK4VDO1_jBvKOMAcdFDuvJq9miGOUHbk5JIsIGueypCM1ieKBdx1bOH_uyEf6uMcKSyBEyig4Snzkzrs/file?dl=1#"
ANNOTATION_URL = "https://uca7d50a84bc7eb1899737390ba2.dl.dropboxusercontent.com/cd/0/get/DNTKJLUAVs7fonFCPJSLB_XulnbLT7N4L079_WHVOF8K7piBV6mnzd2REUho45Hjtt6Mcu00xWkSWzgZWspXzmIziIkWZzC_sbqp1VS7VkgRFg0j9sQD2pEgsohvGAAZwnGrjd-M1hYNAsDqqnoiXl0Y/file?dl=1#"

REFERENCE_FNAME = "ovine_model_05.nii"
ANNOTATION_FNAME = "ovine_model_labels.nii"
LABELS_FNAME = "Neuromorphometrics_sheep_V1.0.xlsx"

BG_ROOT_DIR = Path.home() / "brainglobe_workingdir" / ATLAS_NAME
DOWNLOAD_DIR_PATH = BG_ROOT_DIR / "downloads"

REFERENCE_PATH = DOWNLOAD_DIR_PATH / REFERENCE_FNAME
ANNOTATION_PATH = DOWNLOAD_DIR_PATH / ANNOTATION_FNAME
LABELS_PATH = DOWNLOAD_DIR_PATH / LABELS_FNAME


def generate_pseudorandom_rgbs(n_rgbs: int, seed: int = 0):
    """Generate a list of n_rgbs RGB triplets given a seed."""
    rng = np.random.default_rng(seed)
    # n_rgbs RGB values, each channel between 0 and 255 inclusive
    rgb_values = rng.integers(0, 256, size=(n_rgbs, 3)).tolist()
    return rgb_values


def download_resources():
    """Download the necessary resources for the atlas with Pooch."""
    BG_ROOT_DIR.mkdir(exist_ok=True, parents=True)
    DOWNLOAD_DIR_PATH.mkdir(exist_ok=True)

    needs_download = (
        (not REFERENCE_PATH.exists())
        or (not ANNOTATION_PATH.exists())
        or (not LABELS_PATH.exists())
    )
    if needs_download:
        utils.check_internet_connection()

    def should_fetch(path: Path) -> bool:
        if not path.exists():
            return True
        return not SKIP_DOWNLOADS_IF_PRESENT

    if should_fetch(REFERENCE_PATH):
        pooch.retrieve(
            url=REFERENCE_URL,
            known_hash=None,
            path=DOWNLOAD_DIR_PATH,
            fname=REFERENCE_FNAME,
            progressbar=True,
            processor=pooch.Unzip(extract_dir=""),
        )

    if should_fetch(ANNOTATION_PATH) or should_fetch(LABELS_PATH):
        pooch.retrieve(
            url=ANNOTATION_URL,
            known_hash=None,
            path=DOWNLOAD_DIR_PATH,
            fname=ANNOTATION_FNAME,
            progressbar=True,
            processor=pooch.Unzip(extract_dir=""),
        )


def retrieve_reference_and_annotation():
    """
    Retrieve the reference and annotation volumes.

    If possible, use brainglobe_utils.IO.image.load_any for opening images.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        A tuple containing the reference volume and the annotation volume.
    """
    reference = np.asarray(load_any(REFERENCE_PATH))
    annotation = np.asarray(load_any(ANNOTATION_PATH))

    # Rescale reference from float to uint16
    ref_min = reference.min()
    ref_max = reference.max()
    reference = (reference - ref_min) / (ref_max - ref_min) * 65535
    reference = reference.astype(np.uint16)

    # Collapse hemisphere-specific IDs into one. Use L ids
    annotation = np.where(annotation % 10 == 5 and annotation > 50, annotation + 5, annotation)
    annotation = np.where(annotation % 10 == 5 and annotation < 50, annotation - 5, annotation)
    
    annotation = annotation.astype(np.uint32)
    return reference, annotation


def retrieve_hemisphere_map():
    """
    Retrieve a hemisphere map for the atlas.

    Use a hemisphere map if the atlas is asymmetrical. This map is an array
    with the same shape as the template, where 1 marks the left hemisphere
    and 2 marks the right.

    Returns
    -------
    np.ndarray or None
        A numpy array representing the hemisphere map, or None if the atlas
        is symmetrical.
    """
    return None


def retrieve_structure_information():
    """
    Return a list of dictionaries with information about the atlas.

    Returns a list of dictionaries, where each dictionary represents a
    structure and contains its ID, name, acronym, hierarchical path,
    and RGB triplet.

    The expected format for each dictionary is:

    .. code-block:: python

        {
            "id": int,
            "name": str,
            "acronym": str,
            "structure_id_path": list[int],
            "rgb_triplet": list[int, int, int],
        }

    Returns
    -------
    list[dict]
        A list of dictionaries, each containing information for a single
        atlas structure.
    """
    xl = pd.ExcelFile(LABELS_PATH)
    # xl.sheet_names # it has two excel sheets
    # 'DevCCFv1_Ontology', 'README'
    df = xl.parse("DevCCFv1_Ontology", header=1)
    df = df[["Acronym", "ID16", "Name", "Structure ID Path16", "R", "G", "B"]]
    df.rename(
        columns={
            "Acronym": "acronym",
            "ID16": "id",
            "Name": "name",
            "Structure ID Path16": "structure_id_path",
            "R": "r",
            "G": "g",
            "B": "b",
        },
        inplace=True,
    )
    structures = list(df.to_dict(orient="index").values())
    for structure in structures:
        if structure["acronym"] == "mouse":
            structure["acronym"] = "root"
        structure_path = structure["structure_id_path"]
        structure["structure_id_path"] = [
            int(id) for id in structure_path.strip("/").split("/")
        ]
    labels = pd.read_csv(LABELS_PATH)
    structures_by_id: dict[int, dict] = {
        ROOT_ID: {
            "id": ROOT_ID,
            "name": "root",
            "acronym": "root",
            "structure_id_path": [ROOT_ID],
            "rgb_triplet": [255, 255, 255],
        }
    }
    rgbs = generate_pseudorandom_rgbs(labels.shape[0], 1337)

    for index, row in labels.iterrows():
        id = int(row["left label"])
        name = row["Structure"].strip('"')
        acronym = row["abbreviation"].strip()
        structure_id_path = [ROOT_ID, id]
        structures_by_id[id] = {
            "id": id,
            "name": name,
            "acronym": acronym,
            "structure_id_path": structure_id_path,
            "rgb_triplet": rgbs[index],
        }

    # Amend some duplicate names and aconyms in the provided data
    structures_by_id[75]["name"] = (
        "Dorsal Nucleus of the Inferior Reticular Formation"
    )
    structures_by_id[75]["acronym"] = "DIRtF"

    structures_by_id[215]["acronym"] = "DLT"

    structures_by_id[109]["acronym"] = "IPD"
    structures_by_id[110]["acronym"] = "IPV"

    structures = list(structures_by_id.values())
    structures.sort(key=lambda s: (len(s["structure_id_path"]), s["id"]))
    return structures


def retrieve_or_construct_meshes(annotated_volume, structures):
    """
    Return a dictionary mapping structure IDs to paths of mesh files.

    If the atlas is packaged with mesh files, download and use them. Otherwise,
    construct the meshes using available helper functions.

    Returns
    -------
    dict
        A dictionary where keys are structure IDs and values are paths to the
        corresponding mesh files.
    """
    meshes_dict = construct_meshes_from_annotation(
        save_path=Path(BG_ROOT_DIR),
        volume=annotated_volume,
        structures_list=structures,
        closing_n_iters=2,
        decimate_fraction=0.2,
        smooth=False,
        parallel=True,
        verbosity=0,
    )
    return meshes_dict


def retrieve_additional_references():
    """
    Return a dictionary of additional reference images.

    This function should be edited only if the atlas includes additional
    reference images. The dictionary should map the name of each additional
    reference image to its corresponding image stack data.

    Returns
    -------
    dict
        A dictionary mapping reference image names to their image stack data.
    """
    additional_references = {}
    return additional_references


if __name__ == "__main__":
    BG_ROOT_DIR.mkdir(parents=True, exist_ok=True)

    # Fail early if any version of this atlas already exists
    atlas_prefix = atlas_name_from_repr(ATLAS_NAME, RESOLUTION)
    existing = list(BG_ROOT_DIR.glob(f"{atlas_prefix}_v*"))

    if existing:
        raise FileExistsError(
            f"Atlas output already exists in {BG_ROOT_DIR}. "
        )
    download_resources()
    reference_volume, annotated_volume = retrieve_reference_and_annotation()
    additional_references = retrieve_additional_references()
    hemispheres_stack = retrieve_hemisphere_map()
    structures = retrieve_structure_information()
    meshes_dict = retrieve_or_construct_meshes(annotated_volume, structures)

    output_filename = wrapup_atlas_from_data(
        atlas_name=ATLAS_NAME,
        atlas_minor_version=__version__,
        citation=CITATION,
        atlas_link=ATLAS_LINK,
        species=SPECIES,
        resolution=(RESOLUTION,) * 3,
        orientation=ORIENTATION,
        root_id=ROOT_ID,
        reference_stack=reference_volume,
        annotation_stack=annotated_volume,
        structures_list=structures,
        meshes_dict=meshes_dict,
        working_dir=BG_ROOT_DIR,
        hemispheres_stack=None,
        cleanup_files=False,
        compress=True,
        scale_meshes=True,
        additional_references=additional_references,
        atlas_packager=ATLAS_PACKAGER,
    )
