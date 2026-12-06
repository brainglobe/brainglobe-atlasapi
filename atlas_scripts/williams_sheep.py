"""Package the Williams et al Sheep Brain Atlas.

This script generates the sheep brain atlas,
based on data published by Williams et al. It downloads the necessary
annotation and structure data, processes it to create an atlas,
and then wraps it up into the BrainGlobe atlas format.
"""

from pathlib import Path

from matplotlib.pylab import sample
import nibabel as nib
import numpy as np
import xmltodict
import pooch

import json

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

REFERENCE_URL = "https://www.dropbox.com/scl/fi/6dvipo734u6rupqu9bua1/ovine_05mm.zip?rlkey=iaei0ryez45ugeylo9ysy4ljs&st=tcdir0se&dl=1"
ANNOTATION_URL = "https://www.dropbox.com/scl/fi/we4rysia8oit4wwakdnz9/Neuromorphometrics_sheep_V1.0.zip?rlkey=51f28wcgsbetx8mmz20ttx44r&st=vd385y47&dl=1"

REFERENCE_FNAME = "ovine_model_05.nii"
ANNOTATION_FNAME = "ovine_model_labels.nii"
LABELS_FNAME = "Neuromorphometrics_sheep_V1.0.xml"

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
            known_hash="53ea2b6a9f3f9e96d10db0ff3f70abd941636c09c90dbba3371ea25a02e489da",
            path=DOWNLOAD_DIR_PATH,
            progressbar=True,
            processor=pooch.Unzip(extract_dir=""),
        )

    if should_fetch(ANNOTATION_PATH) or should_fetch(LABELS_PATH):
        pooch.retrieve(
            url=ANNOTATION_URL,
            known_hash="a51d62e863f4037f4393c0e8288251fcf866a66833335b9aaa380d2df9deb2a3",
            path=DOWNLOAD_DIR_PATH,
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
    annotation = np.where((annotation % 10 == 5) & (annotation > 50), annotation + 5, annotation)
    annotation = np.where((annotation % 10 == 5) & (annotation < 50), annotation - 5, annotation)
    
    # Fix stray id for 31
    annotation = np.where(annotation == 31, annotation -1, annotation)
    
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
    with open(LABELS_PATH, "r") as f:
        structures_xml = f.read()
    
    structures_dict = xmltodict.parse(structures_xml)
    
    name_id = []
    
    for row in structures_dict["Workbook"]["Worksheet"]["Table"]["Row"]:
        if len(row["Cell"]) < 3:
            continue
        if row["Cell"][1]["Data"]["@ss:Type"] != "Number":
            continue
        name_id.append(
            (row["Cell"][0]["Data"]["#text"],
             int(row["Cell"][1]["Data"]["#text"]))
        )
    
    rgbs = generate_pseudorandom_rgbs(len(name_id), 2026)
    
    structures_by_id: dict[int, dict] = {
        ROOT_ID: {
            "id": ROOT_ID,
            "name": "root",
            "acronym": "root",
            "structure_id_path": [ROOT_ID],
            "rgb_triplet": [255, 255, 255],
        }
    }

    for i, region in enumerate(name_id):
        id = region[1]
        name = region[0]
        acronym = name
        structure_id_path = [ROOT_ID, id]
        structures_by_id[id] = {
            "id": id,
            "name": name,
            "acronym": acronym,
            "structure_id_path": structure_id_path,
            "rgb_triplet": rgbs[i],
        }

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
        closing_n_iters=5,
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
        scale_meshes=True,
        additional_references=additional_references,
        atlas_packager=ATLAS_PACKAGER,
    )
