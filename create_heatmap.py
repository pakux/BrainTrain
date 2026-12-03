#! /usr/bin/env python

__author__ = "Paul Kuntke"
import os
import logging


import torch
import pandas as pd
import nibabel as nib
from rich import print
from utils import models
from rich.logging import RichHandler
from torch.utils.data import DataLoader
from rich.progress import track, Progress


logging.basicConfig(
    level="INFO",
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(rich_tracebacks=True)],
)
log = logging.getLogger(__name__)


def _normalize_batch_maps(maps, mode="magnitude"):
    """Normalize attention maps per sample.

    Args:
        maps: torch.Tensor [B, D, H, W]
        mode: 'magnitude' -> [0, 1], 'signed' -> [-1, 1]
    """
    flat = maps.flatten(1)
    if mode == "magnitude":
        mins = flat.min(dim=1)[0].view(-1, 1, 1, 1)
        maxs = flat.max(dim=1)[0].view(-1, 1, 1, 1)
        denom = (maxs - mins).clamp_min(1e-8)
        return (maps - mins) / denom

    max_abs = flat.abs().max(dim=1)[0].view(-1, 1, 1, 1).clamp_min(1e-8)
    return maps / max_abs


def compute_saliency(
    model, images, target="logit_diff", class_idx=None, mode="magnitude"
):
    """
    Compute saliency map (gradient of output w.r.t. input).

    Args:
        model: PyTorch model
        images: Input image tensor [B,1,D,H,W]
        target: 'logit_diff' (default), 'pred', 'target_class', or 'output'
        class_idx: Target class index (only used if target='target_class')
        mode: 'magnitude' (absolute value) or 'signed' (preserve sign)

    Returns:
        saliency: Attention maps [B,D,H,W]
        pred_class: Predicted class per sample [B]
        confidence: Prediction confidence per sample [B]
    """
    images = images.clone().detach().requires_grad_(True)
    model.zero_grad(set_to_none=True)

    logits = model(images)
    probs = torch.softmax(logits, dim=1)

    # Determine target
    if target == "logit_diff" and logits.shape[1] == 2:
        score = (logits[:, 1] - logits[:, 0]).sum()
        pred_classes = (probs[:, 1] > probs[:, 0]).long()
        confs = probs.gather(1, pred_classes.unsqueeze(1)).squeeze(1)
    elif target == "output":
        # Regression-style target: use raw model output.
        if logits.dim() > 1 and logits.shape[1] == 1:
            out = logits[:, 0]
        elif logits.dim() == 1:
            out = logits
        else:
            raise ValueError(
                "target='output' expects regression output shape [B] or [B,1]"
            )
        score = out.sum()
        pred_classes = torch.zeros(out.shape[0], dtype=torch.long, device=out.device)
        confs = out.abs()
    elif target == "pred":
        pred_classes = torch.argmax(probs, dim=1)
        score = logits.gather(1, pred_classes.unsqueeze(1)).squeeze(1).sum()
        confs = probs.gather(1, pred_classes.unsqueeze(1)).squeeze(1)
    elif target == "target_class":
        if class_idx is None:
            raise ValueError("Must specify class_idx when target='target_class'")
        pred_classes = torch.argmax(probs, dim=1)
        score = logits[:, class_idx].sum()
        confs = probs[:, class_idx]
    else:
        raise ValueError(f"Unknown target: {target}")

    # Backward
    score.backward()

    # Get saliency map
    if mode == "magnitude":
        saliency = images.grad.data.abs().mean(dim=1)  # [B, D, H, W]
        saliency = _normalize_batch_maps(saliency, mode="magnitude")
    else:  # signed
        saliency = images.grad.data.mean(dim=1)  # [B, D, H, W]
        saliency = _normalize_batch_maps(saliency, mode="signed")

    return (
        saliency.detach().cpu().numpy(),
        pred_classes.detach().cpu().tolist(),
        confs.detach().cpu().tolist(),
    )


def save_nifti(heatmap, image, subject_id: int, outdir: str, affine=None):
    """
    Save a 3D array as gzipped NIfTI file.

    Parameters
    ----------
    heatmap:
    image:
    subject_id: int
        SubjectID for output-filenames
    outdir: str
        Where to store the outputs
    affine: np.ndarray, optional
        4x4 affine matrix; identity if not given
    """

    if affine is None:
        affine = np.eye(4)

    # Save brain image as NIfTI
    brain_nifti_path = os.path.join(outdir, f"sub-{subject_id}_brain.nii.gz")
    brain_img = nib.Nifti1Image(image, affine)
    nib.save(brain_img, brain_nifti_path)
    log.info(f"Saved brain NIfTI: {brain_nifti_path}")

    # Save heatmap as NIfTI
    heatmap_nifti_path = os.path.join(outdir, f"sub-{subject_id}_heatmap.nii.gz")
    heatmap_img = nib.Nifti1Image(heatmap, affine)
    nib.save(heatmap_img, heatmap_nifti_path)
    log.info(f"Saved heatmap NIfTI: {heatmap_nifti_path}")


def heatmap(
    subject_id: str, modality: str, testname: str, outdir: str, device="cuda:0"
):
    """
    Generate heatmap for a single given subject id

    Parameters
    ----------

    subject_id: str
        SubjectID
    modality: str
        Modality "t1w" or "flair"
    testname: str
        Functionality test: "pst", "mdt", "cst", "wst"

    """

    model_path = f"../../data_extEU/models/sfcn/{modality}/worst_progressor_2ycutoff_{testname}_2z_e1000_b16_im96.pth"
    log.info(f"[{subject_id}] Loading model: {model_path}")
    model = models.load_model(model_path, device)

    test_dataset = dataloader.BrainDataset(
        csv_file=f"../../data_extEU/data/mspaths/{modality}/external_test/worst_progressor_2ycutoff_{testname}.csv"
    )

    log.info(f"[{subject_id}] Test set: {len(test_dataset)} scans")

    test_loader = DataLoader(
        test_dataset, batch_size=16, num_workers=8, drop_last=False
    )

    for eids, images, labels in test_loader:
        log.debug(f"[{subject_id}] Batch eids: {list(eids)}")


def generate_heatmaps(subject_ids: list, modality: str, testname: str):
    """
    Generate heatmaps for all given subject ids

    Parameters
    ----------
    subject_ids: list of int
        all subject_ids
    modality: str
        Modality "t1w" or "flair"
    testname: str
        Functionality test: "pst", "mdt", "cst", "wst"
    """

    log.info(f"Generating heatmaps for {len(subject_ids)} subjects")

    with Progress() as progress:
        task = progress.add_task("Subject", total=len(subject_ids))
        for subject_id in subject_ids:
            progress.update(task, description=f"Subject [bold]{subject_id}[/bold]")

            heatmap(str(subject_id), modality, testname)
            progress.advance(task)


def read_subject_ids(path: str) -> list:
    """
    Read subject ids from a text file, one id per line.
    Empty lines are skipped.
    """
    with open(path) as f:
        return [int(line.strip()) for line in f if line.strip()]


def main():
    """
    For standalone running
    """

    import argparse

    parser = argparse.ArgumentParser(
        description="Generate heatmaps for given subject ids"
    )
    parser.add_argument(
        "subject_ids",
        metavar="SUBJECT_ID",
        type=int,
        nargs="*",
        help="one or more subject ids",
    )
    parser.add_argument(
        "-f",
        "--file",
        metavar="FILE",
        help="text file with one subject id per line",
    )
    parser.add_argument(
        "-m",
        "--modality",
        default="t1w",
        choices=["t1w", "flair"],
        help="image modality (default: %(default)s)",
    )
    parser.add_argument(
        "-t",
        "--testname",
        default="pst",
        choices=["pst", "mdt", "cst", "wst"],
        help="functionality test (default: %(default)s)",
    )

    parser.add_argument(
        "-d",
        "--device",
        default="cuda:0",
        help="torch device, e.g. 'cuda:0' or 'cpu' (default: %(default)s)",
    )
    parser.add_argument(
        "-o",
        "--output",
        metavar="DIR",
        default="heatmaps",
        help="output directory for heatmaps (default: %(default)s)",
    )

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_const",
        dest="log_level",
        const="DEBUG",
        help="show debug output (e.g. per-batch details)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_const",
        dest="log_level",
        const="WARNING",
        help="only show warnings and errors",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="logging level (default: %(default)s)",
    )
    args = parser.parse_args()

    subject_ids = list(args.subject_ids)
    if args.file:
        subject_ids += read_subject_ids(args.file)

    if not subject_ids:
        parser.error("no subject ids given (positional or via --file)")

    log.info(f"{len(subject_ids)} subject(s) to process")
    generate_heatmaps(
        subject_ids, args.modality, args.testname, args.device, args.output
    )


if __name__ == "__main__":
    main()
