"""Create TS-AI inputs from preprocessed subject data. See README.md."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import nibabel as nib
import numpy as np
from nibabel.cifti2 import cifti2_axes as axes
from scipy import io, sparse

ROOT = Path(__file__).resolve().parent
REF = ROOT / "references"
VERTICES = 32492
TRACT = {
    "L": [0,2,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,29,31,33,35,37,39,41,43,45,46,48,50,52,54,56,58,60,62,64,66,68,70],
    "R": [1,3,4,5,6,7,8,9,10,11,13,15,17,19,21,23,25,27,28,30,32,34,36,38,40,42,44,45,47,49,51,53,55,57,59,61,63,65,67,69,71],
}


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def matlab_stage(stage, **arrays):
    # MATLAB v5 transport supports individual arrays smaller than 2 GiB.
    with tempfile.TemporaryDirectory() as tmp:
        io.savemat(Path(tmp) / "input.mat", arrays)
        env = dict(os.environ, TSAI_STAGE=stage)
        matlab_dir = str(ROOT / "matlab").replace("'", "''")
        subprocess.run([env.get("MATLAB_BIN", "matlab"), "-batch",
                        f"addpath('{matlab_dir}'); run_stage"], cwd=tmp, env=env, check=True)
        return io.loadmat(Path(tmp) / "result.mat", variable_names=["result"])["result"]


def metric(path):
    data = [item.data for item in nib.load(path).darrays]
    matrix = np.column_stack(data)
    if matrix.shape[0] != VERTICES:
        raise ValueError(f"Expected 32k surface metrics with {VERTICES} vertices: {path}")
    return matrix


def write_metric(path, data, hemi):
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != VERTICES or not np.isfinite(arr).all():
        raise ValueError("Unexpected or nonfinite 32k output")
    image = nib.gifti.GiftiImage()
    image.meta["AnatomicalStructurePrimary"] = {"L":"CortexLeft","R":"CortexRight"}[hemi]
    for col in arr.T:
        image.add_gifti_data_array(nib.gifti.GiftiDataArray(np.ascontiguousarray(col)))
    nib.save(image, path)


def filter_series(args):
    img = nib.load(args.series)
    axis = img.header.get_axis(0)
    if not isinstance(axis, axes.SeriesAxis) or axis.unit != "SECOND":
        raise ValueError("A dense time series with TR in seconds is required")
    tr = args.tr if args.tr is not None else axis.step
    if not 0 < tr < 5:
        raise ValueError("TR must support the 0.1 Hz upper band edge")
    data = np.asarray(img.dataobj)
    with tempfile.TemporaryDirectory() as d:
        filtered = Path(d) / "filtered.dtseries.nii"
        result = matlab_stage("filter", timeseries=data, tr=float(tr))
        nib.save(nib.Cifti2Image(result.astype(np.float32), header=img.header), filtered)
        sigma = str(4 / 2.3548)
        run("wb_command", "-cifti-smoothing", filtered, sigma, sigma, "COLUMN",
            args.output, "-left-surface", args.left_surface, "-right-surface", args.right_surface)


def extract_ica(args):
    if args.series:
        img = nib.load(args.series)
        ref = nib.load(REF / "groupICA_d100_47.dscalar.nii")
        brain = img.header.get_axis(1)
        if not isinstance(img.header.get_axis(0), axes.SeriesAxis) or brain != ref.header.get_axis(1):
            raise ValueError("Input must have the reference CIFTI brainordinate layout")
        signal = np.asarray(img.dataobj)
        refs = np.asarray(ref.dataobj)
    else:
        if not args.right:
            raise ValueError("--left also requires --right")
        signal = np.vstack((metric(args.left), metric(args.right))).T
        refs = np.vstack([metric(REF / f"groupICA_d100_47.{h}.32k_fs_LR.func.gii")
                          for h in ("L", "R")]).T
        signal[:, refs.mean(axis=0) == 0] = 0
    if not np.isfinite(signal).all():
        raise ValueError("Input contains nonfinite signal values")
    result = matlab_stage("ica", timeseries=signal, reference=refs).T
    if result.shape != (signal.shape[1], 47):
        raise ValueError("GIG-ICA returned an unexpected shape")
    if args.series:
        surfaces = {}
        for name, region, model in brain.iter_structures():
            if name in ("CIFTI_STRUCTURE_CORTEX_LEFT", "CIFTI_STRUCTURE_CORTEX_RIGHT"):
                hemi = "L" if name.endswith("LEFT") else "R"
                values = np.zeros((VERTICES, 47), np.float32)
                if model.nvertices[name] != VERTICES:
                    raise ValueError("Expected fs_LR 32k surface")
                values[model.vertex] = result[region]
                surfaces[hemi] = values
    else:
        surfaces = dict(zip(("L", "R"), np.split(result, 2)))
    for h in ("L", "R"):
        write_metric(args.outdir / f"idv_scan1_gig_ICd100_47{args.space}.{h}.32k_fs_LR.func.gii",
                     surfaces[h], h)


def connectivity(path):
    if path.suffix == ".mat":
        return sparse.csr_matrix(io.loadmat(path, variable_names=["conn_sp"])["conn_sp"])
    triples = np.loadtxt(path, ndmin=2)
    if triples.shape[1] != 3:
        raise ValueError("Expected FSL matrix2 triplets")
    coord = triples[:, :2].astype(np.int64)
    if not np.array_equal(coord, triples[:, :2]) or (coord < 1).any():
        raise ValueError("Expected one-based integer matrix coordinates")
    return sparse.csr_matrix((triples[:, 2], (coord[:, 0]-1, coord[:, 1]-1)),
                             shape=tuple(coord.max(axis=0)))


def tract_features(args):
    seg = nib.load(args.bundles)
    lookup = nib.load(args.lookup)
    if (seg.shape != lookup.shape + (72,) or not np.allclose(seg.affine, lookup.affine, atol=1e-4)
            or not np.allclose(lookup.header.get_zooms()[:3], 5, atol=1e-3)):
        raise ValueError("Expected 72 tract maps on the same 5 mm grid and affine as the lookup")
    indices = np.asarray(lookup.dataobj)
    active = indices > 0
    rows = indices[active].astype(np.int64) - 1
    if not len(rows) or not np.array_equal(indices[active], rows+1):
        raise ValueError("Expected positive integer lookup indices inside the target mask")
    # The ADNI reslice can repeat a label. Match the original x,y,z loops:
    # the last visited voxel wins and missing internal indices retain zero.
    last = np.full(int(rows.max()) + 1, -1, dtype=np.int64)
    np.maximum.at(last, rows, np.arange(len(rows)))
    present = last >= 0
    if not args.resliced_lookup and (not present.all() or len(rows) != len(last)):
        raise ValueError("Expected a one-to-one lookup; check the matrix2 target grid")
    weights = np.zeros((len(last), 41), dtype=np.float64)
    for col, tract in enumerate(TRACT[args.hemi]):
        weights[present, col] = np.asarray(seg.dataobj[..., tract])[active][last[present]]
    total = weights.sum(axis=0)
    if (weights < 0).any() or (total <= 0).any() or not np.isfinite(total).all():
        raise ValueError("Check alignment: negative, empty or nonfinite tract weights")
    matrix = connectivity(args.matrix)
    if matrix.shape[1] != weights.shape[0]:
        raise ValueError("Matrix and lookup use different numbers of voxels")
    result = np.log1p((matrix @ weights) / total)
    if args.vertices:
        ids = np.loadtxt(args.vertices, dtype=int, ndmin=1)
        if (ids.ndim != 1 or len(ids) != len(result) or len(np.unique(ids)) != len(ids)
                or ids.min() < 0 or ids.max() >= VERTICES):
            raise ValueError("Invalid zero-based seed vertex order")
        full = np.zeros((VERTICES, 41))
        full[ids] = result
        result = full
    elif result.shape[0] != VERTICES:
        raise ValueError("Masked tracking rows require --vertices in the exact seed order")
    write_metric(args.output, result, args.hemi)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("filter", help="Band-pass a clean CIFTI series, then smooth on the surface")
    for opt in ("series", "left-surface", "right-surface", "output"):
        f.add_argument("--"+opt, type=Path, required=True)
    f.add_argument("--tr", type=float, help="Explicit filter TR in seconds; default uses the series header")
    f.set_defaults(fn=filter_series)
    g = sub.add_parser("ica", help="Run GIG-ICA on one preprocessed scan")
    group = g.add_mutually_exclusive_group(required=True)
    group.add_argument("--series", type=Path)
    group.add_argument("--left", type=Path)
    g.add_argument("--right", type=Path)
    g.add_argument("--space", choices=["", "_MSMAll"], default="",
                   help="Select _MSMAll only for input already registered to MSMAll")
    g.add_argument("--outdir", type=Path, required=True)
    g.set_defaults(fn=extract_ica)
    d = sub.add_parser("tract", help="Compute 41 tract-wise features for one hemisphere")
    for opt in ("bundles", "lookup", "matrix", "output"):
        d.add_argument("--"+opt, type=Path, required=True)
    d.add_argument("--vertices", type=Path)
    d.add_argument("--resliced-lookup", action="store_true",
                   help="Use the last voxel for repeated indices in the resliced ADNI lookup")
    d.add_argument("--hemi", choices=["L","R"], required=True)
    d.set_defaults(fn=tract_features)
    args = p.parse_args()
    if args.command == "ica":
        if args.series and args.right:
            p.error("--right applies only with --left")
        args.outdir.mkdir(exist_ok=True, parents=True)
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
    args.fn(args)


if __name__ == "__main__":
    main()
