#
# Export a ply whose Gaussian colors are the argmax semantic class colors.
# Only needs numpy + plyfile (no torch / GPU).
#
import os
import re
import sys
import numpy as np
from argparse import ArgumentParser
from plyfile import PlyData, PlyElement

from utils.semantic_utils import SEMANTIC_PALETTE, SEMANTIC_CLASS_NAMES

C0 = 0.28209479177387814


def find_latest_iteration(model_path):
    pc_dir = os.path.join(model_path, "point_cloud")
    iters = []
    if os.path.isdir(pc_dir):
        for d in os.listdir(pc_dir):
            m = re.fullmatch(r"iteration_(\d+)", d)
            if m:
                iters.append(int(m.group(1)))
    if not iters:
        sys.exit(f"No iteration_* folder found under {pc_dir}")
    return max(iters)


def numeric_sorted(names):
    return sorted(names, key=lambda x: int(x.split('_')[-1]))


def main(model_path, iteration):
    if iteration == -1:
        iteration = find_latest_iteration(model_path)
    folder = os.path.join(model_path, "point_cloud", "iteration_{}".format(iteration))
    in_path = os.path.join(folder, "point_cloud.ply")
    out_path = os.path.join(folder, "point_cloud_semantic.ply")
    print("Reading", in_path)

    vertex = PlyData.read(in_path).elements[0]
    data = vertex.data
    names = [p.name for p in vertex.properties]

    sem_names = numeric_sorted([n for n in names if n.startswith("sem_")])
    if len(sem_names) == 0:
        sys.exit("No sem_* properties in this ply (was it trained with semantics?)")
    logits = np.stack([np.asarray(data[n]) for n in sem_names], axis=1)
    classes = logits.argmax(axis=1)

    if len(sem_names) > len(SEMANTIC_PALETTE):
        sys.exit(f"ply has {len(sem_names)} classes but palette only has {len(SEMANTIC_PALETTE)}")

    rgb = SEMANTIC_PALETTE[classes].astype(np.float32) / 255.0
    f_dc = (rgb - 0.5) / C0

    # Keep the original attribute order, minus sem_*
    keep = [n for n in names if not n.startswith("sem_")]
    out = np.empty(data.shape[0], dtype=[(n, data.dtype[n]) for n in keep])
    for n in keep:
        out[n] = data[n]
    for i in range(3):
        out["f_dc_{}".format(i)] = f_dc[:, i]
    for n in keep:
        if n.startswith("f_rest_"):
            out[n] = 0.0

    PlyData([PlyElement.describe(out, 'vertex')]).write(out_path)
    print("Saved", out_path)

    counts = np.bincount(classes, minlength=len(sem_names))
    total = counts.sum()
    print("Class distribution ({} Gaussians):".format(total))
    for i, c in enumerate(counts):
        print("  {:2d} {:<18s} {:>9d}  {:6.2f}%".format(i, SEMANTIC_CLASS_NAMES[i] if i < len(SEMANTIC_CLASS_NAMES) else "?", c, 100.0 * c / total))


if __name__ == "__main__":
    parser = ArgumentParser(description="Export a semantic-colored ply")
    parser.add_argument("--model_path", "-m", required=True, type=str)
    parser.add_argument("--iteration", default=-1, type=int)
    args = parser.parse_args()
    main(args.model_path, args.iteration)
