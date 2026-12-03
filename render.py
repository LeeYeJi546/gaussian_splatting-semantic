#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from PIL import Image
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

# Fixed 19-class palette (Cityscapes train-id colors), RGB 0-255
SEMANTIC_PALETTE = torch.tensor([
    [128,  64, 128], [244,  35, 232], [ 70,  70,  70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170,  30], [220, 220,   0], [107, 142,  35], [152, 251, 152],
    [ 70, 130, 180], [220,  20,  60], [255,   0,   0], [  0,   0, 142], [  0,   0,  70],
    [  0,  60, 100], [  0,  80, 100], [  0,   0, 230], [119,  11,  32],
], dtype=torch.uint8)

def colorize_semantic(label_map):
    """(H, W) integer class map -> (3, H, W) float RGB in [0, 1]"""
    palette = SEMANTIC_PALETTE.to(label_map.device)
    return palette[label_map.long()].permute(2, 0, 1).float() / 255.0

def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")

    semantic_path = os.path.join(model_path, name, "ours_{}".format(iteration), "semantic")
    semantic_color_path = os.path.join(model_path, name, "ours_{}".format(iteration), "semantic_color")
    semantic_gt_color_path = os.path.join(model_path, name, "ours_{}".format(iteration), "semantic_gt_color")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(semantic_path, exist_ok=True)
    makedirs(semantic_color_path, exist_ok=True)
    makedirs(semantic_gt_color_path, exist_ok=True)

    pixel_accs = []

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh, render_semantic=True)
        rendering = render_pkg["render"]
        gt = view.original_image[0:3, :, :]

        if args.train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

        if "semantic" in render_pkg:
            semantic_pred = render_pkg["semantic"].argmax(dim=0)  # (H, W)
            semantic_gt = view.semantic_gt.to(semantic_pred.device) if view.semantic_gt is not None else None

            if args.train_test_exp:
                semantic_pred = semantic_pred[..., semantic_pred.shape[-1] // 2:]
                if semantic_gt is not None:
                    semantic_gt = semantic_gt[..., semantic_gt.shape[-1] // 2:]

            name_png = '{0:05d}'.format(idx) + ".png"
            Image.fromarray(semantic_pred.to(torch.uint8).cpu().numpy(), mode="L").save(os.path.join(semantic_path, name_png))
            torchvision.utils.save_image(colorize_semantic(semantic_pred), os.path.join(semantic_color_path, name_png))

            if semantic_gt is not None:
                torchvision.utils.save_image(colorize_semantic(semantic_gt), os.path.join(semantic_gt_color_path, name_png))
                pixel_accs.append((semantic_pred == semantic_gt).float().mean().item())

    if len(pixel_accs) > 0:
        print("[{}] Mean semantic pixel accuracy ({} views): {:.4f}".format(name, len(pixel_accs), sum(pixel_accs) / len(pixel_accs)))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)