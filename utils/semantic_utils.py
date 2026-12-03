import numpy as np

# Fixed 19-class palette (Cityscapes train-id colors), RGB 0-255, shape (19, 3) uint8
SEMANTIC_PALETTE = np.array([
    [128,  64, 128], [244,  35, 232], [ 70,  70,  70], [102, 102, 156], [190, 153, 153],
    [153, 153, 153], [250, 170,  30], [220, 220,   0], [107, 142,  35], [152, 251, 152],
    [ 70, 130, 180], [220,  20,  60], [255,   0,   0], [  0,   0, 142], [  0,   0,  70],
    [  0,  60, 100], [  0,  80, 100], [  0,   0, 230], [119,  11,  32],
], dtype=np.uint8)

SEMANTIC_CLASS_NAMES = [
    "door", "ceiling", "wall", "blind", "floor", "chair", "table", "window", "trash can", "tv",
    "poster", "light", "water purifier", "microwave", "plant", "vase", "fire extinguisher", "rug", "other",
]
