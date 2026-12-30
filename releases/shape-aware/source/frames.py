"""One immutable measurement per target. All crop bounds are row first."""
import hashlib
import numpy as np


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def register(rgb, support, bounds):
    if rgb.dtype != np.uint8 or support.dtype != bool or rgb.shape != (*support.shape, 3):
        raise ValueError("Invalid original measurement")
    r0, r1, c0, c1 = bounds
    if r0 >= r1 or c0 >= c1:
        raise ValueError("Empty progressive crop")
    centers = 2*np.arange(512)+1
    rows = r0 + centers*(r1-r0)//1024
    cols = c0 + centers*(c1-c0)//1024
    h, w = support.shape
    valid = ((rows >= 0) & (rows < h))[:, None] & ((cols >= 0) & (cols < w))[None, :]
    ix = np.ix_(rows.clip(0, h-1), cols.clip(0, w-1))
    visible = support[ix] & valid
    y = rgb[ix]
    y[~visible] = 127
    return y, visible


def validate_query(query, args, bounds):
    import cv2
    r0, r1, c0, c1 = bounds
    region = np.s_[r0:r1, c0:c1]
    if (np.shares_memory(query.init_img_canvas, query.img_canvas) or
            np.shares_memory(query.init_query_mask_canvas, query.query_mask_canvas)):
        raise ValueError("Original and working arrays alias")
    current = query.query_mask_canvas[region].astype(np.uint8)
    repair = query.occ_mask_canvas[region].astype(np.uint8) + query.outpaint_mask_canvas[region].astype(np.uint8)
    repair = cv2.dilate(np.minimum(repair, 1), np.ones((5, 5), np.uint8), iterations=3)
    if (not np.array_equal(current, args["sd_modal_mask"]) or
            not np.array_equal(query.img_canvas[region].astype(np.uint8), args["sd_img"]) or
            not np.array_equal(repair, args["sd_occ_mask"])):
        raise ValueError("Progressive query, working image or dilated repair differs")
    return current, repair
