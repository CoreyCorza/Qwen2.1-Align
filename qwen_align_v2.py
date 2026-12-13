import cv2
import numpy as np
import scipy.ndimage
import torch
import torch.nn.functional as F
from comfy_api.latest import io
from kornia.color import lab_to_rgb, rgb_to_lab
from kornia.filters import gaussian_blur2d


def _features(gray):
    detector = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
    points, descriptors = detector.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 2), np.float32), None
    # Keep textured subjects from consuming the entire matching budget.
    height, width = gray.shape
    counts = {}
    selected = []
    for index in sorted(range(len(points)), key=lambda i: points[i].response, reverse=True):
        x, y = points[index].pt
        cell = (min(5, int(x * 6 / width)), min(5, int(y * 6 / height)))
        if counts.get(cell, 0) < 100:
            selected.append(index)
            counts[cell] = counts.get(cell, 0) + 1
    return np.float32([points[i].pt for i in selected]), descriptors[selected]


def _align(original, edited, edge_fill="Original image"):
    height, width = original.shape[:2]
    edit_height, edit_width = edited.shape[:2]
    scale = min(1.0, 1400 / max(height, width))
    work_width, work_height = max(1, round(width * scale)), max(1, round(height * scale))

    def gray(image):
        small = cv2.resize(image, (work_width, work_height), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor((np.clip(small, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)

    reference_points, reference_desc = _features(gray(original))
    edit_points, edit_desc = _features(gray(edited))

    def unchanged():
        result = edited if (edit_height, edit_width) == (height, width) else cv2.resize(
            edited, (width, height), interpolation=cv2.INTER_LANCZOS4)
        return np.clip(result, 0, 1), False

    if reference_desc is None or edit_desc is None or min(len(reference_desc), len(edit_desc)) < 12:
        return unchanged()
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def good_matches(a, b):
        return {pair[0].queryIdx: pair[0].trainIdx
                for pair in matcher.knnMatch(a, b, k=2)
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance}

    forward = good_matches(edit_desc, reference_desc)
    backward = good_matches(reference_desc, edit_desc)
    pairs = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    if len(pairs) < 12:
        return unchanged()
    source = np.float32([edit_points[a] for a, b in pairs])
    target = np.float32([reference_points[b] for a, b in pairs])
    matrix, inliers = cv2.estimateAffine2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5,
        maxIters=5000, confidence=0.999, refineIters=20)
    if matrix is None:
        return unchanged()
    keep = inliers.ravel().astype(bool)
    count = int(keep.sum())
    spread = np.ptp(target[keep], axis=0) / [work_width, work_height]
    coverage = cv2.contourArea(cv2.convexHull(target[keep])) / (work_width * work_height)
    singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
    if count < 12 or count / len(pairs) < 0.3 or min(spread) < 0.3 or coverage < 0.08:
        return unchanged()
    if np.linalg.det(matrix[:, :2]) <= 0 or singular.min() < 0.75 or singular.max() > 1.33:
        return unchanged()

    # Convert the estimated transform to full-resolution pixel-center coordinates.
    source_scale = np.array([work_width / edit_width, work_height / edit_height])
    target_scale = np.array([width / work_width, height / work_height])
    full = matrix.copy()
    full[:, :2] = target_scale[:, None] * matrix[:, :2] * source_scale[None, :]
    full[:, 2] = target_scale * (matrix[:, :2] @ (0.5 * source_scale - 0.5) + matrix[:, 2] + 0.5) - 0.5
    aligned = cv2.warpAffine(edited, full, (width, height), flags=cv2.INTER_LANCZOS4,
                             borderMode=cv2.BORDER_REFLECT_101)
    if edge_fill == "Original image":
        coverage_mask = cv2.warpAffine(
            np.ones((edit_height, edit_width), np.float32), full, (width, height),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = (coverage_mask >= 0.999).astype(np.uint8)
        if not valid.all():
            distance = cv2.distanceTransform(valid, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            weight = np.clip(distance / 4.0, 0, 1)
            weight = (weight * weight * (3.0 - 2.0 * weight))[..., None]
            aligned = aligned * weight + original * (1.0 - weight)
    return np.clip(aligned, 0, 1), True


def _snapback(image, reference, mask, change_threshold, blur, feather, shade_match):
    # Both images are aligned RGB tensors [H, W, 3] in 0..1.
    diff = (image - reference).abs().mean(-1)[None, None] * 255
    if blur > 0:
        kernel = int(round(blur * 8 + 1)) | 1
        diff = gaussian_blur2d(diff, (kernel, kernel), (blur, blur), border_type="reflect")
    core = diff[0, 0] >= change_threshold
    if mask is not None:
        core |= mask > 0.5
    if not core.any():
        return reference
    distance = torch.from_numpy(scipy.ndimage.distance_transform_edt((~core).cpu().numpy())).to(image)
    if feather > 0:
        weight = (1.0 - distance / feather).clamp(0.0, 1.0)
        weight = weight * weight * (3 - 2 * weight)
    else:
        weight = core.to(image.dtype)
    if shade_match:
        ring = (distance > 0) & (distance <= max(round(feather), 1))
        if ring.sum() > 50:
            lab = rgb_to_lab(image.movedim(-1, 0)[None])
            shift = (rgb_to_lab(reference.movedim(-1, 0)[None]) - lab)[0][:, ring].mean(-1)
            image = lab_to_rgb(lab + shift[None, :, None, None])[0].movedim(0, -1)
    return torch.lerp(reference, image, weight[..., None])


class Qwen21AlignV2(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Qwen21AlignV2", display_name="Qwen2.1 Align v2",
            category="Qwen2.1/image",
            description="Align with SIFT feature matching, then restore unchanged reference pixels with a feathered change mask and optional shade matching. If alignment is unreliable, returns the resized edit without snapback.",
            inputs=[io.Image.Input("edited_image"), io.Image.Input("original_image"),
                    io.Combo.Input("edge_fill", options=["Original image", "Reflect"], default="Original image",
                                   optional=True, advanced=True, tooltip="Fill exposed borders by reflection, or use the original image with a 4 pixel feather into the aligned edit."),
                    io.Mask.Input("mask", optional=True, tooltip="Areas that always keep the edited pixels."),
                    io.Float.Input("change_threshold", default=15.0, min=0.0, max=255.0, step=0.5, advanced=True,
                                   tooltip="Mean RGB difference (0-255), after blurring, from which a pixel counts as changed."),
                    io.Float.Input("blur", default=8.0, min=0.0, max=64.0, step=0.5, advanced=True,
                                   tooltip="Gaussian sigma of the difference before the threshold."),
                    io.Float.Input("feather", default=60.0, min=0.0, max=512.0, step=1.0, advanced=True,
                                   tooltip="Width in pixels of the blend from changed areas to the reference."),
                    io.Boolean.Input("shade_match", default=True, advanced=True,
                                     tooltip="Shift the edit's colours to match the reference just outside the changed areas.")],
            outputs=[io.Image.Output(display_name="composited_image")],
        )

    @classmethod
    def execute(cls, edited_image: torch.Tensor, original_image: torch.Tensor, edge_fill="Original image",
                change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True, mask=None) -> io.NodeOutput:
        for image in (original_image, edited_image):
            if image.ndim != 4 or image.shape[-1] not in (3, 4) or image.shape[0] == 0:
                raise ValueError("Qwen2.1 Align v2 expects nonempty RGB or RGBA IMAGE batches.")
        if original_image.shape[0] not in (1, edited_image.shape[0]):
            raise ValueError("Use one original image for all edits, or matching original and edited batch sizes.")
        if mask is not None:
            mask = mask.reshape(-1, *mask.shape[-2:]).to(edited_image.device)
            if mask.shape[-2:] != original_image.shape[1:3]:
                mask = F.interpolate(mask[:, None], size=original_image.shape[1:3], mode="nearest")[:, 0]
        results = []
        for index in range(edited_image.shape[0]):
            original = original_image[0 if original_image.shape[0] == 1 else index, ..., :3].detach().cpu().float().numpy()
            edited = edited_image[index, ..., :3].detach().cpu().float().numpy()
            aligned, success = _align(original, edited, edge_fill)
            aligned = torch.from_numpy(np.ascontiguousarray(aligned)).to(edited_image)
            if success:
                reference = torch.from_numpy(np.ascontiguousarray(original)).to(edited_image)
                selected_mask = None if mask is None else mask[min(index, mask.shape[0] - 1)]
                aligned = _snapback(aligned, reference, selected_mask, change_threshold, blur, feather, shade_match)
            results.append(aligned)
        return io.NodeOutput(torch.stack(results))


NODE_CLASS_MAPPINGS = {"Qwen21AlignV2": Qwen21AlignV2}
NODE_DISPLAY_NAME_MAPPINGS = {"Qwen21AlignV2": "Qwen2.1 Align v2"}
