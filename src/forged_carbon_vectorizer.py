#!/usr/bin/env python3
"""Forged carbon scan to Illustrator-editable SVG artwork.

This is a deterministic image-processing pipeline for pad-print artwork
development. It intentionally produces a simplified, editable interpretation:
chip silhouettes, tone groups, and direction-based hatching.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import svgwrite
from shapely.geometry import GeometryCollection, LineString, MultiLineString, Polygon


TONE_COLORS = {
    "dark_tone_chips": "#2f2f2f",
    "mid_tone_chips": "#858585",
    "light_tone_chips": "#c9c9c9",
}


@dataclass
class Parameters:
    input: str
    output_dir: str
    min_area: float
    line_spacing: float
    line_width: float
    tone_levels: int
    simplify: float
    max_chips: int
    max_paths: int
    min_line_length: float
    debug: bool
    orientation_method: str
    segmentation_mode: str
    invert: bool
    scale: float
    hatch_curve: float
    hatch_curve_frequency: float


@dataclass
class Chip:
    contour: np.ndarray
    polygon: Polygon
    area: float
    mean_tone: float
    tone_group: str
    angle_deg: float | None
    centroid: tuple[float, float]


@dataclass
class HatchSegment:
    chip_index: int
    line: LineString


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a forged carbon scan into layered SVG artwork for pad-print development."
    )
    parser.add_argument("--input", default="input/forged_carbon_scan.png", help="Input scan path.")
    parser.add_argument("--output-dir", default="output", help="Directory for PNG/SVG outputs.")
    parser.add_argument("--min-area", type=float, default=100.0, help="Minimum chip area in pixels.")
    parser.add_argument("--line-spacing", type=float, default=6.0, help="Hatching line spacing in pixels.")
    parser.add_argument("--line-width", type=float, default=0.3, help="SVG hatching stroke width.")
    parser.add_argument("--tone-levels", type=int, default=3, choices=(2, 3, 4), help="Tone groups to classify.")
    parser.add_argument("--simplify", type=float, default=2.0, help="Contour simplification epsilon in pixels.")
    parser.add_argument("--max-chips", type=int, default=300, help="Maximum accepted chips, keeping largest first.")
    parser.add_argument("--max-paths", type=int, default=5000, help="Maximum estimated SVG path/line count.")
    parser.add_argument("--min-line-length", type=float, default=4.0, help="Minimum clipped hatch segment length.")
    parser.add_argument("--debug", action="store_true", help="Write debug preview images.")
    parser.add_argument(
        "--orientation-method",
        default="structure-tensor",
        choices=("structure-tensor", "pca", "auto"),
        help="Dominant fiber orientation method.",
    )
    parser.add_argument(
        "--segmentation-mode",
        default="edges",
        choices=("adaptive", "edges", "watershed"),
        help="Chip segmentation strategy.",
    )
    parser.add_argument("--invert", action="store_true", help="Invert grayscale before segmentation.")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale image before processing and SVG export.")
    parser.add_argument(
        "--hatch-curve",
        type=float,
        default=0.38,
        help="Subtle curvature for fiber hatching as a ratio of line spacing. 0 keeps lines straight.",
    )
    parser.add_argument(
        "--hatch-curve-frequency",
        type=float,
        default=1.15,
        help="Wave frequency used for curved hatching paths.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = run(args)
        print_summary(report)
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def run(args: argparse.Namespace) -> dict:
    input_path = Path(args.input).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    params = Parameters(
        input=str(input_path),
        output_dir=str(output_dir),
        min_area=args.min_area,
        line_spacing=args.line_spacing,
        line_width=args.line_width,
        tone_levels=args.tone_levels,
        simplify=args.simplify,
        max_chips=args.max_chips,
        max_paths=args.max_paths,
        min_line_length=args.min_line_length,
        debug=args.debug,
        orientation_method=args.orientation_method,
        segmentation_mode=args.segmentation_mode,
        invert=args.invert,
        scale=args.scale,
        hatch_curve=args.hatch_curve,
        hatch_curve_frequency=args.hatch_curve_frequency,
    )

    image = load_image(input_path, args.scale)
    clean = clean_grayscale(image, invert=args.invert)
    height, width = clean.shape[:2]
    cv2.imwrite(str(output_dir / "01_clean_grayscale.png"), clean)

    candidates, rejected_small, detected_count = segment_candidates(
        clean,
        segmentation_mode=args.segmentation_mode,
        min_area=args.min_area,
        simplify=args.simplify,
    )
    chips = build_chips(
        clean,
        candidates,
        tone_levels=args.tone_levels,
        orientation_method=args.orientation_method,
    )
    chips.sort(key=lambda chip: chip.area, reverse=True)
    if len(chips) > args.max_chips:
        warnings.append(f"Accepted chip count exceeded max_chips; kept largest {args.max_chips} of {len(chips)}.")
        chips = chips[: args.max_chips]

    segmented_preview = render_segmented_preview(clean.shape, chips)
    cv2.imwrite(str(output_dir / "02_segmented_chips.png"), segmented_preview)

    hatch_segments = generate_all_hatching(
        chips,
        line_spacing=args.line_spacing,
        min_line_length=args.min_line_length,
        max_paths=args.max_paths,
        hatch_curve=args.hatch_curve,
        hatch_curve_frequency=args.hatch_curve_frequency,
        warnings=warnings,
    )
    estimated_paths = len(chips) * 2 + len(hatch_segments)
    if estimated_paths > args.max_paths:
        warnings.append(f"Estimated SVG path count {estimated_paths} exceeds max_paths {args.max_paths}.")

    write_svg(
        output_dir / "03_chip_boundaries.svg",
        width,
        height,
        chips,
        hatch_segments=[],
        include_tones=False,
        include_boundaries=True,
        include_hatching=False,
        line_width=args.line_width,
    )
    write_svg(
        output_dir / "04_fiber_hatching.svg",
        width,
        height,
        chips,
        hatch_segments=hatch_segments,
        include_tones=False,
        include_boundaries=False,
        include_hatching=True,
        line_width=args.line_width,
    )
    final_svg = output_dir / "05_combined_artwork.svg"
    write_svg(
        final_svg,
        width,
        height,
        chips,
        hatch_segments=hatch_segments,
        include_tones=True,
        include_boundaries=True,
        include_hatching=True,
        line_width=args.line_width,
    )
    validate_svg(final_svg)

    if args.debug:
        write_debug_images(output_dir, clean.shape, chips, rejected_small, hatch_segments)

    report = {
        "input_path": str(input_path),
        "output_path": str(output_dir),
        "image_size": {"width": width, "height": height},
        "detected_chip_count": detected_count,
        "accepted_chip_count": len(chips),
        "rejected_small_region_count": len(rejected_small),
        "hatching_line_count": len(hatch_segments),
        "estimated_svg_path_count": estimated_paths,
        "parameters_used": asdict(params),
        "warnings": warnings,
    }
    (output_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_image(input_path: Path, scale: float) -> np.ndarray:
    if not input_path.exists():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")
    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read input image: {input_path}")
    if scale <= 0:
        raise ValueError("--scale must be greater than 0")
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


def clean_grayscale(image: np.ndarray, invert: bool) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if invert:
        gray = cv2.bitwise_not(gray)
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    normalized = clahe.apply(gray)
    filtered = cv2.bilateralFilter(normalized, d=7, sigmaColor=38, sigmaSpace=7)
    return cv2.medianBlur(filtered, 3)


def segment_candidates(
    gray: np.ndarray,
    segmentation_mode: str,
    min_area: float,
    simplify: float,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    masks = {
        "adaptive": adaptive_masks(gray),
        "edges": edge_masks(gray),
        "watershed": watershed_masks(gray),
    }[segmentation_mode]

    accepted: list[np.ndarray] = []
    rejected: list[np.ndarray] = []
    detected = 0
    seen_masks = np.zeros(gray.shape, dtype=np.uint8)

    for mask in masks:
        contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < 4:
                continue
            detected += 1
            simplified = cv2.approxPolyDP(contour, max(0.1, simplify), True)
            simplified_area = float(cv2.contourArea(simplified))
            if simplified_area < min_area:
                rejected.append(simplified)
                continue
            chip_mask = np.zeros(gray.shape, dtype=np.uint8)
            cv2.drawContours(chip_mask, [simplified], -1, 255, cv2.FILLED)
            overlap = cv2.countNonZero(cv2.bitwise_and(seen_masks, chip_mask))
            mask_area = max(1, cv2.countNonZero(chip_mask))
            if overlap / mask_area > 0.55:
                continue
            seen_masks = cv2.bitwise_or(seen_masks, chip_mask)
            accepted.append(simplified)

    return accepted, rejected, detected


def adaptive_masks(gray: np.ndarray) -> list[np.ndarray]:
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    masks = []
    for threshold_type in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
        mask = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            threshold_type,
            35,
            2,
        )
        masks.append(clean_binary_mask(mask))
    return masks


def edge_masks(gray: np.ndarray) -> list[np.ndarray]:
    """Estimate chip interiors by treating strong gradients as chip barriers.

    Forged carbon scans are full-field textures, so a plain threshold often
    selects the whole scan as one giant region. Blurring first suppresses fiber
    striations inside chips; thresholding the remaining gradient gives us
    boundary-like barriers. The inverse barrier mask becomes chip candidates.
    """
    smooth = cv2.GaussianBlur(gray, (7, 7), 0)
    grad_x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.normalize(cv2.magnitude(grad_x, grad_y), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    threshold = float(np.percentile(magnitude, 70))
    barriers = np.where(magnitude > threshold, 255, 0).astype(np.uint8)
    barriers = cv2.morphologyEx(
        barriers,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    barriers = cv2.dilate(barriers, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1)
    interiors = cv2.bitwise_not(barriers)
    interiors = cv2.morphologyEx(
        interiors,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    return [interiors]


def watershed_masks(gray: np.ndarray) -> list[np.ndarray]:
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    mask = clean_binary_mask(mask)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    markers = np.zeros_like(gray, dtype=np.int32)
    sure_fg = np.where(distance > 0.22 * distance.max(), 255, 0).astype(np.uint8)
    contours, _hierarchy = cv2.findContours(sure_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for idx, contour in enumerate(contours, start=1):
        cv2.drawContours(markers, [contour], -1, idx, cv2.FILLED)
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cv2.watershed(color, markers)
    out_masks = []
    for marker_id in range(1, int(markers.max()) + 1):
        out_masks.append(np.where(markers == marker_id, 255, 0).astype(np.uint8))
    return out_masks if out_masks else [mask]


def clean_binary_mask(mask: np.ndarray) -> np.ndarray:
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    return mask


def build_chips(
    gray: np.ndarray,
    contours: list[np.ndarray],
    tone_levels: int,
    orientation_method: str,
) -> list[Chip]:
    chips: list[Chip] = []
    tone_values = []
    chip_masks = []

    for contour in contours:
        polygon = contour_to_polygon(contour)
        if polygon is None:
            continue
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        mean_tone = float(cv2.mean(gray, mask=mask)[0])
        tone_values.append(mean_tone)
        chip_masks.append(mask)

    tone_groups = classify_tones(tone_values, tone_levels)
    for contour, mask, mean_tone, tone_group in zip(contours, chip_masks, tone_values, tone_groups, strict=False):
        polygon = contour_to_polygon(contour)
        if polygon is None:
            continue
        centroid = contour_centroid(contour, polygon)
        angle = estimate_orientation(gray, mask, contour, orientation_method)
        chips.append(
            Chip(
                contour=contour,
                polygon=polygon,
                area=float(polygon.area),
                mean_tone=mean_tone,
                tone_group=tone_group,
                angle_deg=angle,
                centroid=centroid,
            )
        )
    return chips


def classify_tones(values: list[float], tone_levels: int) -> list[str]:
    if not values:
        return []
    if tone_levels == 2:
        labels = ("dark_tone_chips", "light_tone_chips")
    else:
        labels = ("dark_tone_chips", "mid_tone_chips", "light_tone_chips", "light_tone_chips")[:tone_levels]
    data = np.array(values, dtype=np.float32).reshape(-1, 1)
    if len(values) < tone_levels:
        ranks = np.argsort(np.argsort(data.flatten()))
        return [labels[min(int(rank), len(labels) - 1)] for rank in ranks]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _compactness, raw_labels, centers = cv2.kmeans(data, tone_levels, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    order = np.argsort(centers.flatten())
    rank = np.zeros_like(order)
    rank[order] = np.arange(tone_levels)
    return [labels[int(rank[int(label[0])])] for label in raw_labels]


def contour_to_polygon(contour: np.ndarray) -> Polygon | None:
    points = contour.reshape(-1, 2)
    if len(points) < 3:
        return None
    polygon = Polygon([(float(x), float(y)) for x, y in points])
    if not polygon.is_valid:
        polygon = polygon.buffer(0)
    if polygon.is_empty or polygon.area <= 0:
        return None
    if polygon.geom_type == "MultiPolygon":
        polygon = max(polygon.geoms, key=lambda geom: geom.area)
    return polygon if isinstance(polygon, Polygon) else None


def contour_centroid(contour: np.ndarray, polygon: Polygon) -> tuple[float, float]:
    moments = cv2.moments(contour)
    if moments["m00"]:
        return (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))
    centroid = polygon.centroid
    return (float(centroid.x), float(centroid.y))


def estimate_orientation(gray: np.ndarray, mask: np.ndarray, contour: np.ndarray, method: str) -> float | None:
    if method == "pca":
        return pca_angle(contour)
    structure_angle = structure_tensor_angle(gray, mask)
    if method == "structure-tensor":
        return structure_angle
    return structure_angle if structure_angle is not None else pca_angle(contour)


def structure_tensor_angle(gray: np.ndarray, mask: np.ndarray) -> float | None:
    ys, xs = np.where(mask > 0)
    if len(xs) < 25:
        return None
    pixels = gray[ys, xs].astype(np.float32)
    if float(np.std(pixels)) < 2.5:
        return None
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gx = grad_x[ys, xs]
    gy = grad_y[ys, xs]
    jxx = float(np.mean(gx * gx))
    jyy = float(np.mean(gy * gy))
    jxy = float(np.mean(gx * gy))
    energy = math.hypot(jxx - jyy, 2.0 * jxy)
    if energy < 1.0:
        return None
    gradient_angle = 0.5 * math.atan2(2.0 * jxy, jxx - jyy)
    return math.degrees(gradient_angle + math.pi / 2.0) % 180.0


def pca_angle(contour: np.ndarray) -> float | None:
    points = contour.reshape(-1, 2).astype(np.float32)
    if len(points) < 3:
        return None
    _mean, eigenvectors = cv2.PCACompute(points, mean=None, maxComponents=2)
    vec = eigenvectors[0]
    return math.degrees(math.atan2(float(vec[1]), float(vec[0]))) % 180.0


def generate_all_hatching(
    chips: list[Chip],
    line_spacing: float,
    min_line_length: float,
    max_paths: int,
    hatch_curve: float,
    hatch_curve_frequency: float,
    warnings: list[str],
) -> list[HatchSegment]:
    segments: list[HatchSegment] = []
    for chip_index, chip in enumerate(chips):
        if chip.angle_deg is None:
            continue
        for line in hatch_lines_for_polygon(
            chip.polygon,
            chip.angle_deg,
            line_spacing,
            hatch_curve,
            hatch_curve_frequency,
        ):
            if line.length < min_line_length:
                continue
            if len(segments) + len(chips) * 2 >= max_paths:
                warnings.append(f"Hatching stopped early at max_paths limit ({max_paths}).")
                return segments
            segments.append(HatchSegment(chip_index=chip_index, line=line))
    return segments


def hatch_lines_for_polygon(
    polygon: Polygon,
    angle_deg: float,
    spacing: float,
    hatch_curve: float,
    hatch_curve_frequency: float,
) -> Iterable[LineString]:
    spacing = max(2.0, float(spacing))
    minx, miny, maxx, maxy = polygon.bounds
    diagonal = math.hypot(maxx - minx, maxy - miny) + spacing * 4.0
    angle = math.radians(angle_deg)
    direction = np.array([math.cos(angle), math.sin(angle)], dtype=float)
    normal = np.array([-math.sin(angle), math.cos(angle)], dtype=float)
    center = np.array([(minx + maxx) / 2.0, (miny + maxy) / 2.0], dtype=float)
    half = direction * (diagonal / 2.0)
    count = int(diagonal / spacing) + 3
    for index in range(-count, count + 1):
        offset = normal * (index * spacing)
        start = center - half + offset
        end = center + half + offset
        candidate = curved_hatch_candidate(
            start,
            end,
            normal,
            spacing,
            index,
            center,
            hatch_curve,
            hatch_curve_frequency,
        )
        clipped = candidate.intersection(polygon)
        yield from extract_lines(clipped)


def curved_hatch_candidate(
    start: np.ndarray,
    end: np.ndarray,
    normal: np.ndarray,
    spacing: float,
    index: int,
    center: np.ndarray,
    hatch_curve: float,
    hatch_curve_frequency: float,
) -> LineString:
    amplitude = max(0.0, hatch_curve) * spacing
    length = float(np.linalg.norm(end - start))
    sample_count = max(6, min(28, int(length / 12.0) + 2))
    phase_seed = math.sin(center[0] * 12.9898 + center[1] * 78.233 + index * 37.719) * 43758.5453
    phase = (phase_seed - math.floor(phase_seed)) * math.tau
    points: list[tuple[float, float]] = []

    for sample in range(sample_count):
        t = sample / float(sample_count - 1)
        base = start + (end - start) * t
        envelope = math.sin(math.pi * t)
        wave = math.sin(math.tau * hatch_curve_frequency * t + phase)
        wave += 0.35 * math.sin(math.tau * (hatch_curve_frequency * 2.1) * t + phase * 0.7)
        displaced = base + normal * (amplitude * envelope * wave)
        points.append((float(displaced[0]), float(displaced[1])))

    return LineString(points)


def extract_lines(geometry) -> list[LineString]:
    if geometry.is_empty:
        return []
    if isinstance(geometry, LineString):
        return [geometry]
    if isinstance(geometry, MultiLineString):
        return list(geometry.geoms)
    if isinstance(geometry, GeometryCollection):
        lines: list[LineString] = []
        for geom in geometry.geoms:
            lines.extend(extract_lines(geom))
        return lines
    return []


def render_segmented_preview(shape: tuple[int, int], chips: list[Chip]) -> np.ndarray:
    preview = np.full((shape[0], shape[1], 3), 245, dtype=np.uint8)
    colors = {
        "dark_tone_chips": (45, 45, 45),
        "mid_tone_chips": (135, 135, 135),
        "light_tone_chips": (205, 205, 205),
    }
    for chip in chips:
        cv2.drawContours(preview, [chip.contour], -1, colors[chip.tone_group], cv2.FILLED)
    return preview


def write_svg(
    path: Path,
    width: int,
    height: int,
    chips: list[Chip],
    hatch_segments: list[HatchSegment],
    include_tones: bool,
    include_boundaries: bool,
    include_hatching: bool,
    line_width: float,
) -> None:
    drawing = svgwrite.Drawing(
        filename=str(path),
        size=(f"{width}px", f"{height}px"),
        viewBox=f"0 0 {width} {height}",
        profile="tiny",
    )
    if include_tones:
        for group_id, color in TONE_COLORS.items():
            group = drawing.g(id=group_id, fill=color, stroke="none")
            for chip in chips:
                if chip.tone_group == group_id:
                    group.add(drawing.path(d=path_d_from_contour(chip.contour)))
            drawing.add(group)

    if include_boundaries:
        group = drawing.g(id="chip_boundaries", fill="none", stroke="#111111", stroke_width=0.45)
        for chip in chips:
            group.add(drawing.path(d=path_d_from_contour(chip.contour)))
        drawing.add(group)

    if include_hatching:
        group = drawing.g(
            id="fiber_hatching",
            fill="none",
            stroke="#000000",
            stroke_width=line_width,
            stroke_linecap="round",
            opacity=0.72,
        )
        for segment in hatch_segments:
            d = path_d_from_line(segment.line)
            if not d:
                continue
            group.add(drawing.path(d=d))
        drawing.add(group)

    drawing.save(pretty=True)


def path_d_from_contour(contour: np.ndarray) -> str:
    points = contour.reshape(-1, 2)
    if len(points) == 0:
        return ""
    commands = [f"M {float(points[0][0]):.2f},{float(points[0][1]):.2f}"]
    commands.extend(f"L {float(x):.2f},{float(y):.2f}" for x, y in points[1:])
    commands.append("Z")
    return " ".join(commands)


def path_d_from_line(line: LineString) -> str:
    points = np.asarray(line.coords, dtype=np.float32)
    if len(points) < 2:
        return ""
    if len(points) == 2:
        p0, p3 = points[0], points[1]
        c1 = p0 + (p3 - p0) / 3.0
        c2 = p0 + 2.0 * (p3 - p0) / 3.0
        return cubic_path_d([(p0, c1, c2, p3)])
    smoothed = smooth_polyline(points, window=5)
    return cubic_path_d(polyline_to_cubic_beziers(smoothed, alpha=0.5))


def smooth_polyline(points: np.ndarray, window: int = 5) -> np.ndarray:
    if len(points) < window:
        return points
    radius = window // 2
    padded = np.pad(points, ((radius, radius), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / float(window)
    x = np.convolve(padded[:, 0], kernel, mode="valid")
    y = np.convolve(padded[:, 1], kernel, mode="valid")
    return np.column_stack([x, y]).astype(np.float32)


def polyline_to_cubic_beziers(
    points: np.ndarray,
    alpha: float,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    if len(points) < 2:
        return []
    if len(points) == 2:
        p0, p3 = points[0], points[1]
        return [(p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3)]

    padded = np.vstack([points[0], points, points[-1]]).astype(np.float32)
    segments = []
    for index in range(1, len(padded) - 2):
        p0 = padded[index - 1]
        p1 = padded[index]
        p2 = padded[index + 1]
        p3 = padded[index + 2]
        c1 = p1 + (p2 - p0) * (alpha / 3.0)
        c2 = p2 - (p3 - p1) * (alpha / 3.0)
        segments.append((p1, c1, c2, p2))
    return segments


def cubic_path_d(segments: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> str:
    if not segments:
        return ""
    p0 = segments[0][0]
    parts = [f"M {p0[0]:.2f},{p0[1]:.2f}"]
    for _p1, c1, c2, p3 in segments:
        parts.append(f"C {c1[0]:.2f},{c1[1]:.2f} {c2[0]:.2f},{c2[1]:.2f} {p3[0]:.2f},{p3[1]:.2f}")
    return " ".join(parts)


def write_debug_images(
    output_dir: Path,
    shape: tuple[int, int],
    chips: list[Chip],
    rejected: list[np.ndarray],
    hatch_segments: list[HatchSegment],
) -> None:
    contours = np.full((shape[0], shape[1], 3), 255, dtype=np.uint8)
    orientation = contours.copy()
    rejected_img = contours.copy()
    hatching = contours.copy()

    for chip in chips:
        cv2.drawContours(contours, [chip.contour], -1, (0, 0, 0), 1)
        cv2.drawContours(orientation, [chip.contour], -1, (180, 180, 180), 1)
        if chip.angle_deg is not None:
            cx, cy = chip.centroid
            length = max(12.0, min(46.0, math.sqrt(chip.area) * 0.45))
            angle = math.radians(chip.angle_deg)
            dx = math.cos(angle) * length
            dy = math.sin(angle) * length
            cv2.line(
                orientation,
                (int(cx - dx), int(cy - dy)),
                (int(cx + dx), int(cy + dy)),
                (0, 0, 220),
                1,
                cv2.LINE_AA,
            )

    for contour in rejected:
        cv2.drawContours(rejected_img, [contour], -1, (0, 0, 255), 1)

    for segment in hatch_segments:
        coords = list(segment.line.coords)
        if len(coords) >= 2:
            for start, end in zip(coords, coords[1:], strict=False):
                cv2.line(
                    hatching,
                    (int(start[0]), int(start[1])),
                    (int(end[0]), int(end[1])),
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )

    cv2.imwrite(str(output_dir / "debug_contours.png"), contours)
    cv2.imwrite(str(output_dir / "debug_orientation_vectors.png"), orientation)
    cv2.imwrite(str(output_dir / "debug_rejected_regions.png"), rejected_img)
    cv2.imwrite(str(output_dir / "debug_hatching_preview.png"), hatching)


def validate_svg(path: Path) -> None:
    ET.parse(path)


def print_summary(report: dict) -> None:
    warnings = report["warnings"] or ["none"]
    print(f"Detected chips: {report['detected_chip_count']}")
    print(f"Accepted chips: {report['accepted_chip_count']}")
    print(f"Rejected small chips: {report['rejected_small_region_count']}")
    print(f"Generated hatching lines: {report['hatching_line_count']}")
    print(f"Estimated SVG paths: {report['estimated_svg_path_count']}")
    print(f"Warnings: {'; '.join(warnings)}")


if __name__ == "__main__":
    raise SystemExit(main())
