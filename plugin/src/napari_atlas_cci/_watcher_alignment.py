"""Complete alignment tables from watchers that only save pairwise results."""

import numpy as np
import pandas as pd


def _missing(value):
    return value is None or value is pd.NA or (
        isinstance(value, (float, np.floating)) and np.isnan(value)
    )


def needs_reconstruction(frame):
    missing_rois = frame["cumulative_ROI"].map(_missing)
    if "cumulative_shift" not in frame:
        if not missing_rois.any():
            return False  # Older tables can be rendered using cumulative ROIs alone.
        missing_shifts = pd.Series(True, index=frame.index)
    else:
        missing_shifts = frame["cumulative_shift"].map(_missing)
    if missing_rois.all() and missing_shifts.all():
        return True
    if missing_rois.any() or missing_shifts.any():
        raise ValueError("Watcher table contains partially populated cumulative alignment")
    return False


def prepare_pairwise_alignment(frame):
    """Order the rows and identify gaps that need an assumed zero shift."""
    if "reference_section_number" not in frame:
        raise ValueError("Missing reference section numbers needed to reconstruct alignment")
    ordered = frame.sort_values("moving_section_number", ignore_index=True)
    ordered["current_shift"] = ordered["current_shift"].astype(object)
    gaps = []
    gaps_without_shift = []
    previous_section = None
    for index, row in ordered.iterrows():
        section = row["moving_section_number"]
        reference = row["reference_section_number"]
        shift = row["current_shift"]
        follows_gap = previous_section is not None and section > previous_section + 1
        if follows_gap:
            gaps.append((previous_section, section))
        if previous_section is None:
            if not _missing(reference) and reference != section:
                raise ValueError(f"First section {section} has an unexpected reference")
            ordered.at[index, "reference_section_number"] = section
            if _missing(shift):
                shift = np.zeros(2)
        elif follows_gap and _missing(reference) and _missing(shift):
            gaps_without_shift.append((previous_section, section))
            shift = np.zeros(2)
        elif _missing(reference) or reference != previous_section:
            raise ValueError(f"Section {section} has a missing or disconnected pairwise reference")

        if not valid_pairwise_shift(shift):
            raise ValueError(f"Missing or invalid pairwise shift for section {section}")
        if previous_section is None and np.any(shift != 0):
            raise ValueError("The first section must have zero pairwise shift")
        ordered.at[index, "current_shift"] = shift
        previous_section = section
    return ordered, gaps, gaps_without_shift


def valid_pairwise_shift(shift):
    return (
        isinstance(shift, np.ndarray)
        and shift.shape == (2,)
        and shift.dtype.kind in "iuf"
        and np.isfinite(shift).all()
    )


def remove_incomplete_duplicates(frame, sections):
    """Identify duplicate rows that contain no pairwise measurement.

    All populated fields must agree with the sole complete measurement. Return
    a positional selection so repeated DataFrame index labels are harmless.
    """
    keep = np.ones(len(frame), dtype=bool)
    repaired = []
    numbers = frame["moving_section_number"].to_numpy()
    duplicated = frame["moving_section_number"].duplicated(keep=False).to_numpy()
    if not duplicated.any():
        return frame, repaired
    pairwise_fields = ("moving_ROI", "reference_ROI", "current_shift")
    for number in pd.unique(numbers[duplicated]):
        positions = np.flatnonzero(numbers == number)
        rows = [frame.iloc[pos] for pos in positions]
        conflict = f"Conflicting duplicate alignment rows for section {number}"
        complete = [
            row for row in rows
            if valid_roi(row["moving_ROI"])
            and valid_roi(row.get("reference_ROI"))
            and valid_pairwise_shift(row["current_shift"])
            and valid_down_scale(row["down_scale"])
        ]
        if len(complete) != 1:
            raise ValueError(conflict)
        winner = complete[0]
        if {"reference_section_number", "reference_z_index"} <= set(frame.columns):
            reference = winner["reference_section_number"]
            reference_z = winner["reference_z_index"]
            valid_indices = all(
                isinstance(value, (int, float, np.integer, np.floating))
                and not isinstance(value, (bool, np.bool_))
                for value in (reference, reference_z)
            )
            if not valid_indices or reference not in sections or reference_z != sections[reference]["z_index"]:
                raise ValueError(f"Duplicate alignment for section {number} has an invalid stitched reference")
        for pos, row in zip(positions, rows):
            if row is winner:
                continue
            if not all(_missing(row.get(column)) for column in pairwise_fields):
                raise ValueError(conflict)
            for column in frame.columns:
                value = row[column]
                if _missing(value):
                    continue
                other = winner[column]
                if _missing(other) or not np.array_equal(value, other):
                    raise ValueError(conflict)
            keep[pos] = False
        repaired.append(number)
    return frame.iloc[keep].copy(), repaired


def valid_down_scale(scale):
    return (
        isinstance(scale, (int, float, np.integer, np.floating))
        and not isinstance(scale, (bool, np.bool_))
        and np.isfinite(scale)
        and scale >= 1
        and int(scale) == scale
    )


def _roi_from_stitched_section(images, section, scale):
    from atlas.alignment import ROI, first_last_true
    from atlas.image_analysis.utils import mask_low_and_saturation
    from skimage.transform import downscale_local_mean

    height, width = section["shape_yx"]
    image = np.asarray(images[section["z_index"], :height, :width])
    downsampled = downscale_local_mean(image, (scale, scale)).astype(image.dtype)
    mask = ~mask_low_and_saturation(downsampled, max_factor=0.8)
    x0, x1 = first_last_true(np.any(mask, axis=0))
    y0, y1 = first_last_true(np.any(mask, axis=1))
    return ROI(x0, x1, y0, y1)


def valid_roi(roi):
    from atlas.alignment import ROI

    return (
        isinstance(roi, ROI)
        and all(
            isinstance(bound, (int, np.integer)) and not isinstance(bound, (bool, np.bool_))
            for bound in roi
        )
        and roi.x0 < roi.x1
        and roi.y0 < roi.y1
    )


def reconstruct_alignment(frame, sections, images, gaps):
    """Fill missing anchor ROIs and accumulate shifts in section order."""
    from atlas.alignment import calculate_cumulative_shifts

    scales = frame["down_scale"]
    if not all(map(valid_down_scale, scales)) or scales.nunique() != 1:
        raise ValueError("Watcher alignment requires one valid downsampling factor")
    scale = int(scales.iloc[0])
    gap_starts = {section for _, section in gaps}
    # Pandas can infer a numeric dtype when a column contains only NaNs.
    for column in ("moving_ROI", "reference_ROI", "cumulative_ROI"):
        if column in frame:
            frame[column] = frame[column].astype(object)

    for index, row in frame.iterrows():
        section = row["moving_section_number"]
        record = sections[section]
        roi = row["moving_ROI"]
        if _missing(roi) and (index == 0 or section in gap_starts):
            roi = _roi_from_stitched_section(images, record, scale)
            frame.at[index, "moving_ROI"] = roi
            if index == 0 and "reference_ROI" in frame:
                frame.at[index, "reference_ROI"] = roi

        height, width = record["shape_yx"]
        if not valid_roi(roi) or not (
            0 <= roi.x0 and roi.x1 * scale <= width
            and 0 <= roi.y0 and roi.y1 * scale <= height
        ):
            raise ValueError(f"Missing or invalid source ROI for section {section}")

    return calculate_cumulative_shifts(frame)
