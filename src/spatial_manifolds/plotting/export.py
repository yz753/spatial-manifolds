"""Export complete PDFs and vector-preserving individual panels.

Panel boxes are explicit, versioned page rectangles in the figure manifest.
Exporting from the SAME composition retains overlays, shared annotations and
schematics. The analysis and drawing code is never duplicated for panels.
"""


from spatial_manifolds.common.config import file_path as _configured_file

from pathlib import Path


def validate_rect(rect):
    if len(rect) != 4 or not all(isinstance(x, (float, int)) for x in rect):
        raise ValueError("A panel rectangle needs four normalized coordinates")
    x0, y0, x1, y1 = rect
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"Invalid panel rectangle: {rect}")


def export_panels(source, destination, figure_id, panels, selected=None):
    import pymupdf

    if not panels:
        raise ValueError(f"{figure_id} has no lettered panels; use --full.")
    selected = list(panels) if selected is None else selected
    unknown = set(selected) - set(panels)
    if unknown:
        raise ValueError(f"Unknown panels: {sorted(unknown)}. Available: {list(panels)}")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    outputs = []
    with pymupdf.open(source) as doc:
        for label in selected:
            spec = panels[label]
            rect = spec["rect"] if isinstance(spec, dict) else spec
            validate_rect(rect)
            index = spec.get("page", 0) if isinstance(spec, dict) else 0
            page = doc[index]
            clip = pymupdf.Rect(
                rect[0] * page.rect.width,
                rect[1] * page.rect.height,
                rect[2] * page.rect.width,
                rect[3] * page.rect.height,
            )
            target = destination / _configured_file("figure_id_label_pdf", figure_id=figure_id, label=label)
            with pymupdf.open() as out:
                out.new_page(width=clip.width, height=clip.height).show_pdf_page(
                    pymupdf.Rect(0, 0, clip.width, clip.height), doc, index, clip=clip
                )
                # A few original compositions interleave a neighbouring label
                # with a schematic's bounding box. Hide only those explicitly
                # registered neighbour regions, never data within this panel.
                for mask in spec.get("exclude", []) if isinstance(spec, dict) else []:
                    validate_rect(mask)
                    box = pymupdf.Rect(
                        mask[0] * page.rect.width - clip.x0,
                        mask[1] * page.rect.height - clip.y0,
                        mask[2] * page.rect.width - clip.x0,
                        mask[3] * page.rect.height - clip.y0,
                    )
                    out[0].draw_rect(box, color=None, fill=(1, 1, 1), overlay=True)
                out.save(target, garbage=4, deflate=True)
            outputs.append(target)
    return outputs
