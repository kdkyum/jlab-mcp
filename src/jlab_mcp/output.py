"""Output selection and preview rendering shared by notebooks and run history."""

import base64
import io
import json
import re

from mcp.server.mcpserver import Image
from PIL import Image as PILImage

from jlab_mcp.image_utils import resize_image_if_needed


def render_outputs(
    outputs: list[dict],
    *,
    metadata: dict | None = None,
    include_images: bool = False,
    max_chars: int = 10000,
    output_index: int | None = None,
    start_output: int = 0,
    end_output: int = -1,
    metadata_only: bool = False,
    image_resolution: str = "preview",
    max_image_dimension: int = 2576,
) -> list:
    if image_resolution not in ("preview", "original"):
        raise ValueError("image_resolution must be preview or original")
    if max_image_dimension < 1 or max_chars < 0:
        raise ValueError(
            "max_image_dimension must be positive and max_chars nonnegative"
        )
    if output_index is not None and (start_output != 0 or end_output != -1):
        raise ValueError("Specify output_index or an output range, not both")
    count = len(outputs)

    def resolve(index):
        value = count + index if index < 0 else index
        if not 0 <= value < count:
            raise IndexError(f"Output index {index} out of range ({count} outputs)")
        return value

    if output_index is not None:
        selected = [resolve(output_index)]
    elif count:
        first, last = resolve(start_output), resolve(end_output)
        if first > last:
            raise ValueError("start_output is after end_output")
        selected = list(range(first, last + 1))
    else:
        selected = []
    descriptors = []
    for index, out in enumerate(outputs):
        entry = {"output_index": index, "type": out["type"]}
        if out["type"] == "image":
            try:
                with PILImage.open(io.BytesIO(base64.b64decode(out["content"]))) as img:
                    entry.update(width=img.width, height=img.height)
            except (ValueError, OSError, PILImage.DecompressionBombError):
                entry["dimensions_unknown"] = True
        elif out["type"] == "text":
            entry["characters"] = len(out["content"])
        elif out["type"] == "error":
            entry.update(
                ename=out.get("ename"),
                evalue=out.get("evalue"),
                transient=out.get("transient", False),
            )
        descriptors.append(entry)
    summary = {
        **(metadata or {}),
        "output_count": count,
        "outputs": descriptors,
        "selected_output_indices": selected,
        "image_resolution": image_resolution,
    }
    parts: list = [json.dumps(summary)]
    if metadata_only:
        return parts
    if not outputs:
        return parts + ["(cell has no saved outputs)"]
    texts = []
    images = []
    for index in selected:
        out = outputs[index]
        if out["type"] == "image":
            images.append(out)
        elif out["type"] == "text":
            texts.append(out["content"])
        elif out["type"] == "error":
            traceback = re.sub(
                r"\x1b\[[0-9;]*m", "", "\n".join(out.get("traceback", []))
            )
            texts.append(f"Error: {out.get('ename')}: {out.get('evalue')}\n{traceback}")
    text = "\n".join(texts)
    if max_chars and len(text) > max_chars:
        text = f"[…truncated to last {max_chars} chars]\n" + text[-max_chars:]
    if text:
        parts.append(text)
    if images and not include_images:
        parts.append(
            f"({len(images)} image output(s) not shown; pass include_images=true to fetch them)"
        )
    elif images:
        for out in images:
            data = base64.b64decode(out["content"])
            if image_resolution == "preview":
                data = resize_image_if_needed(data, max_dim=max_image_dimension)
            parts.append(Image(data=data, format="png"))
    return parts
