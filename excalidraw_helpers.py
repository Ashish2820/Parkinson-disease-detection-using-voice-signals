"""Shared element builders for generating native .excalidraw files.
Reused across the architecture, use-case, and class diagrams.
"""
import json
import math
import random
import string

elements = []


def reset():
    elements.clear()


def _id():
    return ''.join(random.choices(string.ascii_letters + string.digits, k=16))


def _seed():
    return random.randint(1, 2_000_000_000)


def rect(x, y, w, h, stroke="#1e1e1e", bg="transparent", fill="hachure",
         stroke_width=2, stroke_style="solid", roughness=2, label=None,
         font_size=16, text_color=None, rounded=True):
    rid = _id()
    el = {
        "id": rid, "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": stroke, "backgroundColor": bg,
        "fillStyle": fill, "strokeWidth": stroke_width, "strokeStyle": stroke_style,
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 3} if rounded else None, "seed": _seed(), "version": 1,
        "versionNonce": _seed(), "isDeleted": False, "boundElements": [], "updated": 1,
        "link": None, "locked": False,
    }
    elements.append(el)
    if label:
        add_bound_text(rid, x, y, w, h, label, font_size, text_color or stroke)
    return rid


def ellipse(x, y, w, h, stroke="#1e1e1e", bg="transparent", fill="hachure",
            stroke_width=2, roughness=2, label=None, font_size=15, text_color=None):
    rid = _id()
    el = {
        "id": rid, "type": "ellipse", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": stroke, "backgroundColor": bg,
        "fillStyle": fill, "strokeWidth": stroke_width, "strokeStyle": "solid",
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 2}, "seed": _seed(), "version": 1,
        "versionNonce": _seed(), "isDeleted": False, "boundElements": [], "updated": 1,
        "link": None, "locked": False,
    }
    elements.append(el)
    if label:
        add_bound_text(rid, x, y, w, h, label, font_size, text_color or stroke)
    return rid


def add_bound_text(container_id, x, y, w, h, text_content, font_size=16, color="#1e1e1e"):
    tid = _id()
    lines = text_content.split("\n")
    line_height = font_size * 1.25
    text_h = line_height * len(lines)
    el = {
        "id": tid, "type": "text", "x": x + 8, "y": y + (h - text_h) / 2, "width": w - 16,
        "height": text_h, "angle": 0, "strokeColor": color, "backgroundColor": "transparent",
        "fillStyle": "hachure", "strokeWidth": 1, "strokeStyle": "solid", "roughness": 1,
        "opacity": 100, "groupIds": [], "frameId": None, "roundness": None, "seed": _seed(),
        "version": 1, "versionNonce": _seed(), "isDeleted": False, "boundElements": [],
        "updated": 1, "link": None, "locked": False, "text": text_content, "fontSize": font_size,
        "fontFamily": 1, "textAlign": "center", "verticalAlign": "middle",
        "containerId": container_id, "originalText": text_content, "lineHeight": 1.25,
    }
    elements.append(el)
    for e in elements:
        if e["id"] == container_id:
            e["boundElements"].append({"id": tid, "type": "text"})
    return tid


def text(x, y, content, font_size=16, color="#1e1e1e", align="left", width=None):
    tid = _id()
    lines = content.split("\n")
    line_height = font_size * 1.25
    el = {
        "id": tid, "type": "text", "x": x, "y": y,
        "width": width or (font_size * 0.6 * max(len(l) for l in lines)),
        "height": line_height * len(lines), "angle": 0, "strokeColor": color,
        "backgroundColor": "transparent", "fillStyle": "hachure", "strokeWidth": 1,
        "strokeStyle": "solid", "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": None, "seed": _seed(), "version": 1, "versionNonce": _seed(),
        "isDeleted": False, "boundElements": [], "updated": 1, "link": None, "locked": False,
        "text": content, "fontSize": font_size, "fontFamily": 1, "textAlign": align,
        "verticalAlign": "top", "containerId": None, "originalText": content, "lineHeight": 1.25,
    }
    elements.append(el)
    return tid


def arrow(x1, y1, x2, y2, stroke="#1e1e1e", stroke_width=2, stroke_style="solid",
          roughness=2, dashed=False, start_head=None, end_head="triangle"):
    el = {
        "id": _id(), "type": "arrow", "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
        "angle": 0, "strokeColor": stroke, "backgroundColor": "transparent", "fillStyle": "hachure",
        "strokeWidth": stroke_width, "strokeStyle": "dashed" if dashed else stroke_style,
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "isDeleted": False,
        "boundElements": [], "updated": 1, "link": None, "locked": False,
        "points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": start_head, "endArrowhead": end_head,
    }
    elements.append(el)


def multi_arrow(points, stroke="#1e1e1e", stroke_width=2, roughness=2, dashed=False, end_head="triangle"):
    x0, y0 = points[0]
    rel = [[px - x0, py - y0] for px, py in points]
    el = {
        "id": _id(), "type": "arrow", "x": x0, "y": y0,
        "width": max(p[0] for p in rel), "height": max(p[1] for p in rel),
        "angle": 0, "strokeColor": stroke, "backgroundColor": "transparent", "fillStyle": "hachure",
        "strokeWidth": stroke_width, "strokeStyle": "dashed" if dashed else "solid",
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "isDeleted": False,
        "boundElements": [], "updated": 1, "link": None, "locked": False,
        "points": rel, "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": end_head,
    }
    elements.append(el)


def line(x1, y1, x2, y2, stroke="#1e1e1e", stroke_width=2, roughness=2, dashed=False):
    el = {
        "id": _id(), "type": "line", "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
        "angle": 0, "strokeColor": stroke, "backgroundColor": "transparent", "fillStyle": "hachure",
        "strokeWidth": stroke_width, "strokeStyle": "dashed" if dashed else "solid",
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "isDeleted": False,
        "boundElements": [], "updated": 1, "link": None, "locked": False,
        "points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": None,
    }
    elements.append(el)


def diamond(x, y, w, h, stroke="#1e1e1e", bg="transparent", fill="solid", roughness=1):
    rid = _id()
    el = {
        "id": rid, "type": "diamond", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": stroke, "backgroundColor": bg,
        "fillStyle": fill, "strokeWidth": 1.5, "strokeStyle": "solid",
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": None, "seed": _seed(), "version": 1,
        "versionNonce": _seed(), "isDeleted": False, "boundElements": [], "updated": 1,
        "link": None, "locked": False,
    }
    elements.append(el)
    return rid


def actor(x, y, color="#1e1e1e", scale=1.0, label=""):
    """Simple UML stick-figure actor: head + body + arms + legs, label below."""
    s = scale
    head_d = 26 * s
    cx = x + head_d / 2
    ellipse(x, y, head_d, head_d, stroke=color, roughness=1.5)
    body_top = y + head_d
    body_bot = body_top + 40 * s
    line(cx, body_top, cx, body_bot, stroke=color, stroke_width=2, roughness=1.5)
    arm_y = body_top + 12 * s
    line(cx - 22 * s, arm_y + 14 * s, cx + 22 * s, arm_y - 2 * s, stroke=color, stroke_width=2, roughness=1.5)
    line(cx, body_bot, cx - 18 * s, body_bot + 32 * s, stroke=color, stroke_width=2, roughness=1.5)
    line(cx, body_bot, cx + 18 * s, body_bot + 32 * s, stroke=color, stroke_width=2, roughness=1.5)
    if label:
        text(x - 30 * s, body_bot + 36 * s, label, font_size=13, color=color, align="center", width=head_d + 60 * s)
    return cx, y, body_bot + 32 * s  # (center_x, top_y, bottom_y) for connector anchoring


def uml_class(x, y, w, name, attrs=None, methods=None, stroke="#1e1e1e",
               is_abstract=False, row_h=22, name_h=None):
    """Draws a 3-compartment UML class box (name / attributes / methods).
    Returns (cx, cy, half_w, half_h) for use with rect_edge_point."""
    attrs = attrs or []
    methods = methods or []
    name_label = f"«abstract»\n{name}" if is_abstract else name
    # a 2-line title (abstract stereotype, or a wrapped class name) needs
    # more vertical room than a 1-line one, or its second line visually
    # collides with the divider below it
    name_lines = name_label.count("\n") + 1
    if name_h is None:
        name_h = 24 + name_lines * 19

    attr_h = max(len(attrs), 1) * row_h + 10
    method_h = max(len(methods), 1) * row_h + 10
    total_h = name_h + attr_h + method_h

    rect(x, y, w, total_h, stroke=stroke, stroke_width=2, roughness=1.2, rounded=False)
    line(x, y + name_h, x + w, y + name_h, stroke=stroke, stroke_width=1.5, roughness=1)
    line(x, y + name_h + attr_h, x + w, y + name_h + attr_h, stroke=stroke, stroke_width=1.5, roughness=1)

    text(x, y + 4, name_label, font_size=15, color=stroke, align="center", width=w)

    ay = y + name_h + 6
    for a in attrs:
        text(x + 10, ay, f"- {a}", font_size=12, color=stroke)
        ay += row_h
    if not attrs:
        text(x + 10, ay, " ", font_size=12, color=stroke)

    my = y + name_h + attr_h + 6
    for m in methods:
        text(x + 10, my, f"+ {m}()", font_size=12, color=stroke)
        my += row_h
    if not methods:
        text(x + 10, my, " ", font_size=12, color=stroke)

    return (x + w / 2, y + total_h / 2, w / 2, total_h / 2)


def rect_edge_point(center, half_w, half_h, toward_xy):
    cx, cy = center
    tx, ty = toward_xy
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return cx, cy
    scale_candidates = []
    if dx != 0:
        scale_candidates.append(half_w / abs(dx))
    if dy != 0:
        scale_candidates.append(half_h / abs(dy))
    t = min(scale_candidates)
    return cx + dx * t, cy + dy * t


def triangle_marker(tip, base_center, size=14, stroke="#1e1e1e", fill="#ffffff"):
    """Hollow triangle for UML generalization/realization arrowheads, pointed
    at `tip` (on the parent/interface), based toward `base_center`."""
    tx, ty = tip
    bx, by = base_center
    dx, dy = bx - tx, by - ty
    length = math.hypot(dx, dy) or 1
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    b1 = (tx + ux * size + px * size * 0.55, ty + uy * size + py * size * 0.55)
    b2 = (tx + ux * size - px * size * 0.55, ty + uy * size - py * size * 0.55)
    el = {
        "id": _id(), "type": "line", "x": tx, "y": ty, "width": size, "height": size,
        "angle": 0, "strokeColor": stroke, "backgroundColor": fill, "fillStyle": "solid",
        "strokeWidth": 1.6, "strokeStyle": "solid", "roughness": 1, "opacity": 100,
        "groupIds": [], "frameId": None, "roundness": {"type": 2}, "seed": _seed(),
        "version": 1, "versionNonce": _seed(), "isDeleted": False, "boundElements": [],
        "updated": 1, "link": None, "locked": False,
        "points": [[0, 0], [b1[0] - tx, b1[1] - ty], [b2[0] - tx, b2[1] - ty], [0, 0]],
        "lastCommittedPoint": None, "startBinding": None, "endBinding": None,
        "startArrowhead": None, "endArrowhead": None,
    }
    elements.append(el)


def save(filename):
    doc = {
        "type": "excalidraw",
        "version": 2,
        "source": "https://excalidraw.com",
        "elements": elements,
        "appState": {"gridSize": None, "viewBackgroundColor": "#ffffff"},
        "files": {},
    }
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"wrote {filename} with {len(elements)} elements")
