"""Where figures are written (results/figures/) and at what resolution.

Resolution: figures are DRAFT quality (120 dpi) unless asked for otherwise. 600 dpi is for
publishing only -- it is ~5x slower to render and ~10x the file size, which is wasted on a
figure you are drawing to look at. Ask for it explicitly:

    python -m scripts.make_figures --publish        # every family at 600 dpi
    FIG_DPI=600 python -m scripts.<script>          # one script at 600 dpi
"""
import os

FIGURES = os.path.join("results", "figures")
DRAFT_DPI, PUBLISH_DPI = 120, 600
# One knob, read once per process: scripts import DPI, make_figures sets FIG_DPI for the
# subprocesses it starts.
DPI = int(os.environ.get("FIG_DPI") or DRAFT_DPI)


def publishing():
    """True when this process renders at publication resolution."""
    return DPI >= PUBLISH_DPI


def figure_path(*parts):
    """results/figures/{parts}, with its folder created."""
    path = os.path.join(FIGURES, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path

