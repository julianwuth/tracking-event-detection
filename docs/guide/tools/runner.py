"""Executes example blocks (JSON on stdin) in a shared namespace; prints JSON results."""
import base64
import contextlib
import io
import json
import sys
import traceback
import warnings

warnings.filterwarnings("ignore")
payload = json.load(sys.stdin)
ns: dict = {"__name__": "__example__"}
_images: list[str] = []


def show_figure(fig, dpi: int = 70) -> None:
    """Embed a matplotlib figure in the page (PNG)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    _images.append(base64.b64encode(buf.getvalue()).decode())
    print(f"[figure shown below: {fig.get_size_inches()[0]:.1f} x {fig.get_size_inches()[1]:.1f} in]")


def show_image(path, max_width: int = 720) -> None:
    """Embed an image file (PNG / GIF first frame) in the page, downscaled."""
    from PIL import Image

    im = Image.open(path)
    im = im.convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)))
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    _images.append(base64.b64encode(buf.getvalue()).decode())
    print(f"[image shown below: {path}]" if False else "[image shown below]")


ns["show_figure"] = show_figure
ns["show_image"] = show_image
results = []
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for code in payload["setup"]:
            exec(compile(code, "<setup>", "exec"), ns)
    setup_err = None
except Exception:
    setup_err = "SETUP FAILED:\n" + traceback.format_exc()

for code in payload["blocks"]:
    out = io.StringIO()
    err = setup_err
    _images.clear()
    if err is None:
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                exec(compile(code, "<example>", "exec"), ns)
        except Exception:
            err = traceback.format_exc()
    results.append({"out": out.getvalue(), "err": err, "images": list(_images)})
sys.stdout.write("\x00RESULT\x00" + json.dumps(results))
