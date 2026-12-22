"""Shared offline runner for new research notebooks; preserves source notebooks."""

import base64
import contextlib
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import socket
import traceback

from .integrity import sha256_file


def execute_notebook(source: Path, output_dir: Path, figure_dir: Path) -> dict:
    """Execute plain Python cells, capture tables/plots and save a new timestamped copy."""
    notebook = json.loads(source.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / (
        source.stem
        + "_executed_"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        + ".ipynb"
    )
    namespace = {"__name__": "__main__"}
    count = 0
    figures = []
    original_connect = socket.socket.connect

    def deny(*args, **kwargs):
        raise RuntimeError("Notebook runner network disabled")

    socket.socket.connect = deny
    try:
        for ci, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] != "code":
                continue
            count += 1
            cell.update(execution_count=count, outputs=[])
            buffer = io.StringIO()

            def display(*values):
                for value in values:
                    print(value.to_string() if hasattr(value, "to_string") else value)

            namespace["display"] = display
            try:
                with (
                    contextlib.redirect_stdout(buffer),
                    contextlib.redirect_stderr(buffer),
                ):
                    if "plt" in namespace:

                        def show():
                            image = io.BytesIO()
                            namespace["plt"].gcf().savefig(
                                image, format="png", bbox_inches="tight"
                            )
                            file = (
                                figure_dir
                                / f"{source.stem}_cell{ci}_figure{len(figures) + 1}.png"
                            )
                            file.write_bytes(image.getvalue())
                            figures.append(file)
                            cell["outputs"].append(
                                dict(
                                    output_type="display_data",
                                    metadata={},
                                    data={
                                        "image/png": base64.b64encode(
                                            image.getvalue()
                                        ).decode()
                                    },
                                )
                            )
                            namespace["plt"].close("all")

                        namespace["plt"].show = show
                    exec(
                        compile(
                            "".join(cell["source"]), f"{source.name}:cell{ci}", "exec"
                        ),
                        namespace,
                    )
            except Exception as exc:
                cell["outputs"].append(
                    dict(
                        output_type="error",
                        ename=type(exc).__name__,
                        evalue=str(exc),
                        traceback=traceback.format_exc().splitlines(),
                    )
                )
                raise
            finally:
                cell["outputs"].insert(
                    0,
                    dict(
                        output_type="stream",
                        name="stdout",
                        text=buffer.getvalue().splitlines(keepends=True),
                    ),
                )
                target.write_text(
                    json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8"
                )
            print(source.name, "cell", ci, "executed", flush=True)
    finally:
        socket.socket.connect = original_connect
    return dict(
        source=str(source),
        executed=str(target),
        code_cells=count,
        errors=0,
        sha256=sha256_file(target),
        figures=[str(p) for p in figures],
        network_disabled=True,
    )
