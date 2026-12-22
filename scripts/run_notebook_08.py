"""Выполнить реальные ячейки 08 в отдельную копию; исходные outputs не меняются.

Без nbclient/ipykernel: plain Python exec ячеек (без магии/скрытых подмен).
Ошибки останавливают запуск, а частичная копия и traceback сохраняются.
"""

import argparse
import base64
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import socket
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    p.add_argument("--resume-run", type=Path)
    p.add_argument("--stop-after-steps", type=int)
    args = p.parse_args()
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    os.environ["PHARMAMATCHER_RUN_MODE"] = args.mode
    if args.resume_run:
        os.environ["PHARMAMATCHER_RESUME_RUN"] = str(args.resume_run.resolve())
    else:
        os.environ.pop("PHARMAMATCHER_RESUME_RUN", None)
    if args.stop_after_steps:
        os.environ["PHARMAMATCHER_STOP_AFTER_STEPS"] = str(args.stop_after_steps)
    else:
        os.environ.pop("PHARMAMATCHER_STOP_AFTER_STEPS", None)
    os.environ["MPLBACKEND"] = "Agg"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "4"

    def denied(sock, address):
        raise RuntimeError("Network disabled during notebook execution")

    socket.socket.connect = denied
    nb = json.loads((ROOT / "08_pharmamatcher.ipynb").read_text(encoding="utf-8"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = ROOT / "reports/entity_matching" / f"08_{args.mode}_{stamp}.ipynb"
    ns = {"__name__": "__main__"}
    start = __import__("time").perf_counter()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        print("CELL", i, cell.get("id"), flush=True)
        cell["outputs"] = []
        cell["execution_count"] = i
        buf = io.StringIO()

        def display(*values):
            for value in values:
                print(value.to_string() if hasattr(value, "to_string") else value)

        ns["display"] = display
        try:

            class Tee:
                def __init__(self, console):
                    self.console = console

                def write(self, value):
                    buf.write(value)
                    self.console.write(value)
                    self.console.flush()
                    return len(value)

                def flush(self):
                    self.console.flush()

            with (
                contextlib.redirect_stdout(Tee(sys.stdout)),
                contextlib.redirect_stderr(Tee(sys.stderr)),
            ):
                if "plt" in ns:

                    def show():
                        plt = ns["plt"]
                        image = io.BytesIO()
                        plt.gcf().savefig(image, format="png", bbox_inches="tight")
                        cell["outputs"].append(
                            {
                                "output_type": "display_data",
                                "metadata": {},
                                "data": {
                                    "image/png": base64.b64encode(
                                        image.getvalue()
                                    ).decode()
                                },
                            }
                        )
                        plt.close("all")

                    ns["plt"].show = show
                source = "".join(cell["source"])
                exec(compile(source, f"08_cell_{i}", "exec"), ns)
        except Exception as error:
            cell["outputs"].append(
                {
                    "output_type": "error",
                    "ename": type(error).__name__,
                    "evalue": str(error),
                    "traceback": traceback.format_exc().splitlines(),
                }
            )
            raise
        finally:
            cell["outputs"].insert(
                0,
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": buf.getvalue().splitlines(keepends=True),
                },
            )
            report.write_text(
                json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            if "monitor" in ns:
                ns["monitor"].record()
    duration = __import__("time").perf_counter() - start
    result = dict(
        mode=args.mode,
        seconds=duration,
        notebook=str(report.relative_to(ROOT)),
        artifacts=str(ns["OUT"].relative_to(ROOT)),
        seed=567,
        resources=ns["monitor"].close() if "monitor" in ns else None,
    )
    (ROOT / "reports/entity_matching" / f"08_{args.mode}_latest.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
