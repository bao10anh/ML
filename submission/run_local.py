"""Execute ``submission.ipynb`` top to bottom in a real kernel, as Kaggle does.

Not a competition rerun, so the notebook's last cell runs the local gateway
(``server.run(competition_data_folder=...)``) on every scenario under
``<data>/smart_buildings/evaluation_scenarios``. Errors surface with their full
traceback, which a Kaggle rerun never shows.

    .venv/Scripts/python submission/run_local.py                       # 288 steps
    .venv/Scripts/python submission/run_local.py --steps 0             # full episode
    .venv/Scripts/python submission/run_local.py --data <copy of the data with more scenarios>

Needs grpcio, grpcio-tools, polars, pyarrow (the gateway) and nbclient,
ipykernel (to run the notebook) on top of the project's dependencies; all are
in the Kaggle image.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--notebook", type=Path, default=REPO / "submission.ipynb")
    parser.add_argument("--data", type=Path, default=REPO / "kaggle_data", help="competition data folder")
    parser.add_argument("--steps", type=int, default=288, help="steps per scenario; 0 = full episode")
    parser.add_argument("--workdir", type=Path, default=None, help="kernel working directory (gets submission.parquet)")
    parser.add_argument("--executed", type=Path, default=None, help="where to save the executed notebook")
    parser.add_argument("--timeout", type=int, default=6 * 3600, help="per-cell timeout, seconds")
    args = parser.parse_args(argv)

    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    workdir = (args.workdir or REPO / "submission" / "local_run").resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    stale = workdir / "submission.parquet"
    if stale.exists():
        stale.unlink()
    os.environ["SUBMISSION_LOCAL_STEPS"] = str(args.steps)
    os.environ["SMART_BUILDINGS_COMPETITION_DIR"] = str(args.data.resolve())
    os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)

    nb = nbformat.read(args.notebook, as_version=4)
    client = NotebookClient(nb, timeout=args.timeout, kernel_name="python3", resources={"metadata": {"path": str(workdir)}})
    started = time.perf_counter()
    status = 0
    try:
        client.execute()
    except CellExecutionError as err:
        print(err, file=sys.stderr)
        status = 1
    finally:
        executed = args.executed or workdir / "submission.executed.ipynb"
        nbformat.write(nb, executed)
    for i, cell in enumerate(nb.cells):
        for out in cell.get("outputs", []):
            text = out.get("text") or "".join(out.get("data", {}).get("text/plain", ""))
            if out.get("output_type") == "error":
                text = "\n".join(out.get("traceback", []))
            if text:
                print(f"--- cell {i} ({out.get('output_type')}{', ' + out['name'] if 'name' in out else ''})")
                print(text.rstrip()[-6000:])
    print(f"\nexecuted in {time.perf_counter() - started:.0f}s -> {executed}  (status {status})")
    return status


if __name__ == "__main__":
    sys.exit(main())
