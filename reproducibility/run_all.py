"""Jalankan sembilan notebook atau audit hasil tersimpan tanpa training."""
import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ.update(MPLBACKEND="Agg", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
                  PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])


def run():
    import nbformat
    from nbclient import NotebookClient
    paths = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
    assert [p.name[:2] for p in paths] == [f"{i:02}" for i in range(1, 10)]
    for path in paths:
        start = time.perf_counter()
        print("Mulai", path.name, flush=True)
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(nb, kernel_name="python3", timeout=1200, record_timing=False,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute()
        nbformat.validate(nb)
        nbformat.write(nb, path)
        print(f"Selesai {time.perf_counter()-start:.1f} detik", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Cek CSV dan model tanpa melatih")
    args = parser.parse_args()
    start = time.perf_counter()
    if not args.verify:
        run()
    from verify import audit
    audit()
    if not args.verify:
        from export_demo import export
        export()
    print(f"Total {time.perf_counter()-start:.1f} detik")
