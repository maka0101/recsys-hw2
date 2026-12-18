"""Bundle the notebook and local model sources for Kaggle's single-file importer."""

import json
from pathlib import Path


def main():
    notebook = json.loads(Path("experiments.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell.update(outputs=[], execution_count=None, metadata={})

    setup = """from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path.cwd()))
Path("models").mkdir(exist_ok=True)
Path("models/__init__.py").touch()
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "sparse-dot-topn==1.2.1"])"""
    sources = {"setup": setup}
    for path in sorted(Path("models").glob("*.py")):
        sources[path.stem] = f"%%writefile {path}\n{path.read_text()}"
    notebook["cells"][1:1] = [
        dict(id=f"kaggle-{key}", cell_type="code", source=source.splitlines(True),
             outputs=[], execution_count=None, metadata={})
        for key, source in sources.items()
    ]
    Path("kaggle.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
