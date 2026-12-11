import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description="Verify a project notebook in the registered Jupyter kernel.")
    parser.add_argument("--final-project", action="store_true", help="Run the complete final scenario suite.")
    parser.add_argument("--save-outputs", action="store_true")
    args = parser.parse_args()
    filename = "Final_Project.ipynb" if args.final_project else "Project_Demo.ipynb"
    path = Path(__file__).resolve().parents[1] / "notebooks" / filename
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook, timeout=1800, kernel_name="rl-thermal-control",
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()

    cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in cells)
    assert any("image/png" in output.get("data", {}) for cell in cells for output in cell.outputs)
    assert any("text/html" in output.get("data", {}) for cell in cells for output in cell.outputs)
    for cell in cells:
        for output in cell.outputs:
            if output.output_type == "stream":
                print(output.text.rstrip())
    if args.save_outputs:
        nbformat.write(notebook, path)
    print(f"{len(cells)} code cells passed using the rl-thermal-control Jupyter kernel.")
    print("Verified HTML comparison table and PNG figure.")


if __name__ == "__main__":
    main()
