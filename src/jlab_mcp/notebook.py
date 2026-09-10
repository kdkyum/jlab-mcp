import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook


def source_hash(source: str) -> str:
    """Hash the exact source sent to the kernel, without normalization."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class SourceConflict(ValueError):
    def __init__(self, cell: dict, index: int):
        self.current = {
            "status": "conflict", "cell_id": cell["id"], "index": index,
            "source": cell["source"], "source_hash": source_hash(cell["source"]),
        }
        super().__init__(f"Source changed for cell {cell['id']}")


class OutputSourceMismatch(ValueError):
    """The saved cell no longer contains the executed source."""


def _sanitize_filename(name: str) -> str:
    """Sanitize a string for use as a filename."""
    # Replace path separators and other unsafe chars with underscores
    name = re.sub(r'[/\\:*?"<>|\x00]', "_", name)
    # Remove leading/trailing dots and spaces
    name = name.strip(". ")
    # Collapse multiple underscores
    name = re.sub(r"_+", "_", name)
    # Truncate to reasonable length
    name = name[:200]
    if not name:
        name = "unnamed"
    return name


# One lock per notebook FILE (resolved path), shared by every
# NotebookManager instance in the process: sessions can be re-created
# (reconnect purge, racing start_notebook calls) with fresh managers for
# the same .ipynb, and two locks over one file would defeat the guarantee.
_FILE_LOCKS: dict[str, threading.RLock] = {}
_FILE_LOCKS_GUARD = threading.Lock()


def _file_lock(nb_path: Path | str) -> threading.RLock:
    key = str(Path(nb_path).resolve())
    with _FILE_LOCKS_GUARD:
        return _FILE_LOCKS.setdefault(key, threading.RLock())


class NotebookManager:
    """Manages notebook state using nbformat.

    Every mutation is a read-modify-write of the .ipynb file, so all
    mutating methods are serialized through a per-file lock — concurrent
    tool calls (e.g. add_markdown while run_cell saves outputs) must not
    lose each other's changes.
    """

    @staticmethod
    def _lock(nb_path: Path | str) -> threading.RLock:
        return _file_lock(nb_path)

    @staticmethod
    def _resolve_cell_index(nb: nbformat.NotebookNode, cell_index: int | str) -> int:
        """Resolve a cell index (with negative indexing) and bounds-check."""
        if isinstance(cell_index, str):
            for index, cell in enumerate(nb.cells):
                if cell.get("id") == cell_index:
                    return index
            raise KeyError(f"No cell with id {cell_index!r}")
        if cell_index < 0:
            cell_index = len(nb.cells) + cell_index
        if cell_index < 0 or cell_index >= len(nb.cells):
            raise IndexError(
                f"Cell index {cell_index} out of range "
                f"(notebook has {len(nb.cells)} cells)"
            )
        return cell_index

    @staticmethod
    def _insert_cell(nb: nbformat.NotebookNode, cell, index: int) -> int:
        """Insert a cell at index. -1 = append, other negatives raise IndexError."""
        if index == -1:
            nb.cells.append(cell)
            return len(nb.cells) - 1
        if index < 0 or index > len(nb.cells):
            raise IndexError(
                f"Insert index {index} out of range "
                f"(notebook has {len(nb.cells)} cells)"
            )
        nb.cells.insert(index, cell)
        return index

    def create_notebook(self, name: str, directory: str | Path) -> Path:
        """Create an empty .ipynb notebook. Returns the path.

        Never overwrites: if {name}.ipynb already exists, appends _2, _3, ...
        (same collision handling as copy_notebook).
        """
        name = _sanitize_filename(name)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        nb_path = directory / f"{name}.ipynb"
        counter = 2
        while nb_path.exists():
            nb_path = directory / f"{name}_{counter}.ipynb"
            counter += 1

        nb = new_notebook()
        nb.metadata.update(
            {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.10.0",
                },
            }
        )
        self.save_notebook(nb_path, nb)
        return nb_path

    def add_code_cell(
        self,
        nb_path: Path | str,
        code: str,
        outputs: list[dict] | None = None,
        index: int = -1,
    ) -> int:
        """Add a code cell. Returns the cell index.

        Args:
            index: Position to insert. -1 = append (default).
                   0..len = insert at position. Other negatives raise IndexError.
        """
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            cell = new_code_cell(source=code)
            if outputs:
                cell.outputs = self._convert_outputs(outputs)
            idx = self._insert_cell(nb, cell, index)
            self.save_notebook(nb_path, nb)
            return idx

    def add_markdown_cell(
        self, nb_path: Path | str, markdown: str, index: int = -1
    ) -> int:
        """Add a markdown cell. Returns the cell index.

        Args:
            index: Position to insert. -1 = append (default).
                   0..len = insert at position. Other negatives raise IndexError.
        """
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            cell = new_markdown_cell(source=markdown)
            idx = self._insert_cell(nb, cell, index)
            self.save_notebook(nb_path, nb)
            return idx

    def edit_cell(
        self,
        nb_path: Path | str,
        cell_index: int | str,
        new_code: str,
        outputs: list[dict] | None = None,
        expected_source_hash: str = "",
        preserve_history: bool = False,
    ) -> int:
        """Replace a code cell's content and outputs. Returns the resolved cell index."""
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            cell_index = self._resolve_cell_index(nb, cell_index)
            cell = nb.cells[cell_index]
            self._check_source(cell, cell_index, expected_source_hash)
            if cell.cell_type != "code":
                # 'outputs' is only valid on code cells; writing it to a markdown
                # cell produces a schema-invalid notebook
                raise ValueError(
                    f"Cell {cell_index} is a {cell.cell_type} cell, not a code "
                    f"cell (use edit_markdown for markdown cells)"
                )
            if cell.source == new_code:
                return cell_index
            self._archive_outputs(cell, preserve_history)
            cell.source = new_code
            cell.outputs = self._convert_outputs(outputs or [])
            cell.execution_count = None
            self.save_notebook(nb_path, nb)
            return cell_index

    def get_cell_source(self, nb_path: Path | str, cell_index: int) -> str:
        """Read cell source by index. Supports negative indexing."""
        nb = self.get_notebook(nb_path)
        cell_index = self._resolve_cell_index(nb, cell_index)
        return nb.cells[cell_index].source

    def get_cell_type(self, nb_path: Path | str, cell_index: int) -> str:
        """Read cell type by index. Supports negative indexing."""
        nb = self.get_notebook(nb_path)
        cell_index = self._resolve_cell_index(nb, cell_index)
        return nb.cells[cell_index].cell_type

    def update_cell_outputs(
        self,
        nb_path: Path | str,
        cell_index: int,
        outputs: list[dict],
        execution_count: int | None = None,
    ) -> int:
        """Update only the outputs of a cell (source unchanged). Returns resolved index."""
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            cell_index = self._resolve_cell_index(nb, cell_index)
            if nb.cells[cell_index].cell_type != "code":
                raise ValueError(
                    f"Cell {cell_index} is a {nb.cells[cell_index].cell_type} "
                    f"cell; only code cells have outputs"
                )
            cell = nb.cells[cell_index]
            cell.outputs = self._convert_outputs(outputs, execution_count)
            # None clears any stale In[n] from a previous run — an unknown
            # count must not masquerade as a completed one.
            cell.execution_count = execution_count
            self.save_notebook(nb_path, nb)
            return cell_index

    def get_cell_id(self, nb_path: Path | str, cell_index: int) -> str:
        """Read a cell's nbformat id by index. Supports negative indexing.

        Cell ids are stable across inserts/deletes of other cells, unlike
        positional indices — use them to refer to a cell across a long
        kernel execution.
        """
        nb = self.get_notebook(nb_path)
        cell_index = self._resolve_cell_index(nb, cell_index)
        return nb.cells[cell_index]["id"]

    def update_cell_outputs_by_id(
        self,
        nb_path: Path | str,
        cell_id: str,
        outputs: list[dict],
        execution_count: int | None = None,
        executed_source_hash: str = "",
        provenance: dict | None = None,
    ) -> int:
        """Update the outputs of the cell with the given nbformat id.

        Returns the cell's current index. Raises KeyError if no cell with
        that id exists (e.g. it was deleted while the code was executing).
        """
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            for i, cell in enumerate(nb.cells):
                if cell.get("id") == cell_id:
                    if cell.cell_type != "code":
                        raise ValueError(
                            f"Cell {cell_id} is a {cell.cell_type} cell; "
                            f"only code cells have outputs"
                        )
                    meta = cell.metadata.setdefault("jlab_mcp", {})
                    if executed_source_hash and source_hash(cell.source) != executed_source_hash:
                        if provenance:
                            meta.setdefault("history", []).append({
                                **provenance, "source_mismatch": True,
                                "notebook_saved": False,
                            })
                            self.save_notebook(nb_path, nb)
                        raise OutputSourceMismatch(
                            f"Cell {cell_id} changed while executing; outputs remain in run history"
                        )
                    self._archive_outputs(cell, False)
                    if provenance:
                        meta["execution"] = {
                            **provenance, "source_mismatch": False,
                            "notebook_saved": True,
                        }
                    cell.outputs = self._convert_outputs(
                        outputs, execution_count
                    )
                    # None clears any stale In[n] from a previous run
                    cell.execution_count = execution_count
                    self.save_notebook(nb_path, nb)
                    return i
            raise KeyError(f"No cell with id {cell_id!r} in {nb_path}")

    def get_code_cells(self, nb_path: Path | str) -> list[dict]:
        """Return info for all code cells.

        Returns:
            List of dicts: [{"index": i, "source": ...}, ...]
            The index is the absolute notebook cell index (including markdown cells).
        """
        nb = self.get_notebook(nb_path)
        return [
            {"index": i, "source": cell.source}
            for i, cell in enumerate(nb.cells)
            if cell.cell_type == "code"
        ]

    def list_cells(self, nb_path: Path | str, max_first_line: int = 100) -> list[dict]:
        """Return a compact listing of ALL cells (code and markdown).

        Each entry: index, cell_type, first_line (truncated), line_count;
        code cells additionally get execution_count and output kind counts.
        """
        nb = self.get_notebook(nb_path)
        listing = []
        for i, cell in enumerate(nb.cells):
            lines = (cell.source or "").splitlines()
            first = lines[0] if lines else ""
            if len(first) > max_first_line:
                first = first[: max_first_line - 1] + "…"
            entry = {
                "index": i,
                "cell_id": cell["id"],
                "source_hash": source_hash(cell.source),
                "cell_type": cell.cell_type,
                "first_line": first,
                "line_count": len(lines),
            }
            if cell.cell_type == "code":
                entry["execution_count"] = cell.get("execution_count")
                outs = cell.get("outputs", [])
                entry["output_count"] = len(outs)
                if any(o.get("output_type") == "error" for o in outs):
                    entry["has_error"] = True
            listing.append(entry)
        return listing

    def get_cell_outputs(self, nb_path: Path | str, cell_index: int) -> list[dict]:
        """Read a code cell's saved outputs back into our output-dict format.

        The inverse of _convert_outputs: stream -> text, execute_result
        text/plain -> text(result), image/png -> image, error -> error.
        """
        nb = self.get_notebook(nb_path)
        cell_index = self._resolve_cell_index(nb, cell_index)
        cell = nb.cells[cell_index]
        if cell.cell_type != "code":
            raise ValueError(
                f"Cell {cell_index} is a {cell.cell_type} cell; "
                f"only code cells have outputs"
            )
        outputs = []
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            if otype == "stream":
                text = out.get("text", "")
                if isinstance(text, list):
                    text = "".join(text)
                outputs.append({
                    "type": "text",
                    "content": text,
                    "name": out.get("name", "stdout"),
                })
            elif otype in ("execute_result", "display_data"):
                data = out.get("data", {})
                text = data.get("text/plain")
                if isinstance(text, list):
                    text = "".join(text)
                if "image/png" in data:
                    outputs.append(
                        {"type": "image", "content": data["image/png"]}
                    )
                    if text and otype == "execute_result":
                        outputs.append(
                            {"type": "text", "content": text, "result": True}
                        )
                elif text is not None:
                    entry = {"type": "text", "content": text}
                    if otype == "execute_result":
                        entry["result"] = True
                    outputs.append(entry)
            elif otype == "error":
                outputs.append({
                    "type": "error",
                    "ename": out.get("ename", ""),
                    "evalue": out.get("evalue", ""),
                    "traceback": out.get("traceback", []),
                })
        return outputs

    def snapshot_cells(self, nb_path: Path | str) -> list[dict]:
        """One consistent read of all cells: index, id, cell_type, source.

        Unlike separate list/get calls, everything comes from a single
        notebook read, so indices, ids and sources are mutually consistent
        even if another call mutates the file right after.
        """
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            self.clean_notebook(nb)  # ids must exist to be snapshotted
            return [
                {
                    "index": i,
                    "id": cell["id"],
                    "cell_id": cell["id"],
                    "source_hash": source_hash(cell.source),
                    "cell_type": cell.cell_type,
                    "source": cell.source,
                }
                for i, cell in enumerate(nb.cells)
            ]

    def get_notebook(self, nb_path: Path | str) -> nbformat.NotebookNode:
        """Read a notebook from disk."""
        with self._lock(nb_path):
            nb = nbformat.from_dict(json.loads(Path(nb_path).read_text()))
            nb = nbformat.convert(nb, 4)
            missing_ids = any(not c.get("id") for c in nb.cells)
            if missing_ids:
                self.clean_notebook(nb)
            # The nbformat reader rejoins multiline source and output strings.
            nb = nbformat.reads(json.dumps(nb), as_version=4)
            if missing_ids:
                self.save_notebook(nb_path, nb)
            return nb

    def save_notebook(
        self, nb_path: Path | str, notebook: nbformat.NotebookNode
    ) -> None:
        """Write notebook to disk atomically after cleaning."""
        self.clean_notebook(notebook)
        nb_path = Path(nb_path)
        fd, tmp_path = tempfile.mkstemp(
            dir=str(nb_path.parent), suffix=".ipynb.tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                nbformat.write(notebook, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, str(nb_path))
        except BaseException:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def clean_notebook(self, notebook: nbformat.NotebookNode) -> None:
        """Ensure all cells have valid IDs (required by nbformat v5+)."""
        for cell in notebook.cells:
            if "id" not in cell or not cell["id"]:
                cell["id"] = uuid.uuid4().hex[:8]

    def delete_cell(
        self, nb_path: Path | str, cell_index: int | str,
        expected_source_hash: str = "",
    ) -> int:
        """Delete a cell by index. Returns the resolved index."""
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            cell_index = self._resolve_cell_index(nb, cell_index)
            self._check_source(nb.cells[cell_index], cell_index, expected_source_hash)
            del nb.cells[cell_index]
            self.save_notebook(nb_path, nb)
            return cell_index

    def edit_markdown_cell(
        self, nb_path: Path | str, cell_index: int | str, markdown: str,
        expected_source_hash: str = "",
    ) -> int:
        """Replace a markdown cell's content. Returns the resolved index."""
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            cell_index = self._resolve_cell_index(nb, cell_index)
            self._check_source(nb.cells[cell_index], cell_index, expected_source_hash)
            if nb.cells[cell_index].cell_type != "markdown":
                raise ValueError(
                    f"Cell {cell_index} is a {nb.cells[cell_index].cell_type} cell, "
                    f"not a markdown cell"
                )
            if nb.cells[cell_index].source == markdown:
                return cell_index
            nb.cells[cell_index].source = markdown
            self.save_notebook(nb_path, nb)
            return cell_index

    @staticmethod
    def _check_source(cell: dict, index: int, expected: str) -> None:
        if expected and source_hash(cell["source"]) != expected:
            raise SourceConflict(cell, index)

    @staticmethod
    def _archive_outputs(cell: dict, preserve_history: bool) -> None:
        meta = cell["metadata"].setdefault("jlab_mcp", {})
        previous = meta.pop("execution", None)
        if previous or (preserve_history and cell.get("outputs")):
            entry = dict(previous or {})
            entry.setdefault("source_hash", source_hash(cell["source"]))
            if preserve_history:
                entry.update(source=cell["source"], outputs=cell.get("outputs", []),
                             execution_count=cell.get("execution_count"))
            meta.setdefault("history", []).append(entry)

    def get_cell(self, nb_path: Path | str, selector: int | str) -> dict:
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            index = self._resolve_cell_index(nb, selector)
            cell = nb.cells[index]
            return {
                "index": index, "cell_id": cell["id"],
                "cell_type": cell.cell_type, "source": cell.source,
                "source_hash": source_hash(cell.source),
                "execution_count": cell.get("execution_count"),
                "output_count": len(cell.get("outputs", [])),
                "provenance": cell.metadata.get("jlab_mcp", {}),
            }

    def batch_edit(self, nb_path: Path | str, operations: list[dict]) -> list[dict]:
        """Validate every operation in memory, then save once. Indices are sequential."""
        with self._lock(nb_path):
            nb = self.get_notebook(nb_path)
            results = []
            for operation in operations:
                op = operation["op"]
                if op == "insert":
                    kind = operation.get("cell_type", "code")
                    if kind not in ("code", "markdown"):
                        raise ValueError("cell_type must be code or markdown")
                    factory = new_code_cell if kind == "code" else new_markdown_cell
                    cell = factory(source=operation["source"])
                    index = self._insert_cell(nb, cell, operation.get("index", -1))
                elif op in ("edit", "delete", "move"):
                    if "cell_id" in operation and "index" in operation:
                        raise ValueError("Specify cell_id or index, not both")
                    selector = operation.get("cell_id", operation.get("index"))
                    if selector is None:
                        raise ValueError("Operation requires cell_id or index")
                    index = self._resolve_cell_index(nb, selector)
                    cell = nb.cells[index]
                    self._check_source(cell, index, operation.get("expected_source_hash", ""))
                    if op == "delete":
                        del nb.cells[index]
                    elif op == "move":
                        del nb.cells[index]
                        index = self._insert_cell(nb, cell, operation["to_index"])
                    elif cell.source != operation["source"]:
                        if cell.cell_type == "code":
                            self._archive_outputs(cell, operation.get("preserve_history", False))
                            cell.outputs = []
                            cell.execution_count = None
                        cell.source = operation["source"]
                else:
                    raise ValueError(f"Unknown edit operation: {op}")
                results.append({"op": op, "index": index, "cell_id": cell["id"],
                                "source_hash": source_hash(cell.source)})
            nbformat.validate(nb)
            if operations:
                self.save_notebook(nb_path, nb)
            return results

    def get_cell_count(self, nb_path: Path | str) -> int:
        """Get number of cells in a notebook."""
        nb = self.get_notebook(nb_path)
        return len(nb.cells)

    def copy_notebook(self, src_path: Path | str, suffix: str = "_continued") -> Path:
        """Copy a notebook with a suffix. Returns the new path.

        If the destination already exists, appends _2, _3, etc.
        """
        src = Path(src_path)
        dst = src.with_stem(src.stem + suffix)
        if dst.exists():
            counter = 2
            while dst.exists():
                dst = src.with_stem(f"{src.stem}{suffix}_{counter}")
                counter += 1
        shutil.copy2(src, dst)
        return dst

    def _convert_outputs(
        self, outputs: list[dict], execution_count: int | None = None
    ) -> list:
        """Convert our output dicts to nbformat output objects."""
        nb_outputs = []
        for out in outputs:
            if out["type"] == "text":
                if out.get("result"):
                    # Expression value (Out[n]) — keep execute_result semantics
                    nb_outputs.append(
                        nbformat.v4.new_output(
                            output_type="execute_result",
                            data={"text/plain": out["content"]},
                            execution_count=execution_count,
                        )
                    )
                else:
                    nb_outputs.append(
                        nbformat.v4.new_output(
                            output_type="stream",
                            name=out.get("name", "stdout"),
                            text=out["content"],
                        )
                    )
            elif out["type"] == "image":
                nb_outputs.append(
                    nbformat.v4.new_output(
                        output_type="display_data",
                        data={"image/png": out["content"]},
                    )
                )
            elif out["type"] == "error":
                nb_outputs.append(
                    nbformat.v4.new_output(
                        output_type="error",
                        ename=out.get("ename", "Error"),
                        evalue=out.get("evalue", ""),
                        traceback=out.get("traceback", []),
                    )
                )
        return nb_outputs
