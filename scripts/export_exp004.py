"""Re-execute Lab 003 and export EXP-004 tables, including all per-seed rows."""
from pathlib import Path
import argparse
import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = (args.output or root / 'results' / 'exp004').resolve()
    notebook = nbformat.read(root / 'notebooks' / 'LIMINAL_AI_Lab_003.ipynb', as_version=4)
    notebook.cells.append(nbformat.v4.new_code_cell(f'''from pathlib import Path
out = Path({str(output)!r})
out.mkdir(parents=True, exist_ok=True)
assert len(results) == 2100
results.to_csv(out / 'results.csv', index=False)
summary.reset_index().to_csv(out / 'summary.csv', index=False)
comparison.to_csv(out / 'comparison.csv', index=False)
cal.to_csv(out / 'cal.csv', index=False)
'''))
    NotebookClient(notebook, timeout=600, kernel_name='python3', resources={'metadata': {'path': str(root)}}).execute()
    print(f'Exported 4 CSV files to {output}')


if __name__ == '__main__':
    main()
