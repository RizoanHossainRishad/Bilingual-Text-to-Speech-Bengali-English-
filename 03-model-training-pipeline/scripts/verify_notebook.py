"""Execute the notebook in IPython and report completed cells."""
import argparse
import json
import time
from pathlib import Path

NOTEBOOK = (Path(__file__).resolve().parents[1] / 'notebook' /
            'yourtts-multilingual-multispeaker-ddp.ipynb')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export-only', action='store_true',
                        help='Create the notebook project without preparing data or training')
    args = parser.parse_args()
    try:
        from IPython.core.interactiveshell import InteractiveShell
    except ImportError:
        parser.error('Install IPython with python -m pip install ipython to run the notebook verifier.')
    cells = json.loads(NOTEBOOK.read_text())['cells']
    last_export = max(i for i, cell in enumerate(cells) if cell['metadata'].get('embedded_file'))
    shell = InteractiveShell.instance()
    for index, cell in enumerate(cells):
        if cell['cell_type'] != 'code':
            continue
        if args.export_only and index > last_export:
            break
        print(f'Cell {index}', flush=True)
        started = time.monotonic()
        shell.run_cell(''.join(cell['source'])).raise_error()
        print(f'Passed cell {index} ({time.monotonic() - started:.2f}s)', flush=True)


if __name__ == '__main__':
    main()
