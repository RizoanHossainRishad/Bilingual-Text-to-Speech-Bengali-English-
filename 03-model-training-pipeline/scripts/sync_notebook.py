"""Refresh or check the source embedded in the standalone Kaggle notebook."""
import argparse
import json
from pathlib import Path

STAGE = Path(__file__).resolve().parents[1]
ROOT = STAGE.parent
NOTEBOOK = STAGE / 'notebook' / 'yourtts-updated (3).ipynb'
CONFIG = 'source/config/config.yml'
# The Kaggle upload carries its own training profile and runtime adapters.
NOTEBOOK_SPECIFIC = {
    'config.yml', 'requirements.txt', 'source/config/settings.py',
    'source/core/launch.py', 'source/adapters/notebook.py',
}


def source_for(name):
    if name.startswith('data_pipeline/'):
        return ROOT / '02-data-preparation-pipeline' / name
    return STAGE / name


def synchronized_notebook():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    embedded = set()
    for cell in notebook['cells']:
        name = cell.get('metadata', {}).get('embedded_file')
        if not name:
            continue
        if name in embedded:
            raise ValueError(f'Duplicate notebook export for {name}')
        embedded.add(name)
        # IPython requires a body even when writing an empty package initializer.
        if name in NOTEBOOK_SPECIFIC:
            contents = ''.join(cell['source']).partition('\n')[2]
        else:
            contents = source_for(name).read_text(encoding='utf-8') or '\n'
        if name.endswith('.py'):
            compile(contents, name, 'exec')
        target = '{config_destination()}' if name in (CONFIG, 'config.yml') else '{root}/' + name
        cell['source'] = [f'%%writefile "{target}"\n', *contents.splitlines(keepends=True)]
        jupyter = cell['metadata'].get('jupyter', {})
        jupyter.pop('source_hidden', None)
        if not jupyter:
            cell['metadata'].pop('jupyter', None)
        cell['outputs'] = []
        cell['execution_count'] = None
    return json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rendered = synchronized_notebook()
    if args.check:
        if NOTEBOOK.read_text(encoding='utf-8') != rendered:
            parser.error('Run sync_notebook.py to refresh embedded files')
    else:
        NOTEBOOK.write_text(rendered, encoding='utf-8')


if __name__ == '__main__':
    main()
