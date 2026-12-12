"""Refresh the notebook's portable project from the numbered repository stages."""
import json
import re
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[1]
ROOT = TRAINING.parent
DATA = ROOT / '02-data-preparation-pipeline'
APP = ROOT / '05-vits-tts-app'
NOTEBOOK = TRAINING / 'notebook/vits-training.ipynb'
RELOCATED = {
    '.gitignore': ROOT / '.gitignore',
    'README.md': TRAINING / 'notebook/export-readme.md',
    'requirements-utmosv2.txt': APP / 'backend/requirements-utmosv2.txt',
    'source/adapters/api.py': APP / 'backend/main.py',
    'source/adapters/scoring.py': APP / 'backend/scoring.py',
    'source/pages/synthesize.py': APP / 'frontend/app.py',
}


def embedded_source(relative):
    if relative == 'requirements.txt':
        files = (TRAINING / relative, APP / 'backend/requirements.txt', APP / 'frontend/requirements.txt')
        lines = [line for path in files for line in path.read_text(encoding='utf-8').splitlines()
                 if line and not line.startswith('#')]
        return '# Install PyTorch separately for CPU or CUDA.\n' + '\n'.join(dict.fromkeys(lines)) + '\n'
    directory = DATA if relative.startswith('data_pipeline/') else TRAINING
    path = RELOCATED.get(relative, directory / relative)
    content = path.read_text(encoding='utf-8')
    if relative == 'source/config/train.yml':
        # The notebook emits a flat project on an independent filesystem.
        content = re.sub(r'^data_root:.*$', 'data_root: data_pipeline/data', content, flags=re.M)
        content = re.sub(r'^output_dir:.*$', 'output_dir: runs', content, flags=re.M)
    return content


def main():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        files = cell.get('metadata', {}).get('vits_project_files')
        if not files:
            continue
        lines = ['# Generated from repository files by scripts/sync_notebook.py.\n']
        for relative in files:
            content = embedded_source(relative)
            literal = repr(content) if "'''" in content else "r'''" + content + "'''"
            lines.append(f'write_project_file({relative!r}, {literal})\n\n')
        cell['source'] = ''.join(lines).splitlines(keepends=True)
        cell['execution_count'] = None
        cell['outputs'] = []
    NOTEBOOK.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
