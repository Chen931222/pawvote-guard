"""Turn notebook_src.py into pawvote_guard.ipynb.

`# %%` starts a code cell, `# %% [markdown]` a text cell, and `# %% include <path>` copies a
repo file into a %%writefile cell, so the notebook always carries the code the website runs.
--dev swaps in other seeds: develop with it, and use the real test contests only for the final run.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = 'SEEDS = dict(train=101, valid=202, test=303)'


def build(dev: bool) -> pathlib.Path:
    src = (HERE / 'notebook_src.py').read_text(encoding='utf-8')
    if dev:
        assert SEEDS in src
        src = src.replace(SEEDS, 'SEEDS = dict(train=901, valid=902, test=903)')
    cells = []
    for head, body in re.findall(r'^# %%(.*)\n((?:(?!# %%).*\n?)*)', src, flags=re.M):
        head, body = head.strip(), body.strip('\n')
        kind = 'code'
        if head == '[markdown]':
            kind = 'markdown'
            body = re.sub(r'^# ?', '', body, flags=re.M)
        elif head.startswith('include '):
            path = head.split(' ', 1)[1]
            body = f'%%writefile {path}\n' + (HERE.parent / path).read_text(encoding='utf-8').rstrip()
        cell = dict(cell_type=kind, id=f'c{len(cells):02d}', metadata={}, source=body.splitlines(keepends=True))
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    meta = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                language_info=dict(name='python'))
    out = HERE / ('_dev.ipynb' if dev else 'pawvote_guard.ipynb')
    out.write_text(json.dumps(dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5),
                              ensure_ascii=False, indent=1), encoding='utf-8')
    return out


if __name__ == '__main__':
    print(build('--dev' in sys.argv))
