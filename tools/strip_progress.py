"""Remove tqdm / progress-bar noise from notebook outputs (in place). Keeps every other output.

usage: python tools/strip_progress.py notebooks/*.ipynb notebooks/kaggle/*.ipynb
"""
import json
import re
import sys

PROGRESS = re.compile(r'(\d+%\|.*\|)|(\d+/\d+ \[\d+:\d+.*(it/s|s/it|\?it/s))')
WIDGET = 'application/vnd.jupyter.widget-view+json'


def clean_text(text):
    lines = re.split(r'(?<=\n)', text)
    keep = []
    for line in lines:
        last = line.split('\r')[-1]                       # carriage-return redraws: keep only the final state
        if PROGRESS.search(last) or (not last.strip() and '\r' in line):
            continue
        keep.append(last)
    return ''.join(keep)


def clean_nb(path):
    nb = json.load(open(path, encoding='utf-8'))
    removed = 0
    for cell in nb['cells']:
        if cell['cell_type'] != 'code':
            continue
        outs = []
        for o in cell.get('outputs', []):
            if o.get('output_type') == 'stream':
                old = ''.join(o['text'])
                new = clean_text(old)
                removed += old.count('\n') - new.count('\n')
                if not new.strip():
                    continue
                o['text'] = new.splitlines(keepends=True)
            elif WIDGET in o.get('data', {}):
                removed += 1
                continue
            outs.append(o)
        cell['outputs'] = outs
    nb.get('metadata', {}).pop('widgets', None)
    json.dump(nb, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    f = open(path, 'a'); f.write('\n'); f.close()
    return removed


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(f'{clean_nb(p):7d} lines removed  {p}')
