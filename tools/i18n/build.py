"""根据 tr/*.txt（每条三行：id / English / Français）生成 public/i18n/en.js 和 fr.js。
先运行 extract.py 生成 all.json（所有待翻译原文及其 id）。"""
import json, glob, os, re
W = os.path.dirname(os.path.abspath(__file__))
allk = json.load(open(W + '/all.json'))
en, fr = {}, {}
for f in sorted(glob.glob(W + '/tr/*.txt')):
    lines = open(f).read().split('\n')
    i = 0
    while i < len(lines):
        if not lines[i].strip(): i += 1; continue
        h, e, r = lines[i].strip(), lines[i + 1], lines[i + 2]
        if h not in allk: print('UNKNOWN id', h, f)
        un = lambda s: s.replace('\\n', '\n')
        en[h], fr[h] = un(e), un(r)
        # 占位符检查
        for lang, t in (('en', e), ('fr', r)):
            if sorted(re.findall(r'\{\d+\}', allk.get(h, ''))) != sorted(re.findall(r'\{\d+\}', t)): print('PLACEHOLDER mismatch', lang, h)
            if allk.get(h, '').count('<') != t.count('<'): print('TAG count differs', lang, h)
        i += 3
CJK = re.compile(r'[一-鿿]')
missing = [h for h, k in allk.items() if h not in en and CJK.search(k)]
print('translated', len(en), 'missing', len(missing))
out = os.path.join(W, '..', '..', 'public', 'i18n')
os.makedirs(out, exist_ok=True)
for lang, d in (('en', en), ('fr', fr)):
    open(f'{out}/{lang}.js', 'w').write(f'/* Learn LLM · {lang} 翻译（由 i18n 构建脚本生成） */\nwindow.I18N_DICT = ' + json.dumps(d, ensure_ascii=False, indent=0) + ';\n')
json.dump(missing, open(W + '/missing.json', 'w'))
