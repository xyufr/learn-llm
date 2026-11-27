"""扫描 public/js 中被 L() 包裹的中文原文与代码块中的中文注释，生成 all.json 和 todo/*.txt（id<TAB>原文）。
用法（在 public/js 目录下）：python3 ../../tools/i18n/extract.py core.js main.js ch-*.js mha-annotated.js"""
import re, sys, json, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wrap import scan, eval_js_string, is_code_tpl, CJK
def fnv(s):
    h = 0x811c9dc5
    for ch in s:
        h ^= ord(ch); h = (h * 16777619) & 0xffffffff
    return base36(h)
def base36(n):
    d = '0123456789abcdefghijklmnopqrstuvwxyz'; s = ''
    while True:
        n, r = divmod(n, 36); s = d[r] + s
        if n == 0: return s
TOK = re.compile(r'''"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|#.*$''')
def comments_in(code):
    out = []
    for line in code.split('\n'):
        for m in TOK.finditer(line):
            t = m.group(0)
            if t.startswith('#') and CJK.search(t):
                mm = re.match(r'^(#+\s*)([\s\S]*?)(\s*)$', t); out.append(mm.group(2))
    return out
seen = set(); groups = []
for f in sys.argv[1:]:
    src = open(f).read(); keys = []
    # 取被 L 包裹的字面量：直接重新扫描“未包裹”版本不方便，这里匹配 L('...') / L"..." / L`...`
    for m in re.finditer(r"""L\((['"])((?:\\.|(?!\1).)*)\1\)""", src, re.S):
        keys.append(eval_js_string(m.group(2)))
    # 模板：L`...`（含 ${}），用 wrap 的扫描器得到 key
    i = 0
    while True:
        i = src.find('L`', i)
        if i < 0: break
        if i > 0 and (src[i-1].isalnum() or src[i-1] in '_$'): i += 2; continue
        j = i + 2; parts = []; cur = []; nexpr = 0
        while src[j] != '`':
            if src[j] == '\\': cur.append(src[j:j+2]); j += 2; continue
            if src.startswith('${', j):
                parts.append(''.join(cur)); cur = []; nexpr += 1
                d = 0; j += 2
                # 跳过表达式（支持嵌套模板）
                while True:
                    c = src[j]
                    if c == '`':
                        k = j + 1
                        while src[k] != '`':
                            if src[k] == '\\': k += 2; continue
                            k += 1
                        j = k + 1; continue
                    if c in '\'"':
                        k = j + 1
                        while src[k] != c:
                            if src[k] == '\\': k += 1
                            k += 1
                        j = k + 1; continue
                    if c == '{': d += 1
                    if c == '}':
                        if d == 0: break
                        d -= 1
                    j += 1
                j += 1; continue
            cur.append(src[j]); j += 1
        parts.append(''.join(cur))
        keys.append(''.join(eval_js_string(p) + ('{%d}' % k if k < len(parts) - 1 else '') for k, p in enumerate(parts)))
        i = j + 1
    # 代码块中的中文注释
    for m in re.finditer(r'`([^`]*)`', src, re.S):
        body = m.group(1)
        if is_code_tpl(body) or 'def ' in body or '# ' in body:
            keys += comments_in(eval_js_string(body))
    g = []
    for k in keys:
        if k in seen: continue
        seen.add(k); g.append((fnv(k), k))
    groups.append((f, g))
os.makedirs(os.path.dirname(os.path.abspath(__file__)) + '/todo', exist_ok=True)
tot = 0
for f, g in groups:
    tot += len(g)
    with open(os.path.dirname(os.path.abspath(__file__)) + '/todo/' + f.replace('.js', '.txt'), 'w') as o:
        for h, k in g: o.write(h + '\t' + k.replace('\n', '\\n') + '\n')
json.dump({h: k for f, g in groups for h, k in g}, open(os.path.dirname(os.path.abspath(__file__)) + '/all.json', 'w'), ensure_ascii=False)
print('total', tot)
