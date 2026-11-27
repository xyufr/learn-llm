"""把 JS 源码中含中文的字符串字面量包成 L('...') / L`...`；代码块模板（长、多行）跳过。
用法: wrap.py [--write] files...   输出收集到的 key 到 keys.json"""
import re, sys, json
CJK = re.compile(r'[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]')
REGEX_PREV = set('(,=:[!&|?{};+-*%<>~^')

def is_code_tpl(body):
    return body.count('\n') >= 4 and re.search(r'^\s*(def |class |#|for |if |return |import |from |@|\.\.\.)', body, re.M) is not None

def scan(src, i, keys, end_char=None):
    """从 i 开始扫描 JS，返回 (新文本, 结束位置)。end_char='}' 时用于模板 ${} 内部。"""
    out = []; depth = 0; prev_sig = '('
    n = len(src)
    while i < n:
        c = src[i]
        if end_char == '}' :
            if c == '{': depth += 1
            elif c == '}':
                if depth == 0: return ''.join(out), i
                depth -= 1
        if src.startswith('//', i):
            j = src.find('\n', i); j = n if j < 0 else j
            out.append(src[i:j]); i = j; continue
        if src.startswith('/*', i):
            j = src.find('*/', i) + 2
            out.append(src[i:j]); i = j; continue
        if c == '/' and prev_sig in REGEX_PREV:
            # 正则字面量
            j = i + 1; in_cls = False
            while j < n:
                if src[j] == '\\': j += 2; continue
                if src[j] == '[': in_cls = True
                elif src[j] == ']': in_cls = False
                elif src[j] == '/' and not in_cls: break
                j += 1
            j += 1
            while j < n and src[j].isalpha(): j += 1
            out.append(src[i:j]); i = j; prev_sig = 'a'; continue
        if c in '\'"':
            j = i + 1
            while src[j] != c:
                if src[j] == '\\': j += 1
                j += 1
            lit = src[i:j + 1]
            body = lit[1:-1]
            before = ''.join(out).rstrip()
            if CJK.search(body) and not before.endswith('L(') :
                key = eval_js_string(body)
                keys.append(key)
                out.append('L(' + lit + ')')
            else:
                out.append(lit)
            i = j + 1; prev_sig = 'a'; continue
        if c == '`':
            # 模板字面量
            parts = []; exprs = []; j = i + 1; cur = []
            raw_pieces = []
            while src[j] != '`':
                if src[j] == '\\':
                    cur.append(src[j:j + 2]); j += 2; continue
                if src.startswith('${', j):
                    parts.append(''.join(cur)); cur = []
                    inner, k = scan(src, j + 2, keys, '}')
                    exprs.append(inner); j = k + 1; continue
                cur.append(src[j]); j += 1
            parts.append(''.join(cur))
            rebuilt = '`' + ''.join(p + ('${' + exprs[k] + '}' if k < len(exprs) else '') for k, p in enumerate(parts)) + '`'
            static = ''.join(parts)
            before = ''.join(out)
            tagged = before.endswith('L')
            if CJK.search(static) and not is_code_tpl(static) and not tagged:
                key = ''.join(eval_js_string(p) + ('{%d}' % k if k < len(exprs) else '') for k, p in enumerate(parts))
                keys.append(key)
                out.append('L' + rebuilt)
            else:
                out.append(rebuilt)
            i = j + 1; prev_sig = 'a'; continue
        out.append(c)
        if not c.isspace(): prev_sig = c if not (c.isalnum() or c in '_$') else 'a'
        i += 1
    return ''.join(out), i

def eval_js_string(s):
    # 处理常见转义
    return re.sub(r'\\(u\{?[0-9a-fA-F]+\}?|x[0-9a-fA-F]{2}|.)', lambda m: {'n': '\n', 't': '\t', '\\': '\\', "'": "'", '"': '"', '`': '`', '$': '$'}.get(m.group(1), m.group(0)) if len(m.group(1)) == 1 else m.group(0), s)

if __name__ == '__main__':
    write = '--write' in sys.argv
    files = [f for f in sys.argv[1:] if not f.startswith('--')]
    allkeys = []
    for f in files:
        src = open(f).read(); keys = []
        new, _ = scan(src, 0, keys)
        allkeys += keys
        print(f, len(keys), sum(len(k) for k in keys))
        if write: open(f, 'w').write(new)
    uniq = list(dict.fromkeys(allkeys))
    json.dump(uniq, open(sys.argv[0].rsplit('/', 1)[0] + '/keys.json', 'w'), ensure_ascii=False, indent=0)
    print('unique keys', len(uniq), 'chars', sum(len(k) for k in uniq))
