'use strict';
/* =========================================================
 * core.js —— 通用工具：DOM 构建、随机数、矩阵运算、代码高亮、
 *            分步动画播放器 (Stepper)、章节注册
 * ========================================================= */

const LLM = { chapters: [] };

/* ---------- 多语言 ----------
 * 源语言为中文。L('中文') / L`中文${x}` 按内容哈希查当前语言的词典（i18n/*.js），查不到时回退到中文原文。 */
const LANG = window.LANG || 'zh';
const I18N = window.I18N_DICT || {};
const HAS_CJK = /[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]/;
function i18nHash(s) {
  let h = 0x811c9dc5;
  for (const ch of s) { h ^= ch.codePointAt(0); h = Math.imul(h, 16777619) >>> 0; }
  return h.toString(36);
}
function L(s, ...vals) {
  if (Array.isArray(s) && s.raw) {
    const key = s.reduce((a, part, i) => a + (i ? `{${i - 1}}` : '') + part, '');
    const tr = I18N[i18nHash(key)] ?? i18nMiss(key);
    return tr.replace(/\{(\d+)\}/g, (_, n) => String(vals[+n]));
  }
  return I18N[i18nHash(s)] ?? i18nMiss(s);
}
window.__i18nMiss = new Set();
function i18nMiss(s) { if (LANG !== 'zh' && HAS_CJK.test(s)) window.__i18nMiss.add(s); return s; }

function chapter(def) { LLM.chapters.push(def); }

/* ---------- DOM ---------- */
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  if (attrs) for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'style' && typeof v === 'object') Object.assign(el.style, v);
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else el.setAttribute(k, v);
  }
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}
const P = (html) => h('p', { html });
const note = (html, kind = '') => h('div', { class: 'note ' + kind, html });
const sec = (title, ...kids) => h('section', { class: 'sec' }, h('h2', null, title), ...kids);
const shape = (s) => h('code', { class: 'shape' }, s);

/* ---------- 随机数 & 数学 ---------- */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function randn(r) { const u = 1 - r(), v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
const round2 = (x) => Math.round(x * 100) / 100;
function randMat(r, rows, cols, scale = 1) {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, () => round2(randn(r) * scale)));
}
const M = {
  matmul: (A, B) => A.map(row => B[0].map((_, j) => row.reduce((s, a, k) => s + a * B[k][j], 0))),
  T: (A) => A[0].map((_, j) => A.map(r => r[j])),
  dot: (a, b) => a.reduce((s, x, i) => s + x * b[i], 0),
  add: (A, B) => A.map((r, i) => r.map((x, j) => x + B[i][j])),
  softmax(v) { const m = Math.max(...v); const e = v.map(x => Math.exp(x - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); },
  rmsnorm(v, eps = 1e-5) { const ms = v.reduce((s, x) => s + x * x, 0) / v.length; const r = 1 / Math.sqrt(ms + eps); return v.map(x => x * r); },
  silu: (x) => x / (1 + Math.exp(-x)),
  cols: (A, a, b) => A.map(r => r.slice(a, b)),
};
function fmt(x, d = 2) {
  if (x === -Infinity) return '-∞';
  if (x === Infinity) return '∞';
  if (x == null || Number.isNaN(x)) return '';
  const s = x.toFixed(d);
  return s === '-0.00' ? '0.00' : s;
}
function heat(v, max = 2) {
  if (v == null || Number.isNaN(v)) return 'transparent';
  if (v === -Infinity) return 'var(--mask)';
  const a = Math.min(1, Math.abs(v) / max) * 0.85 + 0.06;
  return v >= 0 ? `rgba(232,116,52,${a})` : `rgba(52,112,205,${a})`;
}

/* ---------- 矩阵 / 向量可视化 ---------- */
/**
 * 渲染一个矩阵。values 中为 null 的格子显示为空。
 * 返回元素 el，el.set(r,c,v) 更新单元格，el.cell(r,c) 获取单元格。
 */
function matEl(values, o = {}) {
  const rows = values.length, cols = values[0].length;
  const max = o.max ?? 2, d = o.digits ?? 2;
  const el = h('div', { class: 'mat ' + (o.cls || '') });
  el.style.setProperty('--cols', cols + (o.rowLabels ? 1 : 0));
  if (o.rowLabels) el.style.gridTemplateColumns = `max-content repeat(${cols}, auto)`;
  if (o.colLabels) {
    if (o.rowLabels) el.append(h('div', { class: 'lab corner' }, o.corner || ''));
    o.colLabels.forEach((c, j) => el.append(h('div', { class: 'lab col', 'data-c': j }, c)));
  }
  const cells = [];
  for (let i = 0; i < rows; i++) {
    cells.push([]);
    if (o.rowLabels) el.append(h('div', { class: 'lab row', 'data-r': i }, o.rowLabels[i]));
    for (let j = 0; j < cols; j++) {
      const c = h('div', { class: 'cell', 'data-r': i, 'data-c': j });
      cells[i].push(c);
      el.append(c);
    }
  }
  el.cell = (i, j) => cells[i][j];
  el.cells = cells;
  el.set = (i, j, v) => {
    const c = cells[i][j];
    c.textContent = v == null ? '' : fmt(v, d);
    c.style.background = heat(v, max);
    c.classList.toggle('empty', v == null);
    c.classList.toggle('masked', v === -Infinity);
  };
  el.setAll = (V) => V.forEach((r, i) => r.forEach((v, j) => el.set(i, j, v)));
  el.row = (i) => cells[i];
  el.col = (j) => cells.map(r => r[j]);
  el.setAll(values);
  return el;
}
const empty = (r, c) => Array.from({ length: r }, () => Array(c).fill(null));

/* 带标题的小块 */
function block(title, body, sub) {
  return h('div', { class: 'blk' }, h('div', { class: 'blk-t' }, title, sub ? h('span', { class: 'blk-s' }, sub) : null), body);
}

/* 迷你热力条（用于表示一个很长的向量） */
function strip(vals, max = 2, cls = '') {
  return h('div', { class: 'strip ' + cls }, vals.map(v => h('i', { style: { background: heat(v, max) } })));
}

/* ---------- Python 代码高亮 ---------- */
const PY_KW = new Set('def class return if else elif for in while import from as with not and or is None True False lambda yield pass break continue try except raise global'.split(' '));
const PY_BI = new Set('self super print len range min max sum float int enumerate zip torch nn F math isinstance dict list tuple bytes str'.split(' '));
function esc(s) { return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
function hlLine(line) {
  const re = /(#.*$)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')|(@[\w.]+)|(\b\d+(?:\.\d+)?(?:e-?\d+)?\b)|(\b[A-Za-z_]\w*\b)/g;
  let out = '', last = 0, m, prev = '';
  while ((m = re.exec(line))) {
    out += esc(line.slice(last, m.index));
    const t = m[0];
    let cls = null;
    if (m[1]) { cls = 'c'; if (LANG !== 'zh' && HAS_CJK.test(t)) { const mm = t.match(/^(#+\s*)([\s\S]*?)(\s*)$/); out += `<span class="c">${esc(mm[1] + L(mm[2]) + mm[3])}</span>`; last = re.lastIndex; continue; } }
    else if (m[2]) cls = 's';
    else if (m[3]) cls = 'd';
    else if (m[4]) cls = 'n';
    else if (PY_KW.has(t)) cls = 'k';
    else if (prev === 'def' || prev === 'class') cls = 'f';
    else if (PY_BI.has(t)) cls = 'b';
    else if (line[re.lastIndex] === '(') cls = 'fc';
    out += cls ? `<span class="${cls}">${esc(t)}</span>` : esc(t);
    if (m[5]) prev = t;
    last = re.lastIndex;
  }
  return out + esc(line.slice(last));
}

/** 代码块。返回元素 el，el.highlight([[a,b],...]) 高亮行号（从 1 开始）。 */
function codeBlock(src, title = 'Python · PyTorch') {
  const lines = src.replace(/^\n+|\s+$/g, '').split('\n');
  const body = h('div', { class: 'code-body' });
  const lineEls = lines.map((l, i) => {
    const el = h('div', { class: 'ln' }, h('span', { class: 'no' }, i + 1), h('span', { class: 'src', html: hlLine(l) || ' ' }));
    body.append(el);
    return el;
  });
  const copyBtn = h('button', { class: 'copy', onclick: () => {
    navigator.clipboard?.writeText(lines.join('\n'));
    copyBtn.textContent = L('已复制'); setTimeout(() => (copyBtn.textContent = L('复制')), 1200);
  } }, L('复制'));
  const el = h('div', { class: 'code' }, h('div', { class: 'code-head' }, h('span', { class: 'dots' }, h('i'), h('i'), h('i')), h('span', null, title), copyBtn), body);
  el.highlight = (ranges) => {
    lineEls.forEach(l => l.classList.remove('hl'));
    if (!ranges || !ranges.length) return;
    if (typeof ranges === 'string' || typeof ranges[0] === 'number') ranges = [ranges];
    let first = null;
    const mark = (i) => { if (lineEls[i - 1]) { lineEls[i - 1].classList.add('hl'); first ??= lineEls[i - 1]; } };
    for (const r of ranges) {
      if (typeof r === 'string') lines.forEach((l, i) => l.includes(r) && mark(i + 1));   // 按子串匹配
      else { const [a, b = a] = r; for (let i = a; i <= b; i++) mark(i); }
    }
    if (first) {
      const top = first.getBoundingClientRect().top - body.getBoundingClientRect().top + body.scrollTop - body.clientHeight / 3;
      body.scrollTo({ top: Math.max(0, top), behavior: 'smooth' });
    }
  };
  return el;
}

/* ---------- 分步动画播放器 ---------- */
/**
 * opts = {
 *   title, code, codeTitle, stageClass,
 *   init(stage, ctx)     —— 构建初始画面
 *   steps: [{ t: 标题, d: 说明(html), lines: 代码行, run(ctx) }]
 * }
 * ctx.later(ms, fn) / ctx.each(arr, ms, fn)：带调度的延时动画；
 * 向后跳转时会以 instant 模式快速重放，保证任意步骤可回退。
 */
function Stepper(opts) {
  const steps = opts.steps;
  const stage = h('div', { class: 'stage ' + (opts.stageClass || '') });
  const capT = h('div', { class: 'cap-t' });
  const capD = h('div', { class: 'cap-d' });
  const caption = h('div', { class: 'caption' }, capT, capD);
  const dots = h('div', { class: 'dots-nav' }, steps.map((s, i) => h('button', { title: s.t, onclick: () => { stop(); goto(i); } })));
  const btnPrev = h('button', { class: 'ctl', title: L('上一步'), onclick: () => { stop(); goto(idx - 1); } }, '◀');
  const btnPlay = h('button', { class: 'ctl play', title: L('播放 / 暂停'), onclick: () => (timer ? stop() : play()) }, L('▶ 播放'));
  const btnNext = h('button', { class: 'ctl', title: L('下一步'), onclick: () => { stop(); goto(idx + 1); } }, '▶');
  const btnReset = h('button', { class: 'ctl', title: L('重置'), onclick: () => { stop(); goto(-1); } }, '↺');
  const speedSel = h('select', { class: 'speed', title: L('速度') }, h('option', { value: 1.6 }, '0.6×'), h('option', { value: 1, selected: '' }, '1×'), h('option', { value: 0.6 }, '1.6×'));
  const code = opts.code ? codeBlock(opts.code, opts.codeTitle) : null;

  const root = h('div', { class: 'demo' + (code ? '' : ' no-code') + (opts.stack ? ' stacked' : '') },
    h('div', { class: 'demo-head' },
      h('div', { class: 'demo-title' }, h('span', { class: 'anim-badge' }, L('动画')), opts.title),
      h('div', { class: 'controls' }, btnReset, btnPrev, btnPlay, btnNext, speedSel)),
    h('div', { class: 'demo-body' },
      h('div', { class: 'demo-left' }, stage, caption, dots),
      code));

  let idx = -1, timer = null, ctx = null, pending = [];

  function mkCtx(instant) {
    const c = { stage, instant, data: ctx ? ctx.data : {} };
    c.later = (ms, fn) => {
      if (c.instant) return fn();
      const rec = { fn };
      rec.id = setTimeout(() => { pending = pending.filter(p => p !== rec); fn(); }, ms * +speedSel.value);
      pending.push(rec);
    };
    c.each = (arr, ms, fn, start = 0) => arr.forEach((x, i) => c.later(start + i * ms, () => fn(x, i)));
    return c;
  }
  function flush() {
    if (!pending.length) return;
    const list = pending; pending = [];
    ctx.instant = true;
    stage.classList.add('instant');
    list.forEach(p => { clearTimeout(p.id); p.fn(); });
    void stage.offsetWidth;
    stage.classList.remove('instant');
    stage.querySelectorAll('.pop').forEach(e => e.classList.remove('pop'));
    ctx.instant = false;
  }
  function rebuild(n) {
    pending.forEach(p => clearTimeout(p.id)); pending = [];
    stage.classList.add('instant');
    stage.innerHTML = '';
    ctx = null;
    ctx = mkCtx(true);
    opts.init(stage, ctx);
    for (let i = 0; i < n; i++) steps[i].run?.(ctx);
    void stage.offsetWidth;
    stage.classList.remove('instant');
    stage.querySelectorAll('.pop').forEach(e => e.classList.remove('pop'));
    ctx.instant = false;
  }
  function goto(target) {
    target = Math.max(-1, Math.min(steps.length - 1, target));
    if (target === idx + 1 && target >= 0) {
      flush();
      idx = target;
      steps[idx].run?.(ctx);
    } else if (target !== idx || target === -1) {
      rebuild(Math.max(0, target));
      idx = target;
      if (target >= 0) steps[target].run?.(ctx);
    }
    render();
  }
  function render() {
    const s = steps[idx];
    capT.innerHTML = s ? `<b>${idx + 1}/${steps.length}</b> ${s.t}` : L`<b>准备</b> ${opts.intro ? '' : L('点击 ▶ 播放，或逐步查看')}`;
    capD.innerHTML = s ? (s.d || '') : (opts.intro || L('点击 <kbd>▶ 播放</kbd> 自动演示，或用 ◀ ▶ 逐步查看。右侧代码会同步高亮。'));
    [...dots.children].forEach((d, i) => d.classList.toggle('on', i <= idx));
    btnPrev.disabled = idx < 0;
    btnNext.disabled = idx >= steps.length - 1;
    code?.highlight(s?.lines);
  }
  function play() {
    if (idx >= steps.length - 1) goto(-1);
    btnPlay.textContent = L('❚❚ 暂停');
    root.classList.add('playing');
    const tick = () => {
      if (idx >= steps.length - 1) return stop();
      goto(idx + 1);
      timer = setTimeout(tick, (steps[idx].dur || 2600) * +speedSel.value);
    };
    tick();
  }
  function stop() {
    clearTimeout(timer); timer = null;
    btnPlay.textContent = L('▶ 播放');
    root.classList.remove('playing');
  }
  root.destroy = () => { stop(); pending.forEach(p => clearTimeout(p.id)); };
  rebuild(0); render();
  LLM.active.push(root);
  return root;
}
LLM.active = [];

/* 从元素 a 飞向元素 b 的“数据包”动画 */
function fly(ctx, a, b, o = {}) {
  if (ctx.instant || !a || !b) return;
  const host = ctx.stage, hr = host.getBoundingClientRect();
  const ra = a.getBoundingClientRect(), rb = b.getBoundingClientRect();
  const dur = (o.dur || 650);
  const g = h('div', { class: 'flyer ' + (o.cls || ''), html: o.html ?? a.innerHTML });
  Object.assign(g.style, {
    left: ra.left - hr.left + host.scrollLeft + 'px', top: ra.top - hr.top + host.scrollTop + 'px',
    width: ra.width + 'px', height: ra.height + 'px',
    transition: `transform ${dur}ms cubic-bezier(.55,0,.25,1), opacity ${dur}ms`,
  });
  if (o.bg) g.style.background = o.bg;
  host.append(g);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    g.style.transform = `translate(${rb.left - ra.left + (rb.width - ra.width) / 2}px, ${rb.top - ra.top + (rb.height - ra.height) / 2}px)`;
  }));
  setTimeout(() => g.remove(), dur + 80);
}

/* 给元素加一个一次性的动画 class */
function pulse(el, cls = 'pop') {
  if (!el) return;
  el.classList.remove(cls); void el.offsetWidth; el.classList.add(cls);
}

/* ---------- MiniMind 真实分词器（字节级 BPE，数据见 tokenizer-data.js） ---------- */
const TOY = (() => {
  // GPT-2 的 bytes_to_unicode：把 256 个字节映射成可显示字符（空格 -> Ġ，换行 -> Ċ）
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) if (!bs.includes(b)) { bs.push(b); cs.push(256 + n); n++; }
  const u2b = new Map(bs.map((b, i) => [String.fromCharCode(cs[i]), b]));
  const ADDED = new Set(TOKDATA.added);
  const toBytesStr = (u) => (ADDED.has(u) ? u : [...u].map(ch => String.fromCharCode(u2b.get(ch))).join(''));
  const tok2id = new Map(), id2tok = new Map();
  TOKDATA.vocab.forEach((u, id) => { const t = toBytesStr(u); tok2id.set(t, id); id2tok.set(id, t); });
  const ranks = new Map(TOKDATA.merges.map((m, i) => { const k = m.indexOf(' '); return [toBytesStr(m.slice(0, k)) + '\u0000' + toBytesStr(m.slice(k + 1)), i]; }));
  const SPECIAL = TOKDATA.added;
  const specialRe = new RegExp('(' + SPECIAL.map(x => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')');
  // GPT-2 预分词正则：BPE 只在每个“词”内部合并
  const PRE = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
  const enc = new TextEncoder();
  const toBytes = (text) => Array.from(enc.encode(text), b => String.fromCharCode(b));
  const bytesOf = (t) => Uint8Array.from(t, ch => ch.charCodeAt(0));
  function show(t) {
    if (ADDED.has(t)) return t;
    try {
      const s = new TextDecoder('utf-8', { fatal: true }).decode(bytesOf(t));
      if (/[\x00-\x09\x0b-\x1f]/.test(s)) throw 0;
      return s.replace(/ /g, 'Ġ').replace(/\n/g, 'Ċ');
    } catch { return '<' + [...t].map(c => c.charCodeAt(0).toString(16).padStart(2, '0')).join(' ') + '>'; }
  }
  /** 返回完整的 BPE 过程（用于动画）：toks 为字节串，w 为所属预分词单元 */
  function trace(text) {
    let toks = [], w = [], wi = 0;
    for (const part of text.split(specialRe)) {
      if (!part) continue;
      if (ADDED.has(part)) { toks.push(part); w.push(wi++); continue; }
      for (const m of part.match(PRE) || []) { for (const b of toBytes(m)) { toks.push(b); w.push(wi); } wi++; }
    }
    const out = [{ toks: toks.slice() }];
    while (toks.length > 1) {
      let best = null, br = Infinity;
      for (let i = 0; i < toks.length - 1; i++) {
        if (w[i] !== w[i + 1]) continue;
        const r = ranks.get(toks[i] + '\u0000' + toks[i + 1]);
        if (r !== undefined && r < br) { br = r; best = [toks[i], toks[i + 1]]; }
      }
      if (!best) break;
      const pos = [], next = [], nw = [];
      for (let i = 0; i < toks.length;) {
        if (i < toks.length - 1 && w[i] === w[i + 1] && toks[i] === best[0] && toks[i + 1] === best[1]) { pos.push(next.length); next.push(best[0] + best[1]); nw.push(w[i]); i += 2; }
        else { next.push(toks[i]); nw.push(w[i]); i += 1; }
      }
      const prevToks = toks;
      toks = next; w = nw;
      out.push({ toks: toks.slice(), pair: best, rank: br, pos, prev: prevToks });
    }
    return out;
  }
  const encode = (text) => trace(text).at(-1).toks;
  const decode = (ids) => new TextDecoder().decode(bytesOf(ids.map(i => id2tok.get(i)).filter(t => !ADDED.has(t)).join('')));
  return { trace, encode, decode, show, tok2id, id2tok, bytesOf, SPECIAL, id: (t) => tok2id.get(t), ids: (text) => encode(text).map(t => tok2id.get(t)) };
})();

/* ---------- 全站共用的示例序列 ---------- */
const DEMO = (() => {
  const toks = TOY.encode('I love large language');           // ['I',' love',' large',' language']
  const vocabToks = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '!', ',', 'I', ' I', ' is', ' the', ' cat', ' love', ' large', ' language', ' models', ' world', 'hello']
    .filter(t => TOY.id(t) !== undefined)
    .sort((a, b) => TOY.id(a) - TOY.id(b));
  const r = rng(2024);
  const D = 8;
  const E = new Map(vocabToks.map(t => [t, Array.from({ length: D }, () => round2(randn(r) * 0.9))]));
  // 让 " models" 的向量与 " language" 后的上下文更“相近”，方便后面的 LM Head 演示
  const X = toks.map(t => E.get(t));
  return { toks, ids: toks.map(t => TOY.id(t)), labels: toks.map(t => TOY.show(t)), D, E, vocabToks, X };
})();

/* ---------- 训练章节共用 ---------- */
/** 一行 token 片：items = [{ t, cls, sub, title }] 或字符串 */
function chipRow(items, o = {}) {
  return h('div', { class: 'toks' + (o.cls ? ' ' + o.cls : '') }, items.map(it => {
    if (typeof it === 'string') it = { t: it };
    const special = /^<\|.*\|>$|^<\/?(think|tool_call|tool_response)>$/.test(it.t);
    const el = h('span', { class: 'tok' + (special ? ' special' : '') + (it.cls ? ' ' + it.cls : '') + (it.sub != null ? ' withid' : ''), title: it.title || null }, it.t);
    if (it.sub != null) el.append(h('span', { class: 'id' }, it.sub));
    return el;
  }));
}

/** 折线图（SVG）。el.plot(name, points, color) 设置/更新一条线；points 为 [x,y]，坐标范围由 opts 指定 */
function lineChart(o) {
  const W = o.w || 420, H = o.h || 200, P = 34;
  const NS = 'http://www.w3.org/2000/svg';
  const S = (tag, a = {}, txt) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; return e; };
  const sx = (x) => P + (x - o.x0) / (o.x1 - o.x0) * (W - P - 10);
  const sy = (y) => H - P + 8 - (y - o.y0) / (o.y1 - o.y0) * (H - P - 10);
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, style: 'max-width:100%;overflow:visible' });
  svg.append(S('line', { x1: P, y1: sy(o.y0), x2: W - 10, y2: sy(o.y0), stroke: '#bdb6a8' }), S('line', { x1: P, y1: sy(o.y0), x2: P, y2: 4, stroke: '#bdb6a8' }));
  (o.yticks || []).forEach(t => svg.append(S('text', { x: P - 5, y: sy(t) + 4, 'text-anchor': 'end', style: 'font: 10px var(--mono); fill:#8a8478' }, t)));
  (o.xticks || []).forEach(t => svg.append(S('text', { x: sx(t), y: H - 8, 'text-anchor': 'middle', style: 'font: 10px var(--mono); fill:#8a8478' }, t)));
  if (o.xlabel) svg.append(S('text', { x: W - 10, y: H - 20, 'text-anchor': 'end', style: 'font: italic 11px Georgia; fill:#6d675d' }, o.xlabel));
  if (o.ylabel) svg.append(S('text', { x: P + 6, y: 12, style: 'font: italic 11px Georgia; fill:#6d675d' }, o.ylabel));
  const lines = {};
  svg.plot = (name, pts, color = '#d9231d', dash) => {
    if (!lines[name]) { lines[name] = S('polyline', { fill: 'none', stroke: color, 'stroke-width': 2.5, 'stroke-linejoin': 'round', 'stroke-dasharray': dash || '' }); svg.append(lines[name]); }
    lines[name].setAttribute('points', pts.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' '));
  };
  svg.dot = (x, y, color = '#d9231d', label) => {
    const g = S('g', { class: 'fadein' });
    g.append(S('circle', { cx: sx(x), cy: sy(y), r: 4.5, fill: color }));
    if (label) g.append(S('text', { x: sx(x) + 7, y: sy(y) - 6, style: `font: 600 11px var(--mono); fill:${color}` }, label));
    svg.append(g); return g;
  };
  svg.vline = (x, color = '#999', label) => {
    svg.append(S('line', { x1: sx(x), x2: sx(x), y1: 4, y2: sy(o.y0), stroke: color, 'stroke-dasharray': '4 4' }));
    if (label) svg.append(S('text', { x: sx(x) + 3, y: 14, style: `font: 10px var(--mono); fill:${color}` }, label));
  };
  return svg;
}

/** 对话消息气泡 */
function msgEl(role, content, o = {}) {
  return h('div', { class: 'msg ' + role + (o.cls ? ' ' + o.cls : '') }, h('span', { class: 'role' }, o.label || role), typeof content === 'string' ? h('pre', null, content) : content);
}

/* SVG 构建 */
const SVGNS = 'http://www.w3.org/2000/svg';
function S(tag, a = {}, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in a) if (a[k] != null) e.setAttribute(k, a[k]);
  kids.flat().forEach(k => k != null && e.append(typeof k === 'string' ? document.createTextNode(k) : k));
  return e;
}
