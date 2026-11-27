'use strict';
/* main.js —— 路由、侧边栏、章节框架 */
(() => {
  const side = document.getElementById('sidebar');
  const main = document.getElementById('main');
  const chs = LLM.chapters;

  // 侧边栏
  side.append(h('div', { class: 'side-h' }, L('章节')));
  let group = null;
  chs.forEach(c => {
    if (c.group && c.group !== group) { group = c.group; side.append(h('div', { class: 'side-g' }, group)); }
    side.append(h('a', { class: 'side-a' + (c.sub ? ' sub' : ''), href: '#/' + c.id, 'data-id': c.id, style: { '--c': c.color } },
      h('span', { class: 'side-n' }, c.num), h('span', { title: c.title }, c.title)));
  });
  side.append(h('div', { class: 'side-foot', html: L('结构参考 <a href="https://github.com/jingyaogong/minimind" target="_blank" rel="noopener">MiniMind</a> · 讲解思路参考 <a href="https://nlp.seas.harvard.edu/annotated-transformer/" target="_blank" rel="noopener">The Annotated Transformer</a>') }));

  // 语言切换
  document.querySelector('.tagline').textContent = L('看数据如何一步步流过一个大语言模型');
  const sel = document.getElementById('langSel');
  sel.value = LANG;
  sel.onchange = () => {
    localStorage.setItem('lang', sel.value);
    const u = new URL(location.href);
    if (u.searchParams.has('lang')) {
      // 去掉 ?lang= 参数（查询串变化会触发整页加载）
      u.searchParams.delete('lang');
      location.replace(u.toString());
    } else {
      // URL 不变时 replace 只会被当成锚点跳转，不会重新加载，必须显式 reload
      location.reload();
    }
  };
  // 浏览器“恢复表单状态”可能让下拉框显示的语言与实际不符，页面完全加载后再同步一次
  window.addEventListener('pageshow', () => { sel.value = LANG; });

  document.getElementById('menuBtn').onclick = () => document.body.classList.toggle('side-open');

  // “你在这里”位置条：按图中的数据流顺序
  const PIPE = ['tokenizer', 'embedding', 'transformer', 'rmsnorm', 'linear', 'softmax', 'detokenizer'];
  const SUB = { gqa: 'transformer', moe: 'transformer' };
  const TRAIN = ['pretrain', 'sft', 'lora', 'dpo', 'rlaif', 'tooluse', 'agentic', 'think', 'distill'];
  function trainBar(id) {
    const bar = h('div', { class: 'where' });
    bar.append(h('span', { class: 'where-io' }, L('随机初始化')));
    TRAIN.forEach(pid => {
      const c = chs.find(x => x.id === pid);
      if (!c) return;
      bar.append(h('span', { class: 'where-arrow' }, '→'));
      bar.append(h('a', { href: '#/' + pid, class: 'where-step' + (pid === id ? ' on' : ''), style: { '--c': c.color } }, c.short || c.title));
    });
    bar.append(h('span', { class: 'where-arrow' }, '→'), h('span', { class: 'where-io out' }, L('可用的助手')));
    return bar;
  }
  function whereAmI(id) {
    if (TRAIN.includes(id)) return trainBar(id);
    const cur = SUB[id] || id;
    if (!PIPE.includes(cur)) return null;
    const bar = h('div', { class: 'where' });
    bar.append(h('span', { class: 'where-io' }, '"hello"'));
    PIPE.forEach(pid => {
      const c = chs.find(x => x.id === pid);
      bar.append(h('span', { class: 'where-arrow' }, '→'));
      bar.append(h('a', { href: '#/' + pid, class: 'where-step' + (pid === cur ? ' on' : ''), style: { '--c': c.color } },
        c.short || c.title, pid === 'transformer' ? h('sup', null, '×K') : null,
        pid === 'transformer' && SUB[id] ? h('span', { class: 'where-sub' }, id === 'gqa' ? '› GQA' : '› MoE-FFN') : null));
    });
    bar.append(h('span', { class: 'where-arrow' }, '→'), h('span', { class: 'where-io out' }, '"world"'));
    return bar;
  }

  function show() {
    const id = (location.hash.replace(/^#\/?/, '') || chs[0].id);
    const i = Math.max(0, chs.findIndex(c => c.id === id));
    const c = chs[i];
    LLM.active.forEach(d => d.destroy?.()); LLM.active = [];
    main.innerHTML = '';
    document.body.classList.remove('side-open');
    document.body.style.setProperty('--accent', c.color);
    [...side.querySelectorAll('.side-a')].forEach(a => a.classList.toggle('on', a.dataset.id === c.id));
    // 首页（全景章）保留 index.html 中的完整 SEO 标题
    document.title = i === 0 ? `Learn LLM — ${L('看数据如何一步步流过一个大语言模型')}` : `${c.title} · Learn LLM`;

    const prev = chs[i - 1], next = chs[i + 1];
    main.append(
      h('article', { class: 'chapter' },
        h('header', { class: 'ch-head' },
          h('div', { class: 'ch-num' }, c.num),
          h('div', null,
            h('h1', null, c.title),
            c.en ? h('div', { class: 'ch-en' }, c.en) : null)),
        whereAmI(c.id),
        c.lead ? h('p', { class: 'lead', html: c.lead }) : null,
        c.render(),
        h('footer', { class: 'ch-nav' },
          prev ? h('a', { href: '#/' + prev.id, class: 'prev' }, h('small', null, L('← 上一章')), h('span', null, `${prev.num} ${prev.title}`)) : h('span'),
          next ? h('a', { href: '#/' + next.id, class: 'next' }, h('small', null, L('下一章 →')), h('span', null, `${next.num} ${next.title}`)) : h('span'))));
    window.scrollTo(0, 0);
  }
  window.addEventListener('hashchange', show);

  // 键盘 ← / → 切换上一章 / 下一章
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.isComposing) return;
    // 在输入框、下拉框、滑块等控件里时，方向键留给控件本身
    const t = e.target;
    if (t.closest?.('input, textarea, select, [contenteditable=""], [contenteditable="true"]')) return;
    const id = location.hash.replace(/^#\/?/, '') || chs[0].id;
    const i = Math.max(0, chs.findIndex(c => c.id === id));
    const target = chs[i + (e.key === 'ArrowRight' ? 1 : -1)];
    if (!target) return;
    e.preventDefault();
    location.hash = '#/' + target.id;
  });

  show();
})();
