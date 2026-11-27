'use strict';
/* 第 1 章：Tokenizer */
chapter({
  id: 'tokenizer', num: '01', title: L('Tokenizer 分词器'), en: 'Text → Bytes → BPE merges → Token IDs', color: '#fbe08d', short: 'Tokenizer',
  group: L('数据流'),
  lead: L('神经网络只能处理数字。Tokenizer 负责把字符串切成一个个 <b>token</b>，再映射为整数 id。MiniMind 使用 <b>字节级 BPE（Byte-Pair Encoding）</b>，词表大小 6400：任何文本都先变成 UTF-8 字节，再按照训练时学到的“合并规则”把常见的字节组合粘成更长的 token。'),
  render() {
    const root = h('div');

    const code = `
def bpe_encode(text, merges, vocab):
    # ① 文本 -> UTF-8 字节，每个字节就是一个初始 token
    tokens = [bytes([b]) for b in text.encode("utf-8")]
    while len(tokens) >= 2:
        # ② 找出所有相邻对中“合并优先级”最高(rank 最小)的一对
        pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
        best = min(pairs, key=lambda p: merges.get(p, float("inf")))
        if best not in merges:
            break                      # 再也没有可合并的对了
        # ③ 把序列中所有的 best 对合并成一个新 token
        i, merged = 0, []
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i + 1]) == best:
                merged.append(tokens[i] + tokens[i + 1]); i += 2
            else:
                merged.append(tokens[i]); i += 1
        tokens = merged
    # ④ 查词表：token -> id
    return [vocab[t] for t in tokens]`;

    const holder = h('div');
    const input = h('input', { class: 'text-in', value: 'hello world', maxlength: 40, spellcheck: 'false' });
    const presets = ['hello world', 'I love large language models', L('你好模型'), L('这是一场饕餮盛宴')];
    const stats = h('div', { class: 'lbl', style: { marginTop: '8px' } });

    function tokRow(toks, o = {}) {
      return h('div', { class: 'toks' }, toks.map((t, i) => {
        const s = TOY.show(t);
        const isByte = t.length === 1;
        const el = h('span', { class: 'tok' + (isByte ? ' byte' : '') + (o.pick?.includes(i) ? ' pick' : '') + (o.newm?.includes(i) ? ' newm' : '') + (o.ids ? ' withid' : '') }, s);
        if (o.ids) el.append(h('span', { class: 'id' }, TOY.id(t)));
        return el;
      }));
    }

    function build(text) {
      LLM.active = LLM.active.filter(d => { if (holder.contains(d)) { d.destroy(); return false; } return true; });
      holder.innerHTML = '';
      const tr = TOY.trace(text || ' ');
      const final = tr.at(-1).toks;
      stats.innerHTML = L`${[...text].length} 个字符 → ${tr[0].toks.length} 个字节 → <b>${final.length} 个 token</b>（共 ${tr.length - 1} 次合并）`;
      let area, rankBox;
      const MAXM = 14;
      const merges = tr.slice(1);
      const steps = [{
        t: L('UTF-8 编码：文本 → 字节'), lines: [[2, 3]],
        d: L('每个字符先编码成 1~4 个字节（英文 1 个，汉字 3 个）。字节共 256 种，所以<b>任何文本都能被表示</b>，不存在“未登录词”。为了显示方便，空格字节写作 <code>Ġ</code>，无法单独显示的字节写成十六进制，如 <code>&lt;e4&gt;</code>。'),
        run(ctx) {
          area.innerHTML = '';
          const row = tokRow(tr[0].toks);
          area.append(row);
          ctx.each([...row.children], 45, el => pulse(el));
        },
      }];
      const shown = merges.slice(0, MAXM);
      shown.forEach((m, k) => steps.push({
        t: esc(L`合并 (${TOY.show(m.pair[0])}, ${TOY.show(m.pair[1])}) → ${TOY.show(m.pair[0] + m.pair[1])}`),
        lines: [[5, 17]], dur: 2000,
        d: L`在当前所有相邻对里，<code>(${esc(TOY.show(m.pair[0]))}, ${esc(TOY.show(m.pair[1]))})</code> 的合并优先级最高（rank = <b>${m.rank}</b>，越小越先合并），把它出现的 <b>${m.pos.length}</b> 处都合并成一个新 token。`,
        run(ctx) {
          // 先高亮被选中的相邻对，再合并
          const picks = [];
          let j = 0;
          for (let i = 0; i < m.prev.length;) {
            if (m.pos.includes(j)) { picks.push(i, i + 1); i += 2; } else i += 1;
            j++;
          }
          area.innerHTML = '';
          area.append(tokRow(m.prev, { pick: picks }));
          rankBox.innerHTML = L`当前合并规则 rank <b>${m.rank}</b>：<code>${esc(TOY.show(m.pair[0]))}</code> + <code>${esc(TOY.show(m.pair[1]))}</code>`;
          ctx.later(700, () => { area.innerHTML = ''; area.append(tokRow(m.toks, { newm: m.pos })); });
        },
      }));
      if (merges.length > MAXM) steps.push({
        t: L`其余 ${merges.length - MAXM} 次合并`, lines: [[5, 17]],
        d: L('规则相同，这里一次性跳到结果。'),
        run() { area.innerHTML = ''; area.append(tokRow(final)); },
      });
      steps.push({
        t: L('查词表：token → id'), lines: [[18, 19]], dur: 3200,
        d: L`合并结束，共得到 <b>${final.length}</b> 个 token。最后查词表得到 id 序列 <code>[${final.map(t => TOY.id(t)).join(', ')}]</code>。MiniMind 的词表里：0~35 是特殊 token（含 <code>&lt;think&gt;</code>、<code>&lt;tool_call&gt;</code> 等），36~291 是 256 个单字节，其余 6108 个是 BPE 合并出来的 token，合计 6400。`,
        run(ctx) {
          area.innerHTML = '';
          const row = tokRow(final, { ids: true });
          area.append(row);
          rankBox.innerHTML = L`输出：<code>input_ids = [${final.map(t => TOY.id(t)).join(', ')}]</code> &nbsp; 形状 ${'[1, ' + final.length + ']'}`;
          ctx.each([...row.children], 90, el => pulse(el));
        },
      });
      holder.append(Stepper({
        title: L`BPE 编码 "${text}"`, code, codeTitle: 'bpe.py',
        init(stage) {
          area = h('div', { style: { minHeight: '120px' } }, h('div', { class: 'big-num', style: { fontSize: '30px' } }, `"${text}"`));
          rankBox = h('div', { class: 'lbl', style: { marginTop: '22px' } }, '');
          stage.append(area, rankBox);
        },
        steps,
      }));
    }

    let deb;
    input.addEventListener('input', () => { clearTimeout(deb); deb = setTimeout(() => build(input.value), 350); });
    root.append(h('div', { class: 'panel' },
      h('div', { class: 'panel-h' }, h('span', { class: 'anim-badge' }, L('试一试')), L('输入任意文本（中英文均可），观察它如何被切分（使用 MiniMind 真实词表与合并规则，结果与官方 tokenizer 完全一致）')),
      input,
      h('div', { class: 'row-flex', style: { gap: '6px', marginTop: '8px' } }, presets.map(p => h('button', { class: 'btn', onclick: () => { input.value = p; build(p); } }, p))),
      stats));
    root.append(holder);
    build(input.value);

    root.append(sec(L('BPE 的合并规则从哪里来？'),
      P(L('合并规则是在大规模语料上<b>训练</b>出来的：从 256 个字节开始，反复统计语料中出现次数最多的相邻对，把它合并成新 token 并记录下来，直到词表达到目标大小（MiniMind 为 6400）。先被记录的规则 rank 更小，编码时也更优先。')),
      codeBlock(`
from collections import Counter

def bpe_train(corpus_bytes, vocab_size):
    seqs = [[bytes([b]) for b in s] for s in corpus_bytes]
    merges = {}
    while 256 + len(merges) < vocab_size:
        cnt = Counter()
        for s in seqs:
            cnt.update(zip(s, s[1:]))          # 统计所有相邻对的出现次数
        if not cnt:
            break
        best = cnt.most_common(1)[0][0]        # 出现最多的一对
        merges[best] = len(merges)             # 记录合并规则及其 rank
        seqs = [merge(s, best) for s in seqs]  # 在语料中应用这次合并
    return merges`, 'bpe_train.py'),
      note(L('MiniMind 词表很小（6400），优点是 Embedding 和输出层参数少（6400×768≈4.9M，且两者共享），小模型能把参数花在“思考”上；代价是中文常常被切成更多 token，序列更长。像 Qwen 这类模型的词表则有十几万。'), 'tip')));

    root.append(sec(L('特殊 token 与对话模板'),
      P(L('除了普通文本，词表里还有几个特殊 token，用来标记结构。MiniMind 采用 ChatML 风格（与 Qwen3 一致），<code>&lt;|im_start|&gt;</code> 同时是 bos（id 1），<code>&lt;|im_end|&gt;</code> 是 eos（id 2），<code>&lt;|endoftext|&gt;</code> 是 pad（id 0）：')),
      h('div', { class: 'toks', style: { margin: '10px 0' } },
        ['<|im_start|>', 'user', 'Ġhello', '<|im_end|>', '<|im_start|>', 'assistant'].map(t => h('span', { class: 'tok' + (t.startsWith('<|') ? ' special' : '') }, t))),
      codeBlock(`
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./model")     # MiniMind 的 tokenizer
messages = [{"role": "user", "content": "hello"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
# '<|im_start|>user\\nhello<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n'
input_ids = tokenizer(prompt, return_tensors="pt").input_ids  # 形状 [1, T]
print(tokenizer.convert_ids_to_tokens(input_ids[0]))`, 'chat_template.py'),
      P(L('模型生成到 <code>&lt;|im_end|&gt;</code> 时就知道“这一轮说完了”，于是停止生成。注意 <code>add_generation_prompt=True</code> 时模板默认会注入一段空思考 <code>&lt;think&gt;\\n\\n&lt;/think&gt;</code>，详见第 16 章。'))));
    return root;
  },
});
