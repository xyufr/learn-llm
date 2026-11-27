'use strict';
/* 第 7 章：DeTokenizer */
chapter({
  id: 'detokenizer', num: '07', title: L('DeTokenizer 解码'), en: 'Token IDs → Bytes → UTF-8 Text', color: '#fbe08d', short: 'DeTokenizer',
  group: L('数据流'),
  lead: L('采样得到的是一个整数 id。DeTokenizer 做的是 Tokenizer 的逆过程：<b>id → token 对应的字节 → 拼接 → 按 UTF-8 解码成文本</b>。看似简单，但因为 token 是按“字节”切的，一个汉字可能被拆在两个 token 里，流式输出时需要特别处理。下面的例子用的是 MiniMind 真实词表：“一”“场”各是一个完整 token，而“饕餮盛宴”四个字在只有 6400 个词的词表里都没有完整 token，每个字的 3 个字节被拆进了两个 token。'),
  render() {
    const root = h('div');
    const text = L('一场饕餮盛宴');
    const toks = TOY.encode(text);
    const ids = toks.map(t => TOY.id(t));
    const hex = (t) => [...t].map(c => c.charCodeAt(0).toString(16).padStart(2, '0'));
    const dec = new TextDecoder('utf-8');
    const isWhole = (t) => { try { new TextDecoder('utf-8', { fatal: true }).decode(TOY.bytesOf(t)); return true; } catch { return false; } };
    const partial = toks.map(t => !isWhole(t));
    const partIdx = partial.map((p, i) => (p ? i + 1 : 0)).filter(Boolean);

    const code = `
def decode(ids, id2bytes):
    data = b"".join(id2bytes[i] for i in ids)          # ① id -> 字节片段，② 拼接
    return data.decode("utf-8", errors="replace")      # ③ 整体按 UTF-8 解码

# 流式输出：不完整的 UTF-8 字节先缓存，凑齐了再输出
buf = b""
for i in generated_ids:
    buf += id2bytes[i]
    try:
        print(buf.decode("utf-8"), end="", flush=True)  # 能完整解码就输出
        buf = b""
    except UnicodeDecodeError:
        pass                                           # 半个汉字，等下一个 token

# 实际使用 transformers：
text = tokenizer.decode(ids, skip_special_tokens=True)`;

    let idRow, tokRow, byteRow, outEl;
    const steps = [
      { t: L('模型输出的 id 序列'), lines: 'def decode', d: L`生成阶段依次采样得到的 id：<code>[${ids.join(', ')}]</code>（MiniMind 真实 id）。`,
        run: (ctx) => ctx.each([...idRow.children], 100, e => pulse(e)) },
      { t: L('① 查表：id → token'), lines: 'id2bytes[i] for i in ids', d: L`查词表的反向映射。注意第 ${partIdx.join(L('、'))} 个 token 不是完整的字符，而是零散的字节（显示为十六进制）：这些字没有被合并成完整 token，每个字的 3 个 UTF-8 字节被拆进了两个 token（2 + 1）。词表越小，这种情况越常见。`,
        run(ctx) {
          tokRow.innerHTML = '';
          toks.forEach((t, i) => ctx.later(i * 150, () => { const e = h('span', { class: 'tok' + (partial[i] ? ' byte' : '') }, TOY.show(t)); tokRow.append(e); fly(ctx, idRow.children[i], e, { dur: 450 }); }));
        } },
      { t: L('② 展开为字节并拼接'), lines: 'b"".join', dur: 3000, d: L('每个 token 本质上是一段字节串（英文中的 <code>Ġ</code> 只是空格字节 0x20 的显示形式）。把它们首尾相接，得到一条字节流。'),
        run(ctx) {
          byteRow.innerHTML = '';
          toks.forEach((t, i) => ctx.later(i * 160, () => {
            hex(t).forEach(b => byteRow.append(h('span', { class: 'chip', style: { background: i % 2 ? '#fff4cf' : '#f3ecdc' } }, b)));
          }));
        } },
      { t: L('③ 按 UTF-8 解码'), lines: 'data.decode("utf-8"', dur: 3200, d: L('UTF-8 是变长编码：0x00–0x7F 是单字节 ASCII；以 1110xxxx（0xE0–0xEF）开头的字节表示“我和后面 2 个字节合起来是一个字符”。拼接后的字节流里，被拆开的字节重新凑齐，于是正确解码出“饕餮盛宴”。'),
        run(ctx) { outEl.textContent = ''; const s = dec.decode(TOY.bytesOf(toks.join(''))); [...s].forEach((ch, i) => ctx.later(i * 80, () => { outEl.textContent += ch; })); } },
    ];
    root.append(Stepper({
      title: L('id → 文本'), code, codeTitle: L('detokenize.py（原理示意）'),
      init(stage) {
        idRow = h('div', { class: 'toks' }, ids.map(i => h('span', { class: 'tok', style: { background: '#ece6f6', color: '#5b3c86' } }, i)));
        tokRow = h('div', { class: 'toks', style: { minHeight: '38px' } });
        byteRow = h('div', { style: { display: 'flex', flexWrap: 'wrap', gap: '3px', minHeight: '26px' } });
        outEl = h('div', { class: 'big-num', style: { minHeight: '40px', whiteSpace: 'pre', fontFamily: 'var(--mono)', fontStyle: 'normal', fontSize: '22px' } });
        const row = (lbl, el) => h('div', { style: { display: 'grid', gridTemplateColumns: '90px 1fr', gap: '12px', alignItems: 'center', marginBottom: '16px' } }, h('span', { class: 'blk-t' }, lbl), el);
        stage.append(row('ids', idRow), row('tokens', tokRow), row('bytes', byteRow), row('text', outEl));
      },
      steps,
    }));

    /* ---------- 流式输出 ---------- */
    root.append(sec(L('流式输出的陷阱'), P(L('聊天界面里文字是一个 token 一个 token “蹦”出来的。如果每来一个 token 就立刻单独解码，遇到被拆开的汉字就会输出乱码 <code>�</code>。正确做法是把不完整的字节先放进缓冲区。'))));
    {
      let naive, good, bufEl, cur;
      // 预先模拟缓冲区状态，生成每一步的说明
      let b = '';
      const sim = toks.map(t => { const all = b + t; let out = ''; try { out = new TextDecoder('utf-8', { fatal: true }).decode(TOY.bytesOf(all)); b = ''; } catch { b = all; } return { out, buf: b }; });
      const steps = toks.map((t, i) => ({
        t: L`收到 token ${i + 1}：${esc(TOY.show(t))}`, lines: ['buf += id2bytes[i]', sim[i].out ? 'print(buf.decode' : 'except UnicodeDecodeError'], dur: 2200,
        d: !sim[i].out ? L`字节 ${hex(t).join(' ')} 只是一个汉字的一部分。朴素解码只能输出 <b>�</b>；缓冲方案解码失败，先把字节存起来，什么也不输出。`
          : partial[i] ? L`字节 ${hex(t).join(' ')} 到了，缓冲区里的字节凑成完整的“${sim[i].out}”，一次性输出。而朴素方案又多了一个 �。`
            : L('一个完整的 token，两种方式都能正确输出。'),
        run() {
          cur.textContent = TOY.show(t); pulse(cur);
          naive.textContent += dec.decode(TOY.bytesOf(t));
          const all = (good.dataset.buf || '') + t;
          try {
            const s = new TextDecoder('utf-8', { fatal: true }).decode(TOY.bytesOf(all));
            good.textContent += s; good.dataset.buf = ''; bufEl.textContent = L('（空）');
          } catch { good.dataset.buf = all; bufEl.textContent = hex(all).join(' '); }
          pulse(bufEl);
        },
      }));
      root.append(Stepper({
        title: L('逐 token 解码：朴素 vs 缓冲'), code, codeTitle: L('detokenize.py（原理示意）'),
        init(stage) {
          cur = h('span', { class: 'tok' }, '…');
          naive = h('div', { class: 'big-num', style: { fontFamily: 'var(--mono)', fontStyle: 'normal', fontSize: '19px', whiteSpace: 'pre', color: '#b3100c', minHeight: '32px' } });
          good = h('div', { class: 'big-num', style: { fontFamily: 'var(--mono)', fontStyle: 'normal', fontSize: '19px', whiteSpace: 'pre', color: '#2f7a2c', minHeight: '32px' } });
          bufEl = h('code', null, L('（空）'));
          const row = (lbl, el) => h('div', { style: { display: 'grid', gridTemplateColumns: '150px 1fr', gap: '12px', alignItems: 'center', marginBottom: '14px' } }, h('span', { class: 'blk-t' }, lbl), el);
          stage.append(row(L('当前 token'), h('div', null, cur)), row(L('✗ 逐个解码'), naive), row(L('缓冲区 buf'), h('div', null, bufEl)), row(L('✓ 缓冲后输出'), good));
        },
        steps,
      }));
    }
    root.append(note(L('另外，<code>skip_special_tokens=True</code> 会在解码时丢弃 <code>&lt;|im_start|&gt;</code>、<code>&lt;|im_end|&gt;</code> 等特殊 token，它们只用于标记结构，不应显示给用户。MiniMind 的 OpenAI 兼容服务端还会把 <code>&lt;think&gt;…&lt;/think&gt;</code> 中的内容拆到 <code>reasoning_content</code> 字段里。')));
    return root;
  },
});
