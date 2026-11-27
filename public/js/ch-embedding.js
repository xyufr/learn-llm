'use strict';
/* 第 2 章：Input Embedding */
chapter({
  id: 'embedding', num: '02', title: L('Input Embedding 词嵌入'), en: 'Token IDs → Dense Vectors (a table lookup)', color: '#b9d5ee', short: 'Embedding',
  group: L('数据流'),
  lead: L('Token id 只是一个编号，数值大小没有任何含义（id 281 并不比 id 5 “更大”）。Embedding 层是一张 <b>V × D</b> 的可学习表格：第 i 行就是 id 为 i 的 token 的向量表示。所谓“嵌入”，就是<b>按 id 查表取出一行</b>。训练之后，语义相近的词，向量也会彼此靠近。'),
  render() {
    const root = h('div');
    const { toks, ids, labels, E, vocabToks, D } = DEMO;
    const T = toks.length;
    const table = vocabToks.map(t => E.get(t));
    const rowOf = (t) => vocabToks.indexOf(t);

    const code = `
class MiniMindModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # 一张 [V, D] 的大表：第 i 行就是 id = i 的 token 的向量
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)  # 6400 × 768
        self.dropout = nn.Dropout(cfg.dropout)                              # 默认 dropout = 0.0

    def forward(self, input_ids):              # [B, T]
        h = self.embed_tokens(input_ids)       # 查表 -> [B, T, D]
        h = self.dropout(h)                    # MiniMind: self.dropout(self.embed_tokens(input_ids))
        return h

# 查表 等价于 one-hot 向量 × 权重矩阵
W = model.embed_tokens.weight                                    # [V, D]
one_hot = F.one_hot(input_ids, num_classes=W.shape[0]).float()   # [B, T, V]
assert torch.allclose(one_hot @ W, model.embed_tokens(input_ids))`;

    let chips, tbl, out, oh;
    const steps = [
      { t: L('输入：token id 序列'), lines: [[8, 8]], d: L`上一章得到的 id 序列 <code>[${ids.join(', ')}]</code>，形状 <code>[1, ${T}]</code>。`,
        run: (ctx) => ctx.each([...chips.children], 120, el => pulse(el)) },
      ...toks.map((t, i) => ({
        t: L`查表：id ${ids[i]}（${esc(labels[i])}）`, lines: [[9, 9]], dur: 2200,
        d: L`用 id <b>${ids[i]}</b> 作为行号，在 Embedding 表中取出第 ${ids[i]} 行，这一行的 ${D} 个数字就成为 <code>${esc(labels[i])}</code> 的向量，放到输出的第 ${i} 行。`,
        run(ctx) {
          [...chips.children].forEach((c, j) => c.classList.toggle('pick', j === i));
          tbl.querySelectorAll('.lab.row').forEach((l, r) => l.classList.toggle('hot', r === rowOf(t)));
          tbl.cells.forEach((row, r) => row.forEach(c => c.classList.toggle('dim', r !== rowOf(t))));
          const src = tbl.cells[rowOf(t)];
          ctx.later(450, () => fly(ctx, src[0].parentElement.querySelector(`.lab.row[data-r="${rowOf(t)}"]`), out.cell(i, 0), { html: `id ${ids[i]}`, dur: 700 }));
          ctx.later(1100, () => {
            E.get(t).forEach((v, j) => out.set(i, j, v));
            out.row(i).forEach(c => pulse(c));
          });
        },
      })),
      { t: L`得到隐藏状态 h：[1, ${T}, ${D}]`, lines: [[10, 11]], dur: 3000,
        d: L`每个 token 都变成了一个 ${D} 维向量（minimind-3 中 D = 768）。这个矩阵就是之后所有 Transformer 层的输入，在全站被称为<b>隐藏状态 h</b>。注意 Embedding 表本身也是参数，会随训练一起被梯度更新。`,
        run() {
          [...chips.children].forEach(c => c.classList.remove('pick'));
          tbl.cells.forEach(row => row.forEach(c => c.classList.remove('dim')));
          tbl.querySelectorAll('.lab.row').forEach((l, r) => l.classList.toggle('hot', toks.some(t => rowOf(t) === r)));
        } },
      { t: L('另一种视角：one-hot × W'), lines: [[13, 16]], dur: 3200,
        d: L`把 id 写成长度为 V 的 one-hot 向量（只有第 id 位是 1），再乘以整张表 W，结果恰好就是 W 的第 id 行。所以 Embedding 就是一个<b>没有偏置的线性层</b>，只是用查表代替了乘法，省去大量乘 0 的计算。`,
        run(ctx) {
          oh.classList.remove('hidden');
          const r0 = rowOf(toks[1]);
          ctx.each(vocabToks, 40, (_, k) => oh.set(0, k, k === r0 ? 1 : 0));
          tbl.cells.forEach((row, r) => row.forEach(c => c.classList.toggle('dim', r !== r0)));
        } },
    ];

    root.append(Stepper({
      title: L('Embedding 查表'), code, codeTitle: 'embedding.py',
      init(stage) {
        chips = h('div', { class: 'toks' }, toks.map((t, i) => h('span', { class: 'tok withid' }, labels[i], h('span', { class: 'id' }, ids[i]))));
        tbl = matEl(table, { cls: 'xs', rowLabels: vocabToks.map(t => `${TOY.id(t)} ${TOY.show(t)}`), max: 1.6 });
        out = matEl(empty(T, D), { cls: 'sm', rowLabels: labels, max: 1.6, colLabels: Array.from({ length: D }, (_, j) => 'd' + j) });
        oh = matEl([vocabToks.map(() => null)], { cls: 'xs', max: 1 });
        oh.classList.add('reveal', 'hidden');
        stage.append(
          h('div', { style: { marginBottom: '14px' } }, block('input_ids', chips, `[1, ${T}]`)),
          h('div', { class: 'row-flex', style: { alignItems: 'flex-start', gap: '26px' } },
            block(L('Embedding 表 W'), tbl, L('[V, D]，这里只画出部分行')),
            h('div', null,
              block(L('输出 h'), out, `[1, ${T}, ${D}]`),
              h('div', { style: { marginTop: '18px' } }, block('one-hot(“ love”)', oh, '[1, V]')))));
      },
      steps,
    }));

    root.append(sec(L('为什么不用 id 本身？'),
      P(L('如果直接把 id（例如 281）当作数字输入，模型会误以为 “281 比 5 大”，“282 与 281 很接近”——这些关系毫无意义。Embedding 为每个 token 分配一个<b>独立、可学习</b>的向量，让模型自己在训练中发现：哪些词语义接近、哪些词常常一起出现。')),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('参数量')), P(L('6400 × 768 ≈ <b>4.9M</b> 参数，约占 64M 的 minimind-3 的 7.7%。如果用 Qwen2 的 15 万词表，光这一层就要 1.16 亿参数——比整个模型还大，这就是 MiniMind 坚持小词表的原因。'))),
        h('div', { class: 'card' }, h('h4', null, L('权重共享（weight tying）')), P(L('MiniMind 让 Embedding 表与输出层 <code>lm_head</code> 共用同一个矩阵：一个负责“id → 向量”，一个负责“向量 → 每个 id 的分数”。第 05 章会再见到它。'))),
        h('div', { class: 'card' }, h('h4', null, L('位置信息在哪？')), P(L('Embedding 只编码“是什么词”，不编码“在第几个位置”。原始 Transformer 会在这里加上正弦位置编码；MiniMind 则在注意力内部使用 <b>RoPE</b> 旋转位置编码（见 03.1 章）。'))))));
    return root;
  },
});
