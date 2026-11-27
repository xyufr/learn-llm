'use strict';
/* 第 5 章：Linear（LM Head） */
const LMHEAD = (() => {
  const { vocabToks, E, D } = DEMO;
  const r = rng(5);
  const target = E.get(' models');
  // 最后一个位置的隐藏状态：与 " models" 方向最接近（模型“想”说 models）
  const hLast = M.rmsnorm(target.map((v, i) => v * 1.3 + randn(r) * 0.45 + (E.get(' language')[i] * 0.25)));
  const H = DEMO.X.slice(0, 3).map(v => M.rmsnorm(v.map(x => x + randn(r) * 0.3))).concat([hLast]);
  const dots = vocabToks.map(t => M.dot(E.get(t), hLast));
  const [d1, d2] = dots.slice().sort((a, b) => b - a);
  const sc = 0.9 / (d1 - d2);                       // 让第一名与第二名相差约 0.9，分布更真实
  const logits = dots.map(d => round2(d * sc + 2));
  return { H, hLast, logits, vocabToks };
})();

chapter({
  id: 'linear', num: '05', title: L('Linear 输出层（LM Head）'), en: 'Hidden State → Logits over the Vocabulary', color: '#b9d5ee', short: 'Linear',
  group: L('数据流'),
  lead: L('最后一层的隐藏状态仍是一个 D 维向量，而我们想要的是“下一个词是谁”。输出层 <code>lm_head</code> 是一个 <b>D → V</b> 的线性层（无偏置）：把 h 与词表中每个词的向量各做一次点积，得到 V 个分数，称为 <b>logits</b>。点积越大，说明 h 与这个词越“对齐”。'),
  render() {
    const root = h('div');
    const { H, hLast, logits, vocabToks } = LMHEAD;
    const W = vocabToks.map(t => DEMO.E.get(t));
    const labels = vocabToks.map(t => TOY.show(t));
    const best = logits.indexOf(Math.max(...logits));
    const LMAX = Math.max(...logits.map(Math.abs));

    const code = `
class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)   # W: [V, D]
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight   # 与 Embedding 共享

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])          # [B, T', V]
        loss = None
        if labels is not None:                                              # 训练：错一位的交叉熵（第 09 章）
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)

# generate() 里只取最后一个位置：logits = outputs.logits[:, -1]
# lm_head 做的事：对词表中的每个词 v 做一次点积
#     logits[v] = h · W[v]          （minimind-3 中共 6400 次，每次 768 维）`;

    let mH, mW, barEls, valEls, hv, tieLbl;
    const steps = [
      { t: L('输入：最终归一化后的隐藏状态'), lines: 'hidden_states, past_key_values, aux_loss = self.model(', d: L('经过 K 层 Transformer 和最后的 RMSNorm，得到 <code>[1, 4, D]</code> 的隐藏状态，每一行对应一个输入位置。'),
        run: () => mH.querySelectorAll('.cell').forEach(e => pulse(e)) },
      { t: L('只取最后一个位置'), lines: ['slice_indices = slice(-logits_to_keep', 'logits = outputs.logits[:, -1]'], d: L('位置 i 的向量用于预测第 i+1 个 token。生成时只关心“language 之后是什么”：<code>generate()</code> 取 <code>logits[:, -1]</code>，也可以传 <code>logits_to_keep=1</code> 让 lm_head 只算最后一位。训练时则 4 行都要算，同时学习 4 个“预测下一个词”的任务。'),
        run(ctx) {
          mH.cells.forEach((row, i) => row.forEach(c => c.classList.toggle('dim', i !== 3)));
          mH.querySelectorAll('.lab.row').forEach((l, i) => l.classList.toggle('dim', i !== 3));
          ctx.later(400, () => { hv.parentElement.parentElement.classList.remove('hidden'); fly(ctx, mH.cell(3, 0), hv.cell(0, 0), { html: 'h', dur: 600 }); });
        } },
      { t: L('与词表中每个词做点积'), lines: ['logits = self.lm_head(hidden_states', 'logits[v] = h · W[v]'], dur: 4200,
        d: L('W 的每一行是一个词的向量。用 h 依次与每一行做点积，得到这个词的 logit（右侧条形：橙色为正，蓝色为负）。'),
        run(ctx) {
          ctx.each(vocabToks, 200, (_, v) => {
            mW.cells.forEach((row, i) => row.forEach(c => c.classList.toggle('hot', i === v)));
            const val = logits[v], pct = Math.abs(val) / LMAX * 50;
            barEls[v].style.left = (val >= 0 ? 50 : 50 - pct) + '%';
            barEls[v].style.width = pct + '%';
            barEls[v].classList.toggle('neg', val < 0);
            valEls[v].textContent = val.toFixed(2);
          });
          ctx.later(vocabToks.length * 200 + 50, () => mW.querySelectorAll('.hot').forEach(c => c.classList.remove('hot')));
        } },
      { t: L`得分最高：“${esc(labels[best])}”`, lines: 'logits[v] = h · W[v]', d: L`<code>${esc(labels[best])}</code> 的 logit 最高（${logits[best].toFixed(2)}），因为 h 的方向与它的向量最接近。logits 可以是任意实数，还不是概率，下一章用 SoftMax 把它们变成概率。`,
        run() { barEls[best].parentElement.parentElement.classList.add('win'); mW.querySelectorAll('.lab.row')[best].classList.add('hot'); } },
      { t: L('权重共享：W 就是 Embedding 表'), lines: 'self.model.embed_tokens.weight = self.lm_head.weight', dur: 3400,
        d: L('注意 W 的数值与第 02 章的 Embedding 表<b>完全相同</b>。MiniMind 让输入和输出共用一个矩阵：输入时“id → 向量”是取一行，输出时“向量 → 每个 id 的分数”是和每一行做点积。这样省下了 6400×768 ≈ 4.9M 参数（<code>tie_word_embeddings=True</code>）。'),
        run() { tieLbl.innerHTML = L('W = <span style="color:var(--red)">Embedding 表（同一个矩阵）</span>'); pulse(tieLbl); } },
    ];

    root.append(Stepper({
      title: L('LM Head：h · Wᵀ = logits'), code, codeTitle: L('MiniMindForCausalLM（MiniMind 源码）'),
      init(stage) {
        mH = matEl(H, { cls: 'sm', rowLabels: DEMO.labels, max: 2 });
        hv = matEl([hLast], { cls: 'sm', max: 2 });
        mW = matEl(W, { cls: 'sm', rowLabels: labels, max: 1.6 });
        barEls = []; valEls = [];
        const barsCol = h('div', { style: { display: 'grid', gridAutoRows: '22px', gap: '2px', width: '200px' } }, vocabToks.map(() => {
          const f = h('div', { class: 'bar-fill', style: { left: '50%', width: '0%' } });
          const v = h('span', { style: { font: '600 11px var(--mono)', width: '40px', textAlign: 'right' } });
          barEls.push(f); valEls.push(v);
          return h('div', { class: 'bar-row', style: { gridTemplateColumns: '1fr 40px', display: 'grid' } }, h('div', { class: 'bar-track' }, h('div', { style: { position: 'absolute', left: '50%', top: 0, bottom: 0, borderLeft: '1px solid #bbb' } }), f), v);
        }));
        tieLbl = h('span', null, L('W（lm_head.weight）'));
        stage.append(
          h('div', { class: 'row-flex', style: { alignItems: 'flex-start' } },
            block(L('隐藏状态 H'), mH, '[T, D]'),
            h('div', { class: 'reveal hidden' }, block('h = H[-1]', hv, '[D]'))),
          h('div', { class: 'row-flex', style: { alignItems: 'flex-start', marginTop: '16px', flexWrap: 'nowrap' } },
            h('div', { class: 'blk' }, h('div', { class: 'blk-t' }, tieLbl, h('span', { class: 'blk-s' }, L('[V, D]，只画部分词'))), mW),
            h('div', { class: 'blk' }, h('div', { class: 'blk-t' }, 'logits = W · h', h('span', { class: 'blk-s' }, '[V]')), barsCol)));
      },
      steps,
    }));

    root.append(sec(L('几个要点'),
      h('ul', null,
        h('li', { html: L('<b>计算量</b>：lm_head 是 <code>[T, 768] × [768, 6400]</code> 的矩阵乘法。对大词表模型（如 15 万词）来说，这一层的计算和显存开销相当可观，所以推理时只算最后一个位置。') }),
        h('li', { html: L('<b>训练目标</b>：传入 <code>labels</code> 时，forward 内部把 logits 和 labels 错开一位再做交叉熵（<code>ignore_index=-100</code>），即“每个位置预测下一个词”，详见第 09 章。') }),
        h('li', { html: L('<b>几何直觉</b>：logit 是点积，等于 |h|·|W[v]|·cos(夹角)。最后的 RMSNorm 把 |h| 规范化，模型主要通过<b>方向</b>来“指向”下一个词。') }))));
    return root;
  },
});
