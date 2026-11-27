'use strict';
/* 第 3.1 章附加内容：The Annotated Transformer 中的多头注意力（论文 Figure 2 重绘）
 * 代码节选自 harvardnlp/annotated-transformer（MIT License，Copyright (c) 2018 Alexander Rush） */

function buildMHA() {
  const C = { mm: '#d6cff0', scale: '#f3f1b5', mask: '#f6c9d6', sm: '#c7e8cf', lin: '#d9d9f3', sdpa: '#d6cff0', cat: '#f3f1b5' };
  const node = (id, cx, cy, w, hgt, fill, lines, dashed) => S('g', { class: 'node small', 'data-id': id },
    S('rect', { x: cx - w / 2, y: cy - hgt / 2, width: w, height: hgt, rx: 6, fill, stroke: 'rgba(0,0,0,.3)', 'stroke-width': 1, 'stroke-dasharray': dashed ? '5 3' : null }),
    ...lines.map((t, i) => S('text', { x: cx, y: cy + 4.5 + (i - (lines.length - 1) / 2) * 14, 'text-anchor': 'middle' }, t)));
  // 叠放的“多头”效果
  const stacked = (id, cx, cy, w, hgt, fill, lines, n = 3) => S('g', { class: 'node small', 'data-id': id },
    ...Array.from({ length: n }, (_, k) => S('rect', { x: cx - w / 2 + (n - 1 - k) * 6, y: cy - hgt / 2 - (n - 1 - k) * 6, width: w, height: hgt, rx: 6, fill, stroke: 'rgba(0,0,0,.3)', 'stroke-width': 1 })),
    ...lines.map((t, i) => S('text', { x: cx, y: cy + 4.5 + (i - (lines.length - 1) / 2) * 14, 'text-anchor': 'middle' }, t)));
  const wire = (id, d) => S('path', { class: 'wire', 'data-id': id, d, 'marker-end': 'url(#arr3)' });
  const lbl = (x, y, t, st = 'font: italic 13px Georgia') => S('text', { x, y, 'text-anchor': 'middle', style: st }, t);
  const tag = (x, y, t) => S('text', { class: 'tag', x, y, 'text-anchor': 'middle' }, t);

  const LX = 160, RX = 520;
  const svg = S('svg', { viewBox: '0 0 720 440', width: 720, height: 440 },
    S('defs', null, S('marker', { id: 'arr3', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, S('path', { d: 'M0 0 L10 5 L0 10 z', fill: '#2b2823' }))),
    lbl(LX, 22, 'Scaled Dot-Product Attention', 'font: italic 700 14px Georgia'),
    lbl(RX, 22, 'Multi-Head Attention', 'font: italic 700 14px Georgia'),
    S('line', { x1: 345, y1: 40, x2: 345, y2: 420, stroke: '#e0dacd', 'stroke-dasharray': '4 4' }),
    // ---- 左图：缩放点积注意力 ----
    wire('lq', 'M110 400 V352'), wire('lk', 'M150 400 V352'), wire('lv', `M230 400 V112`),
    wire('l1', 'M130 320 V292'), wire('l2', 'M130 262 V237'), wire('l3', 'M130 207 V182'), wire('l4', 'M130 152 V125 H162'), wire('l5', `M${LX + 15} 95 V50`),
    node('mm1', 130, 336, 110, 30, C.mm, ['MatMul']),
    node('scale', 130, 277, 110, 28, C.scale, ['Scale']),
    node('mask', 130, 222, 110, 28, C.mask, ['Mask (opt.)'], true),
    node('softmax', 130, 167, 110, 28, C.sm, ['SoftMax']),
    node('mm2', LX + 15, 110, 120, 30, C.mm, ['MatMul']),
    lbl(110, 418, 'Q'), lbl(150, 418, 'K'), lbl(230, 418, 'V'),
    // ---- 右图：多头注意力 ----
    wire('rv', `M${RX - 80} 400 V352`), wire('rk', `M${RX} 400 V352`), wire('rq', `M${RX + 80} 400 V352`),
    wire('r1', `M${RX - 80} 322 V262 M${RX} 322 V262 M${RX + 80} 322 V262`),
    wire('r2', `M${RX} 208 V172`), wire('r3', `M${RX} 142 V117`), wire('r4', `M${RX} 87 V50`),
    stacked('linv', RX - 80, 338, 64, 28, C.lin, ['Linear']),
    stacked('link', RX, 338, 64, 28, C.lin, ['Linear']),
    stacked('linq', RX + 80, 338, 64, 28, C.lin, ['Linear']),
    stacked('sdpa', RX, 236, 210, 44, C.sdpa, ['Scaled Dot-Product', 'Attention']),
    node('concat', RX, 157, 110, 28, C.cat, ['Concat']),
    node('linout', RX, 102, 110, 28, C.lin, ['Linear']),
    lbl(RX + 128, 236, 'h', 'font: italic 700 16px Georgia; fill:#d9231d'),
    lbl(RX - 80, 418, 'V'), lbl(RX, 418, 'K'), lbl(RX + 80, 418, 'Q'),
    // GQA 视角标注
    tag(RX - 80, 372, L('4 个头')), tag(RX, 372, L('4 个头')), tag(RX + 80, 372, L('8 个头')),
    tag(RX + 0, 290, L('repeat_kv：每个 KV 头给 2 个 Q 头用')), tag(RX + 150, 342, L('+ QK-Norm、RoPE')),
  );

  // 小例子：一个头，T = 4，d_k = 4
  const r = rng(8);
  const T = 4, dk = 4, labels = DEMO.labels;
  const Qh = randMat(r, T, dk, 1), Kh = randMat(r, T, dk, 1), Vh = randMat(r, T, dk, 1);
  const raw = M.matmul(Qh, M.T(Kh));
  const scaled = raw.map(rw => rw.map(v => v / Math.sqrt(dk)));
  const masked = scaled.map((rw, i) => rw.map((v, j) => (j > i ? -Infinity : v)));
  const Pm = masked.map(M.softmax);
  const Out = M.matmul(Pm, Vh);

  const code = `
def attention(query, key, value, mask=None, dropout=None):
    "Compute 'Scaled Dot Product Attention'"
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = scores.softmax(dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn

class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        "Take in model size and number of heads."
        super(MultiHeadedAttention, self).__init__()
        assert d_model % h == 0
        # We assume d_v always equals d_k
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        "Implements Figure 2"
        if mask is not None:
            # Same mask applied to all h heads.
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)

        # 1) Do all the linear projections in batch from d_model => h x d_k
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]

        # 2) Apply attention on all the projected vectors in batch.
        x, self.attn = attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) "Concat" using a view and apply a final linear.
        x = (
            x.transpose(1, 2)
            .contiguous()
            .view(nbatches, -1, self.h * self.d_k)
        )
        del query
        del key
        del value
        return self.linears[-1](x)`;

  let side;
  const show = (o) => () => {
    svg.querySelectorAll('.node').forEach(n => n.classList.toggle('on', (o.nodes || []).includes(n.dataset.id)));
    svg.querySelectorAll('.wire').forEach(w => w.classList.toggle('on', (o.wires || []).includes(w.dataset.id)));
    side.innerHTML = '';
    side.append(h('div', { class: 'dc fadein' }, h('div', { class: 'dc-t' }, o.title), o.shape ? shape(o.shape) : null,
      o.body ? h('div', { class: 'dc-b', style: { marginTop: '8px' } }, o.body) : null, o.vis ? h('div', { style: { marginTop: '10px' } }, o.vis()) : null));
  };
  const sm = (V, o = {}) => matEl(V, { cls: 'sm', max: o.max ?? 2, rowLabels: o.rows === false ? null : labels, colLabels: o.cols ? labels : null });

  const steps = [
    { t: L('输入：query、key、value'), lines: ['def forward(self, query, key, value, mask=None):', 'nbatches = query.size(0)'], dur: 3000,
      d: L('多头注意力接收三个输入。自注意力时三者是同一个张量 x（<code>self_attn(x, x, x, mask)</code>）；编码器-解码器注意力时 query 来自解码器、key 和 value 来自编码器的 memory。'),
      run: show({ wires: ['rv', 'rk', 'rq'], title: 'query, key, value', shape: '[B, T, d_model = 512]' }) },
    { t: L('① 线性投影并拆成 h 个头'), lines: ['self.linears = clones(nn.Linear(d_model, d_model), 4)', 'self.d_k = d_model // h', 'lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)', 'for lin, x in zip(self.linears, (query, key, value))'], dur: 4000,
      d: L('前 3 个 <code>Linear(512, 512)</code> 分别投影 Q、K、V，再 <code>view</code> 成 h = 8 个头、每头 d_k = 512 / 8 = 64 维，<code>transpose</code> 把头的维度提到前面。每个头维度变小了，所以 8 个头的总计算量和一个 512 维的单头差不多。'),
      run: show({ nodes: ['linq', 'link', 'linv'], wires: ['rv', 'rk', 'rq'], title: L('投影 + 拆头'), shape: '[B, T, 512] → [B, T, 8, 64] → [B, 8, T, 64]', body: L('“叠放的方框”表示 h 个头各有自己的一份（在实现里是同一个大矩阵的不同切片）。') }) },
    { t: L('② 每个头做缩放点积注意力：先 Q·Kᵀ'), lines: ['x, self.attn = attention(', 'scores = torch.matmul(query, key.transpose(-2, -1))'], dur: 3600,
      d: L('所有头一起批量计算（右图中间的方框，展开就是左图）。第一步 MatMul：query 与 key 的转置相乘，得到每对 token 之间的相似度。下面是一个头（T = 4、d_k = 4）的例子。'),
      run: show({ nodes: ['sdpa', 'mm1'], wires: ['r1', 'lq', 'lk'], title: 'Q · Kᵀ', shape: '[B, 8, T, T]', vis: () => sm(raw, { max: 4, cols: true }) }) },
    { t: L('Scale：除以 √d_k'), lines: '/ math.sqrt(d_k)', dur: 4000,
      d: L('如果 q、k 的各维是均值 0、方差 1 的独立随机变量，点积 <code>q·k = Σ qᵢkᵢ</code> 的方差就是 d_k。d_k 越大点积越大，softmax 会被推到梯度极小的饱和区。除以 √d_k 把方差拉回 1。（加性注意力在 d_k 大时之所以优于不缩放的点积注意力，原因就在这里。）下方的互动可以亲手验证。'),
      run: show({ nodes: ['sdpa', 'scale'], wires: ['l1'], title: 'Q·Kᵀ / √d_k', shape: `÷ √${dk} = ÷ ${Math.sqrt(dk)}`, vis: () => sm(scaled, { cols: true }) }) },
    { t: L('Mask（可选）'), lines: ['if mask is not None:', 'scores = scores.masked_fill(mask == 0, -1e9)', 'mask = mask.unsqueeze(1)'], dur: 3600,
      d: L('虚线框表示可选：编码器自注意力只遮 padding；解码器自注意力还要用 <code>subsequent_mask</code> 遮住未来。被遮住的位置填成 −1e9，softmax 后权重≈0。<code>mask.unsqueeze(1)</code> 让同一个掩码作用于所有 h 个头。'),
      run: show({ nodes: ['sdpa', 'mask'], wires: ['l2'], title: 'masked_fill(mask == 0, -1e9)', shape: L('因果掩码：上三角被遮住'), vis: () => sm(masked, { cols: true }) }) },
    { t: L('SoftMax：每一行变成概率'), lines: ['p_attn = scores.softmax(dim=-1)', 'p_attn = dropout(p_attn)'], dur: 3200,
      d: L('沿最后一维做 softmax：每个 query 对所有 key 的权重和为 1。训练时还会对注意力权重做 dropout。'),
      run: show({ nodes: ['sdpa', 'softmax'], wires: ['l3'], title: 'p_attn', shape: L('[B, 8, T, T]，每行和为 1'), vis: () => sm(Pm, { max: 1, cols: true }) }) },
    { t: L('MatMul：按权重汇总 V'), lines: 'return torch.matmul(p_attn, value), p_attn', dur: 3200,
      d: L('注意力权重乘以 value，得到每个 query 位置的输出：其它 token 的信息按“相关程度”被汇总过来。函数同时返回 <code>p_attn</code>，方便可视化。'),
      run: show({ nodes: ['sdpa', 'mm2'], wires: ['l4', 'lv', 'l5'], title: 'p_attn · V', shape: '[B, 8, T, d_k = 64]', vis: () => sm(Out) }) },
    { t: L('③ Concat：把 h 个头拼回去'), lines: ['x.transpose(1, 2)', '.contiguous()', '.view(nbatches, -1, self.h * self.d_k)'], dur: 3200,
      d: L('把头的维度换回去，再 <code>view</code> 成 h × d_k = 512 维。<code>contiguous()</code> 是因为 transpose 之后内存不连续，view 之前需要先整理。'),
      run: show({ nodes: ['concat'], wires: ['r2'], title: 'Concat', shape: '[B, 8, T, 64] → [B, T, 8, 64] → [B, T, 512]' }) },
    { t: L('最后一个 Linear（W^O）'), lines: 'return self.linears[-1](x)', dur: 3200,
      d: L('第 4 个 <code>Linear(512, 512)</code> 就是公式中的 W<sup>O</sup>，把各个头的结果混合起来：<code>MultiHead(Q,K,V) = Concat(head₁…head_h)·W<sup>O</sup></code>，其中 <code>headᵢ = Attention(QWᵢ<sup>Q</sup>, KWᵢ<sup>K</sup>, VWᵢ<sup>V</sup>)</code>。多个头让模型能在不同位置、不同表示子空间里同时关注信息；单头时这些信息会被平均掉。'),
      run: show({ nodes: ['linout'], wires: ['r3', 'r4'], title: 'linears[-1](x)', shape: '[B, T, 512]' }) },
    { t: L('从 MHA 到 MiniMind 的 GQA'), lines: ['self.linears = clones(nn.Linear(d_model, d_model), 4)'], dur: 5200,
      d: L('MiniMind 的 <code>Attention</code> 与上面的 <code>MultiHeadedAttention</code> 骨架相同（投影 → 拆头 → 缩放点积 → 拼接 → 输出投影），区别在于：① 4 个线性层不再一样大——Q 投影到 8 个头，K、V 只投影到 4 个头，用 <code>repeat_kv</code> 复用（GQA）；② 线性层没有偏置；③ 拆头后对 q、k 做 QK-Norm 和 RoPE；④ 训练时用 <code>F.scaled_dot_product_attention</code>（Flash Attention）一次完成左图的全部步骤。'),
      run(ctx) {
        show({ nodes: ['linq', 'link', 'linv', 'sdpa'], title: 'MHA → GQA', body: L('红色标注 = minimind-3 中的变化。本章后面的动画 A 会逐步演示 GQA 的投影与 repeat_kv。') })();
        svg.querySelectorAll('.tag').forEach((t, i) => ctx.later(200 + i * 250, () => t.classList.add('show')));
      } },
  ];

  return Stepper({
    title: L('论文 Figure 2：缩放点积注意力 & 多头注意力'), code, codeTitle: L('the_annotated_transformer.py（harvardnlp，MIT License）'), stack: true,
    init(stage) {
      svg.querySelectorAll('.on').forEach(e => e.classList.remove('on'));
      svg.querySelectorAll('.tag').forEach(e => e.classList.remove('show'));
      side = h('div', { class: 'arch-side' }, h('div', { class: 'dc' }, h('div', { class: 'dc-t' }, 'Attention Is All You Need · Figure 2'), h('div', { class: 'dc-b' }, L('左：一个头内部的缩放点积注意力；右：多头注意力，中间的方框展开就是左图。播放动画，下方代码同步高亮。'))));
      stage.append(h('div', { class: 'row-flex arch', style: { alignItems: 'flex-start', gap: '24px', flexWrap: 'wrap' } }, h('div', { style: { flex: '0 1 680px' } }, svg), side));
    },
    steps,
  });
}

/* 互动：为什么要除以 √d_k */
function buildScaleDemo() {
  const st = { dk: 64, seed: 1 };
  const N = 6;
  const keys = Array.from({ length: N }, (_, i) => `k${i + 1}`);
  const rawChart = barChart(keys), scaledChart = barChart(keys);
  const info = h('div', { class: 'lbl', style: { marginTop: '8px', fontSize: '13.5px' } });
  const out = h('output', null, '');
  function update() {
    const r = rng(st.seed * 7919 + st.dk);
    const q = Array.from({ length: st.dk }, () => randn(r));
    const ks = Array.from({ length: N }, () => Array.from({ length: st.dk }, () => randn(r)));
    const s = ks.map(k => M.dot(q, k));
    const pRaw = M.softmax(s), pScaled = M.softmax(s.map(v => v / Math.sqrt(st.dk)));
    rawChart.set(pRaw, { max: 1, fmt: v => (v * 100).toFixed(1) + '%' });
    scaledChart.set(pScaled, { max: 1, fmt: v => (v * 100).toFixed(1) + '%' });
    const std = Math.sqrt(s.reduce((a, v) => a + v * v, 0) / N);
    out.textContent = st.dk;
    info.innerHTML = L`点积 q·k 的标准差 ≈ <b>${std.toFixed(1)}</b>（理论值 √d_k = ${Math.sqrt(st.dk).toFixed(1)}）。不缩放时最大概率 <b>${(Math.max(...pRaw) * 100).toFixed(1)}%</b>，缩放后 <b>${(Math.max(...pScaled) * 100).toFixed(1)}%</b>。`;
  }
  const dks = [1, 4, 16, 64, 256, 1024];
  const slider = h('input', { type: 'range', min: 0, max: dks.length - 1, step: 1, value: 3, oninput: (e) => { st.dk = dks[+e.target.value]; update(); } });
  const el = h('div', { class: 'panel' },
    h('div', { class: 'panel-h' }, h('span', { class: 'anim-badge' }, L('互动')), L('为什么要除以 √d_k？')),
    P(L('随机生成一个 query 和 6 个 key（每维都服从标准正态分布），比较 softmax(q·k) 与 softmax(q·k / √d_k)。把 d_k 往大拖：不缩放时分布迅速变成“一个 100%、其余 0%”，梯度几乎消失。')),
    h('div', { class: 'row-flex', style: { gap: '10px' } },
      h('label', { class: 'slider', style: { flex: 1 } }, h('span', { style: { width: '50px' } }, 'd_k'), slider, out),
      h('button', { class: 'btn', onclick: () => { st.seed++; update(); } }, L('🎲 重新采样'))),
    h('div', { class: 'vs', style: { marginTop: '10px' } },
      h('div', null, h('div', { class: 'blk-t' }, L('softmax(q·k)  不缩放')), rawChart),
      h('div', null, h('div', { class: 'blk-t' }, L('softmax(q·k / √d_k)  缩放')), scaledChart)),
    info);
  update();
  return el;
}
