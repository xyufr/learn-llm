'use strict';
/* 第 3.1 章：GQA 分组查询注意力 + RoPE */
chapter({
  id: 'gqa', num: '03.1', title: L('GQA 分组查询注意力'), en: 'Grouped-Query Attention · RoPE · Causal Mask', color: '#d3e9c6', short: 'GQA', sub: true,
  group: L('数据流'),
  lead: L('注意力是 token 之间交换信息的唯一途径。每个 token 产生三个向量：<b>Query</b>（我在找什么）、<b>Key</b>（我能提供什么）、<b>Value</b>（我的内容）。用 Q 与所有 K 的点积衡量相关性，再按相关性加权求和 V。<b>GQA</b> 让多个 Query 头共享同一组 K/V 头，在几乎不损失效果的前提下，大幅减小推理时的 KV Cache。'),
  render() {
    const root = h('div');
    root.append(sec(L('从多头注意力说起（The Annotated Transformer）'),
      P(L('GQA 是在标准<b>多头注意力（MHA）</b>上的一个小改动。先用论文 <i>Attention Is All You Need</i> 的 Figure 2（本站重新绘制）和 The Annotated Transformer 的实现，把注意力的每一步走一遍：')),
      h('div', { class: 'formula' }, 'Attention(Q, K, V) = softmax( QKᵀ / √d_k ) V'),
      h('div', { class: 'formula' }, L('MultiHead(Q, K, V) = Concat(head₁, …, head_h) Wᴼ，  headᵢ = Attention(QWᵢᑫ, KWᵢᴷ, VWᵢⱽ)'))));
    root.append(buildMHA(), buildScaleDemo());
    root.append(sec(L('注意力的三种用法'), h('div', { class: 'grid2' },
      h('div', { class: 'card' }, h('h4', null, L('编码器自注意力')), P(L('Q、K、V 都来自上一层编码器输出，每个位置可以看到全部位置。'))),
      h('div', { class: 'card' }, h('h4', null, L('解码器 Masked 自注意力')), P(L('同样 Q=K=V，但用掩码禁止看到后面的位置，保持自回归。<b>MiniMind 只用这一种。</b>'))),
      h('div', { class: 'card' }, h('h4', null, L('编码器-解码器注意力')), P(L('Q 来自解码器，K、V 来自编码器的输出，让解码器每个位置都能看遍输入序列（见第 03 章）。')))),
      P(L('下面回到 MiniMind：看 GQA 如何减少 K、V 的头数，以及 RoPE 与因果注意力的具体计算。'))));
    const X = LAYER.N1, T = X.length, D = DEMO.D;
    const NH = 4, NKV = 2, HD = 2, REP = NH / NKV;
    const r = rng(31);
    const Wq = randMat(r, D, NH * HD, 0.6), Wk = randMat(r, D, NKV * HD, 0.6), Wv = randMat(r, D, NKV * HD, 0.6);
    const Q0 = M.matmul(X, Wq), K0 = M.matmul(X, Wk), V = M.matmul(X, Wv);
    const headNorm = (A) => A.map(row => row.flatMap((_, j) => (j % HD ? [] : M.rmsnorm(row.slice(j, j + HD)))));   // QK-Norm：每个头单独 RMSNorm
    const Q = headNorm(Q0).map(r => r.map(round2)), K = headNorm(K0).map(r => r.map(round2));
    const Krep = K.map(row => Array.from({ length: NH * HD }, (_, j) => row[Math.floor(j / HD / REP) * HD + (j % HD)]));
    const Vrep = V.map(row => Array.from({ length: NH * HD }, (_, j) => row[Math.floor(j / HD / REP) * HD + (j % HD)]));
    const GC = ['#5e9e4a', '#d9822b'];
    const headLabels = (n, prefix, grp) => Array.from({ length: n * HD }, (_, j) => `${prefix}${Math.floor(j / HD)}`);
    const colorLabels = (m, groupOf) => m.querySelectorAll('.lab.col').forEach((l, j) => { l.style.color = '#fff'; l.style.background = GC[groupOf(j)]; l.style.borderRadius = '4px'; l.style.opacity = (Math.floor(j / HD) % 2 ? .75 : 1); });

    const code = `
class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads            # Q 头数：8
        self.n_local_kv_heads = self.num_key_value_heads           # KV 头数：4
        self.n_rep = self.n_local_heads // self.n_local_kv_heads   # 每个 KV 头被 2 个 Q 头共享
        self.head_dim = config.head_dim                            # 768 / 8 = 96
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)   # QK-Norm（Qwen3 同款）
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)                  # 每个头单独做 RMSNorm
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)            # RoPE
        if past_key_value is not None:                             # KV Cache（第 08 章）
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        if self.flash and (seq_len > 1) and (past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1)):
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:                                                      # 与 flash 分支数学上等价的手写版本
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)
            if self.is_causal: scores[:, :, :, -seq_len:] += torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
            if attention_mask is not None: scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores, dim=-1).type_as(xq)) @ xv
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)  # 拼接所有头
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))`;

    /* ---------------- 动画 A：投影与分组 ---------------- */
    {
      let mX, mQ, mK, mV, mKr, mVr, info;
      const fill = (ctx, m, V, ms = 22) => { const cells = []; V.forEach((row, i) => row.forEach((v, j) => cells.push([i, j, v]))); ctx.each(cells, ms, ([i, j, v]) => { m.set(i, j, v); }); };
      const steps = [
        { t: L('输入 x（已经过 RMSNorm）'), lines: 'bsz, seq_len, _ = x.shape', d: L`4 个 token，每个 ${D} 维。为了便于观察，这里设定 <b>${NH} 个 Q 头、${NKV} 个 KV 头、每头 ${HD} 维</b>（minimind-3 中为 8 个 Q 头、4 个 KV 头、每头 96 维，Q/KV 之比同样是 2:1）。`,
          run: (c) => mX.querySelectorAll('.cell').forEach(e => pulse(e)) },
        { t: 'Q = x · Wq', lines: 'xq, xk, xv = self.q_proj(x)', d: L`Query 投影：<code>[4, ${D}] × [${D}, ${NH}×${HD}]</code> → <code>[4, ${NH * HD}]</code>。每 ${HD} 列属于一个头。`,
          run: (c) => fill(c, mQ, Q0) },
        { t: L('K = x · Wk，V = x · Wv（只有 2 个头）'), lines: 'xq, xk, xv = self.q_proj(x)', d: L`K/V 只投影到 <b>${NKV} 个头</b>，矩阵只有 Q 的一半宽：<code>[4, ${NKV * HD}]</code>。这就是 GQA 省参数、省显存的来源。`,
          run: (c) => { fill(c, mK, K0, 30); fill(c, mV, V, 30); } },
        { t: L('.view()：按头切分'), lines: ['xq = xq.view(', 'xk = xk.view(', 'xv = xv.view('], d: L`<code>view</code> 不移动数据，只是把最后一维看成 <code>[头数, head_dim]</code>。颜色表示分组：<span style="color:${GC[0]}">■ 组 0</span> 的 Q 头 0、1 共享 KV 头 0，<span style="color:${GC[1]}">■ 组 1</span> 的 Q 头 2、3 共享 KV 头 1。`,
          run: (c) => { colorLabels(mQ, j => Math.floor(j / HD / REP)); colorLabels(mK, j => Math.floor(j / HD)); colorLabels(mV, j => Math.floor(j / HD)); } },
        { t: L('QK-Norm：每个头的 q、k 再做一次 RMSNorm'), lines: ['xq, xk = self.q_norm(xq)', 'self.q_norm = RMSNorm', 'self.k_norm = RMSNorm'], dur: 3200,
          d: L`minimind-3 与 Qwen3 一样，在 RoPE 之前对<b>每个头</b>的 q、k 向量（head_dim 维）单独做 RMSNorm。这样 q·k 的数值范围被控制住，注意力 logits 不会因为某些维度过大而爆炸，训练更稳定。V 不做归一化。`,
          run: (c) => { mQ.setAll(Q); mK.setAll(K); [mQ, mK].forEach(m => m.querySelectorAll('.cell').forEach(e => pulse(e))); } },
        { t: L('RoPE：给 Q、K 注入位置'), lines: 'xq, xk = apply_rotary_pos_emb', d: L('Q 和 K 按 token 所在位置旋转一个角度（V 不旋转）。旋转后两者的点积只依赖<b>相对位置</b>，下方的动画专门演示它。') },
        { t: L('repeat_kv：把 KV 头复制给每个 Q 头'), lines: ['repeat_kv(xk, self.n_rep)', '.expand(bs, slen'], dur: 3200,
          d: L`计算注意力前，把每个 KV 头复制 ${REP} 份，使其与 Q 的头数对齐。<code>expand</code> 不真正复制内存，因此 <b>KV Cache 中只需要存 ${NKV} 个头</b>。`,
          run(ctx) {
            mKr.parentElement.parentElement.classList.remove('hidden');
            for (let j = 0; j < NH * HD; j++) {
              const src = Math.floor(j / HD / REP) * HD + (j % HD);
              ctx.later(200 + j * 160, () => {
                fly(ctx, mK.cell(0, src), mKr.cell(0, j), { html: '', bg: GC[Math.floor(src / HD)], dur: 500 });
                fly(ctx, mV.cell(0, src), mVr.cell(0, j), { html: '', bg: GC[Math.floor(src / HD)], dur: 500 });
              });
              ctx.later(700 + j * 160, () => { for (let i = 0; i < T; i++) { mKr.set(i, j, Krep[i][j]); mVr.set(i, j, Vrep[i][j]); } });
            }
            ctx.later(200 + NH * HD * 160 + 600, () => { colorLabels(mKr, j => Math.floor(j / HD / REP)); colorLabels(mVr, j => Math.floor(j / HD / REP)); });
          } },
        { t: L('省了多少？'), lines: 'self.n_rep = self.n_local_heads', dur: 3200,
          d: L`minimind-3 有 8 个 Q 头、4 个 KV 头：K/V 投影参数和 KV Cache 都只有标准多头注意力（MHA）的 <b>1/2</b>（历史版本 minimind2 用 2 个 KV 头，是 1/4）。MHA（每个 Q 头独占 KV）和 MQA（所有 Q 头共享 1 个 KV）是 GQA 的两个极端。`,
          run() { info.classList.remove('hidden'); } },
      ];
      root.append(Stepper({
        title: L('动画 A · Q/K/V 投影与 KV 头分组'), code, codeTitle: L('Attention（MiniMind 源码）'),
        init(stage) {
          mX = matEl(X, { cls: 'sm', rowLabels: DEMO.labels, max: 2 });
          mQ = matEl(empty(T, NH * HD), { cls: 'sm', colLabels: headLabels(NH, 'q'), max: 2.5 });
          mK = matEl(empty(T, NKV * HD), { cls: 'sm', colLabels: headLabels(NKV, 'kv'), max: 2.5 });
          mV = matEl(empty(T, NKV * HD), { cls: 'sm', colLabels: headLabels(NKV, 'kv'), max: 2.5 });
          mKr = matEl(empty(T, NH * HD), { cls: 'sm', colLabels: headLabels(NH, 'q'), max: 2.5 });
          mVr = matEl(empty(T, NH * HD), { cls: 'sm', colLabels: headLabels(NH, 'q'), max: 2.5 });
          info = h('div', { class: 'grid2 reveal hidden', style: { marginTop: '10px' } },
            [['MHA', L('8 Q 头 / 8 KV 头'), '1×'], ['GQA (minimind-3)', L('8 Q 头 / 4 KV 头'), '1/2'], ['MQA', L('8 Q 头 / 1 KV 头'), '1/8']].map(([a, b, c]) =>
              h('div', { class: 'card', style: { padding: '8px 12px' } }, h('b', null, a), h('div', { class: 'lbl' }, b), h('div', null, L('KV Cache：'), h('b', null, c)))));
          stage.append(
            h('div', { class: 'row-flex', style: { alignItems: 'flex-start' } },
              block('x', mX, '[T, D]'), h('div', { class: 'op' }, '→'),
              block('Q', mQ, `[T, ${NH}×${HD}]`), block('K', mK, `[T, ${NKV}×${HD}]`), block('V', mV, `[T, ${NKV}×${HD}]`)),
            h('div', { class: 'row-flex reveal hidden', style: { marginTop: '16px', alignItems: 'flex-start' } },
              block('repeat_kv(K)', mKr, `[T, ${NH}×${HD}]`), block('repeat_kv(V)', mVr, `[T, ${NH}×${HD}]`)),
            info);
        },
        steps,
      }));
    }

    /* ---------------- 动画 B：RoPE ---------------- */
    root.append(sec(L('RoPE：用“旋转”表示位置'),
      P(L('注意力本身对顺序不敏感：把 token 打乱，每个 token 得到的加权和不变。RoPE（Rotary Position Embedding）把 Q、K 的每两维看成一个二维平面上的向量，<b>位置 m 的向量旋转 m·θ 角</b>。由于旋转不改变长度，而两个旋转后向量的夹角只与位置差 m−n 有关，所以 <code>q·k</code> 天然编码了<b>相对位置</b>。'))));
    {
      const theta = 0.55;
      const q0 = [1.0, 0.35], k0 = [0.8, -0.55];
      const rot = ([x, y], a) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
      const svgNS = 'http://www.w3.org/2000/svg';
      const S = (tag, a = {}, txt) => { const e = document.createElementNS(svgNS, tag); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; return e; };
      const C = 150, R = 110;
      let svg, layer, readout;
      const arrow = (v, color, label, dashed) => {
        const [x, y] = [C + v[0] * R, C - v[1] * R];
        const g = S('g', { class: 'fadein' });
        g.append(S('line', { x1: C, y1: C, x2: x, y2: y, stroke: color, 'stroke-width': 3, 'stroke-dasharray': dashed ? '5 4' : '', 'marker-end': `url(#ah-${color.slice(1)})` }));
        g.append(S('text', { x: C + v[0] * (R + 22), y: C - v[1] * (R + 22) + 4, 'text-anchor': 'middle', style: `font: 600 12px var(--mono); fill:${color}` }, label));
        layer.append(g);
      };
      const dotp = (a, b) => a[0] * b[0] + a[1] * b[1];
      const steps = [
        { t: L('位置 0：不旋转'), lines: 'q_embed = ((q * cos', d: L`取 Q 的某两维 <code>q = (${q0.join(', ')})</code>。位置 0 的旋转角为 0。`,
          run() { layer.innerHTML = ''; arrow(q0, '#2f7a2c', 'q@0'); } },
        ...[1, 2, 3].map(m => ({ t: L`位置 ${m}：旋转 ${m}θ`, lines: ['freqs = torch.outer(t, freqs)', 'q_embed = ((q * cos'],
          d: L`同一个 q 出现在位置 ${m} 时，被旋转 ${m}×θ = ${(m * theta).toFixed(2)} 弧度。不同位置的“同一个词”方向不同，模型由此区分顺序。`,
          run() { arrow(rot(q0, m * theta), '#2f7a2c', `q@${m}`, true); } })),
        { t: L('相对位置：q@3 · k@1'), lines: 'k_embed = ((k * cos', dur: 3200,
          d: (() => { const a = dotp(rot(q0, 3 * theta), rot(k0, 1 * theta)); return L`再取一个 k，放在位置 1。q@3 与 k@1 的点积 = <b>${a.toFixed(3)}</b>。`; })(),
          run() { layer.innerHTML = ''; arrow(rot(q0, 3 * theta), '#2f7a2c', 'q@3'); arrow(rot(k0, theta), '#d9822b', 'k@1'); readout.textContent = `q@3 · k@1 = ${dotp(rot(q0, 3 * theta), rot(k0, theta)).toFixed(3)}`; } },
        { t: L('整体平移：q@5 · k@3'), lines: 'k_embed = ((k * cos', dur: 3600,
          d: (() => { const a = dotp(rot(q0, 5 * theta), rot(k0, 3 * theta)); return L`把两者都往后移 2 个位置：q@5 · k@3 = <b>${a.toFixed(3)}</b>，<b>完全相同</b>！点积只取决于位置差 5−3 = 3−1 = 2。这就是 RoPE 的核心性质。`; })(),
          run() { layer.innerHTML = ''; arrow(rot(q0, 5 * theta), '#2f7a2c', 'q@5'); arrow(rot(k0, 3 * theta), '#d9822b', 'k@3'); readout.textContent = L`q@5 · k@3 = ${dotp(rot(q0, 5 * theta), rot(k0, 3 * theta)).toFixed(3)}  （与上一步相同）`; } },
      ];
      root.append(Stepper({
        title: L('动画 B · RoPE 旋转位置编码（二维切片）'),
        code: `
def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # 每两维一个频率：θ_i = rope_base^(-2i/dim)，低维转得快、高维转得慢
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0
    if rope_scaling is not None:          # YaRN：推理时免训练外推到更长上下文（此处略）
        ...
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()                  # [end, dim/2]：位置 m 的角度 m·θ_i
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor
    return freqs_cos, freqs_sin

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    def rotate_half(x): return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    # 二维旋转：(x, y) -> (x·cos − y·sin, y·cos + x·sin)
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed`, codeTitle: L('model_minimind.py · RoPE（MiniMind 源码）'),
        init(stage) {
          svg = S('svg', { viewBox: '0 0 300 300', width: 300, height: 300, style: 'flex:none' });
          const defs = S('defs');
          ['2f7a2c', 'd9822b'].forEach(c => {
            const m = S('marker', { id: 'ah-' + c, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' });
            m.append(S('path', { d: 'M0 0 L10 5 L0 10 z', fill: '#' + c })); defs.append(m);
          });
          svg.append(defs,
            S('circle', { cx: C, cy: C, r: R, fill: 'none', stroke: '#e0dacd', 'stroke-dasharray': '3 4' }),
            S('line', { x1: 20, y1: C, x2: 280, y2: C, stroke: '#e0dacd' }), S('line', { x1: C, y1: 20, x2: C, y2: 280, stroke: '#e0dacd' }));
          layer = S('g'); svg.append(layer);
          readout = h('div', { class: 'big-num', style: { fontSize: '18px', marginTop: '10px' } }, '');
          stage.append(h('div', { class: 'row-flex', style: { gap: '28px', flexWrap: 'nowrap' } }, svg,
            h('div', null, h('div', { class: 'formula', style: { fontSize: '15px' } }, 'RoPE(x, m) = R(m·θ) · x'), P(L('<span class="lbl">θ 取 0.55 弧度仅为演示；实际每两维的频率不同，MiniMind 的 rope_theta = 1e6，max_position_embeddings = 32768，推理时可开启 YaRN 外推。</span>')), readout)));
        },
        steps,
      }));
    }

    /* ---------------- 动画 C：单头注意力 ---------------- */
    root.append(sec(L('注意力的核心计算'), P(L('现在看 <b>Q 头 0</b>（它使用 KV 头 0）的完整计算过程（已做 QK-Norm，为了看清数字省略了 RoPE）。训练时 MiniMind 走 <code>F.scaled_dot_product_attention</code>（Flash Attention）分支，它与下面的手写分支数学上完全等价，只是更快、更省显存。公式只有一行：')),
      h('div', { class: 'formula' }, 'Attention(Q, K, V) = softmax( QKᵀ / √d + mask ) · V')));
    {
      const Qh = M.cols(Q, 0, HD), Kh = M.cols(K, 0, HD), Vh = M.cols(V, 0, HD);
      const raw = M.matmul(Qh, M.T(Kh));
      const scaled = raw.map(r => r.map(x => x / Math.sqrt(HD)));
      const masked = scaled.map((r, i) => r.map((x, j) => (j > i ? -Infinity : x)));
      const Pm = masked.map(M.softmax);
      const O = M.matmul(Pm, Vh);
      // 所有头的输出
      const Oall = Array.from({ length: T }, () => []);
      for (let hh = 0; hh < NH; hh++) {
        const g = Math.floor(hh / REP);
        const q = M.cols(Q, hh * HD, hh * HD + HD), k = M.cols(K, g * HD, g * HD + HD), v = M.cols(V, g * HD, g * HD + HD);
        const p = M.matmul(q, M.T(k)).map((r, i) => M.softmax(r.map((x, j) => (j > i ? -Infinity : x / Math.sqrt(HD)))));
        M.matmul(p, v).forEach((r, i) => Oall[i].push(...r));
      }
      let mQ, mKT, mV, mS, mP, mO, mOall;
      const LB = DEMO.labels;
      const clearHot = () => [mQ, mKT, mV, mS, mP, mO].forEach(m => m.querySelectorAll('.hot').forEach(e => e.classList.remove('hot')));
      const steps = [
        { t: L('取出头 0 的 Q、K、V'), lines: 'xq, xk, xv = (xq.transpose(1, 2)', d: L`Q₀ 是 Q 的第 0、1 列；它属于组 0，所以使用 KV 头 0。每个都是 <code>[4, ${HD}]</code>。K 画成转置的形式 Kᵀ，方便看矩阵乘法。`,
          run: (c) => [mQ, mKT, mV].forEach(m => m.querySelectorAll('.cell').forEach(e => pulse(e))) },
        { t: L('打分：S = Q · Kᵀ'), lines: 'scores = (xq @ xk.transpose', dur: 3400,
          d: L('第 i 行第 j 列 = token i 的 query 与 token j 的 key 的点积，表示“i 对 j 有多感兴趣”。'),
          run(ctx) {
            const cells = []; for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) cells.push([i, j]);
            ctx.each(cells, 170, ([i, j]) => {
              clearHot();
              mQ.row(i).forEach(e => e.classList.add('hot')); mKT.col(j).forEach(e => e.classList.add('hot'));
              mS.set(i, j, raw[i][j]); mS.cell(i, j).classList.add('hot');
            });
            ctx.later(cells.length * 170 + 100, clearHot);
          } },
        { t: L('缩放：除以 √d'), lines: 'scores = (xq @ xk.transpose', d: L`除以 √${HD}。维度越高，点积的方差越大，softmax 会变得极端（接近 one-hot），梯度几乎消失。缩放把方差拉回到 1 附近。`,
          run: (c) => { mS.setAll(scaled); mS.querySelectorAll('.cell').forEach(e => pulse(e)); } },
        { t: L('因果掩码：遮住未来'), lines: 'if self.is_causal: scores', dur: 3000,
          d: L('语言模型是从左到右生成的：预测第 i 个位置的下一个词时，不能偷看 i 之后的 token。把上三角加上 −∞，softmax 之后它们的权重就是 0。'),
          run(ctx) { const cells = []; for (let i = 0; i < T; i++) for (let j = i + 1; j < T; j++) cells.push([i, j]); ctx.each(cells, 160, ([i, j]) => { mS.set(i, j, -Infinity); pulse(mS.cell(i, j)); }); } },
        { t: L('softmax：每一行变成概率'), lines: 'output = self.attn_dropout(F.softmax', dur: 3200,
          d: L('对每一行做 softmax，得到注意力权重 P：每行非负、和为 1。第 0 行只能看自己，所以权重是 1.00。'),
          run(ctx) { ctx.each([0, 1, 2, 3], 350, i => { Pm[i].forEach((v, j) => mP.set(i, j, v)); mP.row(i).forEach(e => pulse(e)); mS.querySelectorAll(`.lab.row[data-r="${i}"]`).forEach(e => pulse(e)); }); } },
        { t: L('加权求和：O = P · V'), lines: 'output = self.attn_dropout(F.softmax', dur: 3400,
          d: L('每个 token 的输出 = 用自己那一行的权重对所有（可见的）V 加权求和。信息就这样从别的 token 流到了当前 token。'),
          run(ctx) {
            ctx.each([0, 1, 2, 3], 450, i => {
              clearHot(); mP.row(i).forEach(e => e.classList.add('hot'));
              O[i].forEach((v, j) => mO.set(i, j, v)); mO.row(i).forEach(e => e.classList.add('hot'));
            });
            ctx.later(4 * 450 + 200, clearHot);
          } },
        { t: L('拼接所有头 + o_proj'), lines: ['output = output.transpose(1, 2).reshape', 'output = self.resid_dropout(self.o_proj(output))'], dur: 3400,
          d: L`4 个头各自独立地做同样的计算（各自关注不同的模式），输出拼接回 <code>[4, ${NH * HD}]</code>，再经过 <code>o_proj</code> 线性层混合各头信息，回到 <code>[4, ${D}]</code>。`,
          run(ctx) { mOall.parentElement.parentElement.classList.remove('hidden'); for (let hh = 0; hh < NH; hh++) ctx.later(hh * 300, () => { for (let i = 0; i < T; i++) for (let j = 0; j < HD; j++) mOall.set(i, hh * HD + j, Oall[i][hh * HD + j]); }); } },
      ];
      root.append(Stepper({
        title: L('动画 C · 单个注意力头的完整计算'), code, codeTitle: L('Attention（MiniMind 源码）'),
        init(stage) {
          mQ = matEl(Qh, { cls: 'sm', rowLabels: LB, max: 2.5 });
          mKT = matEl(M.T(Kh), { cls: 'sm', colLabels: LB, max: 2.5 });
          mV = matEl(Vh, { cls: 'sm', max: 2.5 });
          mS = matEl(empty(T, T), { cls: 'sm', rowLabels: LB, colLabels: LB, max: 2 });
          mP = matEl(empty(T, T), { cls: 'sm', rowLabels: LB, colLabels: LB, max: 1 });
          mO = matEl(empty(T, HD), { cls: 'sm', max: 2 });
          mOall = matEl(empty(T, NH * HD), { cls: 'sm', rowLabels: LB, colLabels: headLabels(NH, 'h'), max: 2 });
          stage.append(
            h('div', { class: 'row-flex', style: { alignItems: 'flex-start' } },
              block('Q₀', mQ, '[T, hd]'), h('div', { class: 'op' }, '·'), block('K₀ᵀ', mKT, '[hd, T]'), h('div', { class: 'op' }, '='), block('S', mS, '[T, T]')),
            h('div', { class: 'row-flex', style: { alignItems: 'flex-start', marginTop: '14px' } },
              block('P = softmax(S)', mP, '[T, T]'), h('div', { class: 'op' }, '·'), block('V₀', mV, '[T, hd]'), h('div', { class: 'op' }, '='), block('O₀', mO, '[T, hd]')),
            h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, block('concat(O₀…O₃)', mOall, `[T, ${NH}×${HD}]`)));
        },
        steps,
      }));
    }

    root.append(sec(L('小结'),
      h('ul', null,
        h('li', { html: L('<b>Q·Kᵀ</b> 决定“看谁”，<b>V</b> 决定“拿什么”。注意力是 token 之间唯一的信息通道。') }),
        h('li', { html: L('<b>多头</b>：每个头用不同的投影，学习不同的关注模式（语法、指代、相邻词……）。') }),
        h('li', { html: L('<b>GQA</b>：多个 Q 头共享一组 K/V，KV Cache 缩小为 n_kv / n_heads（minimind-3：4/8）。') }),
        h('li', { html: L('<b>QK-Norm</b>：对每个头的 q、k 做 RMSNorm，稳定注意力 logits 的数值范围。') }),
        h('li', { html: L('<b>RoPE</b>：旋转 Q/K 注入位置，点积只依赖相对位置，外推性好。') }),
        h('li', { html: L('<b>因果掩码</b>：保证训练时每个位置都只能看到过去，从而可以一次性并行训练所有位置的“预测下一个词”。') }))));
    return root;
  },
});
