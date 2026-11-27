'use strict';
/* 第 3.2 章：MoE-FFN 混合专家 */
chapter({
  id: 'moe', num: '03.2', title: L('MoE-FFN 混合专家'), en: 'N Experts, Active M — Router · Top-M · Weighted Sum', color: '#c9dcf2', short: 'MoE-FFN', sub: true,
  group: L('数据流'),
  lead: L('前馈网络（FFN）占了 Transformer 大部分参数。<b>混合专家（Mixture of Experts）</b>把一个 FFN 换成 <b>N 个结构相同的 FFN（专家）</b>，再用一个 <b>Router（路由器）</b> 为每个 token 只挑选其中 <b>M 个</b>来计算，按权重加权求和。总参数变大（知识容量更多），但每个 token 的计算量几乎不变。<b>minimind-3-moe</b> 默认 N = 4、M = 1（top-1 路由），与 Qwen3-MoE 一样<b>去掉了共享专家</b>：总参数 198M，每个 token 只激活约 64M。'),
  render() {
    const root = h('div');
    const X = LAYER.N2, T = X.length, D = DEMO.D, LB = DEMO.labels;
    const NE = 4, HID = 6;
    const r = rng(77);
    const Wg = randMat(r, NE, D, 0.9);
    const experts = Array.from({ length: NE }, () => ({ g: randMat(r, D, HID, 0.5), u: randMat(r, D, HID, 0.5), d: randMat(r, HID, D, 0.45) }));
    const ffn = (e, x) => { const g = M.matmul([x], e.g)[0], u = M.matmul([x], e.u)[0]; return M.matmul([g.map((v, i) => M.silu(v) * u[i])], e.d)[0]; };
    const logits = M.matmul(X, M.T(Wg));
    const scores = logits.map(M.softmax);
    const EO = X.map(x => experts.map(e => ffn(e, x)));
    const EL = Array.from({ length: NE }, (_, i) => `E-${i + 1}`);

    const code = `
class FeedForward(nn.Module):                        # 一个专家 = 一个 SwiGLU FFN
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size   # ⌈768·π/64⌉·64 = 2432
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]                          # silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)   # Router
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)                                  # [N = B*T, D]
        scores = F.softmax(self.gate(x_flat), dim=-1)                    # [N, E]
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0   # k=1: 前向恒为 1.0，梯度直通 (straight-through)
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):                        # 按专家分发
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()         # 选了专家 i 的 token
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
            elif self.training:
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())  # 让没被选中的专家也留在计算图里
        if self.training and self.config.router_aux_loss_coef > 0:       # 负载均衡辅助损失
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        return y.view(batch_size, seq_len, hidden_dim)`;

    const holder = h('div');
    function build(TOPM) {
      LLM.active = LLM.active.filter(d => { if (holder.contains(d)) { d.destroy(); return false; } return true; });
      holder.innerHTML = '';
      const top = scores.map(s => s.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, TOPM));
      const W = top.map(t => (TOPM === 1 ? [[1.0, t[0][1]]] : (() => { const s = t.reduce((a, b) => a + b[0], 0); return t.map(([v, i]) => [v / s, i]); })()));
      const Wfull = W.map(t => { const row = Array(NE).fill(null); t.forEach(([v, i]) => (row[i] = v)); return row; });
      const Y = X.map((x, i) => Array.from({ length: D }, (_, j) => W[i].reduce((s, [w, e]) => s + w * EO[i][e][j], 0)));
      const load = Array(NE).fill(0); W.forEach(t => t.forEach(([, e]) => load[e]++));
      let mX, mLog, mSc, mW, boxes, mY;
      const steps = [
        { t: L('输入：4 个 token'), lines: 'x_flat = x.view(-1, hidden_dim)', d: L('MoE 是<b>逐 token</b> 的：先把 <code>[B, T, D]</code> 摊平成 <code>[N, D]</code>，每个 token 独立决定去哪个专家。'),
          run: () => mX.querySelectorAll('.lab.row').forEach(e => pulse(e)) },
        { t: L('Router 打分'), lines: ['self.gate = nn.Linear', 'scores = F.softmax(self.gate(x_flat)'], d: L`Router 就是一个 <code>${D} → ${NE}</code> 的线性层（<code>self.gate</code>）：每个 token 对每个专家得到一个分数。`,
          run(ctx) { const cells = []; logits.forEach((row, i) => row.forEach((v, j) => cells.push([i, j, v]))); ctx.each(cells, 60, ([i, j, v]) => mLog.set(i, j, v)); } },
        { t: L('softmax → 专家概率'), lines: 'scores = F.softmax(self.gate(x_flat)', d: L('每行做 softmax，得到该 token 分配给每个专家的概率。'),
          run(ctx) { ctx.each([0, 1, 2, 3], 220, i => { scores[i].forEach((v, j) => mSc.set(i, j, v)); mSc.row(i).forEach(e => pulse(e)); }); } },
        { t: L`Top-${TOPM}：每个 token 只选 ${TOPM} 个专家`, lines: 'torch.topk(scores, k=self.config.num_experts_per_tok', d: L`图中的 “Top M”：每行保留概率最高的 ${TOPM} 个专家，其余专家对这个 token 来说<b>完全不计算</b>。`,
          run() { scores.forEach((row, i) => row.forEach((_, j) => { const sel = W[i].some(([, e]) => e === j); mSc.cell(i, j).classList.toggle('hot', sel); mSc.cell(i, j).classList.toggle('dim', !sel); })); } },
        TOPM > 1
          ? { t: L('权重归一化'), lines: 'topk_weight = topk_weight / (topk_weight.sum', d: L`<code>norm_topk_prob=True</code>：把选中的 ${TOPM} 个概率重新归一化，使它们和为 1，得到图中的 <span class="w-badge">Weight</span>。`,
            run(ctx) { ctx.each([0, 1, 2, 3], 200, i => { Wfull[i].forEach((v, j) => mW.set(i, j, v)); mW.row(i).forEach(e => pulse(e)); }); } }
          : { t: L('Top-1 的权重：前向恒为 1.0'), lines: ['top1 = torch.topk(F.softmax', 'topk_weight = top1 - top1.detach() + 1.0'], dur: 3800,
            d: L('只选 1 个专家时，归一化后的权重永远是 1，Router 就收不到梯度了。MiniMind 用了一个 <b>straight-through</b> 技巧：<code>top1 − top1.detach() + 1.0</code> 前向值恰好是 1.0，反向时梯度却能流回 top1 概率，Router 依然可以学习。'),
            run(ctx) { ctx.each([0, 1, 2, 3], 200, i => { Wfull[i].forEach((v, j) => mW.set(i, j, v)); mW.row(i).forEach(e => pulse(e)); }); } },
        { t: L('分发：token 飞向被选中的专家'), lines: ['for i, expert in enumerate(self.experts)', 'token_idx = mask.any(dim=-1)'], dur: 3600,
          d: L('每个专家拿到选择了它的那些 token，组成一个小 batch 一起计算。各专家的负载并不均匀，没被选中的专家这一步就闲着。'),
          run(ctx) {
            W.forEach((t, i) => t.forEach(([w, e], k) => ctx.later(i * 380 + k * 160, () => {
              const chip = h('span', { class: 'chip' }, LB[i], h('span', { class: 'w' }, '×' + w.toFixed(2)));
              fly(ctx, mX.querySelector(`.lab.row[data-r="${i}"]`), boxes[e].querySelector('.e-in'), { html: LB[i], dur: 600 });
              ctx.later(560, () => { boxes[e].querySelector('.e-in').append(chip); boxes[e].classList.add('on'); boxes[e].querySelector('.e-load').textContent = `${boxes[e].querySelector('.e-in').children.length} tok`; });
            })));
          } },
        { t: L('专家计算，加权写回'), lines: ['y.index_add_(0, token_idx'], dur: 3200,
          d: L('每个专家都是一个 SwiGLU FFN。<code>index_add_</code> 把“权重 × 专家输出”累加回对应 token 的位置。'),
          run(ctx) { ctx.each([0, 1, 2, 3], 300, i => { Y[i].forEach((v, j) => mY.set(i, j, v)); mY.row(i).forEach(e => pulse(e)); }); } },
        { t: L('负载均衡辅助损失'), lines: ['load = F.one_hot(topk_idx', 'self.aux_loss = (load * scores.mean(0))'], dur: 3800,
          d: L`本例中各专家处理的 token 数为 ${load.map((n, i) => `E-${i + 1}: <b>${n}</b>`).join(L('，'))}。如果 Router 总偏爱少数专家，其余专家就学不到东西。训练时加入 <code>aux_loss = N · Σ loadᵢ·Pᵢ · 5e-4</code>，鼓励负载均匀；它会被加到总损失里（第 09 章 <code>res.loss + res.aux_loss</code>）。`,
          run() { boxes.forEach((b, e) => { b.style.borderColor = load[e] === Math.max(...load) ? 'var(--red)' : 'transparent'; }); } },
      ];
      holder.append(Stepper({
        title: L`MoE 路由：N = ${NE} 个专家，每个 token 激活 M = ${TOPM} 个`, code, codeTitle: L('MOEFeedForward（MiniMind 源码）'),
        init(stage) {
          mX = matEl(X, { cls: 'xs', rowLabels: LB, max: 2 });
          mLog = matEl(empty(T, NE), { cls: 'sm', colLabels: EL, max: 2 });
          mSc = matEl(empty(T, NE), { cls: 'sm', colLabels: EL, max: 0.8 });
          mW = matEl(empty(T, NE), { cls: 'sm', colLabels: EL, max: 1 });
          boxes = EL.map(n => h('div', { class: 'expert' }, h('div', { class: 'e-t' }, n, h('span', { class: 'e-load' }, '')), h('div', { class: 'e-in' })));
          mY = matEl(empty(T, D), { cls: 'sm', rowLabels: LB, max: 2 });
          stage.append(
            h('div', { class: 'row-flex', style: { alignItems: 'flex-start', gap: '14px' } },
              block('x', mX, '[N, D]'), h('div', { class: 'op' }, '→'),
              block('Router logits', mLog, '[N, E]'), block('softmax', mSc, ''), block(L`Top-${TOPM} 权重`, mW, '')),
            h('div', { style: { margin: '18px 0' } }, h('div', { class: 'blk-t', style: { marginBottom: '6px' } }, L('Routed Experts（无共享专家）')), h('div', { class: 'experts' }, boxes)),
            block(L('输出 y'), mY, '[N, D]'));
        },
        steps,
      }));
    }
    const btns = [1, 2].map(m => h('button', { class: 'btn' + (m === 1 ? ' primary' : ''), onclick: () => { btns.forEach((b, k) => b.classList.toggle('primary', k === m - 1)); build(m); } }, m === 1 ? L('M = 1（minimind-3-moe 默认）') : L('M = 2（对比）')));
    root.append(h('div', { class: 'row-flex', style: { gap: '8px', marginTop: '10px' } }, h('span', { class: 'lbl' }, L('每个 token 激活的专家数：')), btns), holder);
    build(1);

    root.append(sec(L('一个专家内部：SwiGLU'),
      P(L('每个专家（以及 Dense 版本的 FFN）都是 <b>SwiGLU</b> 结构：两路投影到更高维的中间层，一路经过 SiLU 激活作为“门”，与另一路逐元素相乘，再投影回 D 维。MiniMind 的中间维度 <code>intermediate_size = ⌈768·π / 64⌉ · 64 = 2432</code>，约为 D 的 3.17 倍，并对齐到 64 的倍数以便 GPU 高效计算。')),
      h('div', { class: 'formula' }, 'FFN(x) = W_down · ( SiLU(W_gate · x) ⊙ (W_up · x) )'),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('为什么要“门”？')), P(L('门控让网络对每个中间特征决定“放行多少”，比单纯的 ReLU 表达力更强。实验上 SwiGLU 在同等参数下效果更好，已成为 LLaMA / Qwen 系模型的标配。'))),
        h('div', { class: 'card' }, h('h4', null, 'Dense vs MoE'), P(L('minimind-3（Dense）64M；minimind-3-moe 把每层 FFN 换成 4 个同样大小的专家，总参数 198M，但 top-1 路由下每个 token 只走一个专家，激活参数仍约 64M。这就是 “N*Experts Active M*Experts”。'))),
        h('div', { class: 'card' }, h('h4', null, L('MoE 一定更快吗？')), P(L('不一定。MiniMind README 提到：原生 PyTorch 下 token 要先按专家分桶再分别前向，kernel 启停和调度开销很大，4 专家 top-1 大约比同等激活参数的 Dense 模型<b>慢 50%</b>；真正的加速需要 Triton、DeepSpeed-MoE、Megatron 这类融合算子。'))))));
    return root;
  },
});
