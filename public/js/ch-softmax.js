'use strict';
/* 第 6 章：SoftMax 与采样 */

/* 通用的条形图：支持正负值 */
function barChart(labels) {
  const fills = [], vals = [], rows = [];
  const el = h('div', { class: 'bars' }, labels.map((l, i) => {
    const f = h('div', { class: 'bar-fill', style: { left: '0%', width: '0%' } });
    const v = h('span', { style: { textAlign: 'right' } });
    const row = h('div', { class: 'bar-row' }, h('span', { class: 'w' }, l), h('div', { class: 'bar-track' }, f), v);
    fills.push(f); vals.push(v); rows.push(row);
    return row;
  }));
  el.rows = rows;
  el.set = (values, o = {}) => {
    const signed = values.some(v => v < 0);
    const max = o.max ?? Math.max(1e-9, ...values.map(Math.abs));
    values.forEach((v, i) => {
      const pct = Math.min(1, Math.abs(v) / max) * (signed ? 50 : 100);
      fills[i].style.left = signed ? (v >= 0 ? 50 : 50 - pct) + '%' : '0%';
      fills[i].style.width = pct + '%';
      fills[i].classList.toggle('neg', v < 0);
      vals[i].textContent = o.fmt ? o.fmt(v) : v.toFixed(2);
    });
  };
  return el;
}

chapter({
  id: 'softmax', num: '06', title: L('SoftMax 与采样'), en: 'Logits → Probabilities → Next Token', color: '#f3b585', short: 'SoftMax',
  group: L('数据流'),
  lead: L('logits 是任意实数，SoftMax 把它们变成一个合法的<b>概率分布</b>：全部非负、总和为 1，并且保持大小顺序。有了概率，我们就可以选出下一个 token —— 可以总是选最大的（贪心），也可以按概率<b>随机采样</b>，用温度（temperature）和 top-p 控制“创造力”。'),
  render() {
    const root = h('div');
    const { logits: allLogits, vocabToks } = LMHEAD;
    const order = allLogits.map((v, i) => i).sort((a, b) => allLogits[b] - allLogits[a]).slice(0, 8);
    const labels = order.map(i => TOY.show(vocabToks[i]));
    const z = order.map(i => round2(allLogits[i]));
    const Tm = 0.85;
    const zt = z.map(v => v / Tm), mx = Math.max(...zt), zs = zt.map(v => v - mx), ex = zs.map(Math.exp), sum = ex.reduce((a, b) => a + b, 0), p = ex.map(v => v / sum);

    const code = `
def sample_next(logits, temperature=0.85, top_p=0.85):   # logits: [B, V]
    logits = logits / temperature                         # ① 温度缩放
    logits = logits - logits.max(dim=-1, keepdim=True).values   # ② 减最大值（数值稳定）
    probs = torch.exp(logits)                             # ③ 取指数
    probs = probs / probs.sum(dim=-1, keepdim=True)       # ④ 归一化  => 这就是 softmax
    # ⑤ top-p：只保留累计概率达到 top_p 的最小集合
    sorted_p, idx = torch.sort(probs, descending=True, dim=-1)
    cum = torch.cumsum(sorted_p, dim=-1)
    sorted_p[cum - sorted_p > top_p] = 0
    sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True)
    choice = torch.multinomial(sorted_p, num_samples=1)  # ⑥ 按概率抽样
    return idx.gather(-1, choice)                         # 映射回词表 id

# ---- MiniMind generate() 中的真实实现（节选）----
logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]   # temperature=0.85
if repetition_penalty != 1.0:                       # 已出现过的 token 打折
    for i in range(input_ids.shape[0]):
        seen = torch.unique(input_ids[i]); score = logits[i, seen]; logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
if do_sample and top_k > 0:                         # top_k=50
    logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float('inf')
if do_sample and top_p < 1.0:                       # top_p=0.85
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
    logits[mask.scatter(1, sorted_indices, F.pad(mask[..., :-1], (1, 0)))] = -float('inf')
next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)`;

    let chart, sumBox;
    const steps = [
      { t: L('输入 logits'), lines: 'def sample_next', d: L('上一章得到的分数（这里只画最高的 8 个词）。它们有正有负，不能直接当概率。'),
        run: () => { chart.set(z); sumBox.textContent = ''; } },
      { t: L`① 除以温度 T = ${Tm}`, lines: 'logits / temperature', d: L('T < 1 会放大差距（分布更“尖”，更保守）；T > 1 缩小差距（分布更“平”，更随机）。'),
        run: () => chart.set(zt) },
      { t: L('② 减去最大值'), lines: 'logits.max(dim=-1', d: L`所有值减去最大值 ${mx.toFixed(2)}，最大的变成 0，其余都是负数。数学上结果不变（分子分母同乘一个常数），但能防止 exp 溢出 —— e¹⁰⁰⁰ 在浮点数里是无穷大。`,
        run: () => chart.set(zs) },
      { t: L('③ 取指数 exp'), lines: 'probs = torch.exp(logits)', d: L('指数函数把所有数映射为正数，并且<b>放大差距</b>：差 1 分，概率就差 e ≈ 2.7 倍。'),
        run: () => chart.set(ex, { max: 1 }) },
      { t: L('④ 求和'), lines: 'probs.sum(dim=-1', d: `Σ exp = ${ex.map(v => v.toFixed(3)).join(' + ')} = <b>${sum.toFixed(3)}</b>`,
        run: () => { sumBox.textContent = `Σ = ${sum.toFixed(3)}`; pulse(sumBox); } },
      { t: L('⑤ 除以总和 → 概率'), lines: 'probs = probs / probs.sum', dur: 3200, d: L`每项除以 ${sum.toFixed(3)}，得到概率分布，总和为 1。“${esc(labels[0])}” 的概率为 <b>${(p[0] * 100).toFixed(1)}%</b>。`,
        run: () => { chart.set(p, { max: 1, fmt: v => (v * 100).toFixed(1) + '%' }); sumBox.textContent = 'Σ p = 1.000'; } },
    ];
    root.append(Stepper({
      title: L('SoftMax 的计算过程'), code, codeTitle: L('softmax 展开写法 + MiniMind generate() 源码节选'),
      init(stage) {
        chart = barChart(labels);
        sumBox = h('div', { class: 'big-num', style: { fontSize: '18px', minHeight: '30px', marginTop: '10px' } });
        stage.append(h('div', { class: 'formula', style: { margin: '0 0 16px' } }, 'softmax(z)ᵢ = exp(zᵢ / T) / Σⱼ exp(zⱼ / T)'), chart, sumBox);
        chart.set(z);
      },
      steps,
    }));

    /* ---------- 互动：温度 / top-p / 采样 ---------- */
    const st = { T: 0.85, topP: 0.85 };
    const chart2 = barChart(labels);
    const out = h('div', { class: 'toks', style: { minHeight: '40px', marginTop: '12px' } });
    const info = h('div', { class: 'lbl', style: { marginTop: '6px' } });
    let rolling = false;
    function dist() {
      const pr = M.softmax(z.map(v => v / st.T));
      const ord = pr.map((v, i) => i).sort((a, b) => pr[b] - pr[a]);
      const keep = new Set(); let cum = 0;
      for (const i of ord) { if (cum >= st.topP && keep.size) break; keep.add(i); cum += pr[i]; }
      const s = [...keep].reduce((a, i) => a + pr[i], 0);
      return { pr, keep, final: pr.map((v, i) => (keep.has(i) ? v / s : 0)) };
    }
    function update() {
      const { pr, keep, final } = dist();
      chart2.set(final, { max: 1, fmt: v => (v * 100).toFixed(1) + '%' });
      chart2.rows.forEach((r, i) => r.classList.toggle('cut', !keep.has(i)));
      const H = -final.reduce((a, v) => a + (v > 0 ? v * Math.log2(v) : 0), 0);
      info.innerHTML = L`保留 <b>${keep.size}</b> 个候选（被 top-p 截掉的显示为灰色）· 分布熵 ${H.toFixed(2)} bits · 原始最大概率 ${(Math.max(...pr) * 100).toFixed(1)}%`;
    }
    function sample() {
      if (rolling) return;
      rolling = true;
      const { final } = dist();
      let u = Math.random(), pick = 0;
      for (let i = 0; i < final.length; i++) { u -= final[i]; if (u <= 0 && final[i] > 0) { pick = i; break; } }
      const cand = final.map((v, i) => i).filter(i => final[i] > 0);
      chart2.rows.forEach(r => r.classList.remove('win'));
      let n = 0; const total = 14 + cand.indexOf(pick);
      const tick = () => {
        chart2.rows.forEach(r => r.classList.remove('roll'));
        const i = cand[n % cand.length];
        chart2.rows[i].classList.add('roll');
        if (n >= total && i === pick) {
          chart2.rows[i].classList.remove('roll'); chart2.rows[i].classList.add('win');
          out.append(h('span', { class: 'tok newm' }, labels[pick]));
          rolling = false; return;
        }
        n++; setTimeout(tick, 50 + n * 9);
      };
      tick();
    }
    const slider = (label, key, min, max, step) => {
      const o = h('output', null, st[key]);
      const i = h('input', { type: 'range', min, max, step, value: st[key], oninput: (e) => { st[key] = +e.target.value; o.textContent = st[key]; update(); } });
      return h('label', { class: 'slider' }, h('span', { style: { width: '108px' } }, label), i, o);
    };
    root.append(sec(L('试一试：温度、top-p 与采样'),
      P(L('拖动滑块观察分布的变化，然后点击“采样”多抽几次。温度趋近 0 时就退化为<b>贪心解码</b>（永远选第一名）；温度很高时，冷门词也有机会被选中。MiniMind <code>generate()</code> 的默认值：temperature = 0.85、top_k = 50、top_p = 0.85、repetition_penalty = 1.0。')),
      h('div', { class: 'panel' },
        h('div', { class: 'panel-h' }, h('span', { class: 'anim-badge' }, L('互动')), '“I love large language ___”'),
        h('div', { class: 'grid2' },
          h('div', null, slider(L('温度 T'), 'T', 0.1, 2, 0.05), slider('top-p', 'topP', 0.1, 1, 0.05),
            h('div', { class: 'row-flex', style: { gap: '8px', marginTop: '10px' } },
              h('button', { class: 'btn primary', onclick: sample }, L('🎲 采样')),
              h('button', { class: 'btn', onclick: () => { for (let k = 0; k < 1; k++) out.innerHTML = ''; chart2.rows.forEach(r => r.classList.remove('win')); } }, L('清空'))),
            info, out),
          chart2))));
    update();

    root.append(sec(L('常见解码策略'),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('贪心 Greedy')), P(L('<code>argmax(probs)</code>：确定性、可复现，但容易陷入重复循环。'))),
        h('div', { class: 'card' }, h('h4', null, 'Top-k'), P(L('只在概率最高的 k 个词中采样，k 固定。'))),
        h('div', { class: 'card' }, h('h4', null, L('Top-p（Nucleus）')), P(L('只在累计概率达到 p 的最小集合中采样，候选数量随分布自适应：模型很确定时只剩一两个，不确定时候选更多。'))),
        h('div', { class: 'card' }, h('h4', null, L('重复惩罚')), P(L('对已经出现过的 token 的 logit 打折，降低复读概率。')))),
      note(L('训练时并不采样：交叉熵损失 = −log p(正确的下一个词)。SoftMax 与交叉熵通常合并为一个数值稳定的算子 <code>F.cross_entropy(logits, labels)</code>。'))));
    return root;
  },
});
