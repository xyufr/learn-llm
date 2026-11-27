'use strict';
/* 第 12 章：RLHF-DPO */
chapter({
  id: 'dpo', num: '12', title: L('RLHF · DPO 直接偏好优化'), en: 'Direct Preference Optimization — chosen vs rejected', color: '#f7c6c6', short: 'DPO',
  group: L('训练'),
  lead: L('SFT 只告诉模型“标准答案长什么样”，没有告诉它“什么样的回答更差”。RLHF 用<b>人类偏好</b>来纠正这一点：对同一个问题给出一好一坏两个回答（chosen / rejected）。经典做法要先训练奖励模型再跑 PPO；<b>DPO</b> 证明了可以跳过这两步，直接用一个分类式的损失，让模型<b>相对于参考模型</b>提高 chosen 的概率、降低 rejected 的概率。'),
  render() {
    const root = h('div');
    const beta = 0.15;                                         // train_dpo.py 默认 --beta 0.15
    const prompt = L('推荐一本科幻小说');
    const chosen = L('推荐《三体》，想象力宏大，值得一读。'), rejected = L('不知道。');
    const tk = (s) => [...TOY.encode(s).map(t => TOY.show(t)), '<|im_end|>', 'Ċ'];
    const ct = tk(chosen), rt = tk(rejected);
    const r = rng(42);
    const mk = (n, base) => Array.from({ length: n }, () => round2(base - Math.abs(randn(r)) * 0.9));
    const piC = mk(ct.length, -0.6), piR = mk(rt.length, -0.7);
    const refC = piC.map(v => round2(v - 0.08 - r() * 0.05)), refR = piR.map(v => round2(v + 0.12 + r() * 0.05));
    const sum = (a) => a.reduce((x, y) => x + y, 0);
    const [sPC, sPR, sRC, sRR] = [piC, piR, refC, refR].map(sum);
    const piLR = sPC - sPR, refLR = sRC - sRR, logits = piLR - refLR;
    const lossOf = (z, b = beta) => Math.log1p(Math.exp(-b * z));
    const sig = (z) => 1 / (1 + Math.exp(-z));

    const code = `
def logits_to_log_probs(logits, labels):
    # logits: (batch_size, seq_len, vocab_size)   labels: (batch_size, seq_len)
    log_probs = F.log_softmax(logits, dim=2)
    log_probs_per_token = torch.gather(log_probs, dim=2, index=labels.unsqueeze(2)).squeeze(-1)
    return log_probs_per_token                       # 每个位置“正确 token”的 log p

def dpo_loss(ref_log_probs, policy_log_probs, mask, beta):
    ref_log_probs = (ref_log_probs * mask).sum(dim=1)          # 只在回复部分求和 -> 序列 log p
    policy_log_probs = (policy_log_probs * mask).sum(dim=1)
    batch_size = ref_log_probs.shape[0]                         # 前一半 chosen，后一半 rejected
    chosen_ref_log_probs = ref_log_probs[:batch_size // 2]
    reject_ref_log_probs = ref_log_probs[batch_size // 2:]
    chosen_policy_log_probs = policy_log_probs[:batch_size // 2]
    reject_policy_log_probs = policy_log_probs[batch_size // 2:]
    pi_logratios = chosen_policy_log_probs - reject_policy_log_probs
    ref_logratios = chosen_ref_log_probs - reject_ref_log_probs
    logits = pi_logratios - ref_logratios
    loss = -F.logsigmoid(beta * logits)
    return loss.mean()

# train_dpo.py（节选）
x = torch.cat([x_chosen, x_rejected], dim=0)
y = torch.cat([y_chosen, y_rejected], dim=0)
mask = torch.cat([mask_chosen, mask_rejected], dim=0)
with torch.no_grad():                                           # 参考模型 = 冻结的 SFT 模型
    ref_log_probs = logits_to_log_probs(ref_model(x).logits, y)
policy_log_probs = logits_to_log_probs(model(x).logits, y)
loss = dpo_loss(ref_log_probs, policy_log_probs, mask, beta=args.beta)   # beta 默认 0.15`;

    let rowC, rowR, sumBox, chart, ptDot;
    const curve = Array.from({ length: 81 }, (_, i) => { const z = -20 + i * 0.5; return [z, lossOf(z)]; });
    const fmtS = (v) => v.toFixed(2);
    const steps = [
      { t: L('偏好数据：一个问题，一好一坏'), lines: ["x = torch.cat([x_chosen, x_rejected]"], d: L('MiniMind 的 <code>dpo.jsonl</code> 抽样自 DPO-En-Zh-20k，每条包含 chosen 与 rejected 两段完整对话。两者拼成一个 batch：前一半 chosen，后一半 rejected。'),
        run: (c) => c.each([rowC, rowR], 200, e => pulse(e.parentElement, 'fadein')) },
      { t: L('策略模型：逐 token 的 log p'), lines: ['def logits_to_log_probs', 'policy_log_probs = logits_to_log_probs'], dur: 3200,
        d: L`当前要训练的模型 π<sub>θ</sub> 读完整段对话，取出每个回复 token 的 log p，再按 mask 只对回复部分求和，得到整个回复的 log π<sub>θ</sub>(y|x)。chosen 有 ${ct.length} 个 token，rejected 只有 ${rt.length} 个，所以 chosen 的和更负——<b>单看绝对值没有意义</b>。`,
        run(ctx) {
          ctx.each([...rowC.children], 50, (e, i) => { e.querySelector('.id').textContent = piC[i].toFixed(2); });
          ctx.each([...rowR.children], 50, (e, i) => { e.querySelector('.id').textContent = piR[i].toFixed(2); });
          sumBox.innerHTML = `log π<sub>θ</sub>(chosen) = <b>${fmtS(sPC)}</b> &nbsp; log π<sub>θ</sub>(rejected) = <b>${fmtS(sPR)}</b>`;
        } },
      { t: L('参考模型：同样算一遍（冻结）'), lines: ['with torch.no_grad():', 'ref_log_probs = logits_to_log_probs(ref_model'], d: L`参考模型 π<sub>ref</sub> 是训练开始时的 SFT 模型副本，参数冻结。log π<sub>ref</sub>(chosen) = ${fmtS(sRC)}，log π<sub>ref</sub>(rejected) = ${fmtS(sRR)}。DPO 只看<b>相对参考模型的变化</b>，这同时起到了“别偏离太远”的 KL 约束作用。`,
        run() { sumBox.innerHTML += `<br>log π<sub>ref</sub>(chosen) = <b>${fmtS(sRC)}</b> &nbsp; log π<sub>ref</sub>(rejected) = <b>${fmtS(sRR)}</b>`; } },
      { t: L('两个对数比'), lines: ['pi_logratios =', 'ref_logratios ='], d: L`策略模型眼中 chosen 比 rejected：${fmtS(sPC)} − (${fmtS(sPR)}) = <b>${fmtS(piLR)}</b>；参考模型眼中：<b>${fmtS(refLR)}</b>。`,
        run() { sumBox.innerHTML += `<br>pi_logratios = <b>${fmtS(piLR)}</b> &nbsp; ref_logratios = <b>${fmtS(refLR)}</b>`; } },
      { t: L('logits 与损失'), lines: ['logits = pi_logratios - ref_logratios', 'loss = -F.logsigmoid(beta * logits)'], dur: 3400,
        d: L`logits = ${fmtS(piLR)} − (${fmtS(refLR)}) = <b>${fmtS(logits)}</b>：相比参考模型，策略模型已经稍微更偏向 chosen 了。损失 = −log σ(β·logits) = −log σ(${beta}×${fmtS(logits)}) = <b>${lossOf(logits).toFixed(4)}</b>。这就是一个“chosen 比 rejected 更好”的二分类交叉熵。`,
        run() { chart.closest('.reveal').classList.remove('hidden'); chart.plot('l', curve, '#d9231d'); ptDot?.remove(); ptDot = chart.dot(logits, lossOf(logits), '#1d1b18', `loss=${lossOf(logits).toFixed(3)}`); } },
      { t: L('梯度方向：推高 chosen、压低 rejected'), lines: ['return loss.mean()'], dur: 4200,
        d: L('最小化损失 ⇔ 增大 logits：提高 chosen 相对于参考模型的概率、降低 rejected 的。σ 函数的梯度在 logits 很大时趋于 0，<b>已经分得很开的样本不再被过度优化</b>。β 越大，对偏离参考模型的惩罚越弱、学习越激进。'),
        run(ctx) { [2, 5, 9, 14, 20].forEach((z, k) => ctx.later(k * 500, () => { ptDot?.remove(); ptDot = chart.dot(z, lossOf(z), '#1d1b18', `logits=${z}`); })); } },
    ];

    root.append(Stepper({
      title: L('一对偏好样本的 DPO 损失'), code, codeTitle: L('train_dpo.py（MiniMind 源码节选）'),
      init(stage) {
        const row = (toks) => chipRow(toks.map(t => ({ t, sub: '…', cls: 'small' })));
        rowC = row(ct); rowR = row(rt);
        sumBox = h('div', { class: 'lbl', style: { fontSize: '14px', marginTop: '4px', lineHeight: '1.9' } });
        chart = lineChart({ w: 420, h: 180, x0: -20, x1: 20, y0: 0, y1: 3.2, yticks: [0, 1, 2, 3], xticks: [-20, -10, 0, 10, 20], xlabel: 'logits', ylabel: '−log σ(β·logits)' });
        stage.append(
          msgEl('user', prompt),
          h('div', { class: 'vs', style: { margin: '10px 0' } },
            h('div', null, h('div', { class: 'blk-t', style: { color: '#2f7a2c' } }, '✓ chosen'), rowC),
            h('div', null, h('div', { class: 'blk-t', style: { color: '#b3100c' } }, '✗ rejected'), rowR)),
          sumBox, h('div', { class: 'reveal hidden', style: { marginTop: '10px' } }, chart));
      },
      steps,
    }));

    /* 互动：β 与 logits */
    const st = { beta, z: logits };
    const out = h('div', { class: 'big-num', style: { fontSize: '17px' } });
    const ch2 = lineChart({ w: 420, h: 180, x0: -20, x1: 20, y0: 0, y1: 3.2, yticks: [0, 1, 2, 3], xticks: [-20, 0, 20], xlabel: 'logits' });
    let d2;
    const upd = () => {
      ch2.plot('l', Array.from({ length: 81 }, (_, i) => { const z = -20 + i * 0.5; return [z, Math.min(3.2, lossOf(z, st.beta))]; }), '#d9231d');
      d2?.remove(); d2 = ch2.dot(st.z, Math.min(3.2, lossOf(st.z, st.beta)), '#1d1b18');
      out.innerHTML = L`σ(β·logits) = ${sig(st.beta * st.z).toFixed(3)}（模型认为 chosen 更好的“概率”）&nbsp; loss = <b>${lossOf(st.z, st.beta).toFixed(4)}</b>`;
    };
    const slider = (label, key, min, max, step) => {
      const o = h('output', null, st[key].toFixed(2));
      return h('label', { class: 'slider' }, h('span', { style: { width: '80px' } }, label),
        h('input', { type: 'range', min, max, step, value: st[key], oninput: (e) => { st[key] = +e.target.value; o.textContent = st[key].toFixed(2); upd(); } }), o);
    };
    root.append(sec(L('试一试：β 的作用'),
      h('div', { class: 'panel' }, h('div', { class: 'panel-h' }, h('span', { class: 'anim-badge' }, L('互动')), 'loss = −log σ(β · logits)'),
        h('div', { class: 'grid2' }, h('div', null, slider('β', 'beta', 0.02, 1, 0.01), slider('logits', 'z', -20, 20, 0.5), out), ch2)),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, 'Off-policy'), P(L('DPO 使用静态偏好数据集，可以反复训练多个 epoch，像监督学习一样稳定；只需要 actor 和 ref 两个模型，显存占用低。'))),
        h('div', { class: 'card' }, h('h4', null, L('局限')), P(L('不做在线探索，更多用于“偏好 / 安全”层面的对齐，对“能不能做对题”这种能力提升有限。想让模型自己试错进步，需要下一章的在线强化学习。'))))));
    upd();
    return root;
  },
});
