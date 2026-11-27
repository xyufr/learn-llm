'use strict';
/* 第 13 章：RLAIF —— PPO / GRPO / CISPO */
chapter({
  id: 'rlaif', num: '13', title: 'RLAIF · PPO / GRPO / CISPO', en: 'Online RL with AI / Rule Feedback', color: '#c6d8f7', short: 'RLAIF',
  group: L('训练'),
  lead: L('DPO 只能从现成的偏好数据里学。<b>在线强化学习</b>让模型自己作答：对每个问题采样多个回答 → 用<b>奖励模型 / 规则 / 环境</b>自动打分（不需要人工，所以叫 AI Feedback）→ 鼓励高分回答、抑制低分回答。MiniMind 把所有 PO 算法统一成三个组件：<b>策略项 Φ(r<sub>t</sub>, A<sub>t</sub>)</b>、<b>优势 A<sub>t</sub></b>、<b>KL 正则</b>。PPO、GRPO、CISPO 只是对这三者的不同设计。'),
  render() {
    const root = h('div');
    const G = 6;                                    // train_grpo.py 默认 --num_generations 6
    const resp = [
      { s: L('<think>光合作用涉及光能、二氧化碳和水……（约 120 字）</think> 光合作用是绿色植物利用光能，把二氧化碳和水转化为有机物并释放氧气的过程。'), len: 0.5, think: 1.0, close: 0.25, rep: 0, rm: 1.62 },
      { s: L('光合作用就是光合作用。'), len: -0.5, rep: 0, rm: -1.35 },
      { s: L('光合作用是植物在叶绿体中利用光能合成葡萄糖、并放出氧气的过程，是地球上能量的主要来源。'), len: 0.5, rep: 0, rm: 1.21 },
      { s: L('<think>（思考了 420 字，反复绕圈）</think> 光合作用是植物把光能转化为化学能的过程。'), len: 0.5, think: -0.5, close: 0.25, rep: 0, rm: 0.94 },
      { s: L('植物需要阳光，植物需要阳光，植物需要阳光，所以会长大。'), len: 0.5, rep: -0.45, rm: -0.62 },
      { s: L('<think>先说定义，再说原料和产物。</think> 光合作用：植物用光能把 CO₂ 和水变成糖和氧气。'), len: 0.5, think: 1.0, close: 0.25, rep: 0, rm: 0.48 },
    ];
    const R = resp.map(x => round2((x.len || 0) + (x.think || 0) + (x.close || 0) + x.rep + x.rm));
    const mean = R.reduce((a, b) => a + b, 0) / G;
    const std = Math.sqrt(R.reduce((a, b) => a + (b - mean) ** 2, 0) / G);
    const Adv = R.map(v => (v - mean) / (std + 1e-4));
    // 回答 3 的若干 token 的概率比 r_t = π_θ / π_old
    const tokS = TOY.encode(L('光合作用是植物在叶绿体中利用光能')).map(t => TOY.show(t)).slice(0, 8);
    const ratio = [0.97, 1.04, 1.31, 0.82, 1.12, 1.25, 6.3, 0.91].slice(0, tokS.length);
    const EPS = 0.2, EPS_HIGH = 5.0, BETA = 0.1;
    const a3 = Adv[2];

    const code = `
# ---------------- 奖励：规则 + 奖励模型（train_grpo.py: calculate_rewards）----------------
rewards[idx] += 0.5 if 20 <= len(response.strip()) <= 800 else -0.5          # 长度分
if '</think>' in response:
    thinking_content, answer_content = response.split('</think>', 1)
    rewards[idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5   # 思考长度分
    rewards[idx] += 0.25 if response.count('</think>') == 1 else -0.25           # 标签闭合分
    answer = answer_content.strip()
rewards[idx] -= rep_penalty(answer)                                          # 重复惩罚（≤0.5）
rewards[idx] += reward_model.get_score(messages, answer)                     # InternLM2-1.8B-Reward

# ---------------- GRPO：组内归一化的优势，不需要 Critic ----------------
grouped_rewards = rewards.view(-1, args.num_generations)                     # [B, G]
mean_r = grouped_rewards.mean(dim=1).repeat_interleave(args.num_generations)
std_r = grouped_rewards.std(dim=1, unbiased=False).repeat_interleave(args.num_generations)
advantages = (rewards - mean_r) / (std_r + 1e-4)                             # [B*G]

# ---------------- 策略损失 ----------------
kl_div = ref_per_token_logps - per_token_logps
per_token_kl = torch.exp(kl_div) - kl_div - 1                                # k3 估计，恒 ≥ 0
ratio = torch.exp(per_token_logps - old_per_token_logps)                     # r_t = π_θ / π_old
if args.loss_type == "cispo":
    clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()       # 只裁剪“权重”
    per_token_loss = -(clamped_ratio * advantages.unsqueeze(1) * per_token_logps - args.beta * per_token_kl)
else:                                                                        # GRPO = PPO-clip
    clipped_ratio = torch.clamp(ratio, 1 - args.epsilon, 1 + args.epsilon)
    per_token_loss1 = ratio * advantages.unsqueeze(1)
    per_token_loss2 = clipped_ratio * advantages.unsqueeze(1)
    per_token_loss = -(torch.min(per_token_loss1, per_token_loss2) - args.beta * per_token_kl)
policy_loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp(min=1)).mean()

# ---------------- PPO：Critic + GAE（train_ppo.py）----------------
token_rewards[torch.arange(B)[valid_resp], last_idx[valid_resp]] += rewards[valid_resp]   # 奖励只放在最后一个 token
for t in reversed(range(gen_len)):
    nv = old_resp_values[:, t + 1] if t < gen_len - 1 else 0.0
    delta = token_rewards[:, t] + args.gamma * nv - old_resp_values[:, t]    # TD 误差
    lastgaelam = delta + args.gamma * args.lam * lastgaelam                  # γ=1.0, λ=0.95
    advs_rev.append(lastgaelam)`;

    let pq, rows, ratioRow, cmp, info;
    const rowsEls = [];
    const steps = [
      { t: L('取一个问题，开启/关闭思考'), lines: [], d: L('RLAIF 数据（<code>rlaif.jsonl</code>）只有问题，没有答案。<code>RLAIFDataset</code> 以 <code>thinking_ratio = 0.5</code> 的概率开启 <code>open_thinking</code>，所以同一批里既有“先思考”也有“直接答”的样本。'),
        run: () => pulse(pq, 'fadein') },
      { t: L`Rollout：同一个问题采样 G = ${G} 个回答`, lines: [], dur: 3600, d: L('当前策略模型以 temperature = 0.8 采样 6 个回答。On-policy：数据必须来自<b>当前</b>模型，所以每一步都要重新生成。'),
        run: (ctx) => { rows.closest('.reveal').classList.remove('hidden'); ctx.each(rowsEls, 300, (e) => { e.classList.remove('hidden'); pulse(e, 'fadein'); }); } },
      { t: L('打分：规则 + 奖励模型'), lines: ['rewards[idx] += 0.5 if 20', 'rewards[idx] += 1.0 if 20', 'rewards[idx] += 0.25', 'rep_penalty(answer)', 'reward_model.get_score'], dur: 4200,
        d: L('<code>calculate_rewards</code> 把几种信号相加：长度分 ±0.5、思考长度分（20~300 字 +1.0，否则 −0.5）、<code>&lt;/think&gt;</code> 闭合分 ±0.25、重复惩罚，再加上 InternLM2-1.8B-Reward 给出的连续分数。小模型做难题时二元奖励几乎全是 0，<b>连续的奖励模型分数能区分“很差”和“没那么差”</b>，给出稠密的学习信号。'),
        run(ctx) { ctx.each(rowsEls, 220, (e, i) => { e.querySelector('.r-val').textContent = R[i].toFixed(2); e.querySelector('.r-val').title = JSON.stringify(resp[i]); pulse(e.querySelector('.r-val')); }); } },
      { t: L('GRPO：组内归一化得到优势'), lines: ['grouped_rewards =', 'mean_r =', 'std_r =', 'advantages = (rewards - mean_r)'], dur: 3800,
        d: L`组内均值 μ = ${mean.toFixed(2)}，标准差 σ = ${std.toFixed(2)}。优势 A = (r − μ)/(σ + 1e-4)：比同组平均好的为正（鼓励），差的为负（抑制）。<b>用组内平均当 baseline，省掉了 PPO 的 Critic 网络</b>。如果 6 个回答得分几乎一样（退化组），优势全接近 0，这一组就学不到东西。`,
        run(ctx) { ctx.each(rowsEls, 160, (e, i) => { const b = e.querySelector('.bar-fill'); const pct = Math.min(1, Math.abs(Adv[i]) / 2) * 50; b.style.left = (Adv[i] >= 0 ? 50 : 50 - pct) + '%'; b.style.width = pct + '%'; b.classList.toggle('neg', Adv[i] < 0); e.querySelector('.r-adv').textContent = (Adv[i] >= 0 ? '+' : '') + Adv[i].toFixed(2); }); } },
      { t: L('概率比 r_t = π_θ / π_old'), lines: ['ratio = torch.exp(per_token_logps - old_per_token_logps)'], dur: 3400,
        d: L`每生成一批数据通常会更新多次参数，更新后的模型 π<sub>θ</sub> 与采样时的 π<sub>old</sub> 不再相同，需要用概率比做重要性采样修正。下面是回答 ③（A = +${a3.toFixed(2)}）中几个 token 的 r<sub>t</sub>。`,
        run(ctx) { ratioRow.closest('.reveal').classList.remove('hidden'); ctx.each([...ratioRow.children], 120, (e, i) => { e.querySelector('.id').textContent = 'r=' + ratio[i].toFixed(2); pulse(e); }); } },
      { t: L`PPO / GRPO：裁剪到 [1−ε, 1+ε]，ε = ${EPS}`, lines: ['clipped_ratio = torch.clamp(ratio, 1 - args.epsilon', 'torch.min(per_token_loss1, per_token_loss2)'], dur: 4200,
        d: L`A > 0 时 min(r·A, clip(r)·A) 在 r > 1.2 后变成常数 → <b>梯度为 0</b>（灰色 token）。这能防止一次更新走太远，但代价是：r 很大的 token 往往正是模型“刚学会”的关键 token（如某个转折词），它们被直接踢出了训练。`,
        run() { [...ratioRow.children].forEach((e, i) => { const dead = ratio[i] > 1 + EPS; e.classList.toggle('m0', dead); e.classList.toggle('m1', !dead); }); cmp.innerHTML = L`PPO-clip：${ratio.filter(r => r > 1 + EPS).length} / ${ratio.length} 个 token 没有梯度`; } },
      { t: L`CISPO：只裁剪权重，梯度一个不丢`, lines: ['clamped_ratio = torch.clamp(ratio, max=args.epsilon_high).detach()', 'per_token_loss = -(clamped_ratio * advantages'], dur: 4600,
        d: L`CISPO 把策略项改写成 <code>sg(min(r, ε_high)) · A · log π<sub>θ</sub></code>：r 只作为一个<b>被截断、不传梯度</b>的权重，梯度始终通过 log π 流动。MiniMind 默认 ε_high = ${EPS_HIGH}，所以只有 r = 6.3 的那个 token 权重被截到 5.0，<b>所有 token 都保留梯度</b>。<code>train_grpo.py</code> 的默认 <code>loss_type</code> 就是 cispo。`,
        run() { [...ratioRow.children].forEach((e, i) => { e.classList.remove('m0'); e.classList.add('m1'); e.querySelector('.id').textContent = 'w=' + Math.min(ratio[i], EPS_HIGH).toFixed(2); }); cmp.innerHTML = L`CISPO：${ratio.length} / ${ratio.length} 个 token 都有梯度（权重上限 ${EPS_HIGH}）`; } },
      { t: L`KL 正则：别离参考模型太远（β = ${BETA}）`, lines: ['kl_div = ref_per_token_logps', 'per_token_kl = torch.exp(kl_div)', 'policy_loss = '], dur: 3600,
        d: L('每个 token 加上 β·KL，KL 用 k3 估计 e<sup>x</sup> − x − 1（x = log π<sub>ref</sub> − log π<sub>θ</sub>），恒为非负、方差小。最后按回复长度平均、再对 batch 平均得到 policy_loss。注意这个 loss 不是“越低越好”：判断训练效果要看 reward 曲线和实际生成质量。'),
        run() { info.innerHTML = 'loss = mean( −[Φ(r<sub>t</sub>, A<sub>t</sub>) − β·KL<sub>t</sub>] )'; } },
    ];

    root.append(Stepper({
      title: L('一组回答的 GRPO / CISPO 更新'), code, codeTitle: L('train_grpo.py / train_ppo.py（MiniMind 源码节选）'),
      init(stage) {
        pq = msgEl('user', L('请解释一下什么是光合作用？'));
        rowsEls.length = 0;
        rows = h('div', null, h('div', { class: 'resp', style: { background: 'none', border: 0, fontSize: '11.5px', color: 'var(--muted)' } }, h('span'), h('span', null, L('回答')), h('span', { style: { textAlign: 'right' } }, L('奖励 r')), h('span', null, L('优势 A'))),
          resp.map((x, i) => {
            const e = h('div', { class: 'resp hidden reveal' }, h('span', { class: 'r-id' }, '①②③④⑤⑥'[i]), h('span', { style: { fontSize: '12.5px' } }, x.s),
              h('span', { class: 'r-val' }, '—'),
              h('div', null, h('div', { class: 'bar-track', style: { height: '14px' } }, h('div', { style: { position: 'absolute', left: '50%', top: 0, bottom: 0, borderLeft: '1px solid #bbb' } }), h('div', { class: 'bar-fill', style: { left: '50%', width: '0' } })), h('div', { class: 'r-adv', style: { font: '600 11px var(--mono)', textAlign: 'center' } })));
            rowsEls.push(e); return e;
          }));
        ratioRow = chipRow(tokS.map(t => ({ t, sub: '', cls: 'small' })));
        cmp = h('div', { class: 'big-num', style: { fontSize: '15px', marginTop: '4px' } });
        info = h('div', { class: 'big-num', style: { fontSize: '15px', marginTop: '8px' } });
        stage.append(pq, h('div', { class: 'reveal hidden', style: { marginTop: '10px' } }, rows),
          h('div', { class: 'reveal hidden', style: { marginTop: '12px' } }, h('div', { class: 'blk-t' }, L('回答 ③ 的部分 token')), ratioRow, cmp), info);
      },
      steps,
    }));

    /* 静态对比图：A>0 时每个 token 的有效梯度权重 */
    const ch = lineChart({ w: 460, h: 200, x0: 0, x1: 6.5, y0: 0, y1: 5.5, xticks: [0, 1, 2, 3, 4, 5, 6], yticks: [0, 1, 2, 3, 4, 5], xlabel: 'r = π_θ / π_old', ylabel: L('∇log π 上的权重（A>0）') });
    const xs = Array.from({ length: 131 }, (_, i) => i * 0.05);
    ch.plot('ppo', xs.map(x => [x, x <= 1 + EPS ? x : 0]), '#d9822b');
    ch.plot('cispo', xs.map(x => [x, Math.min(x, EPS_HIGH)]), '#2f6fd1', '6 4');
    ch.vline(1 + EPS, '#d9822b', '1+ε'); ch.vline(EPS_HIGH, '#2f6fd1', 'ε_high');

    root.append(sec(L('三种算法对比'),
      h('div', { class: 'grid2' },
        h('div', null, ch, P(L('<span style="color:#d9822b">━ PPO/GRPO</span>：r 超过 1+ε 后梯度直接归零。<span style="color:#2f6fd1">╍ CISPO</span>：权重只是被封顶，梯度仍在。（A<0 时 PPO 对 r<1−ε 归零，同理。）'))),
        h('table', { class: 'cfg' },
          h('tr', null, h('th', null, ''), h('th', null, 'PPO'), h('th', null, 'GRPO'), h('th', null, 'CISPO')),
          [[L('优势 A'), 'Critic + GAE', L('组内归一化'), L('组内归一化')], [L('额外网络'), L('Critic（value head）'), L('无'), L('无')], [L('策略项'), 'min(rA, clip(r)A)', 'min(rA, clip(r)A)', 'sg(min(r, ε_high))·A·logπ'],
            [L('默认超参'), 'ε=0.2, kl=0.02, γ=1, λ=0.95', 'G=6, ε=0.2, β=0.1', 'ε_high=5.0, β=0.1'], [L('MiniMind 脚本'), 'train_ppo.py', 'train_grpo.py', 'train_grpo.py --loss_type cispo']]
            .map(r => h('tr', null, r.map((c, i) => i ? h('td', null, c) : h('th', null, c)))))),
      note(L('MiniMind 的实验观察：PPO 的 Actor 依赖 Critic 给出的优势，而 Critic 自己也要逐步收敛，两者互相拖累，reward 上升缓慢，显存也要多 1.5~2 倍；GRPO 单网络更稳定，reward 稳定上升到 4 左右。')),
      h('h3', null, L('PPO 的 GAE 是怎么算的？')),
      P(L('PPO 的奖励只放在<b>最后一个 token</b> 上，Critic 为每个位置估计价值 V<sub>t</sub>。从后往前计算 TD 误差 δ<sub>t</sub> = r<sub>t</sub> + γV<sub>t+1</sub> − V<sub>t</sub>，再用 λ 做指数加权：A<sub>t</sub> = δ<sub>t</sub> + γλA<sub>t+1</sub>。这样每个 token 都能分到一个“我对最终结果贡献了多少”的估计；GRPO 则简单地把整条回答的优势平均分给每个 token。'))));
    return root;
  },
});
