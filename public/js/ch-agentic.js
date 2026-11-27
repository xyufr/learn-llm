'use strict';
/* 第 15 章：Agentic RL */
chapter({
  id: 'agentic', num: '15', title: L('Agentic RL 多轮工具强化学习'), en: 'Multi-turn Rollout · Tool Execution · Delayed Reward', color: '#f0e0b8', short: 'Agentic RL',
  group: L('训练'),
  lead: L('普通 RLAIF 是“一问一答一打分”。<b>Agentic RL</b> 中模型要在一个任务里<b>多次</b>调用工具：思考 → 调用 → 观察结果 → 再调用……直到给出答案，最后才对<b>整条轨迹</b>结算奖励。MiniMind 的 <code>train_agent.py</code> 把模板组织、工具执行、多轮 rollout、延迟奖励串成了一个最小实现。训练数据 <code>agent_rl.jsonl</code> 比对话数据多了一个 <code>gt</code> 字段，作为最终校验目标。'),
  render() {
    const root = h('div');
    const task = L('先把 5 英里换算成公里，再乘以 3，结果是多少？');
    const gt = ['8.05', '24.14'];
    const segs = [
      { k: 'prompt', m: 0, text: '<|im_start|>system\n# Tools … unit_converter, calculate_math …<|im_end|>\n<|im_start|>user\n' + task + '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' },
      { k: 'act', m: 1, text: '<tool_call>\n{"name": "unit_converter", "arguments": {"value": 5, "from_unit": "mile", "to_unit": "km"}}\n</tool_call>' },
      { k: 'obs', m: 0, text: '<|im_end|>\n<|im_start|>user\n<tool_response>\n{"result": 8.047}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' },
      { k: 'act', m: 1, text: '<tool_call>\n{"name": "calculate_math", "arguments": {"expression": "8.047 * 3"}}\n</tool_call>' },
      { k: 'obs', m: 0, text: '<|im_end|>\n<|im_start|>user\n<tool_response>\n{"result": "24.141"}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' },
      { k: 'act', m: 1, text: L('5 英里约 8.05 公里，乘以 3 等于 24.14 公里。') },
    ];
    segs.forEach(s => (s.n = TOY.ids(s.text).length));
    const trajs = [
      { d: L('① 两次调用都对，答案包含 8.05 和 24.14'), parts: [[L('tool 对齐（2 次合法调用 = len(gt)）'), 0.5], [L('GT 命中 2/2：2.5 × 2/2'), 2.5]] },
      { d: L('② 只换算了单位就心算，答案只含 24.14'), parts: [[L('tool 对齐：差 1 次'), -0.5], [L('GT 命中 1/2'), 1.25]] },
      { d: L('③ 调用了不存在的工具 multiply，答错'), parts: [[L('tool 对齐：合法 1 次、非法 1 次 → gap 2'), -1.0], [L('GT 命中 0/2'), 0]] },
      { d: L('④ 不调用工具直接猜“大约 15 公里”'), parts: [[L('长度分'), 0.5], [L('奖励模型分'), -0.8]] },
    ];
    const R = trajs.map(t => Math.max(-3, Math.min(3, round2(t.parts.reduce((a, p) => a + p[1], 0)))));
    const mean = R.reduce((a, b) => a + b, 0) / R.length;
    const std = Math.sqrt(R.reduce((a, b) => a + (b - mean) ** 2, 0) / R.length);
    const A = R.map(v => (v - mean) / (std + 1e-4));

    const code = `
def rollout_single(rollout_engine, tokenizer, messages, tools, max_turns=3, max_new_tokens=256, thinking_ratio=0.5, device="cuda"):
    response_ids, response_mask, response_old_logps = [], [], []
    open_thinking = random.random() < thinking_ratio
    for turn in range(max_turns):
        context = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, tools=tools, open_thinking=open_thinking)
        ...
        rollout_result = rollout_engine.rollout(prompt_ids=input_ids, ..., temperature=0.8)
        response_ids.extend(new_ids)                                    # 模型生成的 token
        response_mask.extend([int(t != tokenizer.eos_token_id) for t in new_ids])   # mask = 1
        response_old_logps.extend(new_logps)
        calls = parse_tool_calls(new_text)
        if not calls:
            break                                                       # 给出最终答案
        unfinished = turn == max_turns - 1
        messages.append({"role": "assistant", "content": new_text})
        for call in calls:
            result = execute_tool(call["name"], call["arguments"], valid_names)
            messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)[:2048]})
        obs_delta = tokenizer(observation, add_special_tokens=False)["input_ids"]   # 环境返回的 token
        response_ids.extend(obs_delta)
        response_mask.extend([0] * len(obs_delta))                     # mask = 0：不参与损失
        response_old_logps.extend([0.0] * len(obs_delta))
    return final_output, final_context, prompt_ids, response_ids, response_mask, response_old_logps, list(all_outputs), unfinished

# calculate_rewards：有工具调用时，按执行结果打分
tool_gap = abs(valid_call_count - len(gt)) + max(0, len(tool_calls) - valid_call_count)
reward += 0.5 if tool_gap == 0 else -0.5 * tool_gap                     # tool 对齐分
final_text = "" if unfinished else answer.split('</tool_call>')[-1]
verified = validate_gt_in_text(final_text, gt) if gt else set()
if gt: reward += 2.5 * len(verified) / len(gt)                          # GT 分
if unfinished: reward -= 0.5                                           # 未完成扣分
reward -= rep_penalty(final_text if final_text else answer)
rewards[idx] = max(min(reward, 3.0), -3.0)                              # 总分 Clip 到 [-3, 3]
# 之后与 GRPO 相同：组内归一化优势（num_generations=4），loss_type 默认 cispo`;

    let lane, trajBox, rows;
    const segEl = (s) => h('div', { class: 'msg ' + (s.k === 'act' ? 'assistant' : s.k === 'obs' ? 'tool' : 'system') + ' reveal hidden', style: { maxWidth: '100%' } },
      h('span', { class: 'role' }, (s.k === 'act' ? L('模型生成 · mask=1') : s.k === 'obs' ? L('环境返回 · mask=0') : L('prompt · 不计损失')) + ` · ${s.n} tokens`), h('pre', null, s.text));
    const show = (i) => (ctx) => { const e = lane.children[i]; e.classList.remove('hidden'); pulse(e, 'fadein'); };
    const steps = [
      { t: L('任务 + 工具 + gt'), lines: ['def rollout_single', 'open_thinking = random.random()'], d: L`样本记作 (x, 𝒯, gt)：问题、可用工具、校验目标 <code>${JSON.stringify(gt)}</code>。rollout 最多 <code>max_turns = 3</code> 轮，以 50% 概率开启思考。`, run: show(0) },
      { t: L('第 1 轮：模型决定先换算单位'), lines: ['rollout_result = rollout_engine.rollout', 'response_mask.extend([int(t != tokenizer.eos_token_id)'], d: L('模型生成的 token 记 <b>mask = 1</b>，同时记录采样时的 log p（old_logps），稍后计算概率比。'), run: show(1) },
      { t: L('执行工具，观察结果'), lines: ['result = execute_tool', 'obs_delta = tokenizer(observation', 'response_mask.extend([0] * len(obs_delta))'], d: L('环境返回的 <code>&lt;tool_response&gt;</code> 以及下一轮的模板前缀被拼到序列后面，记 <b>mask = 0</b>：这些 token 不是模型写的，不能对它们算策略梯度。'), run: show(2) },
      { t: L('第 2 轮：用上一步的结果继续算'), lines: ['calls = parse_tool_calls(new_text)'], d: L('模型看到 8.047，再调用 calculate_math。这就是“观察 → 再规划”。'), run: (c) => { show(3)(c); c.later(500, () => show(4)(c)); } },
      { t: L('第 3 轮：给出最终答案'), lines: ['if not calls:', 'break'], d: L('没有新的 tool_call，rollout 结束。整条轨迹 τ = (a₁, o₁, a₂, o₂, a₃)。'), run: show(5) },
      { t: L('对整条轨迹结算奖励（延迟奖励）'), lines: ['tool_gap =', 'reward += 0.5 if tool_gap', 'reward += 2.5 * len(verified)', 'if unfinished', 'rewards[idx] = max(min(reward'], dur: 4600,
        d: L`同一任务采样 G = 4 条轨迹，分别打分。R(τ) = R<sub>tool</sub> + R<sub>answer</sub> + R<sub>format</sub> + R<sub>rm</sub> − R<sub>unfinished</sub>，最后截断到 [−3, 3]。只有第一条两次都调对、答案完整。`,
        run(ctx) { trajBox.classList.remove('hidden'); ctx.each(rows, 300, (e, i) => { e.classList.remove('hidden'); e.querySelector('.r-val').textContent = R[i].toFixed(2); }); } },
      { t: L('优势广播到轨迹里每一个模型 token'), lines: ['loss_type'], dur: 4600,
        d: L`组内归一化：A = (R − ${mean.toFixed(2)}) / ${std.toFixed(2)}。轨迹 ① 的优势 <b>+${A[0].toFixed(2)}</b> 被赋给它所有 mask = 1 的 token（三段绿色），环境 token 不受影响。奖励直到最后才出现，却决定了前面每一步调用的命运——这就是 Agentic RL 的<b>信用分配</b>难题。`,
        run(ctx) {
          ctx.each(rows, 150, (e, i) => { const b = e.querySelector('.bar-fill'); const pct = Math.min(1, Math.abs(A[i]) / 2) * 50; b.style.left = (A[i] >= 0 ? 50 : 50 - pct) + '%'; b.style.width = pct + '%'; b.classList.toggle('neg', A[i] < 0); e.querySelector('.r-adv').textContent = (A[i] >= 0 ? '+' : '') + A[i].toFixed(2); });
          ctx.later(700, () => [...lane.children].forEach((e, i) => { if (segs[i].m) { e.style.boxShadow = '0 0 0 2px #2f9a3c'; e.querySelector('.role').textContent += ` · A = +${A[0].toFixed(2)}`; } else e.classList.add('off'); }));
        } },
    ];

    root.append(Stepper({
      title: L('一条 Agent 轨迹：rollout → reward → update'), code, codeTitle: L('train_agent.py（MiniMind 源码节选）'),
      init(stage) {
        lane = h('div', { class: 'msgs' }, segs.map(segEl));
        rows = trajs.map((t, i) => h('div', { class: 'resp reveal hidden' }, h('span', { class: 'r-id' }, '①②③④'[i]),
          h('span', null, t.d, h('div', { class: 'lbl', style: { fontSize: '11.5px' } }, t.parts.map(p => `${p[0]} ${p[1] >= 0 ? '+' : ''}${p[1]}`).join(L('；')))),
          h('span', { class: 'r-val' }, '—'),
          h('div', null, h('div', { class: 'bar-track', style: { height: '14px' } }, h('div', { style: { position: 'absolute', left: '50%', top: 0, bottom: 0, borderLeft: '1px solid #bbb' } }), h('div', { class: 'bar-fill', style: { left: '50%', width: '0' } })), h('div', { class: 'r-adv', style: { font: '600 11px var(--mono)', textAlign: 'center' } }))));
        trajBox = h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, h('div', { class: 'blk-t' }, L('G = 4 条轨迹的奖励与优势')), rows);
        stage.append(lane, trajBox);
      },
      steps,
    }));

    root.append(sec(L('训推分离：rollout engine'),
      P(L('多轮 rollout 很慢（生成 → 执行工具 → 再生成）。MiniMind 把<b>参数更新</b>和<b>轨迹展开</b>拆开：训练侧负责优化策略；rollout 侧可以是本地 <code>generate</code>，也可以是 sglang 推理服务，负责高吞吐采样；训练完再把新权重同步过去。目前是<b>同步</b>模式（采样完一批再更新），已经具备 OpenRLHF / verl / slime 这类大规模 RL 框架的雏形。')),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('为什么不用奖励模型给轨迹打分？')), P(L('长链路、可执行的语义很难被一个静态的奖励模型看全，容易被“钻空子”（reward hacking）。Agent 场景更依赖<b>环境反馈</b>：代码是否跑通、答案是否命中 gt。'))),
        h('div', { class: 'card' }, h('h4', null, L('为什么环境 token 的 mask = 0？')), P(L('策略梯度优化的是“模型自己的决策”。工具返回什么由环境决定，若对它们求梯度，模型会被奖励去“预测/编造”工具结果。'))))));
    return root;
  },
});
