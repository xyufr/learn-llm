'use strict';
/* 第 16 章：自适应思考 */
chapter({
  id: 'think', num: '16', title: L('自适应思考'), en: 'Adaptive Thinking — <think> on demand', color: '#e6dcf7', short: L('自适应思考'),
  group: L('训练'),
  lead: L('推理模型会先在 <code>&lt;think&gt;…&lt;/think&gt;</code> 里写出思考过程再作答，难题更准，但简单问题也想半天就是浪费。MiniMind 没有单独训练一个“思考模型”，而是把“是否显式思考”下沉到 <b>chat template</b>：同一个模型，用 <code>open_thinking</code> 开关切换；训练时混合<b>空思考</b>与<b>真思考</b>的数据，并用奖励约束思考长度，让模型逐步学会“该想时想、该直答时直答”。'),
  render() {
    const root = h('div');
    const Q = L('一个班 40 人，男生比女生多 6 人，男生有几人？');
    const T0 = '<|im_start|>user\n' + Q + '<|im_end|>\n<|im_start|>assistant\n';
    const thinkTxt = L('设女生 x 人，则男生 x+6 人。\nx + (x+6) = 40 → x = 17。\n男生 = 17 + 6 = 23。');
    const thinkReward = (n) => (n >= 20 && n <= 300 ? 1.0 : -0.5);

    const code = `
# ---- chat_template（Jinja，节选）：开关只影响 assistant 开头注入什么 ----
# {%- if add_generation_prompt %}
#     {{- '<|im_start|>assistant\\n' }}
#     {%- if open_thinking is defined and open_thinking is true %}
#         {{- '<think>\\n' }}                      # 开：只放一个开始标签，模型接着写思考
#     {%- else %}
#         {{- '<think>\\n\\n</think>\\n\\n' }}        # 关：注入空思考，模型直接回答
#     {%- endif %}
# {%- endif %}

# ---- SFT：空思考 80% 概率被删掉，20% 保留（lm_dataset.py）----
def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    if '<think>\\n\\n</think>\\n\\n' in prompt_content:
        if random.random() > empty_think_ratio:
            prompt_content = prompt_content.replace('<think>\\n\\n</think>\\n\\n', '')
    return prompt_content

# ---- RLAIF：一半样本开启思考（RLAIFDataset）----
use_thinking = random.random() < self.thinking_ratio          # thinking_ratio = 0.5
prompt = self.tokenizer.apply_chat_template(conversations[:-1], tokenize=False,
                                            open_thinking=use_thinking, add_generation_prompt=True)

# ---- 奖励：约束思考长度与格式（train_grpo.py）----
if '</think>' in response:
    thinking_content, answer_content = response.split('</think>', 1)
    rewards[idx] += 1.0 if 20 <= len(thinking_content.strip()) <= 300 else -0.5
    rewards[idx] += 0.25 if response.count('</think>') == 1 else -0.25

# ---- 推理时切换（OpenAI 兼容 API）----
response = client.chat.completions.create(
    model="minimind", messages=[{"role": "user", "content": "你是谁？"}],
    extra_body={"chat_template_kwargs": {"open_thinking": True}})`;

    let off, on, mix, chart, dots = [];
    const pre = (txt) => h('pre', { style: { margin: '0', font: '12px/1.55 var(--mono)', whiteSpace: 'pre-wrap', background: '#faf8f3', border: '1px solid var(--line)', borderRadius: '8px', padding: '8px 10px', minHeight: '120px' } }, txt);
    const add = (el, txt, color) => { const s = h('span', { style: { background: color, borderRadius: '3px' } }, txt); el.append(s); return s; };
    const typeInto = (ctx, el, txt, color, ms = 22) => { const s = add(el, '', color); [...txt].forEach((ch, i) => ctx.later(i * ms, () => { s.textContent += ch; })); return txt.length * ms; };
    const steps = [
      { t: L('open_thinking = 0：注入空思考'), lines: ["{{- '<think>\\n\\n</think>\\n\\n' }}"], dur: 3200,
        d: L('模板在 assistant 开头直接写好 <code>&lt;think&gt;\\n\\n&lt;/think&gt;\\n\\n</code>，思考区已经“关上”了，模型只能直接回答。'),
        run(ctx) { add(off, '<think>\n\n</think>\n\n', '#e6dcf7'); ctx.later(400, () => typeInto(ctx, off, L('男生有 23 人。<|im_end|>'), '#cfeac4', 40)); } },
      { t: L('open_thinking = 1：只放一个 <think>'), lines: ["{{- '<think>\\n' }}"], dur: 4600,
        d: L('模板只放一个开始标签，模型会先写思考过程，自己输出 <code>&lt;/think&gt;</code>（id 26），再写答案。同一份权重，两种行为。'),
        run(ctx) { add(on, '<think>\n', '#e6dcf7'); const t = typeInto(ctx, on, thinkTxt + '\n</think>\n\n', '#f1ebfa', 18); ctx.later(t + 100, () => typeInto(ctx, on, L('男生有 23 人。<|im_end|>'), '#cfeac4', 40)); } },
      { t: L('SFT：让模型见过两种格式'), lines: ['def post_processing_chat', 'empty_think_ratio=0.2'], dur: 4000,
        d: L('训练数据中带 <code>reasoning_content</code> 的样本会渲染出完整思考；其余样本的空思考标签以 80% 概率被删除、20% 保留。模型因此同时见过：完整思考、空思考、没有思考标签三种形态。'),
        run(ctx) {
          mix.closest('.reveal').classList.remove('hidden');
          const kinds = ['think', 'empty', 'none', 'none', 'think', 'none', 'empty', 'none', 'think', 'none', 'none', 'think'];
          mix.innerHTML = '';
          kinds.forEach((k, i) => ctx.later(i * 90, () => mix.append(h('span', { class: 'tok small newm ' + (k === 'think' ? 'think' : k === 'empty' ? '' : 'm0') }, k === 'think' ? L('<think>…推理…</think>') : k === 'empty' ? '<think></think>' : L('（无标签）')))));
        } },
      { t: L('RLAIF：一半样本开启思考'), lines: ['use_thinking = random.random() < self.thinking_ratio', 'open_thinking=use_thinking'], d: L('强化学习阶段，每个问题以 <code>thinking_ratio = 0.5</code> 的概率用“开启思考”的模板去采样，两种模式都会得到奖励信号。') },
      { t: L('奖励约束思考长度'), lines: ["rewards[idx] += 1.0 if 20 <= len(thinking_content", "rewards[idx] += 0.25 if response.count('</think>')"], dur: 4600,
        d: L('思考内容在 20~300 字之间 +1.0，太短（敷衍）或太长（绕圈）都 −0.5；<code>&lt;/think&gt;</code> 恰好出现一次 +0.25，否则 −0.25。这些格式分与奖励模型分相加，推动模型把思考控制在“够用就好”的长度。'),
        run(ctx) {
          chart.closest('.reveal').classList.remove('hidden');
          chart.plot('r', Array.from({ length: 121 }, (_, i) => { const n = i * 5; return [n, thinkReward(n) + 0.25]; }), '#8d63c9');
          dots.forEach(d => d.remove()); dots = [];
          [[8, L('8 字')], [150, L('150 字')], [520, L('520 字')]].forEach(([n, l], k) => ctx.later(k * 400, () => dots.push(chart.dot(n, thinkReward(n) + 0.25, '#1d1b18', `${l}: ${(thinkReward(n) + 0.25).toFixed(2)}`))));
        } },
      { t: L('推理时按需切换'), lines: ['extra_body={"chat_template_kwargs": {"open_thinking": True}}'], d: L('CLI（<code>--open_thinking 1</code>）、OpenAI 兼容 API、WebUI 都支持这个开关。注意：README 提到，同时开启思考与工具调用时，小模型还不太能稳定输出思考过程，因为缺少两者同时出现的训练数据。') },
    ];

    root.append(Stepper({
      title: L('同一个模型，两种回答方式'), code, codeTitle: L('chat_template / lm_dataset.py / train_grpo.py（节选）'),
      init(stage) {
        off = pre(T0); on = pre(T0);
        mix = h('div', { class: 'toks' });
        chart = lineChart({ w: 420, h: 170, x0: 0, x1: 600, y0: -0.5, y1: 1.5, xticks: [0, 20, 300, 600], yticks: [-0.5, 0, 0.5, 1, 1.5], xlabel: L('思考字数'), ylabel: L('思考相关奖励') });
        stage.append(
          h('div', { class: 'vs' }, h('div', null, h('div', { class: 'blk-t' }, 'open_thinking = 0'), off), h('div', null, h('div', { class: 'blk-t' }, 'open_thinking = 1'), on)),
          h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, h('div', { class: 'blk-t' }, L('SFT 数据中的思考格式（示意）')), mix),
          h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, chart));
      },
      steps,
    }));

    root.append(sec(L('为什么叫“自适应”？'),
      P(L('“自适应”体现在两个层面：一是<b>使用者</b>可以按需切换（简单闲聊关掉、数学题打开）；二是模型在训练中见过“空思考也能答对”和“难题需要思考”两类样本，并被奖励约束思考长度，从而在开启思考时也会根据题目难度调整思考的长短。')),
      note(L('2026-03 起 MiniMind 移除了独立的 <code>train_reason.py</code> 和 <code>reason_*.pth</code> 权重，统一通过 chat template + SFT + RLAIF 实现思考能力。思考数据主要来自对 Qwen3 系列推理数据的蒸馏（见下一章“黑盒蒸馏”）。'), 'tip')));
    return root;
  },
});
