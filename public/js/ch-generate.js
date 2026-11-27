'use strict';
/* 第 8 章：自回归生成 + KV Cache */
chapter({
  id: 'generate', num: '08', title: L('自回归生成与 KV Cache'), en: 'hello + world → … — the generation loop', color: '#f2a7a0', short: L('生成'),
  group: L('串起来'),
  lead: L('图中最上方的 <b>hello + world</b> 表示：新生成的 token 会被<b>拼接</b>到输入后面，再送回模型预测下一个，如此循环，直到生成结束符 <code>&lt;|im_end|&gt;</code> 或达到最大长度。这就是<b>自回归（autoregressive）</b>生成。为了不重复计算历史 token，推理时会缓存每层注意力的 K 和 V —— <b>KV Cache</b>。'),
  render() {
    const root = h('div');
    const prompt = ['I', ' love', ' large'];
    const gen = [[' language', 0.71], [' models', 0.64], ['<|im_end|>', 0.58]];
    const LAYERS = 3;

    const code = `
@torch.inference_mode()
def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
    input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)
    past_key_values = kwargs.pop("past_key_values", None)
    finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
    for _ in range(max_new_tokens):
        past_len = past_key_values[0][0].shape[1] if past_key_values else 0
        outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
        logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
        ...                                                       # repetition_penalty / top_k / top_p（第 06 章）
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1) if do_sample else torch.argmax(logits, dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token], dim=-1)   # hello + world
        past_key_values = outputs.past_key_values if use_cache else None
        if eos_token_id is not None:
            finished |= next_token.squeeze(-1).eq(eos_token_id)   # 生成 <|im_end|>（id 2）就停
            if finished.all(): break
    return input_ids

# 每一层的注意力里（见 03.1 章）：新 token 的 K/V 追加到缓存末尾
#   xk = torch.cat([past_key_value[0], xk], dim=1)
#   xv = torch.cat([past_key_value[1], xv], dim=1)`;

    let seqEl, model, kvGrid, counter, outTok, stats;
    let seq = [], cacheLen = 0, computed = 0;
    const tokEl = (t, cls = '') => h('span', { class: 'tok ' + cls + (t.startsWith('<|') ? ' special' : '') }, TOY.show(t));
    const renderKV = (newFrom) => {
      kvGrid.innerHTML = '';
      kvGrid.style.gridTemplateColumns = `90px repeat(${Math.max(cacheLen, 1)}, 28px)`;
      for (let l = 0; l < LAYERS; l++) for (const kind of ['k', 'v']) {
        kvGrid.append(h('span', { class: 'lbl', style: { fontSize: '11px' } }, L`层 ${l + 1} · ${kind.toUpperCase()}`));
        for (let j = 0; j < Math.max(cacheLen, 1); j++) kvGrid.append(h('i', { class: j < cacheLen ? kind + (j >= newFrom ? ' new' : '') : '' }));
      }
    };
    const step = (ctx, feed, out, isPrefill) => {
      [...seqEl.children].forEach((e, i) => e.classList.toggle('pick', i >= seq.length - feed));
      model.classList.add('busy');
      counter.innerHTML = L`本步输入 <b>${feed}</b> 个 token`;
      const before = cacheLen;
      ctx.later(500, () => { cacheLen += feed; computed += feed; renderKV(before); });
      ctx.later(1100, () => {
        model.classList.remove('busy');
        outTok.innerHTML = ''; outTok.append(tokEl(out[0], 'newm'), h('span', { class: 'lbl', style: { marginLeft: '8px' } }, `p = ${out[1]}`));
      });
      ctx.later(1700, () => {
        seq.push(out[0]);
        const e = tokEl(out[0], 'newm');
        seqEl.append(e);
        fly(ctx, outTok.firstChild, e, { dur: 500 });
        [...seqEl.children].forEach(x => x.classList.remove('pick'));
        stats.innerHTML = L`累计计算 token 数：<b>${computed}</b>（无缓存需 ${noCache(seq.length)}）`;
      });
    };
    const noCache = (n) => { let s = 0; for (let len = prompt.length; len < n; len++) s += len; return s; };

    const steps = [
      { t: L('输入 prompt'), lines: 'def generate(self', d: L('对话模板处理后的 prompt（这里简化为 3 个 token）。'),
        run: (ctx) => ctx.each([...seqEl.children], 120, e => pulse(e)) },
      { t: L('Prefill：一次处理整个 prompt'), lines: ['past_len = past_key_values[0][0].shape[1]', 'outputs = self.forward(input_ids[:, past_len:]'], dur: 3200,
        d: L('第一次前向把 3 个 token 并行送进模型（GPU 擅长这种并行），同时把每一层每个位置的 K、V 存进缓存。输出最后位置的预测：<code>Ġlanguage</code>。'),
        run: (ctx) => step(ctx, 3, gen[0], true) },
      { t: L('Decode 第 1 步：只喂新 token'), lines: ['outputs = self.forward(input_ids[:, past_len:]', 'xk = torch.cat([past_key_value[0], xk]', 'input_ids = torch.cat([input_ids, next_token]'], dur: 3200,
        d: L('新 token <code>Ġlanguage</code> 的 Q 需要和<b>所有历史</b> K/V 做注意力，但历史的 K/V 已经在缓存里了，只需算这 1 个新 token 的 K/V 并追加（红框）。'),
        run: (ctx) => step(ctx, 1, gen[1]) },
      { t: L('Decode 第 2 步'), lines: ['past_key_values = outputs.past_key_values', 'outputs = self.forward(input_ids[:, past_len:]'], dur: 3200,
        d: L('同样只输入 1 个 token。模型预测出 <code>&lt;|im_end|&gt;</code>。'),
        run: (ctx) => step(ctx, 1, gen[2]) },
      { t: L('遇到结束符，停止'), lines: ['finished |= next_token', 'if finished.all(): break'], dur: 3600,
        d: L`生成结束。去掉特殊 token 后，DeTokenizer 输出 “I love large language models”。KV Cache 让每一步 decode 的计算量与序列长度无关（注意力本身仍需读取全部缓存），代价是显存：每个 token 要缓存 2 × 层数 × KV 头数 × head_dim 个数，minimind-3 为 2×8×4×96 = 6144 个（bf16 约 12KB）。这正是 GQA 要减少 KV 头数的原因。`,
        run() { model.textContent = 'MiniMind ✓'; } },
    ];

    root.append(Stepper({
      title: L('自回归生成循环（带 KV Cache）'), code, codeTitle: L('MiniMindForCausalLM.generate（MiniMind 源码节选）'),
      init(stage) {
        seq = prompt.slice(); cacheLen = 0; computed = 0;
        seqEl = h('div', { class: 'toks', style: { minHeight: '40px' } }, prompt.map(t => tokEl(t)));
        model = h('div', { class: 'model-box' }, 'MiniMind', h('div', { style: { font: '12px var(--sans)', fontStyle: 'normal', color: '#5b4a6e' } }, 'Embedding → K × Layer → Norm → LM Head'));
        outTok = h('div', { class: 'toks', style: { minHeight: '36px' } });
        counter = h('div', { class: 'lbl' }, L('　'));
        kvGrid = h('div', { class: 'kv' });
        stats = h('div', { class: 'lbl', style: { marginTop: '8px' } }, L('　'));
        stage.append(
          block(L('序列 input_ids'), seqEl),
          h('div', { class: 'row-flex', style: { margin: '18px 0', alignItems: 'center' } }, h('div', { class: 'op' }, '↓'), model, h('div', { class: 'op' }, '→'), block(L('下一个 token'), outTok), counter),
          block('KV Cache', kvGrid, L('每格 = 某层某位置的 K 或 V')), stats);
        renderKV(0);
      },
      steps,
    }));

    root.append(sec(L('训练 vs 推理'),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('训练：并行（Teacher Forcing）')), P(L('整段文本一次性输入，借助因果掩码，T 个位置同时学习“预测下一个词”，一次前向就得到 T 个损失。不需要循环，也不需要 KV Cache。'))),
        h('div', { class: 'card' }, h('h4', null, L('推理：串行')), P(L('下一个 token 依赖上一个 token 的采样结果，只能一步一步生成。Prefill 阶段受算力限制，Decode 阶段主要受显存带宽限制（每步都要读一遍全部权重和缓存）。')))),
      h('h3', null, L('回顾整条链路')),
      h('div', { class: 'where', style: { fontSize: '13px' } },
        ['"hello"', 'Tokenizer', 'Embedding', 'Transformer ×K (GQA + MoE)', 'RMSNorm', 'Linear', 'SoftMax', 'DeTokenizer', '"world"'].flatMap((s, i) => [i ? h('span', { class: 'where-arrow' }, '→') : null, h('span', { class: i === 0 || i === 8 ? 'where-io' + (i ? ' out' : '') : 'where-step', style: { '--c': '#e8e0d0' } }, s)])),
      P(L('恭喜你走完了一个大语言模型的完整前向过程！想亲手训练一个？去 <a href="https://github.com/jingyaogong/minimind" target="_blank" rel="noopener">MiniMind</a> 仓库，跟着它的预训练 → SFT → 偏好优化流程，在个人 GPU 上几小时就能从零训练出一个会聊天的小模型。想更深入理解原始 Transformer 的每一行代码，推荐 <a href="https://nlp.seas.harvard.edu/annotated-transformer/" target="_blank" rel="noopener">The Annotated Transformer</a>。'))));
    return root;
  },
});
