'use strict';
/* 第 9 章：Pretrain 预训练 */
chapter({
  id: 'pretrain', num: '09', title: L('Pretrain 预训练'), en: 'Next-Token Prediction on Raw Text', color: '#f6d6a8', short: 'Pretrain',
  group: L('训练'),
  lead: L('前面讲的是模型<b>怎么算</b>，从这一章开始讲模型<b>怎么学</b>。预训练让一个随机初始化的模型去读海量纯文本，目标只有一个：<b>预测下一个 token</b>（“词语接龙”）。事实知识、语法、常识都是在这个过程中被压进参数里的。MiniMind 使用 <code>pretrain_t2t.jsonl</code>，每行一个 <code>{"text": "..."}</code>。'),
  render() {
    const root = h('div');
    const words = ['I', 'Ġlove', 'Ġlarge', 'Ġlanguage', 'Ġmodels'];
    const seq = ['<|im_start|>', ...words, '<|im_end|>', '<|endoftext|>', '<|endoftext|>'];
    const ids = [1, ...TOY.ids('I love large language models'), 2, 0, 0];   // MiniMind 真实 token id
    const labels = ids.map(i => (i === 0 ? -100 : i));
    // 每个位置预测下一个 token 的概率：初始 vs 训练后
    const V = 6400;
    const pTrained = [0.08, 0.21, 0.35, 0.62, 0.71, 0.55];
    const ce = (p) => -Math.log(p);
    const npos = 6;                              // x[0..5] 预测 y[1..6]；之后是 padding

    const code = `
class PretrainDataset(Dataset):
    def __getitem__(self, index):
        sample = self.samples[index]                      # {"text": "..."}
        tokens = self.tokenizer(str(sample['text']), add_special_tokens=False,
                                max_length=self.max_length - 2, truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        labels[input_ids == self.tokenizer.pad_token_id] = -100   # padding 不计算损失
        return input_ids, labels

# MiniMindForCausalLM.forward 内部：logits 与 labels 错开一位
x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)

# train_pretrain.py 主循环（节选）
for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
    lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
    with autocast_ctx:                                    # bf16 混合精度
        res = model(input_ids, labels=labels)
        loss = res.loss + res.aux_loss                    # aux_loss：MoE 负载均衡（Dense 时为 0）
        loss = loss / args.accumulation_steps
    scaler.scale(loss).backward()
    if step % args.accumulation_steps == 0 or step == iters:   # 梯度累积
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):   # trainer_utils.py（略去 warmup）
    angle = math.pi * current_step / total_steps
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))         # 余弦退火：lr -> 0.1·lr`;

    let rowIn, rowLab, pairs, lossBars, avgEl, chart;
    const lossCurve = Array.from({ length: 61 }, (_, i) => { const s = i / 60; return [i, 2.3 + 6.46 * Math.exp(-s * 9) + 0.25 * Math.exp(-s * 2) + Math.sin(i * 1.7) * 0.05 * (1 - s)]; });
    const lrCurve = Array.from({ length: 61 }, (_, i) => [i, (0.1 + 0.45 * (1 + Math.cos(Math.PI * i / 60))) * 9]);

    const steps = [
      { t: L('拼接 bos / eos，补 padding'), lines: ['tokens = [self.tokenizer.bos_token_id]', 'input_ids = tokens +'], d: L('文本先编码，然后在头尾加上 <code>&lt;|im_start|&gt;</code>（bos，id 1）和 <code>&lt;|im_end|&gt;</code>（eos，id 2），再用 <code>&lt;|endoftext|&gt;</code>（pad，id 0）补齐到 <code>max_seq_len</code>（MiniMind 预训练默认 340）。'),
        run: (ctx) => ctx.each([...rowIn.children], 70, e => pulse(e)) },
      { t: L('labels：复制一份，padding 设为 -100'), lines: ['labels = input_ids.clone()', 'labels[input_ids =='], d: L('标签就是输入本身。padding 位置被设为 <code>-100</code>，交叉熵会忽略它们。注意：Dataset 里<b>没有</b>错位，错位发生在模型内部。'),
        run: (ctx) => { rowLab.classList.remove('hidden'); ctx.each([...rowLab.children], 60, e => pulse(e)); } },
      { t: L('错开一位：位置 i 预测 token i+1'), lines: ['x, y = logits[..., :-1, :]'], dur: 3200, d: L('<code>logits[:, :-1]</code> 对齐 <code>labels[:, 1:]</code>：看到 <code>&lt;|im_start|&gt;</code> 要预测 <code>I</code>，看到 <code>I</code> 要预测 <code>Ġlove</code>……因果掩码保证每个位置只看得到自己和之前的 token，所以<b>一条样本同时训练了 T−1 个预测任务</b>。'),
        run(ctx) { pairs.classList.remove('hidden'); ctx.each([...pairs.children], 160, e => pulse(e)); } },
      { t: L('刚初始化：每个位置都在瞎猜'), lines: ['loss = F.cross_entropy'], d: L`随机初始化的模型对 6400 个词几乎一视同仁，p(正确) ≈ 1/6400，每个位置的交叉熵 −log p ≈ ln 6400 = <b>${Math.log(V).toFixed(2)}</b>。这就是预训练 loss 曲线的起点。`,
        run() { lossBars.parentElement.classList.remove('hidden'); lossBars.set(Array(npos).fill(Math.log(V)), { max: 9 }); avgEl.innerHTML = L`平均 loss = <b>${Math.log(V).toFixed(2)}</b>`; } },
      { t: L('训练之后：正确答案的概率变高'), lines: ['loss = F.cross_entropy'], dur: 3200, d: L`经过大量文本训练，模型给正确下一个词的概率明显升高，loss 降到 ${(pTrained.reduce((a, p) => a + ce(p), 0) / npos).toFixed(2)}。第一个位置最难（句子开头可以是任何词），越往后上下文越多，越容易猜。<code>-100</code> 的位置不参与平均。`,
        run() { lossBars.set(pTrained.map(ce), { max: 9, fmt: v => `${v.toFixed(2)}  (p=${Math.exp(-v).toFixed(2)})` }); avgEl.innerHTML = L`平均 loss = <b>${(pTrained.reduce((a, p) => a + ce(p), 0) / npos).toFixed(2)}</b>`; } },
      { t: L('反向传播 + 更新：loss 曲线'), lines: ['scaler.scale(loss).backward()', 'clip_grad_norm_', 'scaler.step(optimizer)', 'return lr * (0.1'], dur: 4200,
        d: L('loss 反向传播得到每个参数的梯度，AdamW 沿梯度反方向更新参数。MiniMind 预训练默认：lr = 5e-4、batch 32、梯度累积 8 步、梯度裁剪 1.0、2 个 epoch，学习率按余弦从 lr 降到 0.1·lr（虚线）。'),
        run(ctx) {
          chart.parentElement.classList.remove('hidden');
          chart.plot('lr', lrCurve, '#8a8478', '4 4');
          ctx.each(lossCurve, 30, (_, i) => chart.plot('loss', lossCurve.slice(0, i + 1), '#d9231d'));
        } },
    ];

    root.append(Stepper({
      title: L('一条预训练样本的一生'), code, codeTitle: L('train_pretrain.py / lm_dataset.py（MiniMind 源码节选）'),
      init(stage) {
        rowIn = chipRow(seq.map((t, i) => ({ t: t, sub: ids[i], cls: 'small' })));
        rowLab = chipRow(seq.map((t, i) => ({ t: t, sub: labels[i], cls: 'small' + (labels[i] === -100 ? ' m0' : '') })));
        rowLab.classList.add('reveal', 'hidden');
        pairs = h('div', { class: 'toks reveal hidden' }, Array.from({ length: npos }, (_, i) => h('span', { class: 'chip' }, seq[i], ' → ', h('b', null, seq[i + 1]))));
        lossBars = barChart(Array.from({ length: npos }, (_, i) => `→ ${seq[i + 1]}`));
        avgEl = h('div', { class: 'big-num', style: { fontSize: '17px', marginTop: '6px' } });
        chart = lineChart({ w: 440, h: 190, x0: 0, x1: 60, y0: 0, y1: 9, yticks: [0, 3, 6, 9], xticks: [0, 30, 60], xlabel: L('训练步数（相对）'), ylabel: 'loss / lr' });
        stage.append(
          block('input_ids', rowIn, '[T]'),
          h('div', { style: { marginTop: '10px' } }, block('labels', rowLab, L('-100 = 不计损失'))),
          h('div', { style: { marginTop: '12px' } }, pairs),
          h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, h('div', { class: 'blk-t' }, L('每个位置的交叉熵 −log p(正确的下一个 token)')), lossBars, avgEl),
          h('div', { class: 'reveal hidden', style: { marginTop: '10px' } }, chart));
      },
      steps,
    }));

    root.append(sec(L('预训练学到了什么？'),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('知识')), P(L('“秦始皇是中国历史上的第一位____”：要接对这个词，模型必须把事实存进参数。'))),
        h('div', { class: 'card' }, h('h4', null, L('语言规律')), P(L('语法、搭配、标点、中英混排……都是“下一个词”的统计规律。'))),
        h('div', { class: 'card' }, h('h4', null, L('它还不会做的')), P(L('预训练模型只会续写，不会“回答”。问它“你是谁？”它可能接着编出一堆问题。学会对话格式是下一章 SFT 的事。')))),
      note(L('为什么 loss 不会降到 0？因为语言本身有不确定性：“我今天吃了____” 后面可以是很多词。最好的模型也只能给出正确的概率分布，而不是确定的答案。'), 'tip')));
    return root;
  },
});
