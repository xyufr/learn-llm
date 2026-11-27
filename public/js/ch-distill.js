'use strict';
/* 第 17 章：模型蒸馏 */
chapter({
  id: 'distill', num: '17', title: L('模型蒸馏'), en: 'Knowledge Distillation — black-box & white-box', color: '#d0e8ee', short: L('蒸馏'),
  group: L('训练'),
  lead: L('蒸馏让小模型（学生）向大模型（教师）学习。<b>黑盒蒸馏</b>只拿教师生成的文本做 SFT（硬标签），MiniMind 主线大量使用这种方式，例如用 qwen3-4b 合成的工具调用数据、Qwen3 的推理数据。<b>白盒蒸馏</b>更进一步：直接拟合教师在每个位置上的<b>整个概率分布</b>（软标签），学生不仅学到“标准答案”，还学到教师对各个候选词的相对偏好。'),
  render() {
    const root = h('div');
    const words = [L('苹果'), L('香蕉'), L('西瓜'), L('草莓'), L('葡萄'), L('芒果'), L('橙子'), L('榴莲')];
    const zt = [4.2, 3.1, 2.6, 2.9, 1.8, 2.2, 1.6, 0.3];          // 教师 logits
    const zs0 = [2.1, 2.4, 0.9, 1.1, 1.9, 0.4, 1.2, 1.5];         // 学生 logits（训练前）
    const label = 0;                                              // 数据里的真实下一个词：苹果
    const ALPHA = 0.5, TEMP = 1.5;                                // train_distillation.py 默认
    const sm = (z, T) => M.softmax(z.map(v => v / T));
    const pt = sm(zt, TEMP);
    const klOf = (zs) => { const ps = sm(zs, TEMP); return pt.reduce((a, t, i) => a + t * Math.log(t / ps[i]), 0); };
    const terms = (zs) => { const ps = sm(zs, TEMP); return pt.map((t, i) => t * Math.log(t / ps[i])); };
    const ceOf = (zs) => -Math.log(M.softmax(zs)[label]);
    const lerp = (k) => zs0.map((v, i) => v + (zt[i] - v) * k);

    const code = `
def distillation_loss(student_logits, teacher_logits, temperature=1.0, reduction='batchmean'):
    with torch.no_grad():
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1).detach()   # 软标签
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    kl = F.kl_div(student_log_probs, teacher_probs, reduction=reduction)       # KL(p_t || p_s)
    return (temperature ** 2) * kl                                             # 乘 T² 保持梯度量级

# train_distillation.py 主循环（节选）
loss_mask = (labels[..., 1:] != -100).float()                                  # 只在回复部分
with autocast_ctx:
    res = model(input_ids)                                                     # 学生
    student_logits = res.logits[..., :-1, :].contiguous()
with torch.no_grad():                                                          # 教师冻结
    teacher_logits = teacher_model(input_ids).logits[..., :-1, :].contiguous()
    teacher_logits = teacher_logits[..., :student_logits.size(-1)]             # 对齐词表
# 1) Ground-Truth CE（硬标签）
ce_loss = F.cross_entropy(student_logits.view(-1, student_logits.size(-1)), shift_labels.view(-1),
                          ignore_index=-100, reduction='none')
ce_loss_raw = torch.sum(ce_loss * loss_mask_flat) / (loss_mask_flat.sum() + 1e-8)
# 2) Distillation Loss（软标签）
distill_loss = distillation_loss(student_logits.view(-1, V)[loss_mask_flat == 1],
                                 teacher_logits.view(-1, V)[loss_mask_flat == 1], temperature=temperature)
# 3) 总损失 = alpha * CE + (1 - alpha) * Distill       默认 alpha=0.5, temperature=1.5
loss = (alpha * ce_loss + (1 - alpha) * distill_loss) / args.accumulation_steps`;

    let cT, cS, cK, info, zsNow = zs0.slice();
    const pct = (v) => (v * 100).toFixed(1) + '%';
    const steps = [
      { t: L('同一段输入，教师和学生各算一遍'), lines: ['res = model(input_ids)', 'teacher_logits = teacher_model(input_ids)'], d: L('输入 “我最喜欢的水果是”，看下一个位置（这里只画 8 个候选词）。教师在 <code>no_grad</code> 下前向，参数冻结；两者必须<b>共用同一个分词器</b>，词表才能逐位对齐。'),
        run: () => { info.innerHTML = L('教师：大模型（如 MoE 版）；学生：要训练的小模型'); } },
      { t: L`教师的软标签：softmax(z / T)，T = ${TEMP}`, lines: ['teacher_probs = F.softmax(teacher_logits / temperature'], dur: 3200,
        d: L`硬标签只说“答案是苹果”；软标签还说“香蕉、草莓也挺可能，榴莲不太可能”。温度 T > 1 让分布更平，放大这些<b>“暗知识”</b>。`,
        run() { cT.set(pt, { max: 0.6, fmt: pct }); } },
      { t: L('学生的分布'), lines: ['student_log_probs = F.log_softmax(student_logits / temperature'], d: L('训练前，学生的分布与教师差别很大：它更偏向香蕉，还给了榴莲不少概率。'),
        run() { cS.set(sm(zsNow, TEMP), { max: 0.6, fmt: pct }); } },
      { t: L('KL(p_t ‖ p_s)：逐词的差异'), lines: ['kl = F.kl_div(student_log_probs, teacher_probs', 'return (temperature ** 2) * kl'], dur: 3600,
        d: L`KL = Σ p<sub>t</sub>·log(p<sub>t</sub>/p<sub>s</sub>)。教师认为可能、学生却没给够概率的词（如苹果）贡献最大。本例 KL = ${klOf(zs0).toFixed(3)}，乘 T² = ${(TEMP * TEMP).toFixed(2)} 后为 <b>${(klOf(zs0) * TEMP * TEMP).toFixed(3)}</b>（温度会把梯度缩小 1/T²，乘回来保持量级）。`,
        run() { cK.closest('.reveal').classList.remove('hidden'); cK.set(terms(zsNow), { max: 0.5, fmt: v => v.toFixed(3) }); } },
      { t: L('再加上硬标签的交叉熵'), lines: ['ce_loss = F.cross_entropy', 'ce_loss_raw ='], d: L`数据里真实的下一个词是“苹果”：CE = −log p<sub>s</sub>(苹果) = <b>${ceOf(zs0).toFixed(3)}</b>（T = 1）。总损失 = ${ALPHA}·CE + ${1 - ALPHA}·T²·KL = <b>${(ALPHA * ceOf(zs0) + (1 - ALPHA) * klOf(zs0) * TEMP * TEMP).toFixed(3)}</b>。`,
        run() { info.innerHTML = `loss = ${ALPHA}×${ceOf(zs0).toFixed(3)} + ${1 - ALPHA}×${(klOf(zs0) * TEMP * TEMP).toFixed(3)} = <b>${(ALPHA * ceOf(zs0) + (1 - ALPHA) * klOf(zs0) * TEMP * TEMP).toFixed(3)}</b>`; } },
      { t: L('训练：学生的分布逐渐靠近教师'), lines: ['loss = (alpha * ce_loss + (1 - alpha) * distill_loss)'], dur: 4600,
        d: L('随着训练进行，学生的 logits 被拉向教师，KL 下降，CE 也下降——学生不仅学会了“苹果”，还学会了教师对其它水果的排序。'),
        run(ctx) {
          [0.25, 0.5, 0.75, 0.95].forEach((k, i) => ctx.later(i * 700, () => {
            zsNow = lerp(k);
            cS.set(sm(zsNow, TEMP), { max: 0.6, fmt: pct });
            cK.set(terms(zsNow), { max: 0.5, fmt: v => v.toFixed(3) });
            const kl = klOf(zsNow) * TEMP * TEMP, ce = ceOf(zsNow);
            info.innerHTML = L`step ${i + 1}：CE = ${ce.toFixed(3)}，T²·KL = ${kl.toFixed(3)}，loss = <b>${(ALPHA * ce + (1 - ALPHA) * kl).toFixed(3)}</b>`;
          }));
        } },
    ];

    root.append(Stepper({
      title: L('白盒蒸馏：拟合教师的整个分布'), code, codeTitle: L('train_distillation.py（MiniMind 源码节选）'),
      init(stage) {
        zsNow = zs0.slice();
        cT = barChart(words); cS = barChart(words); cK = barChart(words);
        info = h('div', { class: 'big-num', style: { fontSize: '15px', marginTop: '8px' } });
        stage.append(msgEl('user', L('我最喜欢的水果是 ___')),
          h('div', { class: 'vs', style: { marginTop: '12px' } }, h('div', null, h('div', { class: 'blk-t' }, L('教师 p_t（软标签）')), cT), h('div', null, h('div', { class: 'blk-t' }, L('学生 p_s')), cS)),
          h('div', { class: 'reveal hidden', style: { marginTop: '12px', maxWidth: '50%' } }, h('div', { class: 'blk-t' }, L('逐词 KL 贡献 p_t·log(p_t/p_s)')), cK), info);
        cT.set(words.map(() => 0), { max: 1, fmt: () => '' }); cS.set(words.map(() => 0), { max: 1, fmt: () => '' });
      },
      steps,
    }));

    /* 互动：温度 */
    const tChart = barChart(words);
    const tOut = h('output', null, '1.50');
    const updT = (T) => { tChart.set(sm(zt, T), { max: 1, fmt: pct }); tOut.textContent = (+T).toFixed(2); };
    root.append(sec(L('试一试：温度如何改变软标签'),
      h('div', { class: 'panel' }, h('div', { class: 'panel-h' }, h('span', { class: 'anim-badge' }, L('互动')), L('教师分布 softmax(z / T)')),
        h('label', { class: 'slider' }, h('span', { style: { width: '80px' } }, L('温度 T')), h('input', { type: 'range', min: 0.3, max: 5, step: 0.1, value: 1.5, oninput: (e) => updT(e.target.value) }), tOut),
        tChart),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('黑盒蒸馏')), P(L('L = CE(y<sub>teacher</sub>, p<sub>student</sub>)。只需要教师的<b>输出文本</b>，任何闭源 API 都能当教师，本质就是在教师生成的数据上做 SFT。学到的是答案、风格和行为模式。'))),
        h('div', { class: 'card' }, h('h4', null, L('白盒蒸馏')), P(L('L = α·CE + (1−α)·T²·KL(p<sub>t</sub><sup>T</sup> ‖ p<sub>s</sub><sup>T</sup>)。需要教师的 logits（必须能拿到权重、且词表一致），信息量更大。MiniMind 的 <code>train_distillation.py</code> 演示了 MoE 教师 → Dense 学生的组合。'))),
        h('div', { class: 'card' }, h('h4', null, L('与第 06 章的联系')), P(L('这里的温度和采样时的温度是同一个东西：都是在 softmax 之前把 logits 除以 T。')))),
      note(L('恭喜你走完了从“随机初始化”到“会思考、会用工具的助手”的完整训练流程。下一步，去 <a href="https://github.com/jingyaogong/minimind" target="_blank" rel="noopener">MiniMind 仓库</a>亲手跑一遍吧！'), 'tip')));
    updT(1.5);
    return root;
  },
});
