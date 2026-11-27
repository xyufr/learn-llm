'use strict';
/* 第 11 章：LoRA */
chapter({
  id: 'lora', num: '11', title: L('LoRA 低秩适配'), en: 'Low-Rank Adaptation — freeze W, learn ΔW = B·A', color: '#e2d4f0', short: 'LoRA',
  group: L('训练'),
  lead: L('全参数微调要为每个参数存梯度和优化器状态，显存开销大，还容易“学了新的忘了旧的”。<b>LoRA</b> 冻结原始权重 W，只在旁边加一条低秩旁路：<code>h = Wx + B·A·x</code>，其中 A 是 <code>r × d</code>、B 是 <code>d × r</code>，r 远小于 d。微调时只训练 A 和 B，训练完还可以把 B·A 直接加回 W，推理零额外开销。'),
  render() {
    const root = h('div');
    const D = 8, R = 2;
    const r = rng(11);
    const W = randMat(r, D, D, 0.7);
    const A = randMat(r, R, D, 0.5);                   // 真实实现中 std=0.02，这里放大以便观察
    const Bt = randMat(r, D, R, 0.6);                  // “训练后”的 B
    const dW = M.matmul(Bt, A);
    const x = Array.from({ length: D }, () => round2(randn(r)));
    const Wx = M.matmul(W, x.map(v => [v])).map(r => r[0]);
    const Ax = M.matmul(A, x.map(v => [v])).map(r => r[0]);
    const BAx = M.matmul(Bt, Ax.map(v => [v])).map(r => r[0]);
    const Wm = M.add(W, dW);
    // MiniMind-3 中真实的 LoRA 参数量：只给 in == out 的线性层（q_proj、o_proj）加 LoRA
    const d = 768, rank = 16, NL = 8;
    const loraParams = 2 * NL * (2 * d * rank);

    const code = `
class LoRA(nn.Module):
    def __init__(self, in_features, out_features, rank, lora_alpha=None):
        super().__init__()
        self.rank = rank
        scaling = (rank if lora_alpha is None else lora_alpha) / rank   # 默认 alpha = rank -> 1.0
        self.register_buffer("scaling", torch.tensor(scaling, dtype=torch.float32))
        self.A = nn.Linear(in_features, rank, bias=False)    # 低秩矩阵 A：d -> r
        self.B = nn.Linear(rank, out_features, bias=False)   # 低秩矩阵 B：r -> d
        self.A.weight.data.normal_(mean=0.0, std=0.02)       # A 高斯初始化
        self.B.weight.data.zero_()                           # B 全 0 初始化 => 一开始 ΔW = 0

    def forward(self, x):
        return self.B(self.A(x)) * self.scaling

def apply_lora(model, rank=16, lora_alpha=None):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and module.in_features == module.out_features:  # 只挂在方阵上
            lora = LoRA(module.in_features, module.out_features, rank=rank, lora_alpha=lora_alpha).to(model.device)
            setattr(module, "lora", lora)
            original_forward = module.forward
            def forward_with_lora(x, layer1=original_forward, layer2=lora):
                return layer1(x) + layer2(x)                 # h = Wx + B·A·x
            module.forward = forward_with_lora

# train_lora.py：冻结一切，只训练名字里带 lora 的参数
for name, param in model.named_parameters():
    param.requires_grad = 'lora' in name

# merge_lora：把增量加回原权重，导出成普通模型
delta = (module.lora.B.weight.data.float() @ module.lora.A.weight.data.float()) * module.lora.scaling.float()
state_dict[f'{name}.weight'] += delta.cpu()`;

    let mW, mA, mB, mD, mX, mOut, lockW, info, mergeBox, mWm;
    const steps = [
      { t: L('冻结原权重 W'), lines: ['param.requires_grad = '], d: L`以某个 ${D}×${D} 的线性层为例。W 来自 SFT 后的模型，LoRA 训练中<b>完全不更新</b>（不存梯度，也不存 Adam 状态）。`,
        run: () => { lockW.classList.remove('hidden'); pulse(lockW); } },
      { t: L('加一条旁路：A 随机，B 全 0'), lines: ['self.A = nn.Linear', 'self.B = nn.Linear', 'normal_(mean=0.0, std=0.02)', 'self.B.weight.data.zero_()'], dur: 3200,
        d: L`A 把 ${D} 维压到 r = ${R} 维，B 再升回 ${D} 维。B 初始化为 0，所以一开始 <b>B·A = 0</b>，模型输出与原来完全相同，训练从“原模型”平滑起步。（真实 A 的 std = 0.02，图中放大了数值方便观察。）`,
        run: (c) => { [mA, mB].forEach(m => m.closest('.reveal').classList.remove('hidden')); mA.setAll(A); mB.setAll(Bt.map(r => r.map(() => 0))); } },
      { t: L('训练：只有 A、B 收到梯度'), lines: ["param.requires_grad = 'lora' in name"], dur: 3000,
        d: L('反向传播后只更新 A 和 B。几轮训练后 B 不再是 0。'),
        run(ctx) { ctx.each(Bt.flatMap((r, i) => r.map((v, j) => [i, j, v])), 50, ([i, j, v]) => { mB.set(i, j, v); pulse(mB.cell(i, j)); }); } },
      { t: L('ΔW = B · A：一个秩为 r 的矩阵'), lines: ['return self.B(self.A(x)) * self.scaling'], dur: 3400,
        d: L`B (${D}×${R}) 乘 A (${R}×${D}) 得到 ${D}×${D} 的 ΔW。它看起来是满的，但秩最多只有 ${R}：每一行都是 A 的两行的线性组合。LoRA 的假设是：<b>微调所需的改动本身就是低秩的</b>。`,
        run(ctx) { mD.closest('.reveal').classList.remove('hidden'); ctx.each(dW.flatMap((r, i) => r.map((v, j) => [i, j, v])), 12, ([i, j, v]) => mD.set(i, j, v)); } },
      { t: L('前向：h = Wx + B·A·x'), lines: ['return layer1(x) + layer2(x)'], dur: 3400,
        d: L('推理/训练时两条路并行：原路径 Wx，加上旁路 B(Ax)。旁路先压到 r 维再升回来，计算量很小。默认 <code>lora_alpha = rank</code>，所以 scaling = 1。'),
        run() { mX.closest('.reveal').classList.remove('hidden'); mOut.setAll([Wx.map((v, i) => v + BAx[i])]); info.innerHTML = L`Wx 与 h 的差 = B·A·x，最大改动 ${Math.max(...BAx.map(Math.abs)).toFixed(2)}`; } },
      { t: L('合并：W′ = W + ΔW'), lines: ['delta = (module.lora.B', "state_dict[f'{name}.weight'] += delta"], dur: 3000,
        d: L('训练结束后用 <code>merge_lora</code> 把 ΔW 加回 W，得到一个普通的模型文件，推理时没有任何额外延迟。也可以不合并，保留一个基模 + 多个小 LoRA 文件（如 lora_medical、lora_identity）按需切换。'),
        run() { mergeBox.classList.remove('hidden'); mWm.setAll(Wm); } },
      { t: L('MiniMind 里到底有多少 LoRA 参数？'), lines: ['module.in_features == module.out_features'], dur: 4200,
        d: L`<code>apply_lora</code> 只给 <b>输入维 = 输出维</b> 的线性层加 LoRA。在 minimind-3（d=768）里，满足条件的只有每层的 <code>q_proj</code>（768→8×96）和 <code>o_proj</code>：8 层 × 2 个 × (768×16 + 16×768) = <b>${(loraParams / 1e6).toFixed(3)}M</b> 参数，约为 64M 全模型的 <b>${(loraParams / 64e6 * 100).toFixed(2)}%</b>。k/v_proj（768→384）、FFN（768→2432）和 lm_head 都不满足条件。`,
        run() { info.innerHTML = L`LoRA 参数：<b>${loraParams.toLocaleString()}</b>（rank = 16）`; } },
    ];

    root.append(Stepper({
      title: L('LoRA：冻结 W，只学低秩增量'), code, codeTitle: L('model_lora.py / train_lora.py（MiniMind 源码节选）'),
      init(stage) {
        mW = matEl(W, { cls: 'sm', max: 1.5 });
        lockW = h('span', { class: 'lock reveal hidden' }, L('🔒 冻结'));
        mA = matEl(empty(R, D), { cls: 'sm', max: 1.2 });
        mB = matEl(empty(D, R), { cls: 'sm', max: 1.2 });
        mD = matEl(empty(D, D), { cls: 'sm', max: 1.5 });
        mX = matEl([x], { cls: 'sm', max: 2 });
        mOut = matEl([Wx], { cls: 'sm', max: 2 });
        mWm = matEl(empty(D, D), { cls: 'sm', max: 1.5 });
        mergeBox = h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, block('W′ = W + ΔW', mWm, L('合并后的权重')));
        info = h('div', { class: 'big-num', style: { fontSize: '16px', marginTop: '10px' } });
        stage.append(
          h('div', { class: 'row-flex', style: { alignItems: 'flex-start' } },
            h('div', { class: 'blk' }, h('div', { class: 'blk-t' }, 'W', lockW, h('span', { class: 'blk-s' }, `[${D}, ${D}]`)), mW),
            h('div', { class: 'reveal hidden' }, block('B', mB, `[${D}, r=${R}]`)),
            h('div', { class: 'reveal hidden' }, block('A', mA, `[r=${R}, ${D}]`))),
          h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, block('ΔW = B·A', mD, L`秩 ≤ ${R}`)),
          h('div', { class: 'reveal hidden', style: { marginTop: '14px' } }, h('div', { class: 'row-flex' }, block('x', mX), h('span', { class: 'op' }, '→'), block('h = Wx + BAx', mOut))),
          mergeBox, info);
      },
      steps,
    }));

    root.append(sec(L('什么时候用 LoRA？'),
      P(L('MiniMind README 的建议：当你想在<b>保留通用能力</b>的前提下快速适配一个垂直领域（例如医疗问答 <code>lora_medical</code>）或修改自我认知（<code>lora_identity</code>）时，LoRA 是首选；数据量足够大时也可以直接全参 SFT，但要小心混合通用数据，避免过拟合垂域样本。')),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('默认超参')), P(L('rank = 16，alpha = rank（scaling = 1），学习率 1e-4（是 SFT 的 10 倍：参数少、从零开始的 B 需要更快学起来），10 个 epoch。<code>train_lora.py</code> 在 CPU 上也能跑完。'))),
        h('div', { class: 'card' }, h('h4', null, L('为什么 B 初始化为 0？')), P(L('如果 A、B 都随机，旁路一开始就会给模型加上噪声，破坏 SFT 学到的能力。B = 0 保证训练起点就是原模型。'))))));
    return root;
  },
});
