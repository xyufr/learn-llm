'use strict';
/* 第 4 章：RMSNorm */
chapter({
  id: 'rmsnorm', num: '04', title: L('RMSNorm 均方根归一化'), en: 'Root Mean Square Layer Normalization', color: '#cfcfcf', short: 'RMSNorm',
  group: L('数据流'),
  lead: L('经过 K 层残差累加后，隐藏状态的数值尺度可能变得很大或很不均匀。在送入输出层之前，模型还要做最后一次 <b>RMSNorm</b>（每个 Transformer 层内部也各用了两次）。它把每个 token 的向量除以自身的<b>均方根</b>，再乘上一组可学习的缩放系数 γ。'),
  render() {
    const root = h('div');
    const x = [1.8, -0.6, 2.4, -1.2, 0.3, -2.1, 0.9, 1.5];
    const gamma = [1.1, 0.9, 0.8, 1.2, 1.0, 0.95, 1.3, 0.85];
    const eps = 1e-6;
    const sq = x.map(v => v * v);
    const ms = sq.reduce((a, b) => a + b, 0) / x.length;
    const rms = Math.sqrt(ms + eps);
    const xn = x.map(v => v / rms);
    const y = xn.map((v, i) => v * gamma[i]);
    const MAX = 6, H = 260;

    const code = `
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps                                     # 实际由 config.rms_norm_eps = 1e-6 传入
        self.weight = nn.Parameter(torch.ones(dim))        # γ，可学习，初始化为 1

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):                                  # x: [B, T, D]
        return (self.weight * self.norm(x.float())).type_as(x)

# ---- norm() 的分步写法（与上面等价）----
ms = x.pow(2).mean(-1, keepdim=True)                       # ① 平方  ② 求均值
inv_rms = torch.rsqrt(ms + eps)                            # ③ 1/√(ms+ε)
y = weight * (x * inv_rms)                                 # ④ 相乘  ⑤ 乘 γ

# 在模型最后：K 层之后、lm_head 之前
hidden_states = self.norm(hidden_states)`;

    let bars, hline, gRow, info;
    const setBars = (vals, color) => bars.forEach((b, i) => {
      const v = vals[i], px = Math.min(1, Math.abs(v) / MAX) * (H / 2);
      const f = b.querySelector('.fill'), t = b.querySelector('.v');
      f.style.top = (v >= 0 ? H / 2 - px : H / 2) + 'px';
      f.style.height = px + 'px';
      f.style.background = color || (v >= 0 ? 'rgba(232,116,52,.85)' : 'rgba(52,112,205,.8)');
      t.textContent = v.toFixed(2);
      t.style.top = (v >= 0 ? H / 2 - px - 17 : H / 2 + px + 2) + 'px';
    });
    const steps = [
      { t: L('输入：一个 token 的向量 x'), lines: 'def forward', d: L`取某个 token 的隐藏状态（这里 D = 8）。它的数值大小参差不齐，最大的有 ${Math.max(...x.map(Math.abs))}。`,
        run: () => { setBars(x); info.innerHTML = ''; } },
      { t: L('① 逐元素平方'), lines: ['ms = x.pow(2)', 'return x * torch.rsqrt'], d: L('把每一维平方：所有值都变成非负，大的值被放得更大。'),
        run: () => setBars(sq, '#9c968a') },
      { t: L('② 求均值 → 均方 (mean square)'), lines: ['ms = x.pow(2)', 'return x * torch.rsqrt'], d: L`8 个平方值的平均：(${sq.map(v => v.toFixed(2)).join(' + ')}) / 8 = <b>${ms.toFixed(3)}</b>。虚线就是这个均值。`,
        run: () => { const px = ms / MAX * (H / 2); hline.style.top = (H / 2 - px) + 'px'; hline.style.opacity = 1; hline.querySelector('span').textContent = `mean = ${ms.toFixed(3)}`; info.innerHTML = `mean(x²) = <b>${ms.toFixed(3)}</b>`; } },
      { t: L('③ 开方 → 均方根 (RMS)'), lines: 'inv_rms = torch.rsqrt', d: L`RMS = √(${ms.toFixed(3)} + ε) = <b>${rms.toFixed(3)}</b>。ε = 1e-6（<code>rms_norm_eps</code>）防止除以 0。它衡量了这个向量“整体有多大”。<code>rsqrt</code> 直接算 1/√(·)，比先开方再除法更快。`,
        run: () => { const px = rms / MAX * (H / 2); hline.style.top = (H / 2 - px) + 'px'; hline.querySelector('span').textContent = `RMS = ${rms.toFixed(3)}`; info.innerHTML = `RMS = √mean(x²) = <b>${rms.toFixed(3)}</b>`; } },
      { t: L('④ 除以 RMS'), lines: ['y = weight * (x * inv_rms)', 'return x * torch.rsqrt'], d: L`每一维都除以 ${rms.toFixed(3)}。结果的均方根恰好为 1：方向不变，尺度被统一了。`,
        run: () => { setBars(xn); hline.style.opacity = 0; info.innerHTML = L`x / RMS，新的 RMS = <b>${Math.sqrt(xn.reduce((s, v) => s + v * v, 0) / 8).toFixed(3)}</b>`; } },
      { t: L('⑤ 乘可学习的 γ'), lines: ['y = weight * (x * inv_rms)', 'return (self.weight * self.norm'], dur: 3200, d: L('最后逐维乘上 γ（weight）。γ 初始为 1，训练中学习每一维“应该放大还是缩小”，把表达能力还给模型。'),
        run: (ctx) => { gRow.classList.remove('hidden'); ctx.later(300, () => setBars(y)); info.innerHTML = 'y = γ ⊙ x / RMS(x)'; } },
    ];

    root.append(Stepper({
      title: L('RMSNorm 五步走'), code, codeTitle: 'RMSNorm',
      init(stage) {
        bars = x.map((_, i) => h('div', { class: 'vbar' }, h('div', { class: 'fill' }), h('div', { class: 'v' }), h('div', { class: 'k' }, 'd' + i)));
        hline = h('div', { class: 'hline', style: { opacity: 0, top: H / 2 + 'px' } }, h('span'));
        const chart = h('div', { class: 'vbars', style: { height: H + 'px' } }, h('div', { class: 'base' }), ...bars, hline);
        gRow = h('div', { class: 'reveal hidden', style: { marginTop: '34px', display: 'flex', gap: '10px', alignItems: 'center' } },
          h('span', { class: 'lbl', style: { width: '30px' } }, 'γ'), h('div', { style: { display: 'flex', gap: '10px', flex: 1, padding: '0 6px' } }, gamma.map(g => h('span', { class: 'pill', style: { flex: 1, textAlign: 'center' } }, g.toFixed(2)))));
        info = h('div', { class: 'big-num', style: { fontSize: '18px', minHeight: '28px', marginTop: '30px' } });
        stage.append(chart, gRow, info);
        setBars(x);
      },
      steps,
    }));

    root.append(sec(L('与 LayerNorm 对比'),
      h('div', { class: 'formula' }, 'LayerNorm(x) = γ ⊙ (x − μ) / √(σ² + ε) + β'),
      h('div', { class: 'formula' }, 'RMSNorm(x) = γ ⊙ x / √(mean(x²) + ε)'),
      P(L('原始 Transformer（The Annotated Transformer 中的实现）使用 LayerNorm：先减均值 μ，再除以标准差，最后还有偏置 β。RMSNorm 去掉了“减均值”和 β，只做缩放：')),
      h('ul', null,
        h('li', { html: L('<b>更省</b>：少算一个均值、少一组参数，在 GPU 上更快。') }),
        h('li', { html: L('<b>效果相当</b>：研究发现 LayerNorm 起作用的主要是“重新缩放”而不是“重新居中”。') }),
        h('li', { html: L('<b>用 float32 计算</b>：代码中的 <code>x.float()</code> 确保在半精度训练时，平方和求均值不会溢出或丢精度，算完再转回原类型。') })),
      note(L('minimind-3 中每层有 4 个 RMSNorm：注意力前、FFN 前各一个（D 维），以及 QK-Norm 的 q_norm、k_norm（head_dim = 96 维）；再加上所有层之后的最后一个（图中 Linear 之前的那个），共 4K + 1 = 33 个。'))));
    return root;
  },
});
