'use strict';
/* 第 3 章：Transformer Layer
 * 第一部分：原始 Transformer（Attention Is All You Need）的编码器-解码器结构，代码来自 The Annotated Transformer
 *           （harvardnlp/annotated-transformer，MIT License，Copyright (c) 2018 Alexander Rush）
 * 第二部分：MiniMind（Decoder-only）的一层，展开到每个线性层 */

/* 用于第 3 章的“真实”小模型计算：输入 X -> 一层 Transformer（03.1 / 03.2 也会用到） */
const LAYER = (() => {
  const X = DEMO.X, D = DEMO.D, T = X.length;
  const r = rng(99);
  const Wq = randMat(r, D, D, 0.45), Wk = randMat(r, D, D, 0.45), Wv = randMat(r, D, D, 0.45), Wo = randMat(r, D, D, 0.4);
  const W1 = randMat(r, D, 16, 0.4), W3 = randMat(r, D, 16, 0.4), W2 = randMat(r, 16, D, 0.35);
  const N1 = X.map(v => M.rmsnorm(v));
  const Q = M.matmul(N1, Wq), K = M.matmul(N1, Wk), V = M.matmul(N1, Wv);
  const S_ = M.matmul(Q, M.T(K)).map((row, i) => row.map((s, j) => (j > i ? -Infinity : s / Math.sqrt(D))));
  const Pm = S_.map(M.softmax);
  const AV = M.matmul(Pm, V);
  const A = M.matmul(AV, Wo);
  const X1 = M.add(X, A);
  const N2 = X1.map(v => M.rmsnorm(v));
  const G = M.matmul(N2, W1), U = M.matmul(N2, W3);
  const GU = G.map((r, i) => r.map((g, j) => M.silu(g) * U[i][j]));
  const F = M.matmul(GU, W2);
  const X2 = M.add(X1, F);
  return { X, N1, Q, K, V, Pm, AV, A, X1, N2, G, U, GU, F, X2, T, D };
})();

chapter({
  id: 'transformer', num: '03', title: 'Transformer Layer', en: 'From "Attention Is All You Need" to a Decoder-only LLM', color: '#cdb2e8', short: 'Transformer Layer',
  group: L('数据流'),
  lead: L('Transformer 层是模型真正“思考”的地方。本章先完整走一遍 2017 年论文 <i>Attention Is All You Need</i> 里的<b>原始 Transformer</b>（编码器 + 解码器，代码来自 <a href="https://nlp.seas.harvard.edu/annotated-transformer/" target="_blank" rel="noopener">The Annotated Transformer</a>），再看今天的 LLM（包括 MiniMind）是如何把它<b>简化成只有解码器</b>、并替换掉其中几个零件的。最后把 MiniMind 的一层展开到每一个线性层，看数据怎么流过。'),
  render() {
    const root = h('div');
    root.append(sec(L('一、原始 Transformer：编码器-解码器'),
      P(L('原始 Transformer 是为<b>机器翻译</b>设计的：编码器读入整句源语言（例如“我 爱 你”），把它变成一组连续表示 <b>memory</b>；解码器再一个词一个词地生成目标语言（“I love you”），每生成一步都可以回头“查看” memory。下面是论文 Figure 1 的结构（本站重新绘制），点击播放逐个模块地走一遍。'))));
    root.append(buildArch());
    root.append(sec(L('二、从原始 Transformer 到 MiniMind'),
      P(L('GPT 系列之后，语言模型几乎都只保留了<b>解码器</b>：没有单独的“源句子”，prompt 和回答都在同一条序列里，用因果掩码从左到右生成。去掉编码器后，解码器里的交叉注意力也随之消失，每层只剩“自注意力 + FFN”两个子层。其余零件也都被换成了更好用的版本：')),
      h('table', { class: 'cfg' },
        h('tr', null, h('th', null, L('零件')), h('th', null, L('原始 Transformer (2017)')), h('th', null, L('MiniMind (Qwen3 风格)')), h('th', null, L('本站章节'))),
        [[L('整体结构'), L('Encoder + Decoder，N = 6'), L('Decoder-only，K = 8'), L('本章')],
          [L('归一化'), L('LayerNorm（减均值、除标准差、带偏置）'), L('RMSNorm（只除均方根）'), '04'],
          [L('归一化位置'), L('论文为 Post-Norm：Norm(x + f(x))（Annotated 代码为简洁写成了 Pre-Norm）'), L('Pre-Norm：x + f(Norm(x))，最后再加一个 Norm'), L('本章')],
          [L('位置编码'), L('正弦位置编码，加在 Embedding 上'), L('RoPE，在注意力里旋转 Q、K'), '03.1'],
          [L('注意力'), L('Multi-Head，h = 8，d_k = 64'), L('GQA：8 个 Q 头、4 个 KV 头，d = 96，外加 QK-Norm'), '03.1'],
          [L('交叉注意力'), L('解码器中 Q 来自目标、K/V 来自编码器'), L('没有（没有编码器）'), '—'],
          ['FFN', L('ReLU，512 → 2048 → 512，带偏置'), L('SwiGLU，768 → 2432 → 768，无偏置；可换成 MoE'), '03.2'],
          [L('Embedding 缩放'), '× √d_model', L('不缩放'), '02'],
          [L('输出层'), L('Linear + log_softmax，与 Embedding 共享权重'), L('lm_head，与 Embedding 共享权重'), '05']]
          .map(r => h('tr', null, r.map((c, i) => (i ? h('td', null, c) : h('th', null, c))))))));
    root.append(sec(L('三、MiniMind 的一层（展开）'),
      P(L('下面把 MiniMind 的 <code>MiniMindBlock</code> 展开到每个线性层：注意力内部的 q/k/v 投影、QK-Norm、RoPE、因果注意力、o_proj，FFN 内部的 gate/up/SiLU/down。右侧数值是一个 4 个 token × 8 维的小例子在每一步之后的真实计算结果。'))));
    root.append(buildBlock());
    root.append(sec(L('两个关键设计'),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('残差连接 Residual')),
          P(L('<code>x + f(x)</code>：即使 f 什么都没学会（输出≈0），信息也能原样传下去。这让几十上百层的网络依然可以训练。可以把残差流想象成一条贯穿全部层的“主干道”，每个子层都只是往上面<b>写入一点增量</b>。'))),
        h('div', { class: 'card' }, h('h4', null, 'Pre-Norm vs Post-Norm'),
          P(L('论文的写法是 <b>Post-Norm</b>：<code>LayerNorm(x + Sublayer(x))</code>。The Annotated Transformer 在 <code>SublayerConnection</code> 中注明“为了代码简洁，norm 放在了前面”，即 <code>x + dropout(sublayer(norm(x)))</code>——这恰好就是现代 LLM 普遍采用的 <b>Pre-Norm</b>：残差主干上没有归一化，深层训练更稳定，但需要在所有层之后再加一个最终的 Norm（Annotated 版本中 <code>Encoder</code>/<code>Decoder</code> 末尾的 <code>self.norm</code>，MiniMind 的 <code>model.norm</code>）。')))),
      P(L('接下来两个小节分别打开这两个子模块：')),
      h('div', { class: 'chapter-grid' },
        h('a', { class: 'ch-card', href: '#/gqa', style: { '--c': '#d3e9c6' } }, h('span', { class: 'n' }, '03.1'), h('h4', null, L('GQA 注意力')), h('p', null, L('Q/K/V、多头、分组共享 KV、QK-Norm、RoPE、因果掩码'))),
        h('a', { class: 'ch-card', href: '#/moe', style: { '--c': '#c9dcf2' } }, h('span', { class: 'n' }, '03.2'), h('h4', null, L('MoE-FFN 混合专家')), h('p', null, L('SwiGLU 专家、Router、Top-M 选择、加权求和')))),
      note(L('第一部分的代码节选自 <a href="https://github.com/harvardnlp/annotated-transformer" target="_blank" rel="noopener">harvardnlp/annotated-transformer</a>（MIT License，Copyright © 2018 Alexander Rush）；结构图根据论文 Figure 1 重新绘制。'))));
    return root;
  },
});

/* ======================================================================
 * 第一部分：原始 Transformer 结构图 + 分步动画
 * ==================================================================== */
function buildArch() {
  const C = { emb: '#f9d3d0', attn: '#fcd9b0', norm: '#f3f1b5', ff: '#c5e2f6', lin: '#d9d9f3', sm: '#c7e8cf' };
  const EX = 170, DX = 440;               // 编码器 / 解码器中心线
  const node = (id, cx, cy, w, hgt, fill, lines, cls = '') => S('g', { class: 'node ' + cls, 'data-id': id },
    S('rect', { x: cx - w / 2, y: cy - hgt / 2, width: w, height: hgt, rx: 7, fill, stroke: 'rgba(0,0,0,.25)', 'stroke-width': 1 }),
    ...lines.map((t, i) => S('text', { x: cx, y: cy + 4.5 + (i - (lines.length - 1) / 2) * 15, 'text-anchor': 'middle' }, t)));
  const plus = (id, cx, cy) => S('g', { class: 'node', 'data-id': id },
    S('circle', { cx, cy, r: 11, fill: '#fff', stroke: '#2b2823', 'stroke-width': 1.6 }),
    S('path', { d: `M${cx - 6} ${cy} H${cx + 6} M${cx} ${cy - 6} V${cy + 6}`, stroke: '#2b2823', 'stroke-width': 1.6 }));
  const pe = (id, cx, cy) => S('g', { class: 'node', 'data-id': id },
    S('circle', { cx, cy, r: 17, fill: '#fff', stroke: '#2b2823', 'stroke-width': 1.4 }),
    S('path', { d: `M${cx - 11} ${cy} q5.5 -11 11 0 t11 0`, fill: 'none', stroke: '#2b2823', 'stroke-width': 1.4 }));
  const wire = (id, d, arrow = true) => S('path', { class: 'wire', 'data-id': id, d, 'marker-end': arrow ? 'url(#arr)' : null });
  const tag = (id, x, y, t, anchor = 'start') => S('text', { class: 'tag', 'data-id': id, x, y, 'text-anchor': anchor }, t);

  const svg = S('svg', { viewBox: '0 0 720 720', width: 720, height: 720 },
    S('defs', null, S('marker', { id: 'arr', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, S('path', { d: 'M0 0 L10 5 L0 10 z', fill: '#2b2823' }))),
    S('rect', { class: 'stack-box', 'data-id': 'enc', x: 68, y: 330, width: 204, height: 238, rx: 16, fill: '#efefef', stroke: '#9a9a9a', 'stroke-width': 1.5 }),
    S('rect', { class: 'stack-box', 'data-id': 'dec', x: 338, y: 214, width: 204, height: 354, rx: 16, fill: '#efefef', stroke: '#9a9a9a', 'stroke-width': 1.5 }),
    S('text', { x: 40, y: 455, style: 'font: 15px Georgia', 'data-id': 'encN' }, 'N×'),
    S('text', { x: 552, y: 395, style: 'font: 15px Georgia', 'data-id': 'decN' }, 'N×'),
    // 编码器连线
    wire('e0', `M${EX} 698 V672`), wire('e1', `M${EX} 640 V612`), wire('e1p', 'M112 600 H158'),
    wire('e2', `M${EX} 589 V555 M130 555 H210 M130 555 V541 M${EX} 555 V541 M210 555 V541`, false),
    wire('e3', `M${EX} 500 V482`), wire('e4', `M${EX} 459 V426`), wire('e5', `M${EX} 385 V367`),
    wire('er1', `M${EX} 572 H262 V470 H251`), wire('er2', `M${EX} 442 H262 V355 H251`),
    wire('mem', `M${EX} 344 V300 H300 V440 H440 M410 440 V426 M440 440 V426`, false),
    // 解码器连线
    wire('d0', `M${DX} 698 V672`), wire('d1', `M${DX} 640 V612`), wire('d1p', 'M498 600 H452'),
    wire('d2', `M${DX} 589 V555 M400 555 H480 M400 555 V541 M${DX} 555 V541 M480 555 V541`, false),
    wire('d3', `M${DX} 500 V482`), wire('d4', `M${DX} 459 V450 H470 V426`),
    wire('d5', `M${DX} 385 V367`), wire('d6', `M${DX} 344 V311`), wire('d7', `M${DX} 270 V252`),
    wire('d8', `M${DX} 229 V176`), wire('d9', `M${DX} 147 V127`), wire('d10', `M${DX} 98 V78`),
    wire('dr1', `M${DX} 572 H532 V470 H521`), wire('dr2', `M${DX} 452 H532 V355 H521`), wire('dr3', `M${DX} 330 H532 V240 H521`),
    // 编码器模块
    node('in_emb', EX, 656, 130, 30, C.emb, ['Input Embedding']),
    plus('enc_add', EX, 600), pe('enc_pe', 95, 600),
    node('enc_mha', EX, 520, 150, 40, C.attn, ['Multi-Head', 'Attention']),
    node('enc_an1', EX, 470, 150, 22, C.norm, ['Add & Norm'], 'small'),
    node('enc_ff', EX, 405, 150, 40, C.ff, ['Feed', 'Forward']),
    node('enc_an2', EX, 355, 150, 22, C.norm, ['Add & Norm'], 'small'),
    // 解码器模块
    node('out_emb', DX, 656, 130, 30, C.emb, ['Output Embedding']),
    plus('dec_add', DX, 600), pe('dec_pe', 515, 600),
    node('dec_mmha', DX, 520, 150, 40, C.attn, ['Masked Multi-Head', 'Attention']),
    node('dec_an1', DX, 470, 150, 22, C.norm, ['Add & Norm'], 'small'),
    node('dec_mha', DX, 405, 150, 40, C.attn, ['Multi-Head', 'Attention']),
    node('dec_an2', DX, 355, 150, 22, C.norm, ['Add & Norm'], 'small'),
    node('dec_ff', DX, 290, 150, 40, C.ff, ['Feed', 'Forward']),
    node('dec_an3', DX, 240, 150, 22, C.norm, ['Add & Norm'], 'small'),
    node('linear', DX, 161, 120, 28, C.lin, ['Linear']),
    node('softmax', DX, 112, 120, 28, C.sm, ['Softmax']),
    S('text', { x: EX, y: 714, 'text-anchor': 'middle', style: 'font: 13px Georgia' }, 'Inputs'),
    S('text', { x: DX, y: 714, 'text-anchor': 'middle', style: 'font: 13px Georgia' }, 'Outputs (shifted right)'),
    S('text', { x: DX, y: 66, 'text-anchor': 'middle', style: 'font: 13px Georgia' }, 'Output Probabilities'),
    S('text', { x: 58, y: 636, 'text-anchor': 'middle', style: 'font: 11px Georgia' }, 'Positional'),
    S('text', { x: 58, y: 649, 'text-anchor': 'middle', style: 'font: 11px Georgia' }, 'Encoding'),
    S('text', { x: 556, y: 636, 'text-anchor': 'middle', style: 'font: 11px Georgia' }, 'Positional'),
    S('text', { x: 556, y: 649, 'text-anchor': 'middle', style: 'font: 11px Georgia' }, 'Encoding'),
    S('text', { x: 400, y: 452, style: 'font: 10px monospace; fill:#6d675d', 'data-id': 'kvlbl' }, 'K V'), S('text', { x: 476, y: 448, style: 'font: 10px monospace; fill:#6d675d', 'data-id': 'qlbl' }, 'Q'),
    // MiniMind 视角的标注
    tag('t1', 550, 524, '← GQA + RoPE + QK-Norm'), tag('t2', 550, 474, L('← RMSNorm（Pre-Norm）')), tag('t3', 550, 294, '← SwiGLU / MoE'),
    tag('t4', 550, 246, L('← RMSNorm（Pre-Norm）')), tag('t5', 510, 684, L('← Embedding（无 √d 缩放）')), tag('t6', 540, 582, L('← 去掉，改用 RoPE')),
    tag('t7', 506, 165, L('→ lm_head（共享权重）')), tag('t8', 170, 300, L('编码器与交叉注意力都被去掉'), 'middle'),
  );
  const pkt = S('circle', { r: 7, fill: '#d9231d', cx: 0, cy: 0, style: `transform: translate(${EX}px, 700px); transition: transform .7s cubic-bezier(.5,0,.2,1)` });
  svg.append(pkt);

  /* 右侧数据卡片的可视化 */
  const peMat = Array.from({ length: 16 }, (_, pos) => Array.from({ length: 32 }, (_, i) => { const k = Math.floor(i / 2) * 2; const a = pos / Math.pow(10000, k / 32); return i % 2 ? Math.cos(a) : Math.sin(a); }));
  const src = [L('我'), L('爱'), L('你')], tgtIn = ['<s>', 'I', 'love', 'you'], tgtOut = ['I', 'love', 'you', '</s>'];
  const r = rng(5);
  const attnGrid = (rows, cols, causal) => Array.from({ length: rows }, (_, i) => M.softmax(Array.from({ length: cols }, (_, j) => (causal && j > i ? -Infinity : randn(r) * 1.3 + (i === j ? 1 : 0)))));
  const encAttn = attnGrid(3, 3, false), decAttn = attnGrid(4, 4, true), crossAttn = [[0.82, 0.1, 0.08], [0.7, 0.18, 0.12], [0.08, 0.86, 0.06], [0.06, 0.1, 0.84]];
  const mask = Array.from({ length: 4 }, (_, i) => Array.from({ length: 4 }, (_, j) => (j > i ? -Infinity : 1)));

  const code = `
class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed, generator):
        super(EncoderDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.generator = generator

    def forward(self, src, tgt, src_mask, tgt_mask):
        "Take in and process masked src and target sequences."
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

class Embeddings(nn.Module):
    def __init__(self, d_model, vocab):
        super(Embeddings, self).__init__()
        self.lut = nn.Embedding(vocab, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)].requires_grad_(False)
        return self.dropout(x)

class SublayerConnection(nn.Module):
    # A residual connection followed by a layer norm.
    # Note for code simplicity the norm is first as opposed to last.
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)
        self.size = size

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)

class Encoder(nn.Module):
    def __init__(self, layer, N):
        super(Encoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))

def subsequent_mask(size):
    "Mask out subsequent positions."
    attn_shape = (1, size, size)
    subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).type(torch.uint8)
    return subsequent_mask == 0

class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)

class Decoder(nn.Module):
    def __init__(self, layer, N):
        super(Decoder, self).__init__()
        self.layers = clones(layer, N)
        self.norm = LayerNorm(layer.size)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)

class Generator(nn.Module):
    "Define standard linear + softmax generation step."
    def __init__(self, d_model, vocab):
        super(Generator, self).__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return log_softmax(self.proj(x), dim=-1)

def make_model(src_vocab, tgt_vocab, N=6, d_model=512, d_ff=2048, h=8, dropout=0.1):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    position = PositionalEncoding(d_model, dropout)
    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(Embeddings(d_model, src_vocab), c(position)),
        nn.Sequential(Embeddings(d_model, tgt_vocab), c(position)),
        Generator(d_model, tgt_vocab),
    )
    return model`;

  let side;
  const POS = {
    in_emb: [EX, 656], enc_add: [EX, 600], enc_mha: [EX, 520], enc_an1: [EX, 470], enc_an2: [EX, 355],
    mem: [300, 300], dec_add: [DX, 600], dec_an1: [DX, 470], dec_mha: [DX, 405], dec_an3: [DX, 240], top: [DX, 70],
  };
  const show = (o) => () => {
    svg.querySelectorAll('.node').forEach(n => n.classList.toggle('on', (o.nodes || []).includes(n.dataset.id)));
    svg.querySelectorAll('.wire').forEach(w => w.classList.toggle('on', (o.wires || []).includes(w.dataset.id)));
    svg.querySelectorAll('.stack-box').forEach(b => b.classList.toggle('on', (o.boxes || []).includes(b.dataset.id)));
    const [x, y] = POS[o.at];
    pkt.style.transform = `translate(${x}px, ${y}px)`;
    side.innerHTML = '';
    side.append(h('div', { class: 'dc fadein' }, h('div', { class: 'dc-t' }, o.title), o.shape ? shape(o.shape) : null,
      o.body ? h('div', { class: 'dc-b', style: { marginTop: '8px' } }, o.body) : null, o.vis ? h('div', { style: { marginTop: '10px' } }, o.vis()) : null));
  };
  const chips = (arr, cls = '') => chipRow(arr.map(t => ({ t, cls: 'small ' + cls })));

  const steps = [
    { t: L('源句子 → Input Embedding'), lines: ['def encode(self, src, src_mask)', 'class Embeddings', 'return self.lut(x) * math.sqrt'], dur: 3000,
      d: L('编码器的输入是整句源语言 token。Embedding 查表得到 d_model = 512 维向量，并且<b>乘以 √d_model ≈ 22.6</b>，让词向量的数值尺度与后面相加的位置编码相当。'),
      run: show({ nodes: ['in_emb'], wires: ['e0', 'e1'], at: 'in_emb', title: 'src_embed(src)', shape: '[B, S=3] → [B, 3, 512]', body: L('Embeddings(d_model, src_vocab)：查表 × √512'), vis: () => chips(src) }) },
    { t: L('加上正弦位置编码'), lines: ['class PositionalEncoding', 'div_term = torch.exp', 'pe[:, 0::2] = torch.sin', 'pe[:, 1::2] = torch.cos', 'x = x + self.pe'], dur: 3800,
      d: L('模型里没有循环也没有卷积，必须显式注入位置。论文用不同频率的正弦、余弦：<code>PE(pos, 2i) = sin(pos / 10000^(2i/d))</code>，<code>PE(pos, 2i+1) = cos(…)</code>。波长从 2π 到 10000·2π 成几何级数；对任意固定偏移 k，PE<sub>pos+k</sub> 都能写成 PE<sub>pos</sub> 的线性函数，便于模型学习相对位置。'),
      run: show({ nodes: ['enc_add', 'enc_pe'], wires: ['e1p', 'e2'], at: 'enc_add', title: 'x + PE[:S]', shape: '[B, 3, 512]', body: L('16 个位置（行）× 32 维（列）的正弦位置编码，橙正蓝负：左边（低维）变化快，右边（高维）变化慢。'), vis: () => matEl(peMat, { cls: 'xs', max: 1 }) }) },
    { t: L('编码器 · 多头自注意力'), lines: ['def forward(self, x, mask):', 'x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))'], dur: 3400,
      d: L('自注意力中 Q、K、V 都来自同一处（上一层的输出）。<b>编码器里没有因果掩码</b>：每个源词都能看到整句话（“我”也能看到“你”）。h = 8 个头，每头 d_k = 64。'),
      run: show({ nodes: ['enc_mha'], wires: ['e2'], at: 'enc_mha', title: 'self_attn(x, x, x, src_mask)', shape: 'Q, K, V: [B, 8, 3, 64]', body: L('注意力权重（示意，每行和为 1，全部可见）：'), vis: () => matEl(encAttn, { cls: 'sm', max: 1, rowLabels: src, colLabels: src }) }) },
    { t: L('Add & Norm（残差 + LayerNorm）'), lines: ['class SublayerConnection', 'return x + self.dropout(sublayer(self.norm(x)))'], dur: 3600,
      d: L('每个子层外面都包着残差连接与 LayerNorm。论文写作 <code>LayerNorm(x + Sublayer(x))</code>（Post-Norm）；Annotated 代码为了简洁把 norm 放在前面：<code>x + dropout(sublayer(norm(x)))</code>——这正是今天 LLM 用的 Pre-Norm。'),
      run: show({ nodes: ['enc_an1'], wires: ['e3', 'er1'], at: 'enc_an1', title: 'SublayerConnection', shape: '[B, 3, 512]', body: L('残差 + dropout(0.1) + LayerNorm(eps = 1e-6)') }) },
    { t: L('编码器 · 前馈网络 + Add & Norm'), lines: ['class PositionwiseFeedForward', 'return self.w_2(self.dropout(self.w_1(x).relu()))', 'return self.sublayer[1](x, self.feed_forward)'], dur: 3400,
      d: L('逐位置的前馈网络：<code>FFN(x) = max(0, xW₁ + b₁)W₂ + b₂</code>，512 → 2048 → 512。对每个位置分别、相同地计算，token 之间不交互（相当于两个 kernel size = 1 的卷积）。'),
      run: show({ nodes: ['enc_ff', 'enc_an2'], wires: ['e4', 'e5', 'er2'], at: 'enc_an2', title: 'feed_forward(x)', shape: '[B, 3, 512] → [B, 3, 2048] → [B, 3, 512]', body: L('ReLU 激活，带偏置') }) },
    { t: L('× N = 6 层 → memory'), lines: ['class Encoder', 'x = layer(x, mask)', 'Encoder(EncoderLayer(d_model'], dur: 3400,
      d: L('同样的层堆叠 N = 6 次，最后再做一次 LayerNorm，得到编码器输出 <b>memory</b>：源句子每个位置一个 512 维向量。它会被解码器的<b>每一层</b>反复读取。'),
      run: show({ boxes: ['enc'], wires: ['mem'], at: 'mem', title: 'memory = encoder(…)', shape: '[B, 3, 512]', body: L('源句子的上下文表示，作为解码器交叉注意力的 K 和 V。') }) },
    { t: L('解码器输入：目标序列右移一位'), lines: ['def decode(self, memory, src_mask, tgt, tgt_mask)', 'return self.decoder(self.tgt_embed(tgt)'], dur: 3600,
      d: L('训练时解码器的输入是目标句子<b>右移一位</b>（前面补起始符 &lt;s&gt;），要预测的标签则是原句。这样位置 i 只能依据位置 &lt; i 的已知输出来预测第 i 个词——与第 09 章预训练的“错一位”完全一样。同样经过 Embedding × √d 和位置编码。'),
      run: show({ nodes: ['out_emb', 'dec_add', 'dec_pe'], wires: ['d0', 'd1', 'd1p'], at: 'dec_add', title: 'tgt_embed(tgt)', shape: '[B, T=4, 512]', body: L('输入（shifted right）→ 要预测的标签'), vis: () => h('div', null, chips(tgtIn), h('div', { class: 'lbl', style: { margin: '4px 0' } }, L('↓ 每个位置预测')), chips(tgtOut, 'good')) }) },
    { t: L('解码器 · Masked 多头自注意力'), lines: ['def subsequent_mask(size):', 'subsequent_mask = torch.triu', 'x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))'], dur: 3800,
      d: L('解码器的自注意力加了<b>后续位置掩码</b>：<code>subsequent_mask</code> 用上三角把“未来”遮住（在 <code>attention</code> 里填成 −1e9，softmax 后权重为 0）。这样训练时所有位置可以并行计算，却不会偷看答案。MiniMind 的每一层都是这种带掩码的自注意力。'),
      run: show({ nodes: ['dec_mmha', 'dec_an1'], wires: ['d2', 'd3', 'dr1'], at: 'dec_an1', title: 'subsequent_mask(4)', shape: '[1, 4, 4]', body: L('左：掩码（灰色 = 被遮住）；右：掩码后的注意力权重（示意）。'), vis: () => h('div', { class: 'row-flex', style: { gap: '14px' } }, matEl(mask, { cls: 'sm', max: 1, digits: 0, rowLabels: tgtIn, colLabels: tgtIn }), matEl(decAttn, { cls: 'sm', max: 1 })) }) },
    { t: L('解码器 · 交叉注意力（Encoder-Decoder Attention）'), lines: ['m = memory', 'x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))'], dur: 4200,
      d: L('第三种注意力：<b>Q 来自解码器</b>（上一个子层的输出），<b>K 和 V 来自编码器的 memory</b>。解码器每个位置都能看遍整句源语言——预测 “love” 时重点看“爱”。这就是 seq2seq 模型中经典的“对齐”机制。'),
      run: show({ nodes: ['dec_mha', 'dec_an2'], wires: ['mem', 'd4', 'd5', 'dr2'], at: 'dec_mha', title: 'src_attn(x, memory, memory)', shape: L('注意力矩阵 [T=4, S=3]'), body: L('行：目标侧的 query；列：源句子的 key（示意数值）'), vis: () => matEl(crossAttn, { cls: 'sm', max: 1, rowLabels: tgtIn, colLabels: src }) }) },
    { t: L('解码器 · 前馈网络，× N = 6'), lines: ['return self.sublayer[2](x, self.feed_forward)', 'class Decoder', 'x = layer(x, memory, src_mask, tgt_mask)'], dur: 3200,
      d: L('第三个子层同样是逐位置的 FFN，外面包着 Add & Norm。解码器层也堆叠 6 次，最后一个 LayerNorm。'),
      run: show({ nodes: ['dec_ff', 'dec_an3'], boxes: ['dec'], wires: ['d6', 'd7', 'dr3'], at: 'dec_an3', title: 'decoder(…)', shape: '[B, 4, 512]' }) },
    { t: L('Linear + Softmax → 下一个词的概率'), lines: ['class Generator', 'return log_softmax(self.proj(x), dim=-1)'], dur: 3400,
      d: L('<code>Generator</code> 用一个线性层把 512 维映射到目标词表大小，再做 log_softmax。论文中两个 Embedding 与这个线性层<b>共享同一个权重矩阵</b>——MiniMind 也这样做（第 05 章）。'),
      run: show({ nodes: ['linear', 'softmax'], wires: ['d8', 'd9', 'd10'], at: 'top', title: 'generator(x)', shape: '[B, 4, tgt_vocab]', body: L('最后一个位置（“you” 之后）的预测（示意）：'), vis: () => { const b = barChart(['</s>', '.', 'too', 'very']); b.set([0.71, 0.14, 0.09, 0.06], { max: 1, fmt: v => (v * 100).toFixed(0) + '%' }); return b; } }) },
    { t: L('MiniMind 视角：只保留解码器'), lines: ['def make_model', 'Decoder(DecoderLayer('], dur: 5600,
      d: L('去掉整个编码器和交叉注意力，解码器每层只剩“Masked 自注意力 + FFN”；再把 LayerNorm 换成 RMSNorm、正弦位置编码换成 RoPE、多头注意力换成 GQA、ReLU-FFN 换成 SwiGLU（或 MoE）——就得到了 MiniMind（以及 LLaMA、Qwen 等）的结构。规模对比：论文 base 模型 N = 6、d = 512、h = 8；minimind-3 为 K = 8、d = 768、8 个 Q 头 / 4 个 KV 头。'),
      run(ctx) {
        show({ nodes: ['dec_mmha', 'dec_ff', 'linear', 'softmax', 'out_emb'], boxes: ['dec'], at: 'top', title: 'Decoder-only', body: L('红色标注 = MiniMind 中对应的替换。下一节把 MiniMind 的一层完整展开。') })();
        ['enc', 'in_emb', 'enc_add', 'enc_pe', 'enc_mha', 'enc_an1', 'enc_ff', 'enc_an2', 'dec_mha', 'dec_an2', 'mem', 'dr2', 'd4', 'd5', 'kvlbl', 'qlbl', 'e0', 'e1', 'e1p', 'e2', 'e3', 'e4', 'e5', 'er1', 'er2', 'encN', 'dec_pe', 'd1p']
          .forEach(id => svg.querySelectorAll(`[data-id="${id}"]`).forEach(e => e.classList.add('faded')));
        svg.querySelectorAll('.tag').forEach((t, i) => ctx.later(300 + i * 220, () => t.classList.add('show')));
      } },
  ];

  return Stepper({
    title: L('原始 Transformer：“我 爱 你” → “I love you”'), code, codeTitle: L('the_annotated_transformer.py（harvardnlp，MIT License）'), stack: true,
    init(stage) {
      svg.querySelectorAll('.faded').forEach(e => e.classList.remove('faded'));
      svg.querySelectorAll('.tag').forEach(e => e.classList.remove('show'));
      svg.querySelectorAll('.on').forEach(e => e.classList.remove('on'));
      pkt.style.transform = `translate(${EX}px, 700px)`;
      side = h('div', { class: 'arch-side' }, h('div', { class: 'dc' }, h('div', { class: 'dc-t' }, L('Transformer（Vaswani et al., 2017）')), h('div', { class: 'dc-b' }, L('左：编码器；右：解码器。播放动画，跟着红点看数据如何流过每个模块；这里会显示这一步的数据形状与可视化，下方代码同步高亮。'))));
      stage.append(h('div', { class: 'row-flex arch', style: { alignItems: 'flex-start', gap: '24px', flexWrap: 'wrap' } }, h('div', { style: { flex: '0 1 660px' } }, svg), side));
    },
    steps,
  });
}

/* ======================================================================
 * 第二部分：MiniMind 的一层，展开到每个线性层
 * ==================================================================== */
function buildBlock() {
  const LY = LAYER;
  const CX = 210;
  const C = { norm: '#d6d6d6', proj: '#e3f1da', qk: '#f3f1b5', rope: '#fcd9b0', attn: '#bfe0b0', ffp: '#cfe3f6', act: '#f9d3d0' };
  const node = (id, cx, cy, w, hgt, fill, lines, cls = 'small') => S('g', { class: 'node ' + cls, 'data-id': id },
    S('rect', { x: cx - w / 2, y: cy - hgt / 2, width: w, height: hgt, rx: 7, fill, stroke: 'rgba(0,0,0,.25)', 'stroke-width': 1 }),
    ...lines.map((t, i) => S('text', { x: cx, y: cy + 4 + (i - (lines.length - 1) / 2) * 13, 'text-anchor': 'middle' }, t)));
  const circ = (id, cx, cy, sym) => S('g', { class: 'node', 'data-id': id },
    S('circle', { cx, cy, r: 12, fill: '#fff', stroke: '#2b2823', 'stroke-width': 1.6 }),
    S('text', { x: cx, y: cy + 5.5, 'text-anchor': 'middle', style: 'font: 700 16px Georgia; font-style: normal' }, sym));
  const wire = (id, d, arrow = true) => S('path', { class: 'wire', 'data-id': id, d, 'marker-end': arrow ? 'url(#arr2)' : null });

  const svg = S('svg', { viewBox: '0 0 440 800', width: 440, height: 800 },
    S('defs', null, S('marker', { id: 'arr2', viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse' }, S('path', { d: 'M0 0 L10 5 L0 10 z', fill: '#2b2823' }))),
    S('rect', { class: 'stack-box', 'data-id': 'attnbox', x: 40, y: 418, width: 350, height: 262, rx: 14, fill: '#eef7e8', stroke: '#9cc48a', 'stroke-width': 1.5 }),
    S('text', { x: 50, y: 436, style: 'font: italic 700 12px Georgia; fill:#4f7d3d' }, 'Attention (GQA)'),
    S('rect', { class: 'stack-box', 'data-id': 'ffnbox', x: 40, y: 112, width: 350, height: 216, rx: 14, fill: '#eaf3fb', stroke: '#8fb6db', 'stroke-width': 1.5 }),
    S('text', { x: 50, y: 130, style: 'font: italic 700 12px Georgia; fill:#3b6d9c' }, 'FeedForward (SwiGLU)'),
    wire('w0', `M${CX} 790 V752`),
    wire('wqkv', `M${CX} 718 V700 M120 700 H300 M120 700 V667 M${CX} 700 V667 M300 700 V667`, false),
    wire('wqn', 'M120 636 V615'), wire('wkn', `M${CX} 636 V615`),
    wire('wrope', `M120 588 V575 M${CX} 588 V575`),
    wire('wv', 'M300 636 V526'),
    wire('watt', 'M165 548 V526'),
    wire('wo', `M${CX} 495 V479`), wire('wadd1', `M${CX} 452 V413`),
    wire('r1', `M${CX} 772 H412 V400 H223`),
    wire('wn2', `M${CX} 388 V368`),
    wire('wgu', `M${CX} 336 V322 M150 322 H270 M150 322 V309 M270 322 V309`, false),
    wire('wsilu', 'M150 280 V263'),
    wire('wmul', 'M150 236 V222 H197 M270 280 V222 H223'),
    wire('wdown', `M${CX} 210 V185`), wire('wadd2', `M${CX} 156 V113`),
    wire('r2', `M${CX} 362 H412 V100 H223`),
    wire('wout', `M${CX} 88 V30`),
    node('n1', CX, 735, 190, 32, C.norm, ['input_layernorm (RMSNorm)']),
    node('q', 120, 651, 76, 30, C.proj, ['q_proj']), node('k', CX, 651, 76, 30, C.proj, ['k_proj']), node('v', 300, 651, 76, 30, C.proj, ['v_proj']),
    node('qn', 120, 601, 76, 26, C.qk, ['q_norm']), node('kn', CX, 601, 76, 26, C.qk, ['k_norm']),
    node('rope', 165, 561, 166, 26, C.rope, [L('RoPE（旋转 q、k）')]),
    node('att', CX + 15, 510, 300, 30, C.attn, ['repeat_kv → softmax(QKᵀ/√d + mask)·V']),
    node('o', CX, 465, 100, 26, C.proj, ['o_proj']),
    circ('add1', CX, 400, '+'),
    node('n2', CX, 352, 250, 30, C.norm, ['post_attention_layernorm (RMSNorm)']),
    node('gate', 150, 294, 90, 28, C.ffp, ['gate_proj']), node('up', 270, 294, 90, 28, C.ffp, ['up_proj']),
    node('silu', 150, 249, 70, 26, C.act, ['SiLU']),
    circ('mul', CX, 222, '×'),
    node('down', CX, 170, 100, 28, C.ffp, ['down_proj']),
    circ('add2', CX, 100, '+'),
    S('text', { x: CX, y: 798, 'text-anchor': 'middle', style: 'font: italic 12px Georgia; fill:#6d675d' }, L('hidden_states（来自上一层）')),
    S('text', { x: CX + 8, y: 22, style: 'font: italic 12px Georgia; fill:#6d675d' }, L('→ 下一层')),
    S('text', { x: 420, y: 560, style: 'font: italic 11px Georgia; fill:#6d675d', transform: 'rotate(90 420 560)' }, 'residual'),
    S('text', { x: 420, y: 210, style: 'font: italic 11px Georgia; fill:#6d675d', transform: 'rotate(90 420 210)' }, 'residual'),
  );
  const pkt = S('circle', { r: 7, fill: '#d9231d', style: `transform: translate(${CX}px, 790px); transition: transform .7s cubic-bezier(.5,0,.2,1)` });
  svg.append(pkt);

  const code = `
class MiniMindBlock(nn.Module):
    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_key_value

class Attention(nn.Module):
    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        ...
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

# MiniMindModel.forward：堆叠 K 层
for layer, past_key_value in zip(self.layers, past_key_values):
    hidden_states, present = layer(hidden_states, position_embeddings, past_key_value=past_key_value, use_cache=use_cache)`;

  let side, counter;
  const P_ = {
    in: [CX, 785], n1: [CX, 735], qkv: [CX, 651], qk: [165, 601], rope: [165, 561], att: [CX + 15, 510], o: [CX, 465], add1: [CX, 400],
    n2: [CX, 352], gu: [CX, 294], mul: [CX, 222], down: [CX, 170], add2: [CX, 100], out: [CX, 40],
  };
  const mat = (V, max = 2) => matEl(V, { cls: 'sm', rowLabels: DEMO.labels, max, digits: 1 });
  const show = (o) => () => {
    svg.querySelectorAll('.node').forEach(n => n.classList.toggle('on', (o.nodes || []).includes(n.dataset.id)));
    svg.querySelectorAll('.wire').forEach(w => w.classList.toggle('on', (o.wires || []).includes(w.dataset.id)));
    svg.querySelectorAll('.stack-box').forEach(b => b.classList.toggle('on', (o.boxes || []).includes(b.dataset.id)));
    const [x, y] = P_[o.at];
    pkt.style.transform = `translate(${x}px, ${y}px)`;
    side.innerHTML = '';
    side.append(h('div', { class: 'dc fadein' }, h('div', { class: 'dc-t' }, o.title), o.shape ? shape(o.shape) : null,
      o.body ? h('div', { class: 'dc-b', style: { marginTop: '8px' } }, o.body) : null, o.vis ? h('div', { style: { marginTop: '10px' } }, o.vis()) : null));
  };
  const half = (A, a, b) => A.map(r => r.slice(a, b));

  const steps = [
    { t: L('输入 hidden_states'), lines: ['def forward(self, hidden_states', 'residual = hidden_states'], d: L('来自 Embedding（或上一层）的隐藏状态。先存一份 <code>residual</code>，留给第一个残差连接。'),
      run: show({ wires: ['w0', 'r1'], at: 'in', title: 'hidden_states', shape: L('真实 [B, T, 768]；示例 [4, 8]'), vis: () => mat(LY.X) }) },
    { t: L('① input_layernorm（RMSNorm）'), lines: 'self.input_layernorm(hidden_states)', d: L('Pre-Norm：先把每个 token 的向量按均方根归一化，再送进注意力（第 04 章）。'),
      run: show({ nodes: ['n1'], wires: ['w0'], at: 'n1', title: 'RMSNorm(x)', shape: '[B, T, 768]', vis: () => mat(LY.N1) }) },
    { t: '② q_proj / k_proj / v_proj', lines: ['xq, xk, xv = self.q_proj(x)', 'xq = xq.view', 'xk = xk.view', 'xv = xv.view'], dur: 3200,
      d: L('三个线性层同时作用在归一化后的 x 上。Q 有 8 个头，K、V 只有 4 个头（GQA），每头 96 维：q_proj 是 768→768，k_proj / v_proj 是 768→384。'),
      run: show({ nodes: ['q', 'k', 'v'], boxes: ['attnbox'], wires: ['wqkv'], at: 'qkv', title: 'Q / K / V', shape: 'q: [B,T,8,96]   k, v: [B,T,4,96]', body: L('示例中 Q 的前 4 维：'), vis: () => mat(half(LY.Q, 0, 4)) }) },
    { t: '③ QK-Norm', lines: 'xq, xk = self.q_norm(xq), self.k_norm(xk)', d: L('对每个头的 q、k（96 维）分别做 RMSNorm，控制注意力分数的数值范围。V 不做。'),
      run: show({ nodes: ['qn', 'kn'], boxes: ['attnbox'], wires: ['wqn', 'wkn'], at: 'qk', title: 'q_norm / k_norm', shape: 'RMSNorm(head_dim = 96)' }) },
    { t: '④ RoPE', lines: 'xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)', d: L('按 token 所在位置把 q、k 旋转一个角度，注入位置信息；点积只取决于相对位置（03.1 动画 B）。'),
      run: show({ nodes: ['rope'], boxes: ['attnbox'], wires: ['wrope'], at: 'rope', title: 'apply_rotary_pos_emb', shape: 'cos, sin: [T, 96]' }) },
    { t: L('⑤ 因果注意力'), lines: ['repeat_kv(xk, self.n_rep)', 'output = F.scaled_dot_product_attention'], dur: 3600,
      d: L('K、V 头复制给对应的 Q 头（repeat_kv），然后做带因果掩码的缩放点积注意力（训练时走 PyTorch 的 Flash Attention 实现）。右侧是示例的注意力权重：每个 token 只看自己和前面的 token。'),
      run: show({ nodes: ['att'], boxes: ['attnbox'], wires: ['wv', 'watt'], at: 'att', title: 'softmax(QKᵀ/√d + mask)·V', shape: L('注意力权重 [B, 8, T, T]'), vis: () => matEl(LY.Pm, { cls: 'sm', max: 1, rowLabels: DEMO.labels, colLabels: DEMO.labels }) }) },
    { t: L('⑥ 拼接各头 + o_proj'), lines: ['output = output.transpose(1, 2).reshape', 'output = self.resid_dropout(self.o_proj(output))'], d: L('8 个头的输出拼接回 768 维，再经过 o_proj（768→768）混合各头的信息。'),
      run: show({ nodes: ['o'], boxes: ['attnbox'], wires: ['wo'], at: 'o', title: L('Attention 输出'), shape: '[B, T, 768]', vis: () => mat(LY.A) }) },
    { t: L('⑦ 第一个残差 ⊕'), lines: 'hidden_states += residual', d: L('注意力的输出加回原输入：<code>h = x + Attn(Norm(x))</code>。'),
      run: show({ nodes: ['add1'], wires: ['r1', 'wadd1'], at: 'add1', title: 'x + Attention(…)', vis: () => mat(LY.X1, 3) }) },
    { t: '⑧ post_attention_layernorm', lines: 'self.post_attention_layernorm(hidden_states)', d: L('为 FFN 再做一次 RMSNorm；这里的 h 同时被留作第二个残差。'),
      run: show({ nodes: ['n2'], wires: ['wn2', 'r2'], at: 'n2', title: 'RMSNorm(h)', vis: () => mat(LY.N2) }) },
    { t: L('⑨ gate_proj 与 up_proj'), lines: 'self.act_fn(self.gate_proj(x)) * self.up_proj(x)', d: L('两个并行的线性层把 768 维升到 2432 维（示例中 8 → 16）。'),
      run: show({ nodes: ['gate', 'up'], boxes: ['ffnbox'], wires: ['wgu'], at: 'gu', title: L('gate_proj(x)、up_proj(x)'), shape: '[B, T, 2432]', body: L('gate 的前 8 维：'), vis: () => mat(half(LY.G, 0, 8)) }) },
    { t: '⑩ SiLU(gate) ⊙ up', lines: 'self.act_fn(self.gate_proj(x)) * self.up_proj(x)', d: L('gate 经过 SiLU 激活（x·σ(x)）后与 up 逐元素相乘：gate 决定每个中间特征“放行多少”。'),
      run: show({ nodes: ['silu', 'mul'], boxes: ['ffnbox'], wires: ['wsilu', 'wmul'], at: 'mul', title: 'SiLU(gate) ⊙ up', shape: '[B, T, 2432]', vis: () => mat(half(LY.GU, 0, 8)) }) },
    { t: '⑪ down_proj', lines: 'return self.down_proj(', d: L('再降回 768 维。MoE 版本中，整个 FFN 框被换成 Router + 4 个这样的专家（03.2）。'),
      run: show({ nodes: ['down'], boxes: ['ffnbox'], wires: ['wdown'], at: 'down', title: L('FFN 输出'), shape: '[B, T, 768]', vis: () => mat(LY.F) }) },
    { t: L('⑫ 第二个残差 ⊕'), lines: 'hidden_states = hidden_states + self.mlp', d: L('<code>h = h + FFN(Norm(h))</code>。一层结束，形状仍是 <code>[B, T, 768]</code>。'),
      run: show({ nodes: ['add2'], wires: ['r2', 'wadd2', 'wout'], at: 'add2', title: L('本层输出'), vis: () => mat(LY.X2, 3) }) },
    { t: L('× K = 8 层'), lines: ['for layer, past_key_value in zip', 'hidden_states, present = layer('], dur: 3600, d: L('同样的结构（参数各不相同）堆叠 8 次。浅层多捕捉词法和局部搭配，深层逐渐形成更抽象的语义。'),
      run(ctx) {
        show({ nodes: ['n1', 'q', 'k', 'v', 'qn', 'kn', 'rope', 'att', 'o', 'add1', 'n2', 'gate', 'up', 'silu', 'mul', 'down', 'add2'], at: 'out', title: L('→ 下一层'), vis: () => mat(LY.X2, 3) })();
        ctx.each([2, 3, 4, 5, 6, 7, 8], 300, k => { counter.textContent = `layer ${k} / 8`; pulse(counter); });
      } },
  ];

  return Stepper({
    title: L('MiniMindBlock 展开：每个线性层的数据流'), code, codeTitle: L('model_minimind.py（MiniMind 源码节选）'), stack: true,
    init(stage) {
      svg.querySelectorAll('.on').forEach(e => e.classList.remove('on'));
      pkt.style.transform = `translate(${CX}px, 790px)`;
      counter = h('div', { class: 'pill', style: { background: '#cdb2e8', marginBottom: '8px' } }, 'layer 1 / 8');
      side = h('div', { class: 'arch-side' }, h('div', { class: 'dc' }, h('div', { class: 'dc-t' }, 'MiniMindBlock'), h('div', { class: 'dc-b' }, L('绿色框：注意力子层；蓝色框：前馈子层；右侧两条线是残差。播放动画，这里会显示示例数据（4 个 token × 8 维）在每一步之后的值。'))));
      stage.append(h('div', { class: 'row-flex arch', style: { alignItems: 'flex-start', gap: '24px', flexWrap: 'wrap' } },
        h('div', { style: { flex: '0 1 420px' } }, counter, svg), side));
    },
    steps,
  });
}
