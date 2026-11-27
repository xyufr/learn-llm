'use strict';
/* 第 0 章：全景 */
chapter({
  id: 'overview', num: '00', title: L('全景：一次前向传播'), en: 'The Big Picture — from "hello" to "world"', color: '#f2ede2', short: L('全景'),
  group: L('开始'),
  lead: L('大语言模型（LLM）做的事情只有一件：<b>给定一段文本，预测下一个 token</b>。本站沿着 MiniMind（当前主线 minimind-3 仅 64M 参数，可在个人 GPU 上从零训练）的结构，把这一件事拆成 7 个步骤。每一章都有一段可以逐步播放的动画，展示数据在这一步中是怎么被处理的，并且和 MiniMind 的真实 PyTorch 源码逐行对应。第 09–17 章接着讲这个模型是怎么一步步<b>训练</b>出来的：Pretrain → SFT → LoRA → DPO → PPO/GRPO/CISPO → Tool Use → Agentic RL → 自适应思考 → 蒸馏。'),
  render() {
    const root = h('div');
    const R = rng(7);
    const D = 16;
    const vec = () => Array.from({ length: D }, () => randn(R) * 1.2);
    const emb = vec(), hid = vec(), nrm = M.rmsnorm(hid);

    const STAGES = [
      { label: 'hello', io: true, bg: '#ee7f2d' },
      { label: 'Tokenizer', c: 'var(--c-tok)' },
      { label: 'Input Embedding', c: 'var(--c-emb)' },
      { label: 'Transformer Layer', c: 'var(--c-tf)', sup: '×K' },
      { label: 'RMSNorm', c: 'var(--c-rms)' },
      { label: 'Linear', c: 'var(--c-lin)' },
      { label: 'SoftMax', c: 'var(--c-sm)' },
      { label: 'DeTokenizer', c: 'var(--c-tok)' },
      { label: 'world', io: true, bg: '#b3100c' },
    ];
    const topk = [['Ġworld', 7.9, 0.62], ['Ġthere', 6.8, 0.21], ['!', 5.9, 0.08], ['Ġeveryone', 5.3, 0.05], [',', 4.9, 0.03]];
    const bars = (rows, key, max, fmtv) => h('div', { class: 'bars' }, rows.map(r => h('div', { class: 'bar-row' },
      h('span', { class: 'w' }, r[0]), h('div', { class: 'bar-track' }, h('div', { class: 'bar-fill', style: { width: (r[key] / max * 100) + '%' } })), h('span', null, fmtv(r[key])))));

    let pipe, packet, card;
    const show = (ctx, i, title, shapeTxt, body) => {
      const boxes = pipe.querySelectorAll('.pipe-box');
      boxes.forEach((b, j) => { b.classList.toggle('on', j === i); b.classList.toggle('done', j < i); });
      packet.style.top = (boxes[i].offsetTop + boxes[i].offsetHeight / 2 - 7) + 'px';
      card.innerHTML = '';
      card.append(h('div', { class: 'dc-t' }, title), shapeTxt ? shape(shapeTxt) : null, h('div', { class: 'dc-body fadein' }, body));
    };

    const steps = [
      { t: L('输入文本'), lines: 'ids = tokenizer("hello"', d: L('用户输入字符串 <code>"hello"</code>。对计算机来说这只是一串字符，神经网络无法直接处理。'),
        run: (c) => show(c, 0, L('字符串 str'), null, h('div', { class: 'tok', style: { display: 'inline-block', fontSize: '20px' } }, '"hello"')) },
      { t: L('Tokenizer：文本 → 整数 id'), lines: 'ids = tokenizer("hello"', d: L('分词器把文本切成 token，并查词表得到整数 id。MiniMind 的词表只有 <b>6400</b> 个 token。'),
        run: (c) => show(c, 1, 'token id', '[B=1, T=1]', h('div', { class: 'toks' }, h('span', { class: 'tok withid' }, 'hello', h('span', { class: 'id' }, 'id ' + TOY.id('hello'))))) },
      { t: L('Embedding：id → 向量'), lines: 'hidden_states = self.dropout(self.embed_tokens', d: L('用 id 去 Embedding 表里“查一行”，得到一个 <b>D=768</b> 维的向量（这里只画 16 维）。从此，一个词就是一个点。'),
        run: (c) => show(c, 2, L('隐藏状态 h'), '[1, 1, 768]', strip(emb)) },
      { t: 'Transformer Layer × K', lines: ['for layer, past_key_value in zip', 'hidden_states, present = layer('], d: L('向量依次穿过 K 个结构相同的 Transformer 层（minimind-3 为 8 层）。每层包括 <b>GQA 注意力</b> 与 <b>MoE 前馈网络</b>，形状保持不变，但内容被反复“改写”，融合了上下文信息。'),
        run: (c) => {
          show(c, 3, L('隐藏状态 h（逐层更新）'), '[1, 1, 768]', h('div', null, ...Array.from({ length: 4 }, (_, k) =>
            h('div', { class: 'row-flex', style: { gap: '8px', marginBottom: '4px' } }, h('span', { class: 'lbl', style: { width: '52px' } }, `layer ${k + 1}`), strip(emb.map((v, j) => v * (1 - k / 4) + hid[j] * k / 4)))), h('div', { class: 'lbl' }, '……')));
        } },
      { t: L('RMSNorm：最后再归一化一次'), lines: 'hidden_states = self.norm(hidden_states)', d: L('把向量的“尺度”拉回到统一范围，让输出层更稳定。'),
        run: (c) => show(c, 4, L('归一化后的 h'), '[1, 1, 768]', h('div', null, h('div', { class: 'lbl' }, L('之前')), strip(hid, 3), h('div', { class: 'lbl', style: { marginTop: '6px' } }, L('之后')), strip(nrm, 3))) },
      { t: L('Linear：向量 → 每个词的分数'), lines: 'logits = self.lm_head(', d: L('输出层（LM Head）是一个 <code>768 → 6400</code> 的线性层：用 h 与词表里每个词的向量做点积，得到 6400 个分数（logits）。'),
        run: (c) => show(c, 5, L('logits（前 5 名）'), '[1, 1, 6400]', bars(topk, 1, 8, v => v.toFixed(1))) },
      { t: L('SoftMax：分数 → 概率'), lines: ['probs = torch.softmax', 'next_id = torch.multinomial'], d: L('SoftMax 把 logits 变成和为 1 的概率分布，然后按概率采样出下一个 token。'),
        run: (c) => show(c, 6, L('概率分布 p'), L('[1, 6400]，Σp = 1'), bars(topk, 2, 0.7, v => (v * 100).toFixed(0) + '%')) },
      { t: L('DeTokenizer：id → 文本'), lines: 'print(tokenizer.decode', d: L('把采样到的 id 查表还原成文本：<code>Ġworld</code> → <code>" world"</code>（Ġ 表示空格）。'),
        run: (c) => show(c, 7, L('下一个 token'), null, h('div', { class: 'toks' }, h('span', { class: 'tok withid' }, 'Ġworld', h('span', { class: 'id' }, 'id ' + TOY.id(' world'))), h('span', { class: 'op' }, '→'), h('span', { class: 'tok', style: { background: '#fff' } }, '" world"'))) },
      { t: L('拼接，继续下一轮'), lines: ['ids = tokenizer("hello"', 'logits = model(ids)', 'print(tokenizer.decode'], d: L('<code>hello</code> + <code>world</code> 拼接后再送回模型，继续预测下一个 token —— 这就是<b>自回归生成</b>，见第 08 章。'), dur: 3200,
        run: (c) => show(c, 8, L('输出文本'), null, h('div', { class: 'toks' }, h('span', { class: 'tok', style: { background: '#ee7f2d', color: '#fff' } }, 'hello'), h('span', { class: 'op' }, '+'), h('span', { class: 'tok', style: { background: '#b3100c', color: '#fff' } }, ' world'))) },
    ];

    const code = `
class MiniMindModel(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        hidden_states = self.dropout(self.embed_tokens(input_ids))          # [B, T] -> [B, T, D]
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])
        for layer, past_key_value in zip(self.layers, past_key_values):    # × K 层，形状不变
            hidden_states, present = layer(hidden_states, position_embeddings, past_key_value=past_key_value, use_cache=use_cache)
        hidden_states = self.norm(hidden_states)                            # 最后的 RMSNorm
        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    def __init__(self, config: MiniMindConfig = None):
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        logits = self.lm_head(hidden_states[:, slice_indices, :])           # [B, T, V]

# ---- 推理一步：hello -> world ----
ids = tokenizer("hello", return_tensors="pt").input_ids                   # Tokenizer
logits = model(ids).logits
probs = torch.softmax(logits[:, -1, :] / 0.85, dim=-1)                    # SoftMax（temperature=0.85）
next_id = torch.multinomial(probs, num_samples=1)                         # 采样
print(tokenizer.decode(next_id[0]))                                       # DeTokenizer -> " world"`;

    root.append(Stepper({
      title: L('一个 token 的旅程：hello → world'),
      code, codeTitle: L('model_minimind.py（MiniMind 源码节选）'),
      init(stage) {
        pipe = h('div', { class: 'pipe' }, STAGES.flatMap((s, i) => [
          i ? h('div', { class: 'pipe-arrow' }) : null,
          h('div', { class: 'pipe-box' + (s.io ? ' io' : ''), style: { '--c': s.c, background: s.bg || s.c } }, s.label, s.sup ? h('sup', null, s.sup) : null),
        ]));
        packet = h('div', { class: 'packet', style: { top: '10px' } });
        pipe.append(packet);
        card = h('div', { class: 'datacard' }, h('div', { class: 'dc-t' }, L('数据')), h('div', { class: 'lbl' }, L('播放动画，观察每一步数据的形态与形状（shape）。')));
        stage.append(h('div', { class: 'row-flex', style: { alignItems: 'flex-start', gap: '28px' } }, pipe, card));
      },
      steps,
    }));

    root.append(sec(L('形状是理解模型的钥匙'),
      P(L('读大模型代码时，最重要的习惯是<b>时刻追踪张量的形状</b>。整条链路里形状只变化了三次：')),
      h('table', { class: 'cfg' },
        h('tr', null, h('th', null, L('位置')), h('th', null, L('形状')), h('th', null, L('含义'))),
        [[L('Tokenizer 之后'), '[B, T]', L('B 句话，每句 T 个 token id')],
          [L('Embedding 之后 → 每个 Transformer 层 → RMSNorm'), '[B, T, D]', L('每个 token 一个 D 维向量（D=768）')],
          [L('Linear 之后 → SoftMax'), '[B, T, V]', L('每个位置对 V=6400 个词的分数 / 概率')]]
          .map(r => h('tr', null, r.map((x, i) => h('td', null, i === 1 ? shape(x) : x))))),
      note(L('B = batch size（批大小），T = 序列长度，D = hidden_size，V = vocab_size。中间所有 Transformer 层都<b>不改变形状</b>，这正是它们能够简单堆叠 K 次的原因。'))));

    root.append(sec(L('MiniMind 的配置'),
      P(L('本站所有数字均来自 MiniMind 仓库当前主线 <b>minimind-3</b> 的默认配置（<code>model/model_minimind.py</code> 中的 <code>MiniMindConfig</code>），结构与 Qwen3 / Qwen3-MoE 生态对齐：')),
      h('div', { class: 'grid2' },
        h('table', { class: 'cfg' },
          h('tr', null, h('th', null, L('参数')), h('th', null, L('默认值')), h('th', null, L('对应章节'))),
          [['vocab_size', '6400', '01 / 05'], ['hidden_size (D)', '768', '02'], ['num_hidden_layers (K)', '8', '03'],
            ['num_attention_heads', '8', '03.1'], ['num_key_value_heads', '4', '03.1'], ['head_dim', '768 / 8 = 96', '03.1'],
            ['rope_theta / max_position', '1e6 / 32768', '03.1'], ['intermediate_size', '⌈768·π/64⌉·64 = 2432', '03.2'],
            ['num_experts / per_tok', L('4 / 1（MoE 版）'), '03.2'], ['router_aux_loss_coef', '5e-4', '03.2'], ['rms_norm_eps', '1e-6', '04'],
            ['tie_word_embeddings', 'True', '02 / 05'], ['dropout', '0.0', '02']]
            .map(r => h('tr', null, h('td', null, h('code', null, r[0])), h('td', null, r[1]), h('td', null, r[2])))),
        h('table', { class: 'cfg' },
          h('tr', null, h('th', null, L('模型')), h('th', null, L('参数量')), h('th', null, 'D / K / kv_heads')),
          [['minimind-3', '64M', '768 / 8 / 4'], ['minimind-3-moe', '198M-A64M', L('768 / 8 / 4，4 专家 top-1')], [L('minimind2-small（历史）'), '26M', '512 / 8 / 2'],
            [L('minimind2（历史）'), '104M', '768 / 16 / 2']]
            .map(r => h('tr', null, r.map(x => h('td', null, x)))))),
      note(L('“198M-A64M” 表示 MoE 版总参数 198M，但每个 token 只激活约 64M（Active）。'))));

    root.append(sec(L('章节地图'),
      h('div', { class: 'chapter-grid' }, LLM.chapters.filter(c => c.id !== 'overview').map(c =>
        h('a', { class: 'ch-card', href: '#/' + c.id, style: { '--c': c.color } }, h('span', { class: 'n' }, c.num), h('h4', null, c.title), h('p', null, c.en))))));
    return root;
  },
});
