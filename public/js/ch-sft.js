'use strict';
/* 第 10 章：SFT 有监督微调 */
chapter({
  id: 'sft', num: '10', title: L('SFT 有监督微调'), en: 'Supervised Fine-Tuning — learning the chat format', color: '#cfe6d8', short: 'SFT',
  group: L('训练'),
  lead: L('预训练模型只会续写。SFT（Supervised Fine-Tuning）用大量 <b>“用户提问 → 助手回答”</b> 的多轮对话继续训练，让模型学会 <code>system / user / assistant / tool</code> 这些角色结构，学会什么时候该停（输出 <code>&lt;|im_end|&gt;</code>）。损失函数和预训练<b>完全一样</b>，唯一的区别是：<b>只在助手回复的 token 上计算损失</b>。'),
  render() {
    const root = h('div');
    const conv = [{ role: 'user', content: L('你好') }, { role: 'assistant', content: L('你好！') }, { role: 'user', content: L('再见') }, { role: 'assistant', content: L('再见！') }];
    const EMPTY = '<think>\n\n</think>\n\n';
    const render = (keepThink) => conv.map(m => m.role === 'assistant'
      ? `<|im_start|>assistant\n${keepThink ? EMPTY : ''}${m.content}<|im_end|>\n`
      : `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`).join('');
    const withThink = render(true), noThink = render(false);
    const ids = TOY.ids(noThink);
    const toks = ids.map(i => TOY.show(TOY.id2tok.get(i)));
    const bos = TOY.ids('<|im_start|>assistant\n'), eos = TOY.ids('<|im_end|>\n');
    // 与 SFTDataset.generate_labels 完全相同的扫描逻辑
    const labels = Array(ids.length).fill(-100);
    const eq = (i, pat) => pat.every((v, k) => ids[i + k] === v);
    for (let i = 0; i < ids.length;) {
      if (eq(i, bos)) {
        const start = i + bos.length; let end = start;
        while (end < ids.length && !eq(end, eos)) end++;
        for (let j = start; j < Math.min(end + eos.length, ids.length); j++) labels[j] = ids[j];
        i = end < ids.length ? end + eos.length : ids.length;
      } else i++;
    }
    const nLab = labels.filter(x => x !== -100).length;

    const code = `
def pre_processing_chat(conversations, add_system_ratio=0.2):
    if any(conv.get('tools') for conv in conversations): return conversations
    if conversations[0].get('role') != 'system':
        if random.random() < add_system_ratio:                 # 20% 概率随机加一条 system
            return [{'role': 'system', 'content': random.choice(SYSTEM_PROMPTS)}] + conversations
    return conversations

def post_processing_chat(prompt_content, empty_think_ratio=0.2):
    if '<think>\\n\\n</think>\\n\\n' in prompt_content:
        if random.random() > empty_think_ratio:                # 80% 概率移除空的思考标签
            prompt_content = prompt_content.replace('<think>\\n\\n</think>\\n\\n', '')
    return prompt_content

class SFTDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        ...
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant\\n', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}\\n', add_special_tokens=False).input_ids

    def generate_labels(self, input_ids):
        labels = [-100] * len(input_ids)
        i = 0
        while i < len(input_ids):
            if input_ids[i:i + len(self.bos_id)] == self.bos_id:      # 找到 "<|im_start|>assistant\\n"
                start = i + len(self.bos_id)
                end = start
                while end < len(input_ids):
                    if input_ids[end:end + len(self.eos_id)] == self.eos_id:
                        break                                         # 找到 "<|im_end|>\\n"
                    end += 1
                for j in range(start, min(end + len(self.eos_id), self.max_length)):
                    labels[j] = input_ids[j]                          # 回复 + 结束符都要学
                i = end + len(self.eos_id) if end < len(input_ids) else len(input_ids)
            else:
                i += 1
        return labels

    def __getitem__(self, index):
        conversations = pre_processing_chat(self.samples[index]['conversations'])
        prompt = self.create_chat_prompt(conversations)          # apply_chat_template
        prompt = post_processing_chat(prompt)
        input_ids = self.tokenizer(prompt).input_ids[:self.max_length]
        input_ids += [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        labels = self.generate_labels(input_ids)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)`;

    let msgs, sysMsg, textEl, row, cursor, info;
    const chipItems = (lab) => toks.map((t, i) => ({ t, cls: 'small' + (lab ? (labels[i] !== -100 ? ' m1' : ' m0') : '') }));
    const steps = [
      { t: L('一条 SFT 样本'), lines: ['def __getitem__', "conversations = pre_processing_chat"], d: L('MiniMind 的 SFT 数据（<code>sft_t2t.jsonl</code>）每行是一个 <code>conversations</code> 列表，这里是 README 里的示例：两轮对话。'),
        run: (ctx) => ctx.each([...msgs.children], 150, e => pulse(e, 'fadein')) },
      { t: L('随机加 system（20%）'), lines: ['def pre_processing_chat', 'add_system_ratio', "return [{'role': 'system'"], d: L('为了让模型适应“有/无系统提示”两种情况，20% 的样本会随机插入一条 system，例如“你是minimind，一个小巧但有用的语言模型。”（本例假设没有抽中）。带工具的样本保持原样。'),
        run(ctx) { sysMsg.classList.remove('hidden'); ctx.later(1200, () => sysMsg.classList.add('off')); } },
      { t: L('套用对话模板'), lines: ['prompt = self.create_chat_prompt'], dur: 3200, d: L('<code>apply_chat_template</code> 把消息拼成一段文本。注意 MiniMind 的模板会给<b>每一条 assistant 消息</b>都加上 <code>&lt;think&gt;\\n\\n&lt;/think&gt;\\n\\n</code>（空思考），与 Qwen3 风格一致。'),
        run() { textEl.textContent = withThink; textEl.classList.remove('hidden'); } },
      { t: L('80% 概率去掉空思考'), lines: ['def post_processing_chat', "prompt_content = prompt_content.replace"], d: L('空思考标签以 80% 的概率被删掉，20% 被保留。这样模型两种格式都见过——这正是第 16 章“自适应思考”的伏笔。本例假设被删掉了。'),
        run() { textEl.textContent = noThink; pulse(textEl); } },
      { t: L`分词：${ids.length} 个 token`, lines: ['input_ids = self.tokenizer(prompt)'], d: L`用 MiniMind 真实的分词器编码（这些 id 与官方 tokenizer 完全一致），再补 padding 到 <code>max_seq_len</code>（SFT 默认 768）。`,
        run(ctx) { row.innerHTML = ''; row.append(...chipRow(chipItems(false)).children); ctx.each([...row.children], 25, e => pulse(e)); } },
      { t: L('扫描 assistant 片段，生成 labels'), lines: ['def generate_labels', 'if input_ids[i:i + len(self.bos_id)]', "labels[j] = input_ids[j]"], dur: 4200,
        d: L`从左到右扫描：遇到 <code>&lt;|im_start|&gt;assistant\\n</code>（id ${bos.join(', ')}）就开始记 label，直到 <code>&lt;|im_end|&gt;\\n</code>（id ${eos.join(', ')}）为止，结束符本身也要学。其余位置都是 <code>-100</code>。`,
        run(ctx) {
          const els = [...row.children];
          ctx.each(els, 45, (e, i) => {
            els.forEach(x => x.classList.remove('pick'));
            e.classList.add('pick');
            e.classList.add(labels[i] !== -100 ? 'm1' : 'm0');
          });
          ctx.later(els.length * 45 + 60, () => els.forEach(x => x.classList.remove('pick')));
        } },
      { t: L`只有 ${nLab} / ${ids.length} 个 token 计算损失`, lines: ["labels[j] = input_ids[j]"], dur: 3400,
        d: L('绿色下划线是参与训练的 token：两段助手回复 + 各自的 <code>&lt;|im_end|&gt;\\n</code>。用户说的话只作为上下文，不学习“如何像用户一样说话”。交给模型后，损失的计算和预训练一模一样（错一位的交叉熵，<code>ignore_index=-100</code>）。'),
        run() { info.innerHTML = L`参与损失的 token：<b>${nLab}</b> / ${ids.length}`; } },
    ];

    root.append(Stepper({
      title: L('把一段对话变成训练样本'), code, codeTitle: L('lm_dataset.py（MiniMind 源码节选）'),
      init(stage) {
        sysMsg = msgEl('system', L('你是minimind，一个小巧但有用的语言模型。'), { cls: 'reveal hidden' });
        msgs = h('div', { class: 'msgs' }, sysMsg, conv.map(m => msgEl(m.role, m.content)));
        textEl = h('pre', { class: 'reveal hidden', style: { font: '12px/1.5 var(--mono)', background: '#f6f3ec', padding: '8px 10px', borderRadius: '8px', whiteSpace: 'pre-wrap', margin: '12px 0' } });
        row = h('div', { class: 'toks' });
        info = h('div', { class: 'big-num', style: { fontSize: '16px', marginTop: '6px' } });
        stage.append(h('div', { style: { maxWidth: '440px' } }, msgs), textEl, row, info);
      },
      steps,
    }));

    root.append(sec(L('SFT 的要点'),
      h('div', { class: 'grid2' },
        h('div', { class: 'card' }, h('h4', null, L('不只是“学格式”')), P(L('MiniMind 主线 SFT 数据达 14GB，包含指令跟随、多轮对话、思考数据和约 10 万条 Tool Call 数据。这么大的量已经接近“mid-training”：继续向模型灌入知识与行为模式。'))),
        h('div', { class: 'card' }, h('h4', null, L('超参数')), P(L('<code>train_full_sft.py</code> 默认：学习率 <b>1e-5</b>（比预训练的 5e-4 小 50 倍，避免遗忘）、batch 16、<code>max_seq_len</code> 768、2 个 epoch。'))),
        h('div', { class: 'card' }, h('h4', null, L('学会“停下来”')), P(L('因为 <code>&lt;|im_end|&gt;</code> 也在 labels 里，模型学会了在回答完时输出它；推理时一生成它就停止（第 08 章）。')))),
      note(L('SFT 之后模型就是一个可以对话的助手了。下一章的 LoRA 是 SFT 的“省钱版”；再往后的 DPO / RLAIF 则用“好坏对比”或“打分”继续优化。'))));
    return root;
  },
});
