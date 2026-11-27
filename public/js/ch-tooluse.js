'use strict';
/* 第 14 章：Tool Use */
chapter({
  id: 'tooluse', num: '14', title: L('Tool Use 工具调用'), en: '<tool_call> → execute → <tool_response> → answer', color: '#d8ecd0', short: 'Tool Use',
  group: L('训练'),
  lead: L('小模型算不准 256×37，也不知道现在几点。<b>工具调用</b>让模型在需要时输出一段结构化的 <code>&lt;tool_call&gt;</code>，由<b>外部程序</b>解析并执行，再把结果用 <code>&lt;tool_response&gt;</code> 塞回上下文，模型据此给出最终回答。模型本身只做一件事：<b>生成文本</b>——工具调用也只是一种特殊格式的文本。MiniMind 的 Tool Call 能力已并入主线 SFT 数据（约 10 万条，由 qwen3-4b 合成）。'),
  render() {
    const root = h('div');
    const tool = { type: 'function', function: { name: 'calculate_math', description: L('计算数学表达式'), parameters: { type: 'object', properties: { expression: { type: 'string' } }, required: ['expression'] } } };
    const call = '<tool_call>\n{"name": "calculate_math", "arguments": {"expression": "256 * 37"}}\n</tool_call>';
    const SYS = '<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n'
      + JSON.stringify(tool) + '\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call><|im_end|>\n';
    const USER = L('<|im_start|>user\n帮我算一下 256 乘以 37 等于多少<|im_end|>\n');
    const GEN = '<|im_start|>assistant\n<think>\n\n</think>\n\n';
    const RESP = '<|im_start|>user\n<tool_response>\n{"result": "9472"}\n</tool_response><|im_end|>\n';
    const FINAL = L('256 乘以 37 等于 9472。');

    const code = `
TOOLS = [
    {"type": "function", "function": {"name": "calculate_math", "description": "计算数学表达式",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    # ... unit_converter / get_current_weather / get_current_time / get_exchange_rate / translate_text
]

def parse_tool_calls(text):                         # 从模型输出里抠出工具调用
    calls = []
    for m in re.findall(r'<tool_call>(.*?)</tool_call>', text, re.DOTALL):
        try: call = json.loads(m.strip())
        except: continue                            # JSON 不合法就忽略
        if not isinstance(call, dict): continue
        args = call.get("arguments", {})
        if isinstance(args, str):
            try: args = json.loads(args)
            except (ValueError, RecursionError): args = {}
        call["name"], call["arguments"] = str(call.get("name", "")), args if isinstance(args, dict) else {}
        calls.append(call)
    return calls

def execute_tool(name, args, valid_names=None):     # 真正干活的是程序，不是模型
    fn = MOCK_RESULTS.get(name)
    if not fn: return {"error": f"未知工具: {name}"}
    if valid_names is not None and name not in valid_names: return {"error": f"当前样本未提供工具: {name}"}
    if not CHECK_ARGS[name](args): return {"error": f"工具参数无效: {name}"}
    try:
        return fn(args)
    except Exception as e:
        return {"error": f"工具执行失败: {str(e)[:80]}"}

# 推理循环（简化示意）
messages = [{"role": "user", "content": "帮我算一下 256 乘以 37 等于多少"}]
while True:
    prompt = tokenizer.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True)
    reply = generate(model, prompt)
    messages.append({"role": "assistant", "content": reply})
    calls = parse_tool_calls(reply)
    if not calls:
        break                                       # 不再调用工具：这就是最终回答
    for c in calls:
        result = execute_tool(c["name"], c["arguments"])
        messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False)})`;

    let msgs, raw, rt, toks;
    const seg = (text, color) => { const s = h('span', { style: { background: color, borderRadius: '3px' } }, text); raw.append(s); raw.scrollTop = raw.scrollHeight; return s; };
    const steps = [
      { t: L('定义工具，提出问题'), lines: ['TOOLS = [', 'messages = [{"role": "user"'], d: L('工具以 JSON Schema 描述：名字、用途、参数。MiniMind 训练中模拟了约 10 个工具，<code>train_agent.py</code> 里有 6 个：数学计算、单位换算、天气、时间、汇率、翻译。'),
        run() { msgs.append(msgEl('user', L('帮我算一下 256 乘以 37 等于多少'))); } },
      { t: L('模板把工具写进 system'), lines: ['prompt = tokenizer.apply_chat_template(messages, tools=TOOLS'], dur: 3400,
        d: L('传入 <code>tools</code> 后，MiniMind 的 chat template 会生成一段 system：列出 <code>&lt;tools&gt;</code> 里的函数签名，并约定“用 <code>&lt;tool_call&gt;&lt;/tool_call&gt;</code> 包裹一个 JSON 来调用”。末尾的 <code>&lt;think&gt;\\n\\n&lt;/think&gt;\\n\\n</code> 表示本轮不显式思考。'),
        run() { raw.innerHTML = ''; seg(SYS, '#eef0e6'); seg(USER, '#fff4cf'); seg(GEN, '#eef5ea'); } },
      { t: L('模型输出一段 tool_call'), lines: ['reply = generate(model, prompt)'], dur: 3600,
        d: L('模型判断自己算不准，于是生成工具调用。<code>&lt;tool_call&gt;</code>、<code>&lt;/tool_call&gt;</code> 在词表中是独立的特殊 token（id 21 / 22），一个 token 就能输出整个标签。'),
        run(ctx) {
          const s = seg('', '#cfeac4');
          [...call].forEach((ch, i) => ctx.later(i * 14, () => { s.textContent += ch; }));
          toks.innerHTML = ''; toks.append(...chipRow(TOY.encode(call).map(t => ({ t: TOY.show(t), cls: 'small' }))).children);
          ctx.later(call.length * 14, () => { seg('<|im_end|>\n', '#cfeac4'); msgs.append(msgEl('assistant', call)); });
        } },
      { t: L('程序解析并执行'), lines: ['def parse_tool_calls', 'call = json.loads', 'def execute_tool', 'return fn(args)'], dur: 3600,
        d: L('外部程序用正则找出 <code>&lt;tool_call&gt;…&lt;/tool_call&gt;</code>，解析 JSON，检查工具名和参数是否合法（<code>CHECK_ARGS</code>），然后执行。JSON 写错、工具名不存在、参数缺失都会返回 error——这些都是模型需要学会避免的。'),
        run() { rt.classList.add('on'); rt.innerHTML = 'parse → {"name": "calculate_math", "arguments": {"expression": "256 * 37"}}<br>CHECK_ARGS ✓ → execute → <b>{"result": "9472"}</b>'; pulse(rt); } },
      { t: L('结果作为 tool_response 回到上下文'), lines: ['messages.append({"role": "tool"'], dur: 3400,
        d: L('注意 MiniMind 的模板把 <code>tool</code> 消息渲染成一个 <b>user 轮</b>：<code>&lt;|im_start|&gt;user\\n&lt;tool_response&gt;…&lt;/tool_response&gt;&lt;|im_end|&gt;</code>。对模型来说，工具结果就像“用户”补充的信息。'),
        run() { msgs.append(msgEl('tool', '{"result": "9472"}')); seg(RESP, '#e7eefa'); seg(GEN, '#eef5ea'); } },
      { t: L('模型给出最终回答'), lines: ['if not calls:', 'break'], dur: 3200,
        d: L('模型读到结果后用自然语言回答。这一轮没有 tool_call，循环结束。'),
        run(ctx) { const s = seg('', '#cfeac4'); [...FINAL].forEach((ch, i) => ctx.later(i * 50, () => { s.textContent += ch; })); ctx.later(FINAL.length * 50, () => { seg('<|im_end|>', '#cfeac4'); msgs.append(msgEl('assistant', FINAL)); }); rt.classList.remove('on'); } },
      { t: L('怎么训练出来的？'), lines: [], dur: 3600,
        d: L('就是第 10 章的 SFT：数据中 <code>tools</code> 挂在 system 上、<code>tool_calls</code> 挂在 assistant 上，模板自动展开成上面的文本。<code>generate_labels</code> 只给 assistant 片段打标签（绿色），工具结果（蓝色，在 user 轮里）不参与损失——模型学“怎么调用”和“怎么用结果回答”，而不是学“编造工具结果”。'),
        run() { raw.querySelectorAll('span').forEach(s => { s.style.opacity = s.style.background.includes('207, 234, 196') ? 1 : 0.45; }); } },
    ];

    root.append(Stepper({
      title: L('一次完整的工具调用'), code, codeTitle: L('train_agent.py 工具部分（MiniMind 源码节选）'),
      init(stage) {
        msgs = h('div', { class: 'msgs' });
        raw = h('pre', { style: { font: '11.5px/1.5 var(--mono)', background: '#faf8f3', border: '1px solid var(--line)', padding: '8px 10px', borderRadius: '8px', whiteSpace: 'pre-wrap', wordBreak: 'break-all', maxHeight: '300px', overflow: 'auto', margin: 0 } });
        rt = h('div', { class: 'runtime' }, L('⚙️ 工具运行时（Python 程序）：等待调用'));
        toks = h('div', { class: 'toks', style: { marginTop: '8px' } });
        stage.append(h('div', { class: 'vs' }, h('div', null, h('div', { class: 'blk-t' }, 'messages'), msgs, h('div', { style: { marginTop: '10px' } }, rt)), h('div', null, h('div', { class: 'blk-t' }, L('模型实际看到的文本（chat template 渲染）')), raw, toks)));
      },
      steps,
    }));

    root.append(sec(L('要点'),
      h('ul', null,
        h('li', { html: L('<b>模型不执行任何东西</b>：它只生成文本。是否调用、调用哪个、参数是什么，全靠训练数据教会它“在这种情况下该输出这种格式”。') }),
        h('li', { html: L('<b>同时开启思考与工具</b>：MiniMind README 提到，目前训练数据中缺少“推理 + 工具调用”同时存在的样本，所以两者一起开时模型不太稳定。') }),
        h('li', { html: L('<b>SFT 只能模仿</b>：模仿数据里的调用方式。想让模型在多步任务中自己探索“先调哪个、再调哪个”，并且以最终结果是否正确作为反馈，就需要下一章的 <b>Agentic RL</b>。') }))));
    return root;
  },
});
