# Learn LLM

**English** · Watch data flow, step by step, through a large language model. Following the [MiniMind](https://github.com/jingyaogong/minimind) architecture, every chapter has a step-by-step animation of how data is processed, synced line by line with real PyTorch code — from the tokenizer to the output layer, and on to training (Pretrain → SFT → LoRA → DPO → PPO/GRPO/CISPO → Tool Use → Agentic RL → Adaptive Thinking → Distillation).

**Languages**: English (default) · Français · 中文 — switch with the selector in the top bar, or open with `?lang=en|fr|zh`. The choice is remembered in `localStorage`.

---

## 中文说明

按照 [MiniMind](https://github.com/jingyaogong/minimind) 的模型结构图，把一次前向传播拆成章节，每章都有**可逐步播放的动画**展示数据处理过程，并与 **PyTorch 代码逐行同步高亮**。讲解思路参考 [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)，第 03 章的原始 Transformer 代码节选自 [harvardnlp/annotated-transformer](https://github.com/harvardnlp/annotated-transformer)（MIT License，© 2018 Alexander Rush）。

| 章节 | 内容 | 动画 |
|---|---|---|
| 00 全景 | hello → world 的完整链路、形状变化、minimind-3 配置 | token 穿过整条管线 |
| 01 Tokenizer | 字节级 BPE（真实词表）、特殊 token、对话模板 | 可输入任意文本，逐次合并 |
| 02 Input Embedding | 查表、one-hot 视角、权重共享 | 按 id 取行 |
| 03 Transformer Layer | 原始 Transformer 编码器-解码器（The Annotated Transformer 代码）、到 Decoder-only 的演化、MiniMind 一层展开 | 论文 Figure 1 重绘 + 逐模块动画；MiniMindBlock 展开到每个线性层 |
| 03.1 GQA | Q/K/V、KV 头分组、QK-Norm、RoPE、因果掩码 | 投影与 repeat_kv / RoPE 旋转 / 单头注意力 |
| 03.2 MoE-FFN | Router、Top-1/Top-2、straight-through、负载均衡 | token 分发到专家 |
| 04 RMSNorm | 均方根归一化、与 LayerNorm 对比 | 五步柱状图 |
| 05 Linear | LM Head、logits、权重共享 | 与词表逐行点积 |
| 06 SoftMax | 温度、top-k、top-p、采样 | 计算过程 + 互动采样 |
| 07 DeTokenizer | 字节拼接、UTF-8、流式缓冲 | 朴素 vs 缓冲解码 |
| 08 生成循环 | 自回归、Prefill/Decode、KV Cache | 缓存逐步增长 |
| 09 Pretrain | bos/eos/pad、labels=-100、错位交叉熵、余弦学习率 | 一条样本的 loss |
| 10 SFT | 对话模板、空思考、只在 assistant 上算损失 | 扫描生成 labels |
| 11 LoRA | 冻结 W、ΔW=B·A、只挂方阵、合并 | 低秩旁路 |
| 12 RLHF-DPO | chosen/rejected、参考模型、β | 损失推导 + 互动 |
| 13 RLAIF | PPO / GRPO / CISPO、奖励构成、KL | 组内优势、裁剪对比 |
| 14 Tool Use | tool_call / tool_response 模板、解析执行 | 完整调用流程 |
| 15 Agentic RL | 多轮 rollout、环境 token mask、延迟奖励 | 轨迹打分与优势广播 |
| 16 自适应思考 | open_thinking 开关、思考长度奖励 | 两种模式对比 |
| 17 模型蒸馏 | 黑盒 / 白盒、T²·KL | 学生分布逼近教师 |

所有数字、代码与 token id 均对齐 MiniMind 仓库当前主线（minimind-3）：`public/js/tokenizer-data.js` 是从仓库 `model/tokenizer.json` 导出的真实词表与合并规则，编码结果与官方 `tokenizers` 库逐 id 一致；代码面板中的代码为 `model/`、`trainer/`、`dataset/` 下源码的节选。

动画中的矩阵数值是浏览器里**真实计算**出来的（小维度、固定随机种子），不是写死的图片。

## 本地预览

纯静态站点，无需构建：

```bash
python3 -m http.server 8787 -d public
```

或使用 Cloudflare 的本地环境：

```bash
npm install
npm run dev
```

## 部署到 Cloudflare Workers

使用 [Workers Static Assets](https://developers.cloudflare.com/workers/static-assets/)，配置见 `wrangler.jsonc`：

```bash
npm install
npx wrangler login
npm run deploy
```

部署完成后会得到 `https://llm.<你的子域>.workers.dev`。

## 目录结构

```
public/
  index.html            # 含 SEO：meta / Open Graph / hreflang / JSON-LD / 无 JS 时的静态章节目录
  robots.txt, sitemap.xml
  og.png                # 社交分享图（源文件 tools/og/og.svg）
  css/style.css
  js/tokenizer-data.js  # MiniMind 真实词表 + BPE 合并规则（Apache-2.0）
  js/core.js            # DOM 工具、矩阵运算、代码高亮、Stepper 分步动画引擎、BPE 分词器
  js/ch-*.js            # 每章一个文件，通过 chapter({...}) 注册
  js/main.js            # 路由与布局
wrangler.jsonc
```

新增章节：新建 `public/js/ch-xxx.js`，调用 `chapter({ id, num, title, render() })`，并在 `index.html` 中引入即可。

## 多语言（i18n）

源语言是中文：代码中所有面向读者的中文字符串都包在 `L('…')` 或 ``L`…${x}…` `` 里。运行时 `L()` 计算原文的 FNV-1a 哈希，在当前语言的词典（`public/i18n/en.js`、`fr.js`）中查找译文，找不到时回退到中文原文；代码面板里的中文注释也会按同样方式翻译。页面顶部选择语言，默认英语。

修改或新增中文文案后：

```bash
cd public/js
python3 ../../tools/i18n/extract.py core.js main.js ch-*.js mha-annotated.js   # 生成 tools/i18n/all.json 与 todo/*.txt（id<TAB>原文）
python3 ../../tools/i18n/build.py                                              # 由 tools/i18n/tr/*.txt 生成 public/i18n/{en,fr}.js，并报告缺失的翻译
```

翻译源文件 `tools/i18n/tr/*.txt` 每条三行：`id` / English / Français。`build.py` 会检查 `{0}` 占位符和 HTML 标签数量是否与原文一致。在非中文模式下，浏览器控制台里的 `window.__i18nMiss` 会列出运行时没有找到译文的字符串。新写的中文字符串可以用 `tools/i18n/wrap.py --write 文件名` 自动包上 `L()`。
