'use strict';
const fs = require('fs');
const path = require('path');
const clamp = (x, lo = 0, hi = 1) => Math.max(lo, Math.min(hi, x));
const lerp = (a, b, t) => a + (b - a) * t;
const { stemEn, extractEnTokens, tokenizeCharNgrams, tokenizeBilingual, chunkMessage, formatDateTag, ZH_STOP_CHARS, isUtcDateMode } = require('./tokenize');

// Five memory types: episodic / semantic / relational / task / working (distinct from the 4 activation strata).
// 谁会淡：情景、任务走幂律；语义冻结（只被新事实覆盖，几十年不掉）；关系不随时间掉；工作状态只是当下
const LAYERS = {
  episodic: { name: '情景记忆', desc: '一次具体经历', fades: true, slow: 1.0 },
  semantic: { name: '语义记忆', desc: '稳定事实', fades: false, frozen: true },
  relational: { name: '关系记忆', desc: '人物、偏好、边界、承诺', fades: false },
  task: { name: '任务记忆', desc: '目标、进度、未完成事项', fades: true, slow: 1 / 0.45 },
  working: { name: '工作状态', desc: '当前正在处理', fades: true, slow: 1 / 3.0 }
};

// Four activation strata: only memories promoted to the active surface stratum enter direct recall.
const SEA_LAYERS = {
  conscious: { name: '顶层意识', rank: 0, desc: '此刻在意识里，可以直接说' },
  active: { name: '活跃潜层', rank: 1, desc: '一叫就想起来，但不主动提' },
  stable: { name: '稳定结构', rank: 2, desc: '构成她的底子，不直接进对话' },
  seed: { name: '种子库', rank: 3, desc: '深层模式，只读' }
};

const ORIGINS = {
  remembered_fact: { name: '真记得', color: '#7cc4ff' },
  reconstructed_detail: { name: '拼的', color: '#c9a6ff' },
  inferred_detail: { name: '猜的', color: '#f0b46e' },
  told_by_user: { name: '你告诉我的', color: '#7fe0b0' },
  self: { name: '她自己说的', color: '#e0c98b' }
};

// 衰减用幂律：D(t) = D0 * (1 + t/τ)^(-0.5)，τ = 半衰期/3
// 为什么不用指数：指数十年后是 1e-11（等于全忘干净），真人不是那样——久到模糊，但不是消失。
// 半衰期是给人看的那个数（「她多久忘掉一半」），默认 10 天，人设或用户可改。
const DECAY_TAIL = 0.5;
const HALF_LIFE_DEFAULT = 10;
const HALF_LIFE_PRESETS = { forgetful: 5, normal: 10, strong: 20 };
let HALF_LIFE = { days: HALF_LIFE_DEFAULT, source: 'default' };

// 记忆侧三个单项开关，由 server 按 settings 同步；缺省全开。
//   forget  会忘记  —— 记忆随时间变淡（关掉则永久冻结在新的一样清楚）
//   cue     提一句就想起来 —— 线索（人名/地点/气味/时间）能把记忆唤回来（关掉只剩语义匹配）
//   rebuild 会重建  —— 记不全时她按常理补细节并标出来（关掉则原样复述，不编）
const SW = { forget: true, cue: true, rebuild: true };
function setSwitches(o) {
  if (!o) return SW;
  if (o.forget !== undefined) SW.forget = o.forget !== false;
  if (o.cue !== undefined) SW.cue = o.cue !== false;
  if (o.rebuild !== undefined) SW.rebuild = o.rebuild !== false;
  return SW;
}
function switches() { return SW; }
// Compatibility helper: setPerfect(true) disables forgetting decay (SW.forget = false)
function setPerfect(v) { SW.forget = !v; }
function isPerfect() { return !SW.forget; }
// Optional decay-rate modulation: lets emotion E, consolidation C, and interference I
// modulate forgetting speed via lambda = lambda0 * (1 - alpha*E) * (1 - beta*C) * (1 + gamma*I).
let MODULATE = false;
function setModulate(v) { MODULATE = !!v; }

function setHalfLife(days, source) {
  const d = Number(days);
  HALF_LIFE = {
    days: Number.isFinite(d) && d > 0 ? clamp(d, 1, 365) : HALF_LIFE_DEFAULT,
    source: source || 'default'
  };
  return HALF_LIFE;
}
function getHalfLife() { return { days: HALF_LIFE.days, source: HALF_LIFE.source }; }
// 某一层实际的半衰期（天）；0 表示该层冻结，永不随时间掉
function halfLifeFor(layer) {
  const L = LAYERS[layer] || LAYERS.episodic;
  if (!L.fades) return 0;
  return HALF_LIFE.days * (L.slow || 1);
}
// 幂律衰减系数（1 = 一点没淡，0.5 = 剩一半）；冻结层恒 1
function decayFactor(layer, days) {
  const hl = halfLifeFor(layer);
  if (!hl) return 1;
  const tau = hl / 3;
  return Math.pow(1 + Math.max(0, days) / tau, -DECAY_TAIL);
}

// 检索门限（P1-18 / t3 A6）
const R_MIN_POOL = 0.25;        // 低于这个且语义不像时不进候选池（沉底 dormant）
const MU_RECALL_FLOOR = 0.30;   // 语义匹配达到这个值时（「你提起来我才想起」），即使记忆很老也能浮上来
const R_RECONSTRUCT = 0.65;     // 高于这个才允许「重建」出连续版本

const SEA_DEMOTE_TURNS = 1;   // 顶层意识停留 1 轮后降级（P1-13）

function newMemory(o) {
  const now = Date.now();
  return {
    id: o.id || ('m' + now.toString(36) + Math.random().toString(36).slice(2, 6)),
    t: o.t || now,
    text: o.text || '',
    layer: o.layer || 'episodic',
    sea_layer: o.sea_layer || 'stable',
    origin: o.origin || 'remembered_fact',
    S: o.S == null ? 0.55 : o.S,
    D: o.D == null ? 0.85 : o.D,
    E: o.E == null ? 0.25 : o.E,
    C: o.C == null ? 0.30 : o.C,
    I: o.I == null ? 0.10 : o.I,
    recall_count: 0,
    last_recall: 0,
    pinned: !!o.pinned,
    archived_at: 0,
    supplemented: !!o.supplemented,
    cues: o.cues || { people: [], place: [], time: [], emotion: [], event: [] },
    weight_hint: o.weight_hint || 0,
    // P0-5 双轨存储（v3 §12.1）：绝不混写「你说过的」和「她自己推的」。
    // kind: fact=事实（有明确来源）/ claim=她自己的说法或推断；source: user_said / her_inference
    kind: o.kind || (o.source === 'her_inference' ? 'claim' : 'fact'),
    source: o.source || 'user_said',
    wall_time: o.wall_time || o.t || now,
    // Optional canonical location cue for cross-session place linking.
    place: o.place || '',
    // 情绪底色（warm/loss/shame/neglect/daily/craft/self_protect）：决定这件事「意味着什么」
    tag: o.tag || '',
    trauma: !!o.trauma,
    subject: o.subject || 'user',
    // R5：人物匹配用。单人场景一律 'me'；换对象（A5 P1）之后才有第二个 id。
    person_id: o.person_id || 'me'
  };
}

// 衰减：按天数推进（不写盘，读时算）。
// D 走幂律：情景/任务会淡，语义/关系冻结（factor 恒 1）；S（意义）比 D 慢一截；
// E 是「这条记忆带多少情绪」，仍是快衰减；片段数跟着 D 走。
// 注意：state.body.emotion_residue 是另一条通道（λ_E，12 小时半衰），不在这里。
function decay(m, now) {
  now = now || Date.now();
  const days = Math.max(0, (now - m.t) / 86400000);
  // Lossless mode: return without temporal decay
  if (!SW.forget) {
    const F0 = m.F || Math.max(1, Math.floor(Math.max(1, m.D * 8)));
    return { D: m.D, S: m.S, E: m.E, F: F0, days, factor: 1, halfLifeDays: 0, frozen: true };
  }
  const hl = halfLifeFor(m.layer);
  // Optional lambda modulation (when MODULATE=true): high E/C slows decay; high I accelerates decay.
  // Clamp rate multiplier to >= 0.05 rather than clamping days so brand-new turns never decay abruptly.
  const modMult = Math.max(
    0.05,
    (1 - 0.80 * clamp(m.E == null ? 0 : m.E))
    * (1 - 0.75 * clamp(m.C == null ? 0 : m.C))
    * (1 + 0.60 * clamp(m.I == null ? 0 : m.I))
  );
  const effDays = MODULATE ? (days * modMult) : days;
  const f = decayFactor(m.layer, effDays);
  const fS = decayFactor(m.layer, effDays * 0.35);
  // High-salience trauma memories use a 90-day half-life when MODULATE is enabled.
  const lamE = (MODULATE && m.trauma) ? (Math.LN2 / 90) : 0.35;
  const D = clamp(m.D * f);
  const S = clamp(m.S * fS);
  const E = clamp(m.E * Math.exp(-lamE * days));
  const F = Math.max(1, Math.floor(Math.max(1, m.D * 8) * Math.pow(f, 1.2)));
  return { D, S, E, F, days, factor: f, halfLifeDays: hl, frozen: !hl };
}

// 新近度：只看真实时间差（按小时算），跟数组下标/顺序无关。
// 72 小时前就是 3 天前——跨天必须真的拉开差距，而不是「排在前面就更近」。
// 168-hour (7-day) recency half-life governs retrieval accessibility independently of long-term D decay.
const RECENCY_HALF_LIFE_HOURS = 168;
function recencyOf(m, now) {
  now = now || Date.now();
  const hours = Math.max(0, (now - (m.t || now)) / 3600000);
  return { hours: Math.round(hours * 100) / 100, value: Math.exp(-hours / RECENCY_HALF_LIFE_HOURS) };
}

// 可检索性 R = sigmoid(w1·S + w2·E + w3·Cue + w4·Recency + w5·Recall − w6·I + bias)
// 拆开「遗忘底噪」与「线索加成」：不再让 w_cue(4.128) + bias(-3.44) 一票否决无线索的记忆。
// w_cue 降到 1.25（< 1.5），bias 回调到 -1.45：老且弱且无线索的记忆仍沉底（R < 0.25），
// 有线索或近期的记忆平稳进入候选池并可跨过 R_RECONSTRUCT(0.65)。
// R3 [我定] 事实类记忆的关系下限 0.15：身份事实不该因为「关系还浅」就整条丢掉。
// 依据：v3 §1 原则②「身份事实不随时间变不可信」+ 16/0038；关系值仍是乘数，只是给事实类垫一个 0.15 的地板。
const FACT_RELATION_FLOOR = 0.15;

const RETRIEVAL = {
  w_s: 0.90,
  w_e: 0.80,
  w_cue: 1.25,
  w_recency: 0.40,
  w_recall: 0.30,
  w_interference: 0.70,
  bias: -1.45
};

// 未归一化的 z（sigmoid 反解就是它）：验收时要拿两次 z 的差去对 3.5088
function retrievalZ(m, ctx, now) {
  now = now || Date.now();
  const d = decay(m, now);
  const cue = ctx && ctx.cueScore != null ? ctx.cueScore : 0;
  const recency = recencyOf(m, now).value;
  const recall = clamp(Math.log1p(m.recall_count || 0) / 3);
  return RETRIEVAL.w_s * d.S + RETRIEVAL.w_e * d.E + RETRIEVAL.w_cue * cue +
         RETRIEVAL.w_recency * recency + RETRIEVAL.w_recall * recall -
         RETRIEVAL.w_interference * clamp(m.I == null ? 0 : m.I) + RETRIEVAL.bias;
}

function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

function retrievability(m, ctx, now) { return sigmoid(retrievalZ(m, ctx, now)); }

// 情绪关联（P0-2 第三项）：她此刻的情绪强度 vs 这条记忆带的情绪，同频=1、完全反向=0。
// 两项都为 0（谁都没带情绪）时算 1：没有情绪不构成阻断。
function emotionLink(m, ctx) {
  const her = clamp((ctx && ctx.emotionLevel) || 0);
  const mem = clamp(m.E == null ? 0 : m.E);
  if (her === 0 && mem === 0) return 1;
  return clamp(1 - Math.abs(her - mem));
}

// 记忆激活是乘法（P0-2 / v3 §6.4）：内容匹配 × 人物关系 × 情绪关联 × 时间因素 × 当前注意资源。
// 任一项为 0 就不召回。加法允许「某一项很高」补偿其他项为 0——一件与你无关但激活值很高的事
// 就会突然冒出来；乘法不会：关系断了就不召回，不管那件事多有趣。
function memoryActivation(f) {
  return clamp(f.match) * clamp(f.relation) * clamp(f.emotion) * clamp(f.time) * clamp(f.resource);
}

// 匹配度 = 语义相似 + 人物匹配 + 任务相关 + 时间匹配 + 情境匹配
const STOP_CHARS = ZH_STOP_CHARS;

function charSet(s) {
  const out = [];
  for (const ch of String(s || '')) {
    if (/[\u4e00-\u9fa5]/.test(ch) && !STOP_CHARS.has(ch)) out.push(ch);
  }
  return out;
}

// 字数越少见的字/英文词元，撞上的意义越大（中英双语 tf·idf + 长度归一）
function buildDf(memories) {
  const df = new Map();
  const enDf = new Map();
  let totalEnLen = 0;
  let enDocCount = 0;
  for (const m of memories) {
    const seen = new Set(charSet(m.text, false));
    for (const ch of seen) df.set(ch, (df.get(ch) || 0) + 1);
    const enToks = extractEnTokens(m.text);
    if (enToks.length) {
      enDocCount++;
      totalEnLen += enToks.length;
      const seenEn = new Set(enToks);
      for (const w of seenEn) enDf.set(w, (enDf.get(w) || 0) + 1);
    }
  }
  const avgEnLen = enDocCount > 0 ? Math.max(4, totalEnLen / enDocCount) : 20;
  return {
    n: Math.max(1, memories.length),
    get: (ch) => df.get(ch) || 0,
    getEn: (w) => enDf.get(w) || 0,
    avgEnLen
  };
}

function matchScore(m, ctx) {
  const q = (ctx && ctx.query) || '';
  const t = m.text || '';
  const df = ctx && ctx.df;
  const cue = ctx && ctx.cueScore != null ? ctx.cueScore : 0;
  // 人物匹配：这条记忆是不是关于「现在这个人」的。单人场景恒为 1，换对象（A5 P1）之后才有区分度。
  const personHit = (m.person_id && ctx && ctx.personId && m.person_id === ctx.personId) ? 1 : 0;

  // 1) 中文通道：非停用汉字 IDF + 非停用实词二元组（保留高区分度，仅对超长文加温和长度归一）
  const qc = (ctx && ctx._qc) ? ctx._qc : new Set(charSet(q));
  let zhScore = 0;
  if (qc.size > 0) {
    const grams = (ctx && ctx._grams) ? ctx._grams : ngrams(q);
    let hit = 0;
    for (const g of grams) if (t.includes(g)) hit++;
    const denom = grams.length ? Math.max(Math.min(grams.length, 2), grams.length * 0.55) : 1;
    const bigram = grams.length ? Math.min(1, hit / denom) : 0;

    let wsum = 0, wh = 0;
    for (const ch of qc) {
      const w = df ? Math.log(1 + df.n / Math.max(1, df.get(ch))) : 1;
      wsum += w;
      if (t.includes(ch)) wh += w;
    }
    const charSim = wsum ? wh / wsum : 0;
    const lenNormZh = t.length > 120 ? (1 / (1 + Math.log1p((t.length - 120) / 180) * 0.35)) : 1;
    zhScore = (0.525 * bigram + 0.475 * charSim) * lenNormZh;
  }

  // 2) 英文/数字通道：小写 + 去停用词 + 词干归一 BM25 风格 IDF 加权 + 前缀词根容错 + 邻近短语加成 + 字符 3-gram 容错
  // 彻底消灭英文 2 字符滑动窗口与停用词在长句上集体撞顶 0.62 的退化问题
  const qEn = (ctx && ctx._qEn) ? ctx._qEn : Array.from(new Set(extractEnTokens(q)));
  let enScore = 0;
  if (qEn.length > 0) {
    const tEn = (ctx && ctx._tEn) ? ctx._tEn : extractEnTokens(t);
    if (tEn.length > 0) {
      const tfMap = new Map();
      for (let i = 0; i < tEn.length; i++) tfMap.set(tEn[i], (tfMap.get(tEn[i]) || 0) + 1);
      const tUniq = Array.from(tfMap.keys());
      const nDocs = df ? df.n : 50;
      const avgdl = df ? df.avgEnLen : 20;
      const k1 = 1.5, b = 0.75;
      let bmSum = 0, idfMax = 0, hitW = 0;
      for (let i = 0; i < qEn.length; i++) {
        const w = qEn[i];
        const d = df ? Math.min(nDocs, df.getEn(w)) : 0;
        const idf = Math.max(0.05, Math.log(1 + (nDocs - d + 0.5) / (d + 0.5)));
        idfMax += idf;
        const tf = tfMap.get(w) || 0;
        if (tf > 0) {
          hitW++;
          bmSum += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (tEn.length / avgdl))));
        } else if (w.length >= 4) {
          // 轻量前缀/派生词根容错（如 camp <-> campfire、counsel <-> counselor、educat <-> education）
          let prefMatched = false;
          for (let j = 0; j < tUniq.length; j++) {
            const tw = tUniq[j];
            if (tw.length < 4) continue;
            if (tw.startsWith(w) || w.startsWith(tw)) {
              const minL = Math.min(w.length, tw.length);
              const maxL = Math.max(w.length, tw.length);
              if (minL / maxL >= 0.50) { prefMatched = true; break; }
            }
          }
          if (prefMatched) {
            hitW += 0.72;
            bmSum += 0.72 * idf * ((1 * (k1 + 1)) / (1 + k1 * (1 - b + b * (tEn.length / avgdl))));
          }
        }
      }
      const normBm = idfMax > 0 ? Math.min(1, bmSum / (idfMax * 1.45)) : 0;
      const cov = Math.min(1, hitW / qEn.length);

      // 邻近短语加成：查询中相邻实词在文档里紧邻出现（间隔 <= 3 词），精准抬高「lake sunrise / tennis racket」等短语命中
      let phraseBonus = 0;
      const qPairs = (ctx && ctx._qEnPairs) ? ctx._qEnPairs : null;
      if (qPairs && qPairs.length && tEn.length >= 2) {
        let pHit = 0;
        for (let pi = 0; pi < qPairs.length; pi++) {
          const [p1, p2] = qPairs[pi];
          if (!tfMap.has(p1) || !tfMap.has(p2)) continue;
          let near = false;
          for (let ti = 0; ti < tEn.length; ti++) {
            if (tEn[ti] === p1 || tEn[ti] === p2) {
              const want = tEn[ti] === p1 ? p2 : p1;
              const end = Math.min(tEn.length, ti + 4);
              for (let tj = ti + 1; tj < end; tj++) {
                if (tEn[tj] === want) { near = true; break; }
              }
              if (near) break;
            }
          }
          if (near) pHit++;
        }
        if (pHit > 0) phraseBonus = Math.min(0.075, 0.045 * (pHit / qPairs.length) + 0.02 * Math.min(2, pHit));
      }

      // 字符 3-gram 容错（覆盖拼写微差/词形变化）
      const q3 = (ctx && ctx._q3) ? ctx._q3 : new Set(tokenizeCharNgrams(q, 3));
      let c3Sim = 0;
      if (q3.size > 0) {
        const t3 = new Set(tokenizeCharNgrams(t, 3));
        let cHit = 0;
        for (const g of q3) if (t3.has(g)) cHit++;
        const lenPen = 1 + Math.log1p(Math.max(0, t.length - 80) / 160) * 0.45;
        c3Sim = Math.min(1, (cHit / q3.size) / lenPen);
      }
      enScore = Math.min(1, 0.63 * normBm + 0.22 * cov + 0.15 * c3Sim + phraseBonus);
    }
  }

  // 按查询中英文词元占比平滑融合（纯中文走中文通道，纯英文走英文通道，中英混合自动兼顾）
  const zhWeight = qc.size;
  const enWeight = qEn.length * 1.5;
  const lexSim = (zhWeight + enWeight > 0)
    ? (zhScore * zhWeight + enScore * enWeight) / (zhWeight + enWeight)
    : 0;

  // 仅当存在实际内容/线索相似时才叠加人物匹配分，避免无关记忆凭固定 personHit 蹭进候选池
  const content = 0.80 * lexSim + 0.12 * cue;
  if (content <= 0.03) return 0;
  return clamp(content + 0.08 * personHit);
}

function ngrams(s) {
  const out = new Set();
  const fallback = new Set();
  const clean = String(s || '').replace(/[\s，。！？、,.!?~…—:：;；"'“”（）()\[\]「」『』]+/g, ' ');
  for (const w of clean.split(' ')) {
    if (w.length < 2) continue;
    // 只对含汉字的词做 2-char bigram；纯英文词已由 extractEnTokens 处理
    if (!/[\u4e00-\u9fa5]/.test(w)) continue;
    for (let i = 0; i < w.length - 1; i++) {
      const g = w.slice(i, i + 2);
      fallback.add(g);
      // 跳过含停用字的伪二元组（如「的号」「糕把」「翻了」），只留实词二元组
      if (!STOP_CHARS.has(g[0]) && !STOP_CHARS.has(g[1])) out.add(g);
    }
  }
  return [...(out.size ? out : fallback)].slice(0, 120);
}

// P0-2：原来的 need = 0.3 + 0.7S 与「加权和」一起删掉了——激活改成五项相乘之后，
// 「需要多少资源」不再单独算：注意资源本身就是五个因子之一（available），不需要再折算一次。
// 公式只有一份实现，就在下面的 recall() 里（t6 裁决三：不留第二份）。

// 一句话拆节点（简化版：人物/任务/状态/主题/关系 + 关键词索引）
// 人名/称呼表：只认这里列出的，绝不把「下雨」「那年」这种句首词当成人。
// 内置的是通用称呼；她的世界里的人物由 setPeople() 从 seed/人设补进来。
const CUE_PEOPLE_BUILTIN = ['外婆','妈妈','爸爸','奶奶','爷爷','姥爷','姥姥','师父','师傅','老师','同学','朋友',
  '室友','同事','客人','老板','阿姨','叔叔','姑姑','舅舅','姐姐','哥哥','妹妹','弟弟','老公','老婆'];
let CUE_PEOPLE = CUE_PEOPLE_BUILTIN.slice();
function setPeople(names) {
  const extra = (names || []).map(x => String(x || '').trim()).filter(x => x.length >= 2 && x.length <= 6);
  CUE_PEOPLE = Array.from(new Set(CUE_PEOPLE_BUILTIN.concat(extra)));
  return CUE_PEOPLE;
}

// 线索抽取停用字（统一复用 tokenize.js ZH_STOP_CHARS）
const CUE_STOP_CHARS = ZH_STOP_CHARS;

function extractContentCues(text) {
  const t = String(text || '');
  // 按标点、空白与停用字切出连续中文实词片段
  const spans = [];
  let cur = '';
  for (const ch of t) {
    if (/[\u4e00-\u9fa5]/.test(ch) && !CUE_STOP_CHARS.has(ch)) {
      cur += ch;
    } else {
      if (cur.length >= 2) spans.push(cur);
      cur = '';
    }
  }
  if (cur.length >= 2) spans.push(cur);

  // 优先铺满整句的 2 字片段，再补 3 字、4 字片段，确保长句尾部的实体不被截断
  const out = [];
  const seen = new Set();
  const push = (w) => {
    if (out.length >= 32 || seen.has(w)) return;
    seen.add(w);
    out.push(w);
  };
  for (let len = 2; len <= 4; len++) {
    for (const seg of spans) {
      if (seg.length < len) continue;
      for (let i = 0; i <= seg.length - len; i++) {
        push(seg.slice(i, i + len));
      }
    }
  }
  // 同步提取去停用词、词干归一后的英文/数字实词（避免 the/to/in/and 撑满线索饱和）
  const enToks = extractEnTokens(t);
  for (const w of enToks) push(w);
  return out;
}

function indexCues(text) {
  const t = String(text || '');
  const cues = { people: [], place: [], time: [], emotion: [], event: [] };
  const timeWords = ['今天', '昨天', '明天', '上周', '下周', '早上', '晚上', '凌晨', '中午', '周末', '生日', '去年', '明年', '刚才'];
  const emoWords = ['开心', '难过', '害怕', '焦虑', '生气', '累', '孤独', '想你', '失望', '委屈', '不安', '安心'];
  const placeWords = ['家', '公司', '学校', '地铁', '医院', '海边', '机场', '宿舍', '床上'];
  for (const w of timeWords) if (t.includes(w)) cues.time.push(w);
  for (const w of emoWords) if (t.includes(w)) cues.emotion.push(w);
  for (const w of placeWords) if (t.includes(w)) cues.place.push(w);
  for (const p of CUE_PEOPLE) if (t.includes(p)) cues.people.push(p);
  cues.event = extractContentCues(t);
  return cues;
}

// Activation stratum classification (pure read, no mutation):
//   用户补过 / 手动钉住 -> 顶层意识；重要性 S>=0.6 -> 活跃潜层；其余 -> 稳定结构
//   顶层意识只在「进来那一轮」停留，轮末由 demoteConscious() 下沉。
function assignSeaLayer(m) {
  if (m.archived_at) return m.sea_layer || 'stable';
  if (m.pinned || m.supplemented) return 'conscious';
  if (m.sea_layer === 'conscious') return 'conscious';
  if ((m.S || 0) >= 0.60) return 'active';
  return m.sea_layer || 'stable';
}

// 轮末下沉：除本轮新写入的，顶层意识一律下沉（S>=0.6 进活跃潜层，否则进稳定结构）
function demoteConscious(items, keepIds) {
  const keep = new Set(keepIds || []);
  for (const m of items) {
    if (m.archived_at) continue;
    if (m.pinned || m.supplemented) continue;
    if (keep.has(m.id)) continue;
    if (m.sea_layer === 'conscious') m.sea_layer = (m.S || 0) >= 0.60 ? 'active' : 'stable';
  }
  return items;
}

// Stage-1 inverted pre-filter index for MemoryIndex (bilingual tokenization + 400-char sliding windows + neighbor context).
// Upgrades linear scan in M.recall() to inverted Top-K pre-filter -> 10-dim cognitive reranking.
const MEM_NEIGHBOR_MAX_GAP_MS = 30 * 60 * 1000;

class MemoryIndex {
  constructor() {
    this.mems = [];
    this.chunks = [];
    this.wordPost = new Map();
    this.charPost = new Map();
    this.zhCharDf = new Map();
    this.enDocDf = new Map();
    this.totalEnLen = 0;
    this.enDocCount = 0;
    this.totalWordLen = 0;
  }

  reset() {
    this.mems = [];
    this.chunks = [];
    this.wordPost = new Map();
    this.charPost = new Map();
    this.zhCharDf = new Map();
    this.enDocDf = new Map();
    this.totalEnLen = 0;
    this.enDocCount = 0;
    this.totalWordLen = 0;
  }

  build(liveMems) {
    this.reset();
    for (let i = 0; i < liveMems.length; i++) this.indexMemory(liveMems[i]);
  }

  indexMemory(m) {
    if (!m || m.archived_at) return;
    const liveIdx = this.mems.length;
    this.mems.push(m);
    const fullText = String(m.text || '');
    if (!fullText) return;

    // 预统计全库中文单字 DF 与英文文档级 DF（防 chunk 数 > mem 数时倒挂产生负 IDF）
    const seenZh = new Set(charSet(fullText));
    for (const ch of seenZh) this.zhCharDf.set(ch, (this.zhCharDf.get(ch) || 0) + 1);
    const fullEn = extractEnTokens(fullText);
    if (fullEn.length) {
      this.enDocCount++;
      this.totalEnLen += fullEn.length;
      const seenEn = new Set(fullEn);
      for (const w of seenEn) this.enDocDf.set(w, (this.enDocDf.get(w) || 0) + 1);
    }

    const segs = chunkMessage(fullText, 400, 320);
    for (let s = 0; s < segs.length; s++) {
      const segText = segs[s];
      const wToks = tokenizeBilingual(segText);
      const cToks = tokenizeCharNgrams(segText, 3);
      const chunkIdx = this.chunks.length;
      this.chunks.push({ liveIdx, text: segText, wordLen: wToks.length });
      this.totalWordLen += wToks.length;

      const wtf = new Map();
      for (let i = 0; i < wToks.length; i++) wtf.set(wToks[i], (wtf.get(wToks[i]) || 0) + 1);
      for (const [term, cnt] of wtf.entries()) {
        let post = this.wordPost.get(term);
        if (!post) { post = []; this.wordPost.set(term, post); }
        post.push(chunkIdx, cnt);
      }

      const ctf = new Map();
      for (let i = 0; i < cToks.length; i++) ctf.set(cToks[i], (ctf.get(cToks[i]) || 0) + 1);
      for (const [gram, cnt] of ctf.entries()) {
        let post = this.charPost.get(gram);
        if (!post) { post = []; this.charPost.set(gram, post); }
        post.push(chunkIdx, cnt);
      }
    }
  }

  getDf() {
    const n = Math.max(1, this.mems.length);
    const avgEnLen = this.enDocCount > 0 ? Math.max(4, this.totalEnLen / this.enDocCount) : 20;
    return {
      n,
      get: (ch) => this.zhCharDf.get(ch) || 0,
      getEn: (w) => this.enDocDf.get(w) || 0,
      avgEnLen
    };
  }

  candidates(query, opts) {
    opts = opts || {};
    const N = this.chunks.length;
    if (!N) return [];
    const topK = Math.max(20, Number(opts.topK) || 80);
    const k1 = 1.5;
    const b = 0.75;
    const avgdl = Math.max(1, this.totalWordLen / N);

    const qWords = tokenizeBilingual(query);
    const qChars = tokenizeCharNgrams(query, 3);
    if (!qWords.length && !qChars.length) return [];

    const qWordUniq = Array.from(new Set(qWords));
    const bm25Scores = new Map();
    const matchedTermsCount = new Map();
    let maxPossibleIdf = 0;

    for (let i = 0; i < qWordUniq.length; i++) {
      const term = qWordUniq[i];
      const post = this.wordPost.get(term);
      const df = post ? (post.length / 2) : 0;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      maxPossibleIdf += idf;
      if (!post) continue;
      for (let p = 0; p < post.length; p += 2) {
        const cid = post[p];
        const ch = this.chunks[cid];
        const tf = post[p + 1];
        const dl = ch.wordLen || 1;
        const sc = idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgdl))));
        bm25Scores.set(cid, (bm25Scores.get(cid) || 0) + sc);
        matchedTermsCount.set(cid, (matchedTermsCount.get(cid) || 0) + 1);
      }
    }

    const qCharUniq = Array.from(new Set(qChars));
    const charScores = new Map();
    let qCharWeightSum = 0;
    for (let i = 0; i < qCharUniq.length; i++) {
      const gram = qCharUniq[i];
      const post = this.charPost.get(gram);
      const df = post ? (post.length / 2) : 0;
      const idf = Math.log((N + 1) / (df + 1)) + 1;
      qCharWeightSum += idf;
      if (!post) continue;
      for (let p = 0; p < post.length; p += 2) {
        const cid = post[p];
        const tf = post[p + 1];
        charScores.set(cid, (charScores.get(cid) || 0) + (1 + Math.log(tf)) * idf);
      }
    }

    const candIds = new Set([...bm25Scores.keys(), ...charScores.keys()]);
    const bm25Scale = Math.max(1.5, maxPossibleIdf * 1.45);
    const bestByMem = new Map();

    for (const cid of candIds) {
      const ch = this.chunks[cid];
      const rawBm25 = bm25Scores.get(cid) || 0;
      const normBm25 = Math.min(1, rawBm25 / bm25Scale);
      const rawChar = charScores.get(cid) || 0;
      const normChar = qCharWeightSum > 0
        ? Math.min(1, rawChar / (qCharWeightSum * (1 + Math.log1p(Math.max(0, ch.text.length - 80) / 140))))
        : 0;
      const coverage = qWordUniq.length > 0 ? ((matchedTermsCount.get(cid) || 0) / qWordUniq.length) : normChar;
      const coarse = 0.62 * normBm25 + 0.23 * normChar + 0.15 * coverage;
      const prev = bestByMem.get(ch.liveIdx);
      if (!prev || coarse > prev.coarse) {
        const m = this.mems[ch.liveIdx];
        bestByMem.set(ch.liveIdx, { liveIdx: ch.liveIdx, m, bestText: ch.text, coarse, bm25: rawBm25 });
      }
    }

    const sorted = Array.from(bestByMem.values())
      .sort((a, b) => b.coarse - a.coarse || b.bm25 - a.bm25 || ((b.m.t || 0) - (a.m.t || 0)));
    const picked = sorted.slice(0, topK);
    const pickedSet = new Set(picked.map(x => x.liveIdx));

    // 为前 16 条高粗排候选补充紧邻同场记忆（±1 轮 <= 30 分钟），供上下句连带维使用
    const rescueN = Math.min(16, picked.length);
    for (let i = 0; i < rescueN; i++) {
      const c = picked[i];
      const ct = Number(c.m.t) || 0;
      for (const delta of [-1, 1]) {
        const ni = c.liveIdx + delta;
        if (ni < 0 || ni >= this.mems.length || pickedSet.has(ni)) continue;
        const nm = this.mems[ni];
        if (!nm || !nm.text) continue;
        if (Math.abs((Number(nm.t) || 0) - ct) > MEM_NEIGHBOR_MAX_GAP_MS) continue;
        pickedSet.add(ni);
        picked.push(bestByMem.get(ni) || {
          liveIdx: ni, m: nm, bestText: String(nm.text).slice(0, 400),
          coarse: 0, bm25: 0, rescuedByNeighbor: true
        });
      }
    }

    // 所有钉住/用户补过的记忆（pinned / supplemented）保底进候选池，绝不被粗排筛丢
    for (let i = 0; i < this.mems.length; i++) {
      const m = this.mems[i];
      if ((m.pinned || m.supplemented) && !pickedSet.has(i)) {
        pickedSet.add(i);
        picked.push({ liveIdx: i, m, bestText: String(m.text || '').slice(0, 400), coarse: 0, bm25: 0 });
      }
    }

    // 挂接同场相邻句（prevText / nextText）与 2 小时场次桶
    for (let i = 0; i < picked.length; i++) {
      const c = picked[i];
      const ct = Number(c.m.t) || 0;
      const pm = c.liveIdx > 0 ? this.mems[c.liveIdx - 1] : null;
      const nm = c.liveIdx + 1 < this.mems.length ? this.mems[c.liveIdx + 1] : null;
      c.prevText = (pm && pm.text && Math.abs((Number(pm.t) || 0) - ct) <= MEM_NEIGHBOR_MAX_GAP_MS)
        ? String(pm.text).slice(0, 260) : '';
      c.nextText = (nm && nm.text && Math.abs((Number(nm.t) || 0) - ct) <= MEM_NEIGHBOR_MAX_GAP_MS)
        ? String(nm.text).slice(0, 260) : '';
      c.sessionBucket = Math.floor(ct / (2 * 3600 * 1000));
    }
    return picked;
  }
}

const _memIndexCache = new WeakMap();
function getCachedMemoryIndex(memories, live) {
  if (memories && memories._store && typeof memories._store.getIndex === 'function') {
    return memories._store.getIndex();
  }
  const hit = memories ? _memIndexCache.get(memories) : null;
  const sig = live.length + ':' + (live.length ? (live[0].id + '|' + live[live.length - 1].id) : '');
  if (hit && hit.sig === sig) return hit.idx;
  const idx = new MemoryIndex();
  idx.build(live);
  if (memories && typeof memories === 'object') _memIndexCache.set(memories, { sig, idx });
  return idx;
}

// Cognitive memory recall:
//   Stage 1: incremental inverted index pre-filter (400-char sliding windows + adjacent context)
//   Stage 2: 10-dim cognitive reranker (6-dim retrievability R, multiplicative activation, dormancy gate,
//            optional E/C/I modulated decay, neighbor co-occurrence, speaker attribution, temporal updates, and MMR).
// Returns { hits, dormant } where dormant holds below-threshold items (R < 0.25 or zero activation).
function recall(memories, ctx, opts) {
  opts = opts || {};
  ctx = ctx || {};
  const now = opts.now != null ? Number(opts.now) : Date.now();
  const available = clamp(opts.available == null ? 0.8 : opts.available);
  const limit = opts.limit || 3;   // P0-3 / v3 §6.7：每次最多取 3 条
  const relation = clamp(ctx.relation);
  const query = String(ctx.query || '').trim();
  const dims = Object.assign(
    { coarse: true, neighbor: true, subject: true, temporal: true, diversity: true },
    opts.dims || {}
  );
  const live = (memories || []).filter(m => m && !m.archived_at);
  if (!live.length) return Object.assign([], { dormant: [] });

  // 第一阶段：使用倒排索引筛选候选并获取全库 DF（无查询词或显式关闭 coarse 时回退全扫）
  let df;
  let candList;
  const useCoarse = !!(dims.coarse && query);
  if (useCoarse) {
    const idx = opts.memIndex || getCachedMemoryIndex(memories, live);
    df = idx.getDf();
    candList = idx.candidates(query, { topK: opts.coarseTopK || 80 });
  } else {
    df = buildDf(memories);
    candList = live.map((m, i) => {
      const ct = Number(m.t) || 0;
      const pm = i > 0 ? live[i - 1] : null;
      const nm = i + 1 < live.length ? live[i + 1] : null;
      return {
        liveIdx: i,
        m,
        bestText: String(m.text || ''),
        coarse: 0,
        prevText: (pm && pm.text && Math.abs((Number(pm.t) || 0) - ct) <= MEM_NEIGHBOR_MAX_GAP_MS) ? String(pm.text).slice(0, 260) : '',
        nextText: (nm && nm.text && Math.abs((Number(nm.t) || 0) - ct) <= MEM_NEIGHBOR_MAX_GAP_MS) ? String(nm.text).slice(0, 260) : '',
        sessionBucket: Math.floor(ct / (2 * 3600 * 1000))
      };
    });
  }
  if (!candList.length) return Object.assign([], { dormant: [] });

  // 预计算查询词元与意图（第 8 维主体 + 第 9 维日历/状态更新）
  const cq = ctx.cues || indexCues(query);
  const cqSets = {};
  for (const k of Object.keys(cq)) {
    if (cq[k] && cq[k].length) cqSets[k] = new Set(cq[k]);
  }
  const cqKeys = Object.keys(cqSets);
  const preQ = {
    _qc: new Set(charSet(query)),
    _grams: ngrams(query),
    _qEn: Array.from(new Set(extractEnTokens(query))),
    _q3: new Set(tokenizeCharNgrams(query, 3))
  };
  const hasZhQ = preQ._qc.size > 0;
  const isPureZh = hasZhQ && preQ._qEn.length === 0;
  const subj = (dims.subject && query) ? parseSubjectIntent(query, cq) : null;
  const temp = (dims.temporal && query) ? parseTemporalIntent(query) : null;
  const hasTempIntent = !!(temp && (temp.asksWhen || temp.asksLatest || temp.asksEarliest || temp.targetYears.size || temp.targetMonths.size || temp.relWindow));

  // 候选池时间跨度（供知识更新 / 首次询问相对时间排序）
  let minAt = Infinity, maxAt = -Infinity;
  for (let i = 0; i < candList.length; i++) {
    const t = Number(candList[i].m.t) || 0;
    if (t > 0) {
      if (t < minAt) minAt = t;
      if (t > maxAt) maxAt = t;
    }
  }
  const spanAt = (maxAt > minAt && isFinite(minAt)) ? (maxAt - minAt) : 0;

  const pool = [];
  const dormant = [];
  for (let i = 0; i < candList.length; i++) {
    const item = candList[i];
    const m = item.m;
    // 线索重叠（兼容磁盘旧记忆：若历史条目 event 为空，按需即时抽取实词片段）
    let overlap = 0;
    const mCues = m.cues || {};
    for (let ki = 0; ki < cqKeys.length; ki++) {
      const k = cqKeys[ki];
      const a = cqSets[k];
      let mList = mCues[k] || [];
      if (k === 'event' && !mList.length && m.text) mList = extractContentCues(m.text);
      for (let j = 0; j < mList.length; j++) if (a.has(mList[j])) overlap++;
    }
    const cueScore = SW.cue ? clamp(overlap / 2.5) : 0;   // 线索开关关掉时，只靠语义匹配
    const c = Object.assign({}, ctx, {
      cueScore: cueScore, df: df,
      _qc: preQ._qc, _grams: preQ._grams, _qEn: preQ._qEn, _q3: preQ._q3
    });
    const R = retrievability(m, c, now);
    // 用最佳 400 字匹配段计算内容匹配（长记忆不断尾），再与第一阶段倒排互补融合
    const matchTarget = (item.bestText && item.bestText !== m.text) ? Object.assign({}, m, { text: item.bestText }) : m;
    const muRaw = matchScore(matchTarget, c);
    const coarse = useCoarse ? clamp(item.coarse || 0) : 0;
    let muEff = useCoarse
      ? (isPureZh ? (muRaw > 0 ? muRaw : 0.35 * coarse)
                  : (hasZhQ ? (0.78 * muRaw + 0.22 * coarse) : (0.58 * muRaw + 0.42 * coarse)))
      : muRaw;

    // 第 7 维：上下句连带维（桥接同场相邻记忆；不破坏原稿门限与乘法）
    let neighborScore = 0;
    if (dims.neighbor && query && (item.prevText || item.nextText)) {
      const nbText = (item.prevText ? item.prevText + ' ' : '') + (item.nextText || '');
      const nbMem = Object.assign({}, m, { text: nbText });
      neighborScore = matchScore(nbMem, Object.assign({}, c, { cueScore: 0 }));
      if (item.rescuedByNeighbor || muEff < 0.05) {
        muEff = Math.max(muEff, 0.42 * neighborScore);
      } else {
        muEff = clamp(muEff + 0.095 * neighborScore);
      }
    }

    if (muEff < 0.10 && cueScore <= 0) continue;
    // P1-18 拆开「遗忘」与「可检索性」：又旧又不像才沉底；语义匹配强（>= MU_RECALL_FLOOR）时即使很老也能浮上来
    if (R < R_MIN_POOL && muEff < MU_RECALL_FLOOR) { dormant.push({ m: m, R: R, match: muEff }); continue; }

    // 第 8 维：主体 / 说话人归属维（作为乘数调制 match，严格守住 P0-2 零乘法铁律）
    let subjectBoost = 0;
    if (dims.subject && subj) {
      const mRole = (m.source === 'her_inference' || m.origin === 'self') ? 'her' : 'user';
      if (subj.wantRole) {
        if (mRole === subj.wantRole) subjectBoost += 0.04;
        else subjectBoost -= 0.015;
      }
      if (subj.entities.length) {
        const lowText = String(item.bestText || m.text || '').toLowerCase();
        const spkMatch = String(item.bestText || m.text || '').match(/^([A-Za-z\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5 _-]{0,18}):\s/);
        const speakerLow = spkMatch ? spkMatch[1].trim().toLowerCase() : '';
        let entHit = 0;
        let speakerIsEntity = false;
        for (let e = 0; e < subj.entities.length; e++) {
          const elow = subj.entities[e].low;
          if (speakerLow && (speakerLow === elow || matchesEntityText(speakerLow, elow))) speakerIsEntity = true;
          if (matchesEntityText(lowText, elow)) entHit++;
        }
        const entRatio = entHit / subj.entities.length;
        subjectBoost += 0.055 * entRatio;
        if (speakerIsEntity) subjectBoost += 0.065;
        else if (speakerLow && entHit === 0) subjectBoost -= 0.045;
      }
    }
    const matchForAct = clamp(muEff * (1 + subjectBoost * 1.4));

    // 第 9 维：日历时间与状态更新维（融入 P0-2 时间因素项，不突破 [0,1] 乘法刻度）
    let temporalBoost = 0;
    const mt = Number(m.t) || 0;
    if (dims.temporal && temp && mt > 0) {
      if (temp.asksWhen && HAS_TIME_EXPR_RE.test(item.bestText || m.text || '')) temporalBoost += 0.065;
      const d = new Date(mt);
      const yr = isUtcDateMode() ? d.getUTCFullYear() : d.getFullYear();
      const mo = isUtcDateMode() ? d.getUTCMonth() : d.getMonth();
      if (temp.targetYears.size && temp.targetYears.has(yr)) temporalBoost += 0.05;
      if (temp.targetMonths.size && temp.targetMonths.has(mo)) temporalBoost += 0.06;
      if (temp.relWindow) {
        const ageDays = (now - mt) / 86400000;
        if (ageDays >= temp.relWindow[0] && ageDays <= temp.relWindow[1]) temporalBoost += 0.055;
      }
      if (spanAt > 0) {
        const relPos = (mt - minAt) / spanAt;
        if (temp.asksLatest) temporalBoost += 0.055 * relPos;
        else if (temp.asksEarliest) temporalBoost += 0.055 * (1 - relPos);
      }
    }

    // P0-2：五项相乘，唯一实现就在这里。任一为 0（关系断了 / 没有注意资源 / 匹配为 0）就不召回。
    const emotion = emotionLink(m, c);
    const recVal = recencyOf(m, now).value;
    const timeFactor = hasTempIntent
      ? clamp(0.62 + 0.16 * recVal + temporalBoost * 2.2)
      : clamp(0.75 + 0.25 * recVal);
    // R3：事实类（kind='fact'）把关系值抬到至少 0.15；claim/lived 仍用裸关系值
    const relOf = (m.kind === 'fact') ? Math.max(relation, FACT_RELATION_FLOOR) : relation;
    const a = memoryActivation({ match: matchForAct, relation: relOf, emotion: emotion, time: timeFactor, resource: available });
    if (a <= 0) { dormant.push({ m: m, R: R, match: muEff, why: 'activation_zero' }); continue; }
    pool.push({
      m: m, R: R, activation: a, match: muEff, resource: available, relation: relOf,
      emotion: emotion, time: timeFactor, cueScore: cueScore,
      coarse: coarse, neighborScore: neighborScore, subjectBoost: subjectBoost, temporalBoost: temporalBoost,
      sessionBucket: item.sessionBucket, bestText: item.bestText || m.text,
      score: a, canReconstruct: R > R_RECONSTRUCT
    });
  }
  pool.sort((x, y) => y.score - x.score || y.match - x.match || ((y.m.t || 0) - (x.m.t || 0)));

  // 第 10 维：多证据防扎堆维（比例缩放 MMR，适配五项相乘分数刻度，保留前 2 条单会话强证）
  let picked;
  if (!dims.diversity || pool.length <= 1) {
    picked = pool.slice(0, limit);
  } else {
    const mmrPool = pool.slice(0, Math.max(limit + 12, 36));
    for (let i = 0; i < mmrPool.length; i++) mmrPool[i]._tokSet = new Set(tokenizeBilingual(mmrPool[i].bestText));
    const selected = [mmrPool[0]];
    const remaining = mmrPool.slice(1);
    const bucketCounts = new Map();
    bucketCounts.set(mmrPool[0].sessionBucket, 1);

    while (selected.length < limit && remaining.length) {
      let bestIdx = 0;
      let bestMmr = -Infinity;
      for (let i = 0; i < remaining.length; i++) {
        const cand = remaining[i];
        const bCnt = bucketCounts.get(cand.sessionBucket) || 0;
        const bucketPenRate = bCnt >= 2 ? Math.min(0.18, 0.06 * (bCnt - 1)) : 0;
        let maxSim = 0;
        for (let j = 0; j < selected.length; j++) {
          const sim = tokenJaccard(cand._tokSet, selected[j]._tokSet);
          if (sim > maxSim) maxSim = sim;
        }
        const redPenRate = maxSim > 0.62 ? (0.16 * maxSim) : 0;
        const mmrScore = cand.score * (1 - bucketPenRate - redPenRate);
        if (mmrScore > bestMmr) { bestMmr = mmrScore; bestIdx = i; }
      }
      const chosen = remaining.splice(bestIdx, 1)[0];
      selected.push(chosen);
      bucketCounts.set(chosen.sessionBucket, (bucketCounts.get(chosen.sessionBucket) || 0) + 1);
    }
    picked = selected;
  }

  return Object.assign(picked, { dormant: dormant.slice(0, 5) });
}

// 重建：片段 + 情境 + 人物模型 + 邻近事件 -> 一个连续版本
// P1-19：told_by_user 一旦标记，任何重建都不得改写来源，只降置信
function reconstruct(hit, ctx, neighbors) {
  const d = decay(hit.m);
  const evidence = clamp(0.60 * d.D + 0.30 * (hit.match || 0) + 0.10 * d.S);
  const inference = clamp(0.80 * (1 - d.D));
  let q = clamp(evidence / (1 + inference));
  let origin = 'remembered_fact';
  if (d.D < 0.80) origin = 'reconstructed_detail';
  if (d.D < 0.50) origin = 'inferred_detail';
  if (hit.m.origin === 'told_by_user' || hit.m.origin === 'self') {
    origin = hit.m.origin;
    q = clamp(q * 0.9);
  }
  return { memory: hit.m, confidence: q, origin: origin, fragments: Math.max(1, Math.round(d.F * 3)), detail: d };
}

// 存储
class MemoryStore {
  constructor(file) { this.file = file; this.items = []; this._memIdx = null; this._idxDirty = true; this._idxLen = -1; this._idxHeadId = ''; this._idxTailId = ''; this.load(); }
  _invalidateIdx() { this._idxDirty = true; }
  getIndex() {
    if (!this._memIdx) this._memIdx = new MemoryIndex();
    const len = this.items.length;
    const headId = len ? (this.items[0] && this.items[0].id) || '' : '';
    const tailId = len ? (this.items[len - 1] && this.items[len - 1].id) || '' : '';
    if (this._idxDirty || len !== this._idxLen || headId !== this._idxHeadId || tailId !== this._idxTailId) {
      this._memIdx.build(this.items.filter(m => m && !m.archived_at));
      this._idxDirty = false;
      this._idxLen = len;
      this._idxHeadId = headId;
      this._idxTailId = tailId;
    }
    return this._memIdx;
  }
  load() {
    this._idxDirty = true;
    try {
      const raw = fs.readFileSync(this.file, 'utf8');
      this.items = raw.split('\n').filter(Boolean).map(l => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean)
        .map(m => {
          if (!m.sea_layer) m.sea_layer = 'stable';
          if (m.archived_at == null) m.archived_at = 0;
          // P0-5 向后兼容：旧行没有双轨字段，一律按 claim / user_said 处理（分不清是不是她推的）
          if (!m.person_id) m.person_id = 'me';   // R5：旧行没有人物字段，回落到单人 id
    if (!m.kind) m.kind = 'claim';
          if (!m.source) m.source = 'user_said';
          if (m.wall_time == null) m.wall_time = m.t || 0;
          if (!m.subject) m.subject = 'user';
          return m;
        });
    } catch { this.items = []; }
  }
  save() {
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    const tmp = this.file + '.tmp.' + process.pid;
    const payload = this.items.map(m => JSON.stringify(m)).join('\n');
    fs.writeFileSync(tmp, payload, 'utf8');
    // Windows NTFS/Defender 短暂锁文件句柄时做安全退避重试（用 hrtime 不受测试固定 Date.now 影响）
    for (let attempt = 0; attempt < 15; attempt++) {
      try {
        fs.renameSync(tmp, this.file);
        return;
      } catch (e) {
        if (e && (e.code === 'EPERM' || e.code === 'EBUSY' || e.code === 'EACCES') && attempt < 14) {
          const waitNs = BigInt((2 + attempt * 2) * 1000000);
          const t0 = process.hrtime.bigint();
          while (process.hrtime.bigint() - t0 < waitNs) {}
          continue;
        }
        try { fs.unlinkSync(tmp); } catch (_) {}
        throw e;
      }
    }
  }
  add(o) {
    const m = newMemory(o);
    this.items.push(m);
    if (this._memIdx && !this._idxDirty && !m.archived_at) {
      this._memIdx.indexMemory(m);
      this._idxLen = this.items.length;
      if (this.items.length === 1) this._idxHeadId = m.id;
      this._idxTailId = m.id;
    } else this._idxDirty = true;
    this.save();
    return m;
  }
  // 批量写入：几千条时逐条 save 会把磁盘打死，这里只落盘一次
  addMany(list) {
    if (!Array.isArray(list) || !list.length) return [];
    const out = [];
    for (const o of list) {
      const m = newMemory(o);
      this.items.push(m);
      if (this._memIdx && !this._idxDirty && !m.archived_at) this._memIdx.indexMemory(m);
      else this._idxDirty = true;
      out.push(m);
    }
    if (!this._idxDirty) {
      this._idxLen = this.items.length;
      this._idxHeadId = this.items.length ? this.items[0].id : '';
      this._idxTailId = this.items.length ? this.items[this.items.length - 1].id : '';
    }
    this.save();
    return out;
  }
  touch(id) {
    const m = this.items.find(x => x.id === id);
    if (m) {
      m.recall_count += 1;
      m.last_recall = Date.now();
      // Consolidation C increases asymptotically on each retrieval event.
      m.C = clamp((m.C == null ? 0.30 : m.C) + 0.08 * (1 - clamp(m.C == null ? 0.30 : m.C)));
      this.save();
    }
    return m;
  }
  // 批量更新本轮召回次数与巩固度：只落盘一次，避免单轮循环 3 次写盘
  touchMany(ids) {
    if (!Array.isArray(ids) || !ids.length) return 0;
    const now = Date.now();
    const set = new Set(ids);
    let n = 0;
    for (let i = 0; i < this.items.length; i++) {
      const m = this.items[i];
      if (!set.has(m.id)) continue;
      m.recall_count += 1;
      m.last_recall = now;
      m.C = clamp((m.C == null ? 0.30 : m.C) + 0.08 * (1 - clamp(m.C == null ? 0.30 : m.C)));
      n++;
    }
    if (n > 0) this.save();
    return n;
  }
  // P0-03：不再物理删除，只收起（30 天内可恢复，原话另有 vault 兜底）
  archive(id) {
    const m = this.items.find(x => x.id === id);
    if (!m) return null;
    m.archived_at = Date.now();
    this._idxDirty = true;
    this.save();
    return m;
  }
  restore(id) {
    const m = this.items.find(x => x.id === id);
    if (!m) return null;
    if (m.archived_at && Date.now() - m.archived_at > 30 * 86400000) return null;
    m.archived_at = 0;
    this._idxDirty = true;
    this.save();
    return m;
  }
  remove(id) { return this.archive(id); }
  live() {
    const arr = this.items.filter(m => !m.archived_at);
    Object.defineProperty(arr, '_store', { value: this, enumerable: false });
    return arr;
  }
  all() { return this.items; }
  view(now) {
    now = now || Date.now();
    return this.items.map(m => {
      const d = decay(m, now);
      return Object.assign({}, m, {
        kept: d,   // 现在还剩多少（D/S/E/F 快照），前端只看这个
        originName: (ORIGINS[m.origin] || {}).name || m.origin,
        layerName: (LAYERS[m.layer] || {}).name || m.layer,
        seaName: (SEA_LAYERS[m.sea_layer] || {}).name || m.sea_layer,
        archived: !!m.archived_at,
        archivedAt: m.archived_at || 0
      });
    }).sort((a, b) => (b.archived ? 0 : 1) - (a.archived ? 0 : 1) || b.t - a.t);
  }
  // Snapshot of the 4 activation strata + read-only pattern mirror
  seaView(patterns) {
    const out = { conscious: [], active: [], stable: 0, seed: [], counts: {} };
    for (const m of this.live()) {
      const sl = assignSeaLayer(m);
      out.counts[sl] = (out.counts[sl] || 0) + 1;
      if (sl === 'conscious') out.conscious.push({ id: m.id, text: m.text.slice(0, 60), S: Math.round((m.S || 0) * 100) });
      else if (sl === 'active') out.active.push({ id: m.id, text: m.text.slice(0, 60), S: Math.round((m.S || 0) * 100) });
      else out.stable += 1;
    }
    for (const k of Object.keys(patterns || {})) {
      const p = patterns[k];
      out.seed.push({ key: k, label: SEED_LABELS[k] || k, value: Math.round((typeof p === 'number' ? p : p.value || 0) * 100),
                      confidence: Math.round((typeof p === 'number' ? 1 : p.confidence || 0) * 100) });
    }
    return out;
  }
}

const SEED_LABELS = {
  social_prediction_bias: '对人有预期', trust_update_bias: '还敢不敢信', absence_sensitivity: '怕被丢下',
  approach_avoidance_bias: '要不要靠近', risk_expectation: '先做好最坏的打算'
};

// ============================================================================
// 两级合体精排（第二阶段：原六维 + 新增四维 = 十维统一认知精排）
//   - 第一阶段由 vault.js VaultIndex 毫秒级筛出 Top-K 候选并附相邻对话上下文
//   - 第二阶段统一在本文件精排，全项目只保留这一套精排大脑：
//       原有核心：线索重叠(Cue) + 中英词法/字符IDF(matchScore) + 时间新近度(recency) + 粗排全局IDF
//       新增第 7 维：上下句连带维（neighbor）—— 桥接跨两轮的问答与残句
//       新增第 8 维：主体/说话人归属维（subject）—— 把 personHit 做真（你/我视角 + 专名主语/说话人）
//       新增第 9 维：日历时间与状态更新维（temporal）—— 识别时间问法/月份年份/相对时间/最新覆盖/首次最早
//       新增第 10 维：多证据防扎堆维（diversity）—— 轻量 MMR + 场次分散，绝不伤 R@1，专提多跳/多会话召回
// ============================================================================
function matchesEntityText(lowText, elow) {
  if (!lowText || !elow) return false;
  if (/^[a-z0-9][a-z0-9'-]*$/.test(elow)) {
    const esc = elow.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp('(?:^|[^a-z0-9])' + esc + '(?:$|[^a-z0-9])').test(lowText);
  }
  return lowText.includes(elow);
}

const Q_SKIP_CAPS = new Set([
  'What','When','Where','Who','Whom','Whose','Why','How','Which','Did','Do','Does','Is','Are','Was','Were',
  'Can','Could','Would','Should','Will','Have','Has','Had','May','Might','In','On','At','For','From','With',
  'The','A','An','My','Your','His','Her','Their','Our','I','We','You','He','She','They','It','If','Based',
  'According','Tell','Give','Name','List','Explain','Describe','Between','After','Before','During','Since',
  'Compare','Mention','Recall','Remember','Also','However','Please','Yes','No','Sure','Okay','Thanks','Sorry',
  'Actually','Maybe','Probably','Really','Just','Only','Still','Even','Here','There','Then','Now','Next',
  'Last','First','Second','Third','One','Two','Three','Both','Each','Every','Some','Any','All','Many','Much',
  'More','Most','Other','Another','Such','This','That','These','Those',
  'Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday',
  'January','February','March','April','June','July','August','September','October','November','December'
]);
const WANT_HER_RE = /你(?:之前|上次|上回|以前|说过|提过|推荐|建议|给我|告诉)|我们(?:上次|之前|以前)(?:聊过|讨论过|商量过|定下来)|\b((?:did\s+)?you\s+(?:recommend(?:ed)?|suggest(?:ed)?|mention(?:ed)?|say|said|tell|told|give|gave|wrote|write|explained|listed|shared|provided|advised|were\s+referring\s+to)|your\s+(?:advice|recommendation|suggestion|previous|earlier|last)|our\s+(?:previous|earlier|last|prior)\s+(?:conversation|chat|discussion))\b/i;
const WANT_USER_RE = /我(?:之前|上次|上回|以前|买|去|看|养|最喜欢|讨厌|的)|\b(did i|have i|where did i|what did i|when did i|my (?:favorite|favourite|daily|new|job|cat|dog|pet|car|trip|friend|mom|dad|sister|brother))\b/i;
const ASKS_WHEN_RE = /\b(when|what date|what day|what month|what year|how long ago|how many (?:days|weeks|months|years))\b|什么时候|哪天|哪一天|几月|几号|哪一年|多久前|几天前|几周前/i;
const ASKS_LATEST_RE = /\b(now|currently|latest|most recent|switched|changed|updated|anymore|present|new)\b|现在|目前|最新|改成|换成|后来改|新换|如今/i;
const ASKS_EARLIEST_RE = /\b(first time|originally|used to|initially|at first|earliest|before (?:switching|changing|moving))\b|第一次|最初|一开始|最早|原本|以前/i;
const HAS_TIME_EXPR_RE = /\b(yesterday|tomorrow|tonight|last (?:night|week|month|year|weekend)|next (?:week|month|year)|ago|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|(?:19|20)\d{2}|\d{1,2}(?:st|nd|rd|th))\b|昨天|前天|明天|后天|今晚|昨晚|上周|下周|上个月|下个月|去年|前年|明年|\d{1,2}月|\d{1,2}[号日]|星期[一二三四五六日天]|周[一二三四五六日末]/i;
const MONTH_MAP = {
  january: 0, jan: 0, february: 1, feb: 1, march: 2, mar: 2, april: 3, apr: 3,
  may: 4, june: 5, jun: 5, july: 6, jul: 6, august: 7, aug: 7,
  september: 8, sep: 8, sept: 8, october: 9, oct: 9, november: 10, nov: 10, december: 11, dec: 11
};

function parseSubjectIntent(q, qCues) {
  const s = String(q || '');
  let wantRole = null;
  if (WANT_HER_RE.test(s) && !WANT_USER_RE.test(s)) wantRole = 'her';
  else if (WANT_USER_RE.test(s) && !WANT_HER_RE.test(s)) wantRole = 'user';

  // 提取英文专名/人名（排除句首疑问词）与中文人物线索
  const entities = [];
  const seen = new Set();
  const addEnt = (w) => {
    const low = w.toLowerCase();
    if (low.length < 2 || seen.has(low)) return;
    seen.add(low);
    entities.push({ raw: w, low });
  };
  const capMatches = s.match(/\b[A-Z][A-Za-z0-9'-]{1,20}\b/g) || [];
  for (let i = 0; i < capMatches.length; i++) {
    const w = capMatches[i].replace(/'s$/i, '');
    if (Q_SKIP_CAPS.has(w)) continue;
    addEnt(w);
  }
  const people = (qCues && qCues.people) || [];
  for (let i = 0; i < people.length; i++) addEnt(people[i]);
  return { wantRole, entities };
}

function parseTemporalIntent(q) {
  const s = String(q || '');
  const asksWhen = ASKS_WHEN_RE.test(s);
  const asksLatest = ASKS_LATEST_RE.test(s);
  const asksEarliest = ASKS_EARLIEST_RE.test(s);

  const targetYears = new Set();
  const yMatches = s.match(/\b(20[12]\d)\b/g) || [];
  for (const y of yMatches) targetYears.add(Number(y));

  const targetMonths = new Set();
  const enMonths = s.toLowerCase().match(/\b(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\b/g) || [];
  for (const m of enMonths) if (MONTH_MAP[m] != null) targetMonths.add(MONTH_MAP[m]);
  const zhMonths = s.match(/(\d{1,2})\s*月/g) || [];
  for (const zm of zhMonths) {
    const mn = Number(zm.replace(/[^\d]/g, ''));
    if (mn >= 1 && mn <= 12) targetMonths.add(mn - 1);
  }

  let relWindow = null;
  if (/昨天|\byesterday\b/i.test(s)) relWindow = [0.3, 3.5];
  else if (/上周|\blast week\b/i.test(s)) relWindow = [3, 16];
  else if (/上个月|\blast month\b/i.test(s)) relWindow = [15, 55];
  else if (/去年|\blast year\b/i.test(s)) relWindow = [180, 560];

  return { asksWhen, asksLatest, asksEarliest, targetYears, targetMonths, relWindow };
}

function tokenJaccard(setA, setB) {
  if (!setA.size || !setB.size) return 0;
  let inter = 0;
  for (const x of setA) if (setB.has(x)) inter++;
  return inter / (setA.size + setB.size - inter);
}

// Dimension 11 soft cognitive salience boost (significance S, emotion E, consolidation C; additive soft weight, never decays raw text to 0):
// 仅当保险箱旧记录或外部语料未显式附存 S/E 时，按中英重大事件与强情绪锚点做轻量估算（普通客观中性句得 0 分，绝不乱加分）。
const TRAUMA_ZH_RE = /去世|离世|过世|葬礼|丧礼|跳楼|自杀|抢救|住院|手术|绝症|癌症|车祸|崩溃|分手|离婚|背叛|大哭|哭惨|绝望|不想活/;
const TRAUMA_EN_RE = /\b(passed away|died|death|funeral|hospitalized|surgery|cancer|car accident|broke up|divorce|betrayed|heartbroken|devastated|panic attack|suicidal|trauma)\b/i;
const HIGH_POS_ZH_RE = /表白|求婚|结婚|生日|纪念日|毕业|录取|升职|答应|约定|一辈子|好开心|感动|最喜欢|最爱/;
const HIGH_NEG_ZH_RE = /发烧|生病|难过|委屈|害怕|孤独|焦虑|哭了|吵架|失业|被骂|挨骂|后悔|对不起|撑不住|难受/;
const HIGH_POS_EN_RE = /\b(proposed|married|wedding|birthday|anniversary|graduated|promoted|adopted|promised|forever|grateful|so happy|overjoyed)\b/i;
const HIGH_NEG_EN_RE = /\b(sick|fever|cried|crying|lonely|anxious|scared|fired|laid off|argued|regret|exhausted|stressed|depressed|grief)\b/i;

function estimateTextSalience(text) {
  const s = String(text || '');
  if (!s) return { S: 0, E: 0, valence: 0.5, trauma: false };
  if (TRAUMA_ZH_RE.test(s) || TRAUMA_EN_RE.test(s)) {
    return { S: 0.90, E: 0.90, valence: 0.12, trauma: true };
  }
  const neg = HIGH_NEG_ZH_RE.test(s) || HIGH_NEG_EN_RE.test(s);
  const pos = HIGH_POS_ZH_RE.test(s) || HIGH_POS_EN_RE.test(s);
  if (neg && pos) return { S: 0.62, E: 0.65, valence: 0.45, trauma: false };
  if (neg) return { S: 0.56, E: 0.62, valence: 0.25, trauma: false };
  if (pos) return { S: 0.54, E: 0.55, valence: 0.82, trauma: false };
  return { S: 0, E: 0, valence: 0.5, trauma: false };
}

/**
 * 第二阶段统一精排：接收 VaultIndex.candidates() 筛出的候选，融合原有核心 + 5 个增强维度完成精排。
 * opts.dims 可用于消融实验单独开关五维：{ neighbor, subject, temporal, diversity, emotion }，默认全开。
 */
function rankVaultCandidates(candidates, ctx, opts) {
  opts = opts || {};
  ctx = ctx || {};
  if (!Array.isArray(candidates) || !candidates.length) return [];

  const q = String(ctx.query || '').trim();
  const now = Number(ctx.now) || Date.now();
  const limit = Math.max(1, Number(opts.limit) || 6);
  const minScore = opts.minScore != null ? Number(opts.minScore) : 0;
  const dims = Object.assign({
    neighbor: true, subject: true, temporal: true, diversity: true, emotion: true,
    topicGate: true, thread: true
  }, opts.dims || {});
  const curEmoLevel = clamp(ctx.emotionLevel == null ? 0 : Number(ctx.emotionLevel));
  const curValence = ctx.valence == null ? null : clamp(Number(ctx.valence));

  const qCues = indexCues(q);
  const subj = dims.subject ? parseSubjectIntent(q, qCues) : null;
  const temp = dims.temporal ? parseTemporalIntent(q) : null;

  // 构建复用全库语料统计的 df 接口（英文直接读 VaultIndex 全库 wordDf，中文按候选+全库）
  const stats = ctx.stats || { N: candidates.length, avgdl: 20, wordDf: () => 0 };
  const zhDfMap = new Map();
  for (let i = 0; i < candidates.length; i++) {
    const seen = new Set(charSet(candidates[i].text));
    for (const ch of seen) zhDfMap.set(ch, (zhDfMap.get(ch) || 0) + 1);
  }
  const df = {
    n: Math.max(1, stats.N || candidates.length),
    get: (ch) => {
      const wdf = stats.wordDf ? stats.wordDf(ch) : 0;
      return wdf > 0 ? wdf : (zhDfMap.get(ch) || 0);
    },
    getEn: (w) => (stats.wordDf ? stats.wordDf(w) : 0),
    avgEnLen: Math.max(6, Number(stats.avgdl) || 20)
  };

  // 计算候选池内时间跨度，供知识更新/首次询问相对排序使用
  let minAt = Infinity, maxAt = -Infinity;
  for (let i = 0; i < candidates.length; i++) {
    const t = Number(candidates[i].at) || 0;
    if (t > 0) {
      if (t < minAt) minAt = t;
      if (t > maxAt) maxAt = t;
    }
  }
  const spanAt = (maxAt > minAt && isFinite(minAt)) ? (maxAt - minAt) : 0;

  // 预计算查询词元一次（避免在候选循环里重复分词，提速 3-4 倍）
  const qEnSeq = extractEnTokens(q);
  const qEnPairs = [];
  for (let i = 0; i + 1 < qEnSeq.length; i++) {
    if (qEnSeq[i] !== qEnSeq[i + 1]) qEnPairs.push([qEnSeq[i], qEnSeq[i + 1]]);
  }
  const preQ = {
    _qc: new Set(charSet(q)),
    _grams: ngrams(q),
    _qEn: Array.from(new Set(qEnSeq)),
    _qEnPairs: qEnPairs,
    _q3: new Set(tokenizeCharNgrams(q, 3))
  };
  const qCueSets = {};
  for (const k of Object.keys(qCues)) {
    if (qCues[k] && qCues[k].length) qCueSets[k] = new Set(qCues[k]);
  }
  const qCueKeys = Object.keys(qCueSets);
  const hasZhQ = preQ._qc.size > 0;

  // 区分「高频说话人/常见实体」与「真正稀有主题词」：防止双人长聊里高频人名 + 时间词把客套废话顶进前 5
  const highFreqEntityStems = new Set();
  const entRarities = [];
  if (subj && subj.entities.length) {
    for (let e = 0; e < subj.entities.length; e++) {
      const elow = subj.entities[e].low;
      const eStem = /^[a-z0-9]+$/.test(elow) ? stemEn(elow) : elow;
      const edf = /^[a-z0-9]+$/.test(elow) ? df.getEn(eStem) : df.get(elow[0]);
      const ratio = edf / Math.max(1, df.n);
      const rarity = clamp(Math.log(1 + df.n / Math.max(1, edf)) / Math.log(1 + df.n / 3), 0.30, 1.0);
      entRarities.push(rarity);
      if (ratio >= 0.10) highFreqEntityStems.add(eStem);
    }
  }
  const topicEnTokens = preQ._qEn.filter(w => !highFreqEntityStems.has(w) && (df.getEn(w) / Math.max(1, df.n)) < 0.35);

  // 逐条计算多维综合分
  const scored = [];
  for (let i = 0; i < candidates.length; i++) {
    const c = candidates[i];
    const mCues = indexCues(c.text);

    // 1) 原有核心：线索重叠 + memory.js 中英 matchScore + 第一阶段全局倒排信号
    let overlap = 0;
    for (let ki = 0; ki < qCueKeys.length; ki++) {
      const k = qCueKeys[ki];
      const a = qCueSets[k];
      const mList = mCues[k] || [];
      for (let j = 0; j < mList.length; j++) if (a.has(mList[j])) overlap++;
    }
    const cueScore = SW.cue ? clamp(overlap / 2.5) : 0;
    const fakeMem = { text: c.text, t: c.at, person_id: 'me', cues: mCues };
    // 每个候选只做一次英文分词，供 matchScore 与 topicGate 共同复用（省掉 1/3 耗时）
    const cEnToks = preQ._qEn.length ? extractEnTokens(c.text) : [];
    const mu = matchScore(fakeMem, {
      query: q, cues: qCues, cueScore, df, personId: 'me',
      _qc: preQ._qc, _grams: preQ._grams, _qEn: preQ._qEn, _qEnPairs: preQ._qEnPairs, _q3: preQ._q3, _tEn: cEnToks
    });
    const coarse = clamp(c.coarse || 0);
    // 融合精排 mu 与全库倒排 coarse：
    // - 纯中文查询：第一阶段倒排只管高速筛候选 + 提供全库 DF，精排 100% 听 memory.js 中文通道（避免 BM25 叠词短句倒挂），仅 mu=0 时由 coarse 兜底；
    // - 中英混合 / 纯英文查询：融合两级互补信号。
    const isPureZh = hasZhQ && preQ._qEn.length === 0;
    let score = isPureZh
      ? (mu > 0 ? mu : 0.35 * coarse)
      : (hasZhQ ? (0.78 * mu + 0.22 * coarse) : (0.64 * mu + 0.36 * coarse));

    // 2) 第 7 维：上下句连带维（桥接跨轮问答；已配合局部团簇回流，此处克制在 0.045 避免双倍计权并守住 Turn R@1）
    let neighborScore = 0;
    let nbEnToks = null;
    if (dims.neighbor && (c.prevText || c.nextText)) {
      const nbText = (c.prevText ? c.prevText + ' ' : '') + (c.nextText || '');
      const nbMem = { text: nbText, t: c.at, person_id: 'me' };
      nbEnToks = preQ._qEn.length ? extractEnTokens(nbText) : [];
      neighborScore = matchScore(nbMem, {
        query: q, cues: qCues, cueScore: 0, df, personId: 'me',
        _qc: preQ._qc, _grams: preQ._grams, _qEn: preQ._qEn, _qEnPairs: preQ._qEnPairs, _q3: preQ._q3, _tEn: nbEnToks
      });
      if (c.rescuedByNeighbor || score < 0.05) {
        const rescueScale = c.rescueDist >= 2 ? 0.26 : 0.42;
        score = Math.max(score, rescueScale * neighborScore);
      } else {
        score += 0.085 * neighborScore;
      }
    }

    // 仅对存在真实内容/邻近相关的候选叠加主体与时间维度（防止零相关句子靠日期/说话人蹭上榜）
    if (score <= 0.02) continue;

    // 计算稀有主题词门控 topicGate：高频人名或「去年」只有在命中真正主题词（或其紧邻上下文命中主题词）时才放行完整加成
    let topicGate = 1.0;
    if (dims.topicGate && topicEnTokens.length > 0) {
      const cSet = new Set(cEnToks);
      const nbSet = nbEnToks ? new Set(nbEnToks) : null;
      let tHit = 0;
      for (let ti = 0; ti < topicEnTokens.length; ti++) {
        const tw = topicEnTokens[ti];
        if (cSet.has(tw)) { tHit += 1; continue; }
        let matched = false;
        if (tw.length >= 4) {
          for (let ci = 0; ci < cEnToks.length; ci++) {
            const cw = cEnToks[ci];
            if (cw.length >= 4 && (cw.startsWith(tw) || tw.startsWith(cw)) && Math.min(tw.length, cw.length) / Math.max(tw.length, cw.length) >= 0.50) {
              tHit += 0.75; matched = true; break;
            }
          }
        }
        if (!matched && nbSet && nbSet.has(tw)) tHit += 0.45;
      }
      const topicCov = Math.min(1, tHit / topicEnTokens.length);
      topicGate = 0.18 + 0.82 * Math.min(1, topicCov * 1.6);
    }

    // 3) 第 8 维：主体 / 说话人归属维（IDF 稀有度加权 + 主题门控，正向防客套废话抢榜、负向错人照扣）
    let subjectBoost = 0;
    if (dims.subject && subj) {
      if (subj.wantRole) {
        if (c.role === subj.wantRole) subjectBoost += 0.04 * topicGate;
        else subjectBoost -= 0.015;
      }
      if (subj.entities.length) {
        const lowText = String(c.text || '').toLowerCase();
        const spkMatch = String(c.text || '').match(/^([A-Za-z\u4e00-\u9fa5][A-Za-z0-9\u4e00-\u9fa5 _-]{0,18}):\s/);
        const speakerLow = spkMatch ? spkMatch[1].trim().toLowerCase() : '';
        let entHitW = 0;
        let entTotalW = 0;
        let entHitCount = 0;
        let speakerIsEntity = false;
        let speakerRarity = 0.5;
        for (let e = 0; e < subj.entities.length; e++) {
          const elow = subj.entities[e].low;
          const r = entRarities[e] != null ? entRarities[e] : 0.7;
          entTotalW += r;
          if (speakerLow && (speakerLow === elow || matchesEntityText(speakerLow, elow))) {
            speakerIsEntity = true;
            speakerRarity = Math.max(speakerRarity, r);
          }
          if (matchesEntityText(lowText, elow)) { entHitW += r; entHitCount++; }
        }
        const entRatio = entTotalW > 0 ? (entHitW / entTotalW) : 0;
        subjectBoost += 0.055 * entRatio * topicGate;
        if (speakerIsEntity) subjectBoost += (0.040 + 0.030 * speakerRarity) * topicGate;
        else if (speakerLow && entHitCount === 0) subjectBoost -= 0.045;
      }
    }

    // 4) 第 9 维：日历时间与状态更新维（受主题门控，防止零相关句光靠「去年/5月」蹭进前 5）
    let temporalBoost = 0;
    if (dims.temporal && temp && c.at > 0) {
      if (temp.asksWhen && HAS_TIME_EXPR_RE.test(c.text)) {
        temporalBoost += 0.065 * topicGate;
      }
      const d = new Date(c.at);
      const yr = isUtcDateMode() ? d.getUTCFullYear() : d.getFullYear();
      const mo = isUtcDateMode() ? d.getUTCMonth() : d.getMonth();
      if (temp.targetYears.size && temp.targetYears.has(yr)) temporalBoost += 0.05 * topicGate;
      if (temp.targetMonths.size && temp.targetMonths.has(mo)) temporalBoost += 0.06 * topicGate;
      if (temp.relWindow) {
        const ageDays = (now - c.at) / 86400000;
        if (ageDays >= temp.relWindow[0] && ageDays <= temp.relWindow[1]) temporalBoost += 0.055 * topicGate;
      }
      if (spanAt > 0) {
        const relPos = (c.at - minAt) / spanAt; // 0=最老, 1=最新
        if (temp.asksLatest) temporalBoost += 0.055 * relPos * topicGate;
        else if (temp.asksEarliest) temporalBoost += 0.055 * (1 - relPos) * topicGate;
      }
    }

    // 5) Dim 11: Soft cognitive salience weight (emotion E, significance S, consolidation C; additive only)
    // 仅在内容/邻近相关性 > 0.08 时温和起效：客观查询由内容主导，模糊查询/近分竞争由「轻重与情绪」拉开差距。
    let emotionBoost = 0;
    if (dims.emotion && score > 0.08) {
      const hasStoredMeta = (c.S != null || c.E != null);
      const meta = hasStoredMeta
        ? {
            S: clamp(c.S == null ? 0.30 : c.S),
            E: clamp(c.E == null ? 0.20 : c.E),
            valence: c.valence == null ? 0.50 : clamp(c.valence),
            trauma: !!c.trauma
          }
        : estimateTextSalience(c.text);
      const sExcess = hasStoredMeta ? Math.max(0, meta.S - 0.35) / 0.65 : meta.S;
      const eExcess = hasStoredMeta ? Math.max(0, meta.E - 0.25) / 0.75 : meta.E;
      const ageDays = c.at > 0 ? Math.max(0, (now - c.at) / 86400000) : 0;
      // P0-09 情绪残留半衰期：创伤 90 天，普通 12 小时（0.5 天）；同时保留高意义 S 的持久锚点
      const hlDays = meta.trauma ? 90 : 0.5;
      const eResidual = eExcess * (0.30 + 0.70 * Math.exp(-Math.LN2 * ageDays / hlDays));
      let resonance = 0;
      if (curValence != null && (eExcess > 0.15 || sExcess > 0.15)) {
        const curDir = curValence - 0.5;
        const memDir = meta.valence - 0.5;
        if (curDir * memDir > 0.02) {
          resonance = Math.min(0.024, Math.abs(curDir) * Math.abs(memDir) * 0.20 * (0.5 + 0.5 * curEmoLevel));
        }
      }
      const recalls = Number(c.recalls) || 0;
      const cBoost = recalls > 0 ? (0.022 * (1 - Math.exp(-0.35 * recalls))) : 0;
      // 软加权克制上限：纯中文精排标度较紧凑，英文同样只做轻度平局/轻重倾斜，绝不喧宾夺主
      const rawEmo = 0.036 * sExcess + 0.024 * eResidual + (meta.trauma ? 0.015 : 0) + resonance + cBoost;
      emotionBoost = Math.min(0.085, rawEmo);
    }

    // 极温和的新近度平局打破（不压死旧记忆，仅同分时略偏近）
    const recTie = 0.012 * recencyOf(fakeMem, now).value;
    const rawTotal = Math.max(0, score + subjectBoost + temporalBoost + emotionBoost + recTie);
    if (rawTotal < minScore) continue;

    scored.push({
      c,
      score: rawTotal,
      mu,
      coarse,
      cueScore,
      neighborScore,
      subjectBoost,
      temporalBoost,
      emotionBoost,
      tokSet: null
    });
  }

  if (!scored.length) return [];

  // 局部对话团簇回流（同场 <= 30 分钟、±2 轮热区互相借光；对称权重 0<α<1 数学保证绝不让弱邻句反超强正句，同时拉高 R@5 / All@5）
  if (dims.thread && scored.length > 1) {
    const byRecIdx = new Map();
    for (let i = 0; i < scored.length; i++) {
      scored[i].baseScore = scored[i].score;
      if (scored[i].c.recIdx != null) byRecIdx.set(scored[i].c.recIdx, scored[i]);
    }
    for (let i = 0; i < scored.length; i++) {
      const a = scored[i];
      if (a.c.recIdx == null) continue;
      let tBoost = 0;
      for (const delta of [-2, -1, 1, 2]) {
        const b = byRecIdx.get(a.c.recIdx + delta);
        if (!b) continue;
        if (Math.abs((Number(b.c.at) || 0) - (Number(a.c.at) || 0)) > MEM_NEIGHBOR_MAX_GAP_MS) continue;
        const w = Math.abs(delta) === 1 ? 0.14 : 0.06;
        const val = w * b.baseScore;
        if (val > tBoost) tBoost = val;
      }
      a.score = a.baseScore + Math.min(0.11, tBoost);
    }
  }

  scored.sort((a, b) => b.score - a.score || b.mu - a.mu || (b.c.at || 0) - (a.c.at || 0));

  // 5) 第 10 维：多证据防扎堆维（仅对前 36 条精排，同场次 >= 2 条才轻度分散 + 去高重合复述，不伤单会话多证据）
  let finalList;
  if (!dims.diversity || scored.length <= 1) {
    finalList = scored.slice(0, limit);
  } else {
    const mmrPool = scored.slice(0, Math.max(limit + 12, 36));
    for (let i = 0; i < mmrPool.length; i++) mmrPool[i].tokSet = new Set(tokenizeBilingual(mmrPool[i].c.text));
    const selected = [mmrPool[0]];
    const remaining = mmrPool.slice(1);
    const bucketCounts = new Map();
    bucketCounts.set(mmrPool[0].c.sessionBucket, 1);

    while (selected.length < limit && remaining.length) {
      let bestIdx = 0;
      let bestMmr = -Infinity;
      for (let i = 0; i < remaining.length; i++) {
        const cand = remaining[i];
        const bCnt = bucketCounts.get(cand.c.sessionBucket) || 0;
        // 允许同一场次保留前 2 条强证据（保护单会话多轮证据），从第 3 条起温和分散到其他场次
        const bucketPen = bCnt >= 2 ? Math.min(0.08, 0.025 * (bCnt - 1)) : 0;
        let maxSim = 0;
        for (let j = 0; j < selected.length; j++) {
          const sim = tokenJaccard(cand.tokSet, selected[j].tokSet);
          if (sim > maxSim) maxSim = sim;
        }
        const redPen = maxSim > 0.62 ? (0.07 * maxSim) : 0;
        const mmrScore = cand.score - bucketPen - redPen;
        if (mmrScore > bestMmr) { bestMmr = mmrScore; bestIdx = i; }
      }
      const chosen = remaining.splice(bestIdx, 1)[0];
      selected.push(chosen);
      bucketCounts.set(chosen.c.sessionBucket, (bucketCounts.get(chosen.c.sessionBucket) || 0) + 1);
    }
    finalList = selected;
  }

  return finalList.map(x => ({
    id: x.c.id,
    at: x.c.at,
    date: x.c.date || formatDateTag(x.c.at),
    role: x.c.role,
    who: x.c.who,
    text: x.c.text,
    fullText: x.c.fullText,
    score: Number(x.score.toFixed(6)),
    mu: Number(x.mu.toFixed(4)),
    coarse: Number(x.coarse.toFixed(4)),
    cueScore: Number(x.cueScore.toFixed(4)),
    neighborScore: Number(x.neighborScore.toFixed(4)),
    subjectBoost: Number(x.subjectBoost.toFixed(4)),
    temporalBoost: Number(x.temporalBoost.toFixed(4)),
    emotionBoost: Number(x.emotionBoost.toFixed(4))
  }));
}

module.exports = {
  setModulate,
  buildDf, charSet, LAYERS, SEA_LAYERS, ORIGINS, MemoryStore, MemoryIndex, newMemory, decay, retrievability, retrievalZ, setPeople, indexCues,
  sigmoid, RETRIEVAL, FACT_RELATION_FLOOR, emotionLink, memoryActivation,
  matchScore, recall, reconstruct, ngrams, assignSeaLayer, demoteConscious,
  rankVaultCandidates, parseSubjectIntent, parseTemporalIntent, estimateTextSalience,
  R_MIN_POOL, MU_RECALL_FLOOR, R_RECONSTRUCT, HALF_LIFE_DEFAULT, HALF_LIFE_PRESETS, setHalfLife, getHalfLife,
  halfLifeFor, decayFactor, DECAY_TAIL, recencyOf, RECENCY_HALF_LIFE_HOURS,
  setPerfect, isPerfect, setSwitches, switches
};
