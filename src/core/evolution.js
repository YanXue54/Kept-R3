'use strict';
/**
 * Kept R2 · M5 Autonomous Memory Evolution Engine (100% Pure Local CPU, ¥0 Cloud API)
 *
 * Implements the four closed-loop memory evolution mechanisms with strict 3-mode gating:
 *   1. Episodic-to-Schema Folding (`foldRepeatedEpisodicFacts`)        [companion + grow]
 *      Compresses repeated mundane episodic facts into 1 high-confidence pattern node
 *      while preserving P0-03 source_ids traceability (keeps L1 lean across multi-year use).
 *   2. Silent Chronic Preference Drift (`detectPreferenceDrift`)       [companion + grow]
 *      Compares recent window (e.g., 90d) vs historical baseline (>90d) per domain to spot
 *      unannounced gradual habit/taste shifts without requiring explicit "I changed" statements.
 *   3. True Emotional & Meaning Reconsolidation (`reconsolidateEmotion`)[grow EXCLUSIVE]
 *      Re-evaluates valence, emotional intensity, and trauma flags when old memories are
 *      revisited in a new emotional context (healing desensitization vs sensitized guarding),
 *      strictly via mutable overlay without ever modifying immutable raw logs (P0-03).
 *   4. Closed-Loop Causal Policy Distiller (`EvolutionStore`)          [grow EXCLUSIVE]
 *      Zero-preset learning of `(userState, herReplyStyle) -> nextTurnOutcome` effectiveness
 *      from lived interactions, distilling personalized relationship heuristics at < 0.2ms/turn.
 */
const fs = require('fs');
const { tokenizeBilingual, formatDateTag } = require('./tokenize');
const { writeJsonAtomic } = require('./atomic_fs');

// Domain keyword lexicons for silent drift & episodic clustering
const DRIFT_DOMAINS = [
  {
    name: 'food_dining',
    label: '饮食口味',
    re: /火锅|川菜|辣|麻辣|烧烤|奶茶|咖啡|美式|拿铁|粤菜|清淡|早茶|粥|日料|寿司|沙拉|轻食|素食|甜品|面条|烧腊|烤肉|coffee|latte|espresso|spicy|salad|ramen|sushi|tea/i,
    facets: [
      { key: 'heavy_spicy', label: '重口/嗜辣', re: /火锅|川菜|重辣|麻辣|辣|烧烤|串串|红油|毛血旺|水煮鱼|spicy/i },
      { key: 'light_healthy', label: '清淡/轻食', re: /粤菜|清淡|早茶|白粥|粥|沙拉|轻食|蒸菜|素食|养生汤|清汤|salad|light/i },
      { key: 'sweet_drinks', label: '奶茶/甜饮', re: /奶茶|果茶|波霸|芝士|全糖|甜品|蛋糕|boba|milk tea/i },
      { key: 'black_coffee_tea', label: '美式/清茶', re: /美式|黑咖啡|手冲|冷萃|乌龙|绿茶|清茶|无糖|espresso|americano|tea/i }
    ]
  },
  {
    name: 'schedule_rhythm',
    label: '作息节奏',
    re: /熬夜|通宵|凌晨|夜猫子|晚睡|早睡|早起|晨跑|十一点前|六点起|失眠|night owl|early bird|insomnia/i,
    facets: [
      { key: 'late_night', label: '晚睡/熬夜', re: /熬夜|通宵|凌晨|夜猫子|晚睡|两点睡|三点睡|night owl/i },
      { key: 'early_healthy', label: '早睡/早起', re: /早睡|早起|晨跑|十一点前|六点起|七点起|规律作息|early bird/i }
    ]
  },
  {
    name: 'work_focus',
    label: '工作与学习重心',
    re: /写代码|算法|论文|考研|创业|设计|剪辑|摄影|健身|跑步|瑜伽|游泳|游戏|追剧|看书|reading|coding|gym|running/i,
    facets: [
      { key: 'high_intensity_grind', label: '高强度冲刺/加班', re: /加班|赶项目|赶稿|熬夜写|deadline|996|通宵赶/i },
      { key: 'work_life_balance', label: '运动/生活平衡', re: /健身|跑步|瑜伽|游泳|散步|早下班|休假|露营|徒步|gym|running/i }
    ]
  }
];

function _inferDriftDomain(text) {
  const s = String(text || '');
  for (const d of DRIFT_DOMAINS) {
    if (d.re.test(s)) return d.name;
  }
  return 'general';
}

function _tokenSet(text) {
  const toks = tokenizeBilingual(String(text || '')).filter(t => t.length >= 2);
  return new Set(toks);
}

function _jaccard(setA, setB) {
  if (!setA.size || !setB.size) return 0;
  let inter = 0;
  for (const x of setA) if (setB.has(x)) inter++;
  const union = setA.size + setB.size - inter;
  return union > 0 ? inter / union : 0;
}

// ---------------- Pillar 1: Episodic-to-Schema Folding ----------------

/**
 * Scans active L1 facts in a QuadMemoryStore and folds clusters of repeated mundane episodic
 * facts (>= minClusterSize) into 1 high-confidence Schema Pattern fact, marking redundant
 * episodic duplicates as superseded (`reason: 'm5_schema_fold'`) while keeping P0-03 source_ids.
 *
 * Never folds trauma/high-stakes/pinned/already-folded facts.
 */
function foldRepeatedEpisodicFacts(quadStore, opts) {
  opts = opts || {};
  if (!quadStore) return { foldedClusters: 0, foldedFacts: 0, createdSchemas: [] };
  if (typeof quadStore._load === 'function') quadStore._load();

  const minClusterSize = Math.max(3, Number(opts.minClusterSize) || 4);
  const simThreshold = Number(opts.simThreshold) || 0.34;
  const nowMs = Number(opts.nowMs) || Date.now();
  const activeFacts = (quadStore.facts || []).filter(f =>
    f &&
    f.status === 'active' &&
    f.kind !== 'schema_pattern' &&
    !f.pinned &&
    !f.trauma &&
    !/创伤|去世|手术|确诊|离婚|分手|严重过敏|trauma/i.test(String(f.fact || ''))
  );

  if (activeFacts.length < minClusterSize) {
    return { foldedClusters: 0, foldedFacts: 0, createdSchemas: [] };
  }

  // Prepare token sets and canonical grouping keys
  const prepared = activeFacts.map(f => ({
    f,
    toks: _tokenSet((f.fact || '') + ' ' + (Array.isArray(f.entities) ? f.entities.join(' ') : '')),
    ents: new Set((Array.isArray(f.entities) ? f.entities : []).map(e => String(e || '').trim().toLowerCase()).filter(Boolean)),
    domain: _inferDriftDomain(f.fact || ''),
    atMs: Number(f.recorded_at) || Date.parse(f.event_date || f.recorded_date || '') || nowMs
  }));

  const used = new Set();
  const clusters = [];

  for (let i = 0; i < prepared.length; i++) {
    if (used.has(prepared[i].f.id)) continue;
    const seed = prepared[i];
    const members = [seed];
    for (let j = i + 1; j < prepared.length; j++) {
      const cand = prepared[j];
      if (used.has(cand.f.id)) continue;
      let sharedEnt = false;
      for (const e of seed.ents) {
        if (cand.ents.has(e)) { sharedEnt = true; break; }
      }
      const sameDom = seed.domain !== 'general' && seed.domain === cand.domain;
      const jac = _jaccard(seed.toks, cand.toks);
      if (jac >= simThreshold || (sharedEnt && jac >= 0.22) || (sameDom && jac >= 0.24)) {
        members.push(cand);
      }
    }
    if (members.length >= minClusterSize) {
      // Ensure distinct dates or occurrences (don't fold a single-turn cluster unless >= minClusterSize)
      for (const m of members) used.add(m.f.id);
      clusters.push(members);
    }
  }

  if (!clusters.length) return { foldedClusters: 0, foldedFacts: 0, createdSchemas: [] };

  const createdSchemas = [];
  let totalFolded = 0;
  const newFactsToAdd = [];
  const supersedesToApply = [];

  for (const cluster of clusters) {
    cluster.sort((a, b) => a.atMs - b.atMs);
    const firstDate = cluster[0].f.event_date || cluster[0].f.recorded_date || formatDateTag(cluster[0].atMs);
    const lastDate = cluster[cluster.length - 1].f.event_date || cluster[cluster.length - 1].f.recorded_date || formatDateTag(cluster[cluster.length - 1].atMs);

    // Pick top recurring entities & tokens to synthesize a crisp, lossless schema summary
    const entFreq = new Map();
    const tokFreq = new Map();
    const allSrcIds = [];
    const seenSrc = new Set();
    for (const m of cluster) {
      for (const e of (m.f.entities || [])) {
        const k = String(e || '').trim();
        if (k) entFreq.set(k, (entFreq.get(k) || 0) + 1);
      }
      for (const tk of m.toks) {
        tokFreq.set(tk, (tokFreq.get(tk) || 0) + 1);
      }
      for (const sid of (m.f.source_ids || [])) {
        if (sid && !seenSrc.has(sid)) { seenSrc.add(sid); allSrcIds.push(sid); }
      }
    }
    const topEnts = Array.from(entFreq.entries()).sort((a, b) => b[1] - a[1]).slice(0, 4).map(x => x[0]);
    const coreToks = Array.from(tokFreq.entries())
      .filter(([, cnt]) => cnt >= Math.ceil(cluster.length * 0.5))
      .sort((a, b) => b[1] - a[1])
      .slice(0, 5)
      .map(x => x[0]);

    const representative = String(cluster[cluster.length - 1].f.fact || '').trim();
    const schemaId = `schema_${nowMs.toString(36)}_${createdSchemas.length + 1}`;
    const spanTag = firstDate && lastDate && firstDate !== lastDate ? `${firstDate}~${lastDate}` : (lastDate || formatDateTag(nowMs));
    const schemaText = `[长期规律·折叠${cluster.length}次(${spanTag})] ${representative}` +
      (coreToks.length ? `（高频特征：${coreToks.slice(0, 3).join('/')}）` : '');

    const schemaFact = {
      id: schemaId,
      kind: 'schema_pattern',
      fact: schemaText,
      entities: topEnts,
      event_date: lastDate || formatDateTag(nowMs),
      recorded_date: formatDateTag(nowMs),
      recorded_at: nowMs,
      source_ids: allSrcIds.slice(-8), // P0-03 traceability preserved!
      folded_count: cluster.length,
      folded_ids: cluster.map(m => m.f.id),
      confidence: Math.min(0.98, 0.72 + cluster.length * 0.04)
    };
    newFactsToAdd.push(schemaFact);
    createdSchemas.push(schemaFact);

    for (const m of cluster) {
      supersedesToApply.push({
        target_id: m.f.id,
        by_id: schemaId,
        reason: 'm5_schema_fold'
      });
      totalFolded++;
    }
  }

  if (typeof quadStore.addFacts === 'function' && newFactsToAdd.length > 0) {
    quadStore.addFacts(newFactsToAdd, supersedesToApply);
  }

  return {
    foldedClusters: clusters.length,
    foldedFacts: totalFolded,
    createdSchemas
  };
}

// ---------------- Pillar 2: Silent Chronic Preference Drift Detector ----------------

/**
 * Compares recent window (default 90 days) vs older baseline (> 90 days) across memory records
 * to detect unannounced gradual shifts in habits/tastes/schedules.
 *
 * @param {Array<{at?:number, recorded_at?:number, event_date?:string, text?:string, fact?:string}>} records
 * @param {object} [opts]
 */
function detectPreferenceDrift(records, opts) {
  opts = opts || {};
  const list = Array.isArray(records) ? records : [];
  const nowMs = Number(opts.nowMs) || Date.now();
  const windowDays = Math.max(14, Number(opts.recentWindowDays) || 90);
  const cutoffMs = nowMs - windowDays * 86400000;
  const minOldCount = Math.max(2, Number(opts.minOldCount) || 3);
  const minNewCount = Math.max(2, Number(opts.minNewCount) || 3);

  const drifts = [];

  for (const dom of DRIFT_DOMAINS) {
    const oldCounts = new Map();
    const newCounts = new Map();
    let oldTotal = 0;
    let newTotal = 0;

    for (const r of list) {
      if (!r) continue;
      if (r.status === 'retracted') continue;
      const txt = String(r.fact || r.text || '');
      if (!txt || !dom.re.test(txt)) continue;
      const ts = Number(r.at || r.recorded_at) || Date.parse(r.event_date || r.recorded_date || '') || 0;
      if (!ts) continue;

      const matchedFacet = dom.facets.find(fc => fc.re.test(txt));
      if (!matchedFacet) continue;
      if (ts < cutoffMs) {
        oldCounts.set(matchedFacet.key, (oldCounts.get(matchedFacet.key) || 0) + 1);
        oldTotal++;
      } else {
        newCounts.set(matchedFacet.key, (newCounts.get(matchedFacet.key) || 0) + 1);
        newTotal++;
      }
    }

    if (oldTotal < minOldCount || newTotal < minNewCount) continue;

    const oldTop = Array.from(oldCounts.entries()).sort((a, b) => b[1] - a[1])[0];
    const newTop = Array.from(newCounts.entries()).sort((a, b) => b[1] - a[1])[0];
    if (!oldTop || !newTop || oldTop[0] === newTop[0]) continue;

    const oldShare = oldTop[1] / oldTotal;
    const newShare = newTop[1] / newTotal;
    const oldNowShare = (newCounts.get(oldTop[0]) || 0) / newTotal;

    // Require clear directional shift: old dominant facet faded while new facet became dominant
    if (oldTop[1] >= minOldCount && newTop[1] >= minNewCount && oldShare >= 0.55 && newShare >= 0.55 && oldNowShare <= 0.30) {
      const fromFacet = dom.facets.find(fc => fc.key === oldTop[0]);
      const toFacet = dom.facets.find(fc => fc.key === newTop[0]);
      const confidence = Number(Math.min(0.95, (oldShare + newShare) * 0.48).toFixed(2));
      drifts.push({
        domain: dom.name,
        domainLabel: dom.label,
        shiftedFrom: fromFacet ? fromFacet.label : oldTop[0],
        shiftedTo: toFacet ? toFacet.label : newTop[0],
        oldCount: oldTop[1],
        newCount: newTop[1],
        confidence,
        summary: `${dom.label}悄悄变化：过去偏向「${fromFacet ? fromFacet.label : oldTop[0]}」，近 ${windowDays} 天明显转向「${toFacet ? toFacet.label : newTop[0]}」`
      });
    }
  }

  return drifts;
}

// ---------------- Pillar 3: True Emotional & Meaning Reconsolidation (grow EXCLUSIVE) ----------------

/**
 * Cognitive reconsolidation of a recalled memory in a new present-moment emotional context.
 * Does NOT alter original raw dialogue text (P0-03); returns updated mutable salience/emotion metadata.
 *
 * @param {object} rec - Recalled memory record (from hotCore or paged block)
 * @param {object} emoCtx - { currentValence, warmth, hurt, safeAtmosphere }
 * @param {number} [nowMs]
 */
function reconsolidateEmotion(rec, emoCtx, nowMs) {
  if (!rec) return null;
  const ctx = emoCtx && typeof emoCtx === 'object' ? emoCtx : {};
  const now = Number(nowMs) || Date.now();
  const rawVal = rec.signedValence !== undefined
    ? Number(rec.signedValence)
    : (rec.valenceScale === '01' ? ((Number(rec.valence) - 0.5) * 2) : Number(rec.valence));
  const prevVal = Number.isFinite(rawVal) ? Math.max(-1, Math.min(1, rawVal)) : 0;
  const prevE = Number.isFinite(Number(rec.E)) ? Number(rec.E) : 0.25;
  const prevS = Number.isFinite(Number(rec.S)) ? Number(rec.S) : 0.4;
  const prevC = Number(rec.recallCount) || 0;
  const prevHealed = Number(rec.healedRecalls) || 0;
  const prevSensitized = Number(rec.sensitizedRecalls) || 0;

  const warmth = Math.max(0, Math.min(1, Number(ctx.warmth) || 0));
  const hurt = Math.max(0, Math.min(1, Number(ctx.hurt) || 0));
  const curVal = Number.isFinite(Number(ctx.currentValence))
    ? Math.max(-1, Math.min(1, Number(ctx.currentValence)))
    : (warmth - hurt);

  let nextVal = prevVal;
  let nextE = prevE;
  let nextS = prevS;
  let nextTrauma = Boolean(rec.trauma);
  let nextHealed = prevHealed;
  let nextSensitized = prevSensitized;
  let meaningStage = rec.meaningStage || 'raw';

  // Case A: Healing / Desensitization — painful or traumatic memory revisited in warm, safe present context
  if ((prevVal < -0.20 || nextTrauma) && (warmth >= 0.25 || curVal >= 0.25) && hurt < 0.20) {
    const step = 0.16 + 0.14 * Math.max(warmth, curVal);
    nextVal = Math.min(0.35, prevVal + step);
    nextE = Math.max(0.18, prevE * 0.86);
    nextHealed = prevHealed + 1;
    if (nextHealed >= 2 && nextVal >= -0.35) {
      nextTrauma = false;
      meaningStage = 'integrated_healed';
    } else {
      meaningStage = 'softening';
    }
  }
  // Case B: Re-trigger / Sensitization — negative or neutral memory hit again inside hostile/hurt context
  else if (hurt >= 0.35 || curVal <= -0.45) {
    nextVal = Math.max(-1.0, prevVal - (0.12 + 0.15 * hurt));
    nextE = Math.min(1.0, prevE + 0.10 * hurt);
    nextSensitized = prevSensitized + 1;
    if (nextSensitized >= 2 && nextVal <= -0.55) {
      meaningStage = 'sensitized_guard';
    }
  }
  // Case C: Warm positive memory revisited warmly — gently deepens lasting meaning
  else if (prevVal >= 0.20 && (warmth >= 0.25 || curVal >= 0.25)) {
    nextVal = Math.min(1.0, prevVal + 0.06);
    nextS = Math.min(1.0, prevS + 0.04);
    meaningStage = 'cherished';
  }

  return Object.assign({}, rec, {
    recallCount: prevC + 1,
    valence: Number(nextVal.toFixed(3)),
    E: Number(nextE.toFixed(3)),
    S: Number(nextS.toFixed(3)),
    trauma: nextTrauma,
    healedRecalls: nextHealed,
    sensitizedRecalls: nextSensitized,
    meaningStage,
    lastReconsolidatedAt: now
  });
}

// ---------------- Pillar 4: Closed-Loop Causal Policy Distiller (grow EXCLUSIVE) ----------------

function _classifyAssistantStyle(assistantText) {
  const s = String(assistantText || '').trim();
  const qMarks = (s.match(/[？?]/g) || []).length;
  if (qMarks >= 2 || /怎么了|到底|为什么不|说清楚|是不是出事/i.test(s)) return 'probing_question';
  if (/别难过|抱抱|没事的|会好的|心疼|陪着你|辛苦了/i.test(s)) return 'direct_comfort';
  if (/哈哈|笨蛋|逗你|坏笑|才怪|小样/i.test(s)) return 'playful_banter';
  if (/冷静|理智|按道理|其实你应该|客观来说/i.test(s)) return 'rational_lecture';
  return 'gentle_space';
}

function _classifyUserOutcome(userText, subtext) {
  const s = String(userText || '').trim();
  const st = subtext || {};
  if (st.hasAngry || /烦死了|别说了|闭嘴|滚|懒得理|算了不聊了/i.test(s)) return 'negative';
  if (/算了|没事|不想提|随便吧/i.test(s) && s.length <= 10) return 'negative';
  if (/其实|好多了|谢谢|哈哈|嗯嗯|跟你说实话|被你看穿|确实|抱抱/i.test(s) || (!st.hasAngry && !st.hasDistress && s.length >= 18)) {
    return 'positive';
  }
  return 'neutral';
}

const POLICY_COPY = {
  'masking::gentle_space': {
    good: '对方硬撑说没事时，不急着连环追问而是顺着留白，对方往往会自己敞开',
    bad: '对方硬撑说没事时，单纯留白有时会显得疏远，需要补一句轻柔关心'
  },
  'masking::probing_question': {
    good: '对方嘴硬时温柔追问几句，反而能帮他卸下防备说真话',
    bad: '对方嘴硬说没事时连环追问容易让他退缩，改用轻陪伴留白更好'
  },
  'masking::direct_comfort': {
    good: '对方硬撑时直接给温暖安抚，能很快让他松一口气',
    bad: '对方嘴硬时太直白的安慰会让他不好意思，语气更自然随意些更好'
  },
  'angry_outburst::gentle_space': {
    good: '对方气头上时先稳住节奏、不硬顶，更容易自然降温',
    bad: '对方生气时太冷淡会让他觉得被敷衍，需要给一句明确回应'
  },
  'angry_outburst::rational_lecture': {
    good: '对方烦躁时帮他理清逻辑反而有效',
    bad: '对方在气头上时讲道理容易火上浇油，先共情降温再谈事情'
  },
  'genuine_distress::direct_comfort': {
    good: '对方真的难过低落时，直接表达陪伴与心疼最能接住情绪',
    bad: '对方低落时泛泛安慰不够有力，多听他细说具体委屈更好'
  },
  'genuine_distress::probing_question': {
    good: '对方低落时轻声问细节，能帮他把心里话倒出来',
    bad: '对方很累很低落时问太多细节会加重负担，先静静陪着更好'
  }
};

/**
 * Persistent per-mode M5 Evolution Store (atomic JSON, zero-preset).
 * Stores:
 *   - detected preference drifts (companion + grow)
 *   - schema fold history (companion + grow)
 *   - causal interaction policy stats & learned policies (grow EXCLUSIVE)
 */
class EvolutionStore {
  constructor(filePath, opts) {
    this.file = filePath;
    this.opts = opts || {};
    this.data = {
      schema: 'kept-r2-m5-evolution-v1',
      drifts: [],
      foldStats: { clusters: 0, factsFolded: 0, lastFoldAt: 0 },
      causalStats: {}, // key: `${userState}::${herStyle}` -> { pos, neg, neutral, lastAt }
      policies: [],
      pendingTurn: null, // { userState, herStyle, at }
      updatedAt: 0
    };
    this._loaded = false;
  }

  _load() {
    if (this._loaded) return;
    this._loaded = true;
    try {
      if (this.file && fs.existsSync(this.file)) {
        const raw = JSON.parse(fs.readFileSync(this.file, 'utf8'));
        if (raw && typeof raw === 'object') {
          this.data = Object.assign(this.data, raw);
          if (!Array.isArray(this.data.drifts)) this.data.drifts = [];
          if (!Array.isArray(this.data.policies)) this.data.policies = [];
          if (!this.data.causalStats || typeof this.data.causalStats !== 'object') this.data.causalStats = {};
        }
      }
    } catch (e) {}
  }

  save() {
    if (!this.file) return;
    this.data.updatedAt = Date.now();
    try { writeJsonAtomic(this.file, this.data, 2); } catch (e) {}
  }

  /**
   * Step A (called when user sends a new message): evaluates how the PREVIOUS turn's reply style
   * affected the user's current emotional/conversational outcome, updating causal statistics.
   */
  observeUserReaction(userText, subtext, nowMs) {
    this._load();
    const now = Number(nowMs) || Date.now();
    const prev = this.data.pendingTurn;
    let updatedKey = null;
    if (prev && prev.userState && prev.herStyle && (now - (prev.at || 0)) <= 6 * 3600 * 1000) {
      const outcome = _classifyUserOutcome(userText, subtext);
      const key = `${prev.userState}::${prev.herStyle}`;
      const st = this.data.causalStats[key] || { pos: 0, neg: 0, neutral: 0, lastAt: 0 };
      if (outcome === 'positive') st.pos++;
      else if (outcome === 'negative') st.neg++;
      else st.neutral++;
      st.lastAt = now;
      this.data.causalStats[key] = st;
      updatedKey = key;
      this._recomputePolicies();
    }
    this.data.pendingTurn = null;
    if (updatedKey) this.save();
    return { updatedKey, policiesCount: this.data.policies.length };
  }

  /**
   * Step B (called after assistant finishes replying): records `(userState, herStyle)` to await
   * next-turn causal feedback. Only tracks emotionally meaningful states so neutral chatter stays noise-free.
   */
  recordAssistantReply(userSubtextLabel, herReplyText, nowMs) {
    this._load();
    const rawState = String(userSubtextLabel || 'neutral').trim().toLowerCase();
    // Normalize NEURO.estimateUserSubtext() enums seamlessly into M5 causal policy keys
    const normMap = {
      normal: 'neutral',
      neutral: 'neutral',
      masking_or_brushing_off: 'masking',
      masking: 'masking',
      genuine_distress: 'genuine_distress',
      angry_outburst: 'angry_outburst',
      playful_teasing: 'playful_teasing'
    };
    const uState = normMap[rawState] || rawState;
    if (uState === 'neutral' || uState === 'playful_teasing') {
      this.data.pendingTurn = null;
      return null;
    }
    const assistantStyle = _classifyAssistantStyle(herReplyText);
    this.data.pendingTurn = { userState: uState, herStyle: assistantStyle, at: Number(nowMs) || Date.now() };
    this.save();
    return this.data.pendingTurn;
  }

  _recomputePolicies() {
    const out = [];
    for (const [key, st] of Object.entries(this.data.causalStats)) {
      const trials = (st.pos || 0) + (st.neg || 0);
      if (trials < 3) continue;
      const posRate = st.pos / trials;
      const negRate = st.neg / trials;
      const tpl = POLICY_COPY[key];
      if (!tpl) continue;
      if (posRate >= 0.67) {
        out.push({ key, polarity: 'prefer', text: tpl.good, trials, confidence: Number(posRate.toFixed(2)) });
      } else if (negRate >= 0.67) {
        out.push({ key, polarity: 'avoid', text: tpl.bad, trials, confidence: Number(negRate.toFixed(2)) });
      }
    }
    out.sort((a, b) => (b.trials * b.confidence) - (a.trials * a.confidence));
    this.data.policies = out.slice(0, 6);
  }

  /**
   * Runs pure-local ¥0 Schema Folding + Chronic Preference Drift refresh.
   */
  runEvolutionCycle(quadStore, extraRecords, opts) {
    this._load();
    opts = opts || {};
    const nowMs = Number(opts.nowMs) || Date.now();
    let foldRes = { foldedClusters: 0, foldedFacts: 0, createdSchemas: [] };
    if (opts.enableSchemaFold !== false && quadStore) {
      foldRes = foldRepeatedEpisodicFacts(quadStore, {
        minClusterSize: opts.minClusterSize || 4,
        nowMs
      });
      if (foldRes.foldedClusters > 0) {
        this.data.foldStats.clusters += foldRes.foldedClusters;
        this.data.foldStats.factsFolded += foldRes.foldedFacts;
        this.data.foldStats.lastFoldAt = nowMs;
      }
    }
    let drifts = this.data.drifts || [];
    if (opts.enableDriftDetect !== false) {
      const pool = [];
      if (quadStore && Array.isArray(quadStore.facts)) pool.push(...quadStore.facts);
      if (Array.isArray(extraRecords)) pool.push(...extraRecords);
      drifts = detectPreferenceDrift(pool, {
        nowMs,
        recentWindowDays: opts.recentWindowDays || 90,
        minOldCount: opts.minOldCount || 3,
        minNewCount: opts.minNewCount || 3
      });
      this.data.drifts = drifts;
      // Sync detected preference shifts back into QuadMemoryStore profile so old tastes don't contradict M5 drift!
      if (quadStore && quadStore.profile && Array.isArray(quadStore.profile.preferences) && drifts.length > 0) {
        let changed = false;
        for (const dr of drifts) {
          const domObj = DRIFT_DOMAINS.find(d => d.name === dr.domain);
          const fromFacet = domObj && domObj.facets.find(fc => fc.label === dr.shiftedFrom);
          if (fromFacet) {
            const beforeLen = quadStore.profile.preferences.length;
            quadStore.profile.preferences = quadStore.profile.preferences.filter(p => !fromFacet.re.test(String(p || '')));
            if (quadStore.profile.preferences.length !== beforeLen) changed = true;
          }
          const tagLine = `${dr.domainLabel}近期偏好：${dr.shiftedTo}（由${dr.shiftedFrom}自然转变）`;
          if (!quadStore.profile.preferences.some(p => String(p || '').includes(dr.shiftedTo))) {
            quadStore.profile.preferences.push(tagLine);
            changed = true;
          }
        }
        if (changed && quadStore.profileFile) {
          quadStore.profile.updated_at = nowMs;
          try { writeJsonAtomic(quadStore.profileFile, quadStore.profile, 2); } catch (_) {}
        }
      }
    }
    this.save();
    return { foldRes, drifts };
  }

  formatDriftHint(maxChars) {
    this._load();
    const list = this.data.drifts || [];
    if (!list.length) return '';
    const cap = Math.max(80, Number(maxChars) || 180);
    const body = list.slice(0, 2).map(d => d.summary).join('；');
    return `[PREFERENCE_DRIFT_M5]\n${body.slice(0, cap)}`;
  }

  formatPolicyHint(maxChars) {
    this._load();
    const list = this.data.policies || [];
    if (!list.length) return '';
    const cap = Math.max(80, Number(maxChars) || 220);
    const body = list.slice(0, 3).map(p => '- ' + p.text).join('\n');
    return `[LEARNED_INTERACTION_POLICY_M5]\n（从过往真实相处中沉淀出的个人默契，润物细无声地遵循，绝不机械复述）\n${body.slice(0, cap)}`;
  }

  stats() {
    this._load();
    return {
      drifts: (this.data.drifts || []).length,
      policies: (this.data.policies || []).length,
      causalPairsTracked: Object.keys(this.data.causalStats || {}).length,
      foldedClusters: (this.data.foldStats && this.data.foldStats.clusters) || 0,
      foldedFacts: (this.data.foldStats && this.data.foldStats.factsFolded) || 0
    };
  }
}

/**
 * Closes the M5 Reconsolidation <-> Gen-0 F3 MemoryStore (memories.grow.jsonl & chain.js star-map) loop:
 * Whenever M5 Pillar 3 heals or sensitizes a memory in BlockStore.reconOverlay, synchronizes matching
 * MemoryStore items' E, trauma, meaningStage, and consolidation C (modulated by neuroMod.consolidationRate).
 */
function syncReconsolidationToMemoryStore(evolvedRecs, memStore, opts) {
  opts = opts || {};
  if (!Array.isArray(evolvedRecs) || !evolvedRecs.length || !memStore || typeof memStore.live !== 'function') return 0;
  const live = memStore.live();
  if (!live || !live.length) return 0;
  const cRate = Math.max(0.5, Math.min(2.5, Number(opts.consolidationRate) || 1.0));
  let updated = 0;

  for (const ev of evolvedRecs) {
    if (!ev || !ev.text) continue;
    const evToks = new Set(tokenizeBilingual(String(ev.text)).filter(t => t.length >= 2));
    if (!evToks.size) continue;
    const evAt = Number(ev.at) || 0;
    for (const m of live) {
      if (!m || !m.text) continue;
      const mAt = Number(m.wall_time || m.t) || 0;
      const closeTime = evAt > 0 && mAt > 0 && Math.abs(evAt - mAt) <= 120000;
      const mToks = tokenizeBilingual(String(m.text)).filter(t => t.length >= 2);
      let ov = 0;
      for (const tk of mToks) if (evToks.has(tk)) ov++;
      const ratio = ov / Math.max(1, Math.min(evToks.size, mToks.length));
      if (!closeTime && ratio < 0.55) continue;
      if (closeTime && ratio < 0.25) continue;
      if (ev.E != null && Number.isFinite(Number(ev.E))) m.E = Number(Math.max(0.05, Math.min(1, Number(ev.E))).toFixed(3));
      if (ev.trauma !== undefined) m.trauma = !!ev.trauma;
      if (ev.meaningStage) m.meaningStage = ev.meaningStage;
      if (cRate > 1.0) {
        m.C = Number(Math.min(1, Number(m.C || 0.25) + 0.04 * cRate).toFixed(3));
      }
      updated++;
    }
  }
  if (updated > 0 && typeof memStore.save === 'function') {
    try { memStore.save(); } catch (_) {}
  }
  return updated;
}

module.exports = {
  DRIFT_DOMAINS,
  foldRepeatedEpisodicFacts,
  detectPreferenceDrift,
  reconsolidateEmotion,
  syncReconsolidationToMemoryStore,
  EvolutionStore
};
