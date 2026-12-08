'use strict';
/**
 * Kept R3 · Zero-Dependency Local Conversational Memory & Retrieval Stack
 *
 * Combines:
 *   1) ShardedBlockStore + ShardedPostingIndex (monthly .pack SSD paging, 256B Bloom,
 *      1-bit multi-centroid Zone Maps, bounded LRU RAM, crash-safe atomic writes)
 *   2) Bilingual (ZH + EN) 11-dim cognitive reranker + optional local int8/float32 VectorStore
 *   3) R3 Materialized Views: EntityTimelineIndex (df-gated) + DomainPreferenceLedger (10 domains)
 *      + ProgramAidedVerifier (deterministic JS count / sum / calendar day-delta reconciliation)
 *   4) ARVB (Adaptive Role-Asymmetric Verbosity Budgeting, 1.91 ms deterministic CPU transform)
 *
 * License: PolyForm Noncommercial License 1.0.0 (see LICENSE). Commercial use prohibited without authorization.
 */
const fs = require('fs');
const path = require('path');

const atomicFs = require('./core/atomic_fs');
const tokenize = require('./core/tokenize');
const memory = require('./core/memory');
const vault = require('./core/vault');
const evolution = require('./core/evolution');
const shardPostings = require('./core/shard_postings');
const vector = require('./core/vector');
const blockStore = require('./core/block_store');
const materializedViews = require('./core/materialized_views');
const presentation = require('./core/presentation');

const PREF_INTENT_RE = /(?:recommend|suggest|advice|tips\b|gift\b|ideas?\b|prefer|favorite|favourite|what\s+should\s+i|where\s+should\s+i|推荐|建议|喜欢|偏好|爱好|习惯)/i;

function parseDateMs(dateOrMs, fallbackMs) {
  if (typeof dateOrMs === 'number' && Number.isFinite(dateOrMs)) return dateOrMs;
  if (typeof dateOrMs === 'string' && dateOrMs.trim()) {
    const s = dateOrMs.trim();
    const iso = /^\d{4}-\d{2}-\d{2}$/.test(s) ? (s + 'T12:00:00Z') : s;
    const ms = Date.parse(iso);
    if (Number.isFinite(ms)) return ms;
  }
  return Number.isFinite(fallbackMs) ? fallbackMs : Date.now();
}

class KeptR3 {
  /**
   * @param {object} [opts]
   * @param {string} opts.dataDir Directory for monthly .pack shards, postings, and facts ledger
   * @param {number} [opts.blockSize=200] Micro-block seal threshold
   * @param {number} [opts.selectiveMaxDf=42] Max corpus df for EntityTimelineIndex expansion
   * @param {number} [opts.maxFactsPerEntity=32] Max retained chronological facts per entity
   */
  constructor(opts) {
    opts = opts || {};
    this.dataDir = path.resolve(opts.dataDir || path.join(process.cwd(), '.kept-r3-data'));
    fs.mkdirSync(this.dataDir, { recursive: true });

    this.store = new blockStore.ShardedBlockStore(path.join(this.dataDir, 'blocks'), {
      blockSize: opts.blockSize || 200,
      maxCachedBlocks: opts.maxCachedBlocks,
      usePostingIndex: opts.usePostingIndex !== false,
      preserveChronology: opts.preserveChronology !== false
    });

    this.timelines = new materializedViews.EntityTimelineIndex({
      selectiveMaxDf: opts.selectiveMaxDf || 42,
      maxFactsPerEntity: opts.maxFactsPerEntity || 32
    });
    this.preferences = new materializedViews.DomainPreferenceLedger();
    this.factsFile = path.join(this.dataDir, 'facts.jsonl');
    this.facts = [];
    this._factSeq = 1;

    this._hydrateFactsFromDisk();
  }

  _hydrateFactsFromDisk() {
    if (!fs.existsSync(this.factsFile)) return;
    const raw = fs.readFileSync(this.factsFile, 'utf8');
    const parsed = atomicFs.parseJsonlSafe(raw);
    const rows = Array.isArray(parsed) ? parsed : (parsed && Array.isArray(parsed.items) ? parsed.items : []);
    for (let i = 0; i < rows.length; i++) {
      const f = rows[i];
      if (!f || !(f.fact || f.text)) continue;
      this.facts.push(f);
      this.timelines.addBaseFact(f);
      if (f.kind === 'preference') this.preferences.addBaseFact(f);
    }
    this.timelines.finalizeBase();
    this.preferences.finalizeBase();
    this._factSeq = this.facts.length + 1;
  }

  /**
   * Appends a single verbatim conversational turn to the local sharded block store.
   */
  addTurn(turn, opts) {
    return this.addTurns([turn], opts);
  }

  /**
   * Batch-ingests verbatim conversational turns into monthly .pack micro-blocks + sharded BM25 index.
   */
  addTurns(turns, opts) {
    opts = opts || {};
    const list = Array.isArray(turns) ? turns : [turns];
    const normalized = [];
    for (let i = 0; i < list.length; i++) {
      const t = list[i];
      if (!t || !t.text) continue;
      const at = parseDateMs(t.at != null ? t.at : t.date, Date.now());
      const date = t.date || tokenize.formatDateTag(at);
      normalized.push({
        id: t.id,
        session_id: t.sessionId || t.session_id,
        at,
        date,
        role: (t.role === 'assistant' || t.role === 'her') ? 'assistant' : 'user',
        kind: t.kind || 'turn',
        domain: t.domain,
        text: String(t.text),
        entities: Array.isArray(t.entities) ? t.entities : undefined,
        S: t.S,
        E: t.E,
        valence: t.valence,
        vec: t.vec
      });
    }
    return this.store.ingest(normalized, { flush: opts.flush !== false });
  }

  /**
   * Records a structured atomic fact or user preference into R3 materialized views
   * (EntityTimelineIndex + DomainPreferenceLedger) and appends atomically to `facts.jsonl`.
   */
  addFact(factObj, opts) {
    opts = opts || {};
    if (!factObj || !(factObj.fact || factObj.text)) return null;
    const at = parseDateMs(factObj.at != null ? factObj.at : (factObj.eventDate || factObj.event_date || factObj.date), Date.now());
    const dateTag = factObj.date || tokenize.formatDateTag(at);
    const entry = {
      id: String(factObj.id || `f_${at.toString(36)}_${this._factSeq++}`),
      fact: String(factObj.fact || factObj.text).trim(),
      kind: factObj.kind || 'fact',
      session_id: String(factObj.sessionId || factObj.session_id || ''),
      event_date: String(factObj.eventDate || factObj.event_date || dateTag),
      recorded_date: String(factObj.recordedDate || factObj.recorded_date || dateTag),
      recorded_at: at,
      entities: Array.isArray(factObj.entities) ? factObj.entities : [],
      source_turn_ids: Array.isArray(factObj.sourceTurnIds || factObj.source_turn_ids)
        ? (factObj.sourceTurnIds || factObj.source_turn_ids) : []
    };
    this.facts.push(entry);
    this.timelines.addBaseFact(entry);
    this.timelines.finalizeBase();
    if (entry.kind === 'preference') {
      this.preferences.addBaseFact(entry);
      this.preferences.finalizeBase();
    }
    if (opts.persist !== false) {
      atomicFs.appendJsonlSafe(this.factsFile, entry);
    }
    return entry;
  }

  addFacts(facts, opts) {
    const list = Array.isArray(facts) ? facts : [facts];
    const out = [];
    for (let i = 0; i < list.length; i++) {
      const e = this.addFact(list[i], opts);
      if (e) out.push(e);
    }
    return out;
  }

  /**
   * Flushes all open write buffers, Zone Map headers, and BM25 posting shards to disk.
   */
  flush() {
    return this.store.flush();
  }

  /**
   * End-to-end R3 + ARVB retrieval pipeline:
   *   ShardedBlockStore (4-Key + 11-dim ranker) -> EntityTimelineIndex -> DomainPreferenceLedger
   *   -> ARVB token-cap budgeting -> Deterministic Calendar Math scaffold.
   */
  retrieve(query, opts) {
    opts = opts || {};
    const t0 = process.hrtime.bigint();
    const q = String(query || '').trim();
    const budgetTokens = Math.max(400, Number(opts.budgetTokens || opts.maxTokens) || 3600);
    const limit = Math.max(4, Number(opts.limit) || 18);
    const refMs = parseDateMs(opts.nowMs || opts.refDate, Date.now());

    // 1. Sharded 4-Key local retrieval + 11-dim cognitive reranking
    const qRes = this.store.query(q, {
      limit,
      nowMs: refMs,
      maxBlocks: opts.maxBlocks || 8,
      fallbackBlocks: opts.fallbackBlocks || 20,
      useGravity: opts.useGravity !== false,
      gravityWeight: opts.gravityWeight != null ? opts.gravityWeight : 0.30,
      ranker: opts.ranker || 'full11'
    });
    const hits = Array.isArray(qRes && qRes.hits) ? qRes.hits : [];

    // 2. R3 Pillar 1: Selective df-gated Entity Timeline Expansion
    const seedFacts = hits.slice(0, 6).map(h => ({
      id: h.id,
      fact: h.text,
      entities: h.entities || [],
      combScore: h.score || h._objScore || 0.5
    }));
    const tl = this.timelines.expandForQuery(q, seedFacts, {
      refMs,
      maxSiblings: opts.maxSiblings || 16,
      maxBlocks: opts.maxTimelineBlocks || 4
    });

    // 3. R3 Pillar 2: Life-Domain Preference Ledger (on preference intent or explicit flag)
    const wantPrefs = opts.includePreferences === true || (opts.includePreferences !== false && PREF_INTENT_RE.test(q));
    const prefRes = wantPrefs
      ? this.preferences.retrieveDomainCandidates(q, refMs, { limit: opts.maxPreferences || 10 })
      : { domains: [], candidates: [] };
    const prefCandidates = Array.isArray(prefRes) ? prefRes : (prefRes && prefRes.candidates ? prefRes.candidates : []);

    // 4. Group retrieved turns into session buckets and apply ARVB deterministic budgeting
    const bySession = new Map();
    for (let i = 0; i < hits.length; i++) {
      const h = hits[i];
      const sid = h.session_id || h.date || h.blockId || `s_${i}`;
      let bucket = bySession.get(sid);
      if (!bucket) {
        bucket = { session_id: sid, date: h.date || tokenize.formatDateTag(h.at), score: h.score || 0.5, turns: [] };
        bySession.set(sid, bucket);
      }
      bucket.score = Math.max(bucket.score, h.score || 0.5);
      bucket.turns.push({ role: h.role || 'user', text: h.text, at: h.at });
    }
    const sessions = Array.from(bySession.values()).sort((a, b) => b.score - a.score);
    const turnBudget = Math.max(300, Math.round(budgetTokens * 0.68));
    const packed = presentation.packBudgetedTurns(sessions, q, {
      maxTokens: turnBudget,
      overflowPolicy: opts.overflowPolicy || 'skip'
    });

    // 5. Assemble clean final context (Materialized Timelines + Preferences + ARVB Turns + Calendar Math)
    const prefBlock = prefCandidates.length
      ? '[Domain Preference Ledger]\n' + prefCandidates.slice(0, 8).map(p => `  * [${p.date || p.recorded_date || ''}] ${p.fact}`).join('\n')
      : '';
    const timelineBlock = tl.timelineBlocks.length ? tl.timelineBlocks.join('\n\n') : '';
    const datedItems = [
      ...tl.siblingFacts.map(f => ({ date: f.date || f.recorded_date, text: f.fact })),
      ...hits.map(h => ({ date: h.date || tokenize.formatDateTag(h.at), text: h.text }))
    ];
    const calendarMathObj = presentation.compilePairwiseCalendarMath
      ? presentation.compilePairwiseCalendarMath(q, datedItems, refMs)
      : { text: '', pairs: [], events: [] };
    const calendarMath = calendarMathObj && calendarMathObj.text ? String(calendarMathObj.text) : '';

    const assembled = presentation.assembleLeanContext({
      profilePrefix: prefBlock,
      spinePrefix: timelineBlock,
      midBlocks: [packed.text],
      computedMath: calendarMath
    }, { maxTokens: budgetTokens });

    const elapsedMs = Number((Number(process.hrtime.bigint() - t0) / 1e6).toFixed(2));
    return {
      context: assembled.text,
      tokensEst: assembled.tokens_est,
      hits,
      timelines: tl.timelineBlocks,
      siblingFacts: tl.siblingFacts,
      matchedEntities: tl.matchedEntities,
      preferences: prefCandidates,
      packedTurns: packed,
      calendarMath,
      elapsedMs
    };
  }

  /**
   * R3 Pillar 3: Deterministic JS verification & arithmetic reconciliation for structured model output.
   */
  verifyAnswer(rawModelOutput) {
    return materializedViews.reconcileProgramAidedAnswer(rawModelOutput);
  }

  stats() {
    const bs = this.store.stats();
    return {
      dataDir: this.dataDir,
      blocks: bs.blocks,
      records: bs.records,
      packBytes: bs.pack_bytes,
      factsIndexed: this.facts.length,
      timelines: this.timelines.stats(),
      preferencesDomains: this.preferences.baseByDomain.size,
      totalPreferences: this.preferences.totalBasePrefs
    };
  }
}

module.exports = {
  KeptR3,
  // Low-level core modules for custom pipelines & academic reproduction
  ShardedBlockStore: blockStore.ShardedBlockStore,
  DynamicMemoryGovernor: blockStore.DynamicMemoryGovernor,
  ShardedPostingIndex: shardPostings.ShardedPostingIndex,
  VectorStore: vector.VectorStore,
  QuantizedSessionIndex: vector.QuantizedSessionIndex,
  Vault: vault.Vault,
  VaultIndex: vault.VaultIndex,
  EntityTimelineIndex: materializedViews.EntityTimelineIndex,
  DomainPreferenceLedger: materializedViews.DomainPreferenceLedger,
  parseStructuredVerificationJson: materializedViews.parseStructuredVerificationJson,
  reconcileProgramAidedAnswer: materializedViews.reconcileProgramAidedAnswer,
  packBudgetedTurns: presentation.packBudgetedTurns,
  assembleLeanContext: presentation.assembleLeanContext,
  computeCorpusRoleSkew: presentation.computeCorpusRoleSkew,
  rankVaultCandidates: memory.rankVaultCandidates,
  // Full namespace modules
  core: {
    atomicFs,
    tokenize,
    memory,
    vault,
    evolution,
    shardPostings,
    vector,
    blockStore,
    materializedViews,
    presentation
  }
};
