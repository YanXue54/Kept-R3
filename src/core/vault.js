'use strict';
// 原始日志（保险箱 / 唯一真正的全量长期记忆库）：每句原话都留，一字不改，永不删、永不衰减。
// 两级合体检索架构（全项目唯一检索流水线，不再写两套并列算法）：
//   - 第一阶段（本文件 VaultIndex）：高速增量倒排目录 + 400 字滑动分段，1ms 内筛出 Top-K 候选并附带相邻上下文；
//   - 第二阶段（memory.js rankVaultCandidates）：统一由 memory.js 的多维认知引擎精排定胜负！
const fs = require('fs');
const path = require('path');
const { tokenizeBilingual, tokenizeCharNgrams, chunkMessage, formatDateTag, annotateRelativeDates } = require('./tokenize');
const { writeJsonAtomic, appendJsonlSafe } = require('./atomic_fs');

let _idSeq = 0;
function newId() {
  _idSeq = (_idSeq + 1) % 1679616;
  return 'v' + Date.now().toString(36) + _idSeq.toString(36).padStart(4, '0') + Math.random().toString(36).slice(2, 8);
}

// 判断两条相邻对话是否属于同一场对话（间隔 <= 30 分钟视为同一场，用于上下句连带维）
const NEIGHBOR_MAX_GAP_MS = 30 * 60 * 1000;

class VaultIndex {
  constructor() {
    this.records = [];            // 原始记录列表
    this.idToIdx = new Map();     // id -> recIdx O(1) 查找（供完整轮次恢复）
    this.dateToRecIdxs = new Map(); // YYYY-MM-DD -> recIdx[] O(1) 按日查场次
    this.chunks = [];             // { recIdx, id, at, role, text, wordLen }
    this.wordPost = new Map();    // term -> [chunkIdx, tf, ...]
    this.charPost = new Map();    // gram -> [chunkIdx, tf, ...]
    this.totalWordLen = 0;
    this.fileSize = -1;
    this.fileMtime = -1;
    this.fileIno = -1;
  }

  reset() {
    this.records = [];
    this.idToIdx = new Map();
    this.dateToRecIdxs = new Map();
    this.chunks = [];
    this.wordPost = new Map();
    this.charPost = new Map();
    this.totalWordLen = 0;
  }

  /**
   * Trims RAM-resident VaultIndex to only the latest `keepCount` records once ShardedBlockStore is attached,
   * eliminating unbounded full-history RAM growth at 100k-1M records while keeping recent chat 0ms hot.
   */
  trimToLatest(keepCount) {
    const keep = Math.max(10, Number(keepCount) || 2000);
    if (this.records.length <= keep) return 0;
    const dropped = this.records.length - keep;
    const tailRecs = this.records.slice(-keep);
    const savedSize = this.fileSize, savedMtime = this.fileMtime, savedIno = this.fileIno;
    this.reset();
    for (let i = 0; i < tailRecs.length; i++) this.indexRecord(tailRecs[i]);
    this.fileSize = savedSize;
    this.fileMtime = savedMtime;
    this.fileIno = savedIno;
    return dropped;
  }

  indexRecord(rec) {
    if (!rec || !rec.text) return;
    const recIdx = this.records.length;
    this.records.push(rec);
    if (rec.id) this.idToIdx.set(rec.id, recIdx);
    const dTag = rec.at ? formatDateTag(rec.at) : '';
    if (dTag) {
      let arr = this.dateToRecIdxs.get(dTag);
      if (!arr) { arr = []; this.dateToRecIdxs.set(dTag, arr); }
      arr.push(recIdx);
    }
    const segs = chunkMessage(rec.text, 400, 320);
    for (let s = 0; s < segs.length; s++) {
      const segText = segs[s];
      const wToks = tokenizeBilingual(segText);
      // 写入期纯本地相对时间锚定：把「昨天 / last month」解析出的绝对年月词元并入粗排索引（不改原话）
      const relDate = annotateRelativeDates(segText, rec.at);
      if (relDate.dateTokens.length) {
        for (let di = 0; di < relDate.dateTokens.length; di++) wToks.push(relDate.dateTokens[di]);
      }
      const cToks = tokenizeCharNgrams(segText, 3);
      const chunkIdx = this.chunks.length;
      this.chunks.push({
        recIdx,
        id: rec.id,
        at: Number(rec.at) || 0,
        role: rec.role === 'her' ? 'her' : 'user',
        text: segText,
        wordLen: wToks.length
      });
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

  /**
   * 第一阶段：高速倒排粗排，筛出 Top-K 候选并附带相邻对话上下文（prevText / nextText）与语料 DF 统计，
   * 交给 memory.js 第二阶段多维认知引擎统一精排。
   */
  candidates(query, opts) {
    opts = opts || {};
    const N = this.chunks.length;
    if (!N) return { items: [], stats: { N: 0, avgdl: 1, wordDf: () => 0 } };
    const beforeAt = Number(opts.beforeAt) || 0;
    const since = Number(opts.since) || 0;
    const topK = Math.max(10, Number(opts.topK) || 80);
    const k1 = 1.5;
    const b = 0.75;
    const avgdl = N > 0 ? Math.max(1, this.totalWordLen / N) : 1;

    const qWords = tokenizeBilingual(query);
    const qChars = tokenizeCharNgrams(query, 3);
    if (!qWords.length && !qChars.length) {
      return { items: [], stats: { N, avgdl, wordDf: () => 0 } };
    }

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
        if (beforeAt && ch.at >= beforeAt) continue;
        if (since && ch.at < since) continue;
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
      // 跳过高频垃圾 3-gram（如 ing/ion/ent 在大库中命中 >35% 切片），避免 O(N) 退化扫描
      if (N >= 40 && df / N > 0.35) continue;
      const idf = Math.log((N + 1) / (df + 1)) + 1;
      qCharWeightSum += idf;
      if (!post) continue;
      for (let p = 0; p < post.length; p += 2) {
        const cid = post[p];
        const ch = this.chunks[cid];
        if (beforeAt && ch.at >= beforeAt) continue;
        if (since && ch.at < since) continue;
        const tf = post[p + 1];
        charScores.set(cid, (charScores.get(cid) || 0) + (1 + Math.log(tf)) * idf);
      }
    }

    const candIds = new Set([...bm25Scores.keys(), ...charScores.keys()]);
    if (!candIds.size) {
      return { items: [], stats: { N, avgdl, wordDf: (w) => { const p = this.wordPost.get(w); return p ? p.length / 2 : 0; } } };
    }

    const bm25Scale = Math.max(1.5, maxPossibleIdf * 1.45);
    const bestByRec = new Map();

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

      const prev = bestByRec.get(ch.recIdx);
      if (!prev || coarse > prev.coarse) {
        const rec = this.records[ch.recIdx];
        bestByRec.set(ch.recIdx, {
          recIdx: ch.recIdx,
          id: rec.id,
          at: ch.at,
          date: '',
          role: ch.role,
          who: ch.role === 'her' ? 'her' : 'user',
          text: ch.text,
          fullText: rec.text,
          S: rec.S != null ? Number(rec.S) : null,
          E: rec.E != null ? Number(rec.E) : null,
          valence: rec.valence != null ? Number(rec.valence) : null,
          trauma: !!rec.trauma,
          recalls: (opts.recallsMap && opts.recallsMap.get(rec.id)) || Number(rec.recalls) || 0,
          coarse,
          bm25: rawBm25,
          normBm25,
          normChar,
          coverage
        });
      }
    }

    // 粗排先取 topK 候选，延迟到截断后再格式化日期标签（省去万次无用 formatDateTag）
    const sorted = Array.from(bestByRec.values())
      .sort((a, b) => b.coarse - a.coarse || b.bm25 - a.bm25 || b.at - a.at);

    const picked = sorted.slice(0, topK);
    for (let i = 0; i < picked.length; i++) picked[i].date = formatDateTag(picked[i].at);
    const pickedIdxSet = new Set(picked.map(x => x.recIdx));

    // 为前 16 条高粗排候选补充紧邻同场对话（±1 轮，以及前 10 条的 ±2 轮 <= 30 分钟内），
    // 使跨两三句的残缺答句与代词指代句也有机会进入精排池参与局部话题团簇回流
    const neighborRescueLimit = Math.min(16, picked.length);
    for (let i = 0; i < neighborRescueLimit; i++) {
      const c = picked[i];
      const deltas = i < 10 ? [-2, -1, 1, 2] : [-1, 1];
      for (const delta of deltas) {
        const ni = c.recIdx + delta;
        if (ni < 0 || ni >= this.records.length || pickedIdxSet.has(ni)) continue;
        const nr = this.records[ni];
        if (!nr || !nr.text) continue;
        const nat = Number(nr.at) || 0;
        if (beforeAt && nat >= beforeAt) continue;
        if (since && nat < since) continue;
        if (Math.abs(nat - c.at) > NEIGHBOR_MAX_GAP_MS) continue;
        pickedIdxSet.add(ni);
        const existing = bestByRec.get(ni);
        if (existing) {
          if (!existing.date) existing.date = formatDateTag(existing.at);
          picked.push(existing);
        } else {
          picked.push({
            recIdx: ni,
            id: nr.id,
            at: nat,
            date: formatDateTag(nat),
            role: nr.role === 'her' ? 'her' : 'user',
            who: nr.role === 'her' ? 'her' : 'user',
            text: String(nr.text).slice(0, 400),
            fullText: nr.text,
            S: nr.S != null ? Number(nr.S) : null,
            E: nr.E != null ? Number(nr.E) : null,
            valence: nr.valence != null ? Number(nr.valence) : null,
            trauma: !!nr.trauma,
            recalls: (opts.recallsMap && opts.recallsMap.get(nr.id)) || Number(nr.recalls) || 0,
            coarse: 0,
            bm25: 0,
            normBm25: 0,
            normChar: 0,
            coverage: 0,
            rescuedByNeighbor: true,
            rescueDist: Math.abs(delta)
          });
        }
      }
    }

    // 给每个候选挂上同场相邻句（prevText / nextText）供第二阶段上下句连带维使用
    for (let i = 0; i < picked.length; i++) {
      const c = picked[i];
      const pRec = c.recIdx > 0 ? this.records[c.recIdx - 1] : null;
      const nRec = c.recIdx + 1 < this.records.length ? this.records[c.recIdx + 1] : null;
      c.prevText = (pRec && pRec.text && Math.abs((Number(pRec.at) || 0) - c.at) <= NEIGHBOR_MAX_GAP_MS && (!since || (Number(pRec.at) || 0) >= since))
        ? String(pRec.text).slice(0, 260) : '';
      c.nextText = (nRec && nRec.text && Math.abs((Number(nRec.at) || 0) - c.at) <= NEIGHBOR_MAX_GAP_MS && (!beforeAt || (Number(nRec.at) || 0) < beforeAt))
        ? String(nRec.text).slice(0, 260) : '';
      // 粗粒度场次桶（按 2 小时切分近似同一场对话，用于多证据防扎堆维，绝不依赖外部 session_id 标签）
      c.sessionBucket = Math.floor(c.at / (2 * 3600 * 1000));
    }

    return {
      items: picked,
      stats: {
        N,
        avgdl,
        wordDf: (w) => { const p = this.wordPost.get(w); return p ? p.length / 2 : 0; }
      }
    };
  }
}

class Vault {
  constructor(file, opts) {
    opts = opts || {};
    this.file = file;
    this.metaFile = file + '.c.json';
    this.tombstoneFile = file + '.tombstones.json';
    this._idx = new VaultIndex();
    this._recalls = new Map();
    this._recallsLoaded = false;
    this._tombstones = new Map(); // P0-03: 逻辑收起/墓碑掩码（永不物理删 vault.jsonl，30 天可恢复）
    this._tombstonesLoaded = false;
    this._loaded = false;
    // Unified ShardedBlockStore cold-backing & sliding hot-window memory ceiling
    this._blockStore = null;
    this._hotWindowLimit = Math.max(20, Number(opts.hotWindowLimit) || 4000);
    this._hotKeepCount = Math.max(10, Math.min(this._hotWindowLimit, Number(opts.hotKeepCount) || 2000));
    this._hotWindowTrimmed = false;
    this._totalSeenCount = 0;
  }

  /**
   * Attaches a ShardedBlockStore as this Vault's cold SSD paging engine and enforces a bounded RAM hot window.
   */
  attachBlockStore(blockStore, opts) {
    opts = opts || {};
    this._blockStore = blockStore || null;
    if (opts.hotWindowLimit != null) this._hotWindowLimit = Math.max(20, Number(opts.hotWindowLimit));
    if (opts.hotKeepCount != null) this._hotKeepCount = Math.max(10, Math.min(this._hotWindowLimit, Number(opts.hotKeepCount)));
    if (this._blockStore && this._loaded && this._idx.records.length > this._hotWindowLimit) {
      this._enforceHotWindow();
    }
    return this;
  }

  _enforceHotWindow() {
    if (!this._blockStore) return 0;
    if (this._idx.records.length <= this._hotWindowLimit) return 0;
    const dropped = this._idx.trimToLatest(this._hotKeepCount);
    if (dropped > 0) this._hotWindowTrimmed = true;
    return dropped;
  }

  /**
   * Dynamically adjusts the RAM hot-window ceiling (called by Global DynamicMemoryGovernor).
   */
  setHotWindow(limit, keep) {
    this._hotWindowLimit = Math.max(20, Number(limit) || 4000);
    this._hotKeepCount = Math.max(10, Math.min(this._hotWindowLimit, Number(keep) || Math.floor(this._hotWindowLimit / 2)));
    return this._enforceHotWindow();
  }

  /**
   * Releases in-RAM VaultIndex for inactive modes (0 bytes held while idle; reloads cleanly on demand).
   */
  releaseIdleRam() {
    const freedRecs = this._idx.records.length;
    this._idx.reset();
    this._idx.fileSize = -1;
    this._idx.fileMtime = -1;
    this._idx.fileIno = -1;
    this._loaded = false;
    return freedRecs;
  }

  /**
   * Zero-copy O(1) record count without triggering full-file loading of inactive modes or array copies on 20s polling!
   */
  count() {
    if (this._loaded) return Math.max(this._totalSeenCount, this._idx.records.length);
    if (this._blockStore && typeof this._blockStore.stats === 'function') {
      const bsRecs = this._blockStore.stats().records || 0;
      if (bsRecs > 0) return bsRecs;
    }
    try {
      const st = fs.statSync(this.file);
      if (st.size <= 0) return 0;
      if (this._cachedCountSize === st.size && this._cachedCountMtime === st.mtimeMs) return this._cachedCountVal;
      // Stream-count newlines using ONE tiny 64 KB buffer (never reads 50 MB into a V8 string!)
      const fd = fs.openSync(this.file, 'r');
      const buf = Buffer.allocUnsafe(65536);
      let pos = 0, lines = 0;
      try {
        while (pos < st.size) {
          const n = fs.readSync(fd, buf, 0, Math.min(buf.length, st.size - pos), pos);
          if (n <= 0) break;
          for (let i = 0; i < n; i++) if (buf[i] === 0x0A) lines++;
          pos += n;
        }
      } finally { fs.closeSync(fd); }
      this._cachedCountSize = st.size;
      this._cachedCountMtime = st.mtimeMs;
      this._cachedCountVal = lines;
      return lines;
    } catch (_) { return 0; }
  }

  memoryStats() {
    this._syncIndex();
    return {
      hot_indexed_records: this._idx.records.length,
      total_seen_records: Math.max(this._totalSeenCount, this._idx.records.length),
      hot_window_limit: this._hotWindowLimit,
      hot_window_trimmed: this._hotWindowTrimmed,
      block_store_attached: Boolean(this._blockStore)
    };
  }

  _loadTombstones() {
    if (this._tombstonesLoaded) return;
    this._tombstonesLoaded = true;
    try {
      const raw = fs.readFileSync(this.tombstoneFile, 'utf8');
      const obj = JSON.parse(raw);
      if (obj && typeof obj === 'object') {
        for (const k of Object.keys(obj)) {
          if (obj[k]) this._tombstones.set(k, obj[k]);
        }
      }
    } catch (e) {}
  }

  _saveTombstones() {
    try {
      const obj = {};
      for (const [k, v] of this._tombstones.entries()) obj[k] = v;
      writeJsonAtomic(this.tombstoneFile, obj);
    } catch (e) {}
  }

  // M1 / P0-03：逻辑墓碑屏蔽（物理原话一字不删，仅从正常检索池隐藏，支持 untombstoneIds 恢复）
  tombstoneIds(ids, reason) {
    if (!Array.isArray(ids) || !ids.length) return 0;
    this._loadTombstones();
    let added = 0;
    const now = Date.now();
    const rsn = String(reason || 'retracted').slice(0, 120);
    for (let i = 0; i < ids.length; i++) {
      const id = String(ids[i] || '').trim();
      if (!id) continue;
      if (!this._tombstones.has(id)) added++;
      this._tombstones.set(id, { at: now, reason: rsn });
    }
    if (added > 0) this._saveTombstones();
    return added;
  }

  untombstoneIds(ids) {
    if (!Array.isArray(ids) || !ids.length) return 0;
    this._loadTombstones();
    let removed = 0;
    for (let i = 0; i < ids.length; i++) {
      const id = String(ids[i] || '').trim();
      if (id && this._tombstones.delete(id)) removed++;
    }
    if (removed > 0) this._saveTombstones();
    return removed;
  }

  isTombstoned(id) {
    if (!id) return false;
    this._loadTombstones();
    return this._tombstones.has(String(id));
  }

  tombstoneCount() {
    this._loadTombstones();
    return this._tombstones.size;
  }

  _loadRecalls() {
    if (this._recallsLoaded) return;
    this._recallsLoaded = true;
    try {
      const raw = fs.readFileSync(this.metaFile, 'utf8');
      const obj = JSON.parse(raw);
      if (obj && typeof obj === 'object') {
        for (const k of Object.keys(obj)) {
          const v = Number(obj[k]);
          if (v > 0) this._recalls.set(k, v);
        }
      }
    } catch (e) {}
  }

  _saveRecalls() {
    try {
      const obj = {};
      for (const [k, v] of this._recalls.entries()) obj[k] = v;
      writeJsonAtomic(this.metaFile, obj);
    } catch (e) {}
  }

  // 巩固 C：记录被真正回忆到的原话次数（写极轻量侧车文件，绝不重写只追加的 vault.jsonl 原话日志）
  touchIds(ids) {
    if (!Array.isArray(ids) || !ids.length) return;
    this._loadRecalls();
    let changed = false;
    for (let i = 0; i < ids.length; i++) {
      const id = String(ids[i] || '');
      if (!id) continue;
      this._recalls.set(id, (this._recalls.get(id) || 0) + 1);
      changed = true;
    }
    if (changed) this._saveRecalls();
  }

  _syncIndex() {
    let st = null;
    try { st = fs.statSync(this.file); } catch (e) {
      if (e && e.code === 'ENOENT') {
        if (this._loaded && this._idx.records.length) { this._idx.reset(); }
        this._loaded = true;
        this._idx.fileSize = 0;
        this._idx.fileMtime = 0;
        this._idx.fileIno = 0;
      }
      // 瞬时 EBUSY/EPERM 锁冲突时保留现有内存索引且不更新 fileSize/mtime，下次再重试
      return;
    }
    const ino = Number(st.ino) || 0;
    if (this._loaded && st.size === this._idx.fileSize && st.mtimeMs === this._idx.fileMtime && ino === this._idx.fileIno) return;

    // 增量尾部读取：当同一文件只发生追加增长（st.size > fileSize 且 fileSize > 0）时，O(Δ) 仅读新增字节
    if (this._loaded && this._idx.fileSize > 0 && st.size > this._idx.fileSize && (!ino || ino === this._idx.fileIno)) {
      let fd = null;
      try {
        fd = fs.openSync(this.file, 'r');
        // 核验上次读取末尾确实以换行结束（若被外部重写/覆盖则退回全量重建）
        const prevTail = Buffer.alloc(1);
        const rPrev = fs.readSync(fd, prevTail, 0, 1, this._idx.fileSize - 1);
        if (rPrev === 1 && prevTail[0] === 0x0A) {
          const deltaLen = st.size - this._idx.fileSize;
          const deltaBuf = Buffer.alloc(deltaLen);
          let readTotal = 0;
          while (readTotal < deltaLen) {
            const n = fs.readSync(fd, deltaBuf, readTotal, deltaLen - readTotal, this._idx.fileSize + readTotal);
            if (n <= 0) break;
            readTotal += n;
          }
          const deltaText = deltaBuf.subarray(0, readTotal).toString('utf8');
          // 只消费完整以换行结束的新行，避免半截写入导致丢行
          const lastNl = deltaText.lastIndexOf('\n');
          if (lastNl >= 0) {
            const completePart = deltaText.slice(0, lastNl + 1);
            const lines = completePart.split('\n').filter(Boolean);
            for (let i = 0; i < lines.length; i++) {
              try {
                const rec = JSON.parse(lines[i]);
                if (rec) this._idx.indexRecord(rec);
              } catch (e) {}
            }
            const consumedBytes = Buffer.byteLength(completePart, 'utf8');
            this._idx.fileSize += consumedBytes;
            this._idx.fileMtime = st.mtimeMs;
            this._idx.fileIno = ino;
            this._totalSeenCount += lines.length;
            this._enforceHotWindow();
            return;
          }
          return;
        }
      } catch (e) {
        // 读失败：不破坏旧索引，不假装加载成功
        return;
      } finally {
        if (fd !== null) { try { fs.closeSync(fd); } catch (_) {} }
      }
    }

    // 大文件尾读快启动：当已挂接 ShardedBlockStore 且日志 > 1.5 MB 时，只从尾部按块读最后 hotKeepCount 条，
    // 彻底消除 50 MB 历史日志启动时 fs.readFileSync 造成的 250 MB 瞬时 V8 堆峰值！
    const TAIL_ONLY_BYTES = 1536 * 1024;
    if (this._blockStore && st.size > TAIL_ONLY_BYTES) {
      const tailRecs = this.tail(this._hotKeepCount, { includeTombstoned: true });
      const nextIdx = new VaultIndex();
      for (let i = 0; i < tailRecs.length; i++) nextIdx.indexRecord(tailRecs[i]);
      nextIdx.fileSize = st.size;
      nextIdx.fileMtime = st.mtimeMs;
      nextIdx.fileIno = ino;
      this._idx = nextIdx;
      const bsCount = (typeof this._blockStore.stats === 'function' ? (this._blockStore.stats().records || 0) : 0);
      this._totalSeenCount = Math.max(this._totalSeenCount, bsCount, tailRecs.length);
      this._hotWindowTrimmed = true;
      this._loaded = true;
      return;
    }

    // 小文件（<= 1.5 MB）全量原子重建：先读入临时 VaultIndex，成功后再整体切换（防读失败导致永久空库锁死）
    let raw = null;
    try {
      raw = fs.readFileSync(this.file, 'utf8');
    } catch (e) {
      return;
    }
    const nextIdx = new VaultIndex();
    const lines = raw.split('\n').filter(Boolean);
    for (let i = 0; i < lines.length; i++) {
      try {
        const rec = JSON.parse(lines[i]);
        if (rec) nextIdx.indexRecord(rec);
      } catch (e) { /* skip malformed line */ }
    }
    nextIdx.fileSize = st.size;
    nextIdx.fileMtime = st.mtimeMs;
    nextIdx.fileIno = ino;
    this._idx = nextIdx;
    this._totalSeenCount = Math.max(this._totalSeenCount, lines.length);
    this._loaded = true;
    if (this._blockStore && this._idx.records.length > this._hotWindowLimit) {
      this._enforceHotWindow();
    }
  }

  add(entry) {
    const rec = {
      id: entry.id || newId(),
      at: entry.at || Date.now(),
      role: entry.role === 'her' ? 'her' : 'user',
      text: String(entry.text || '').slice(0, 4000)
    };
    if (entry.kind) rec.kind = String(entry.kind);
    // Optional cognitive salience metadata (S / E / valence; verbatim text untouched, backward-compatible)
    if (entry.S != null && isFinite(Number(entry.S))) rec.S = Number(Number(entry.S).toFixed(3));
    if (entry.E != null && isFinite(Number(entry.E))) rec.E = Number(Number(entry.E).toFixed(3));
    if (entry.valence != null && isFinite(Number(entry.valence))) rec.valence = Number(Number(entry.valence).toFixed(3));
    if (entry.trauma) rec.trauma = true;
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    // 追加前检查是否被外部写入导致偏移漂移；若有漂移先同步再追加，绝不静默丢外部记录
    if (this._loaded) {
      try {
        const pre = fs.statSync(this.file);
        if (pre.size !== this._idx.fileSize) this._syncIndex();
      } catch (e) {}
    }
    appendJsonlSafe(this.file, rec);
    if (this._loaded) {
      this._idx.indexRecord(rec);
      this._totalSeenCount++;
      this._enforceHotWindow();
      try {
        const st = fs.statSync(this.file);
        this._idx.fileSize = st.size;
        this._idx.fileMtime = st.mtimeMs;
        this._idx.fileIno = Number(st.ino) || 0;
      } catch (e) {}
    }
    return rec;
  }

  addMany(entries) {
    if (!Array.isArray(entries) || !entries.length) return [];
    fs.mkdirSync(path.dirname(this.file), { recursive: true });
    if (this._loaded) {
      try {
        const pre = fs.statSync(this.file);
        if (pre.size !== this._idx.fileSize) this._syncIndex();
      } catch (e) {}
    }
    const recs = [];
    const lines = [];
    for (let i = 0; i < entries.length; i++) {
      const entry = entries[i] || {};
      const rec = {
        id: entry.id || newId(),
        at: entry.at || Date.now(),
        role: entry.role === 'her' ? 'her' : 'user',
        text: String(entry.text || '').slice(0, 4000)
      };
      if (entry.kind) rec.kind = String(entry.kind);
      if (entry.S != null && isFinite(Number(entry.S))) rec.S = Number(Number(entry.S).toFixed(3));
      if (entry.E != null && isFinite(Number(entry.E))) rec.E = Number(Number(entry.E).toFixed(3));
      if (entry.valence != null && isFinite(Number(entry.valence))) rec.valence = Number(Number(entry.valence).toFixed(3));
      if (entry.trauma) rec.trauma = true;
      recs.push(rec);
      lines.push(JSON.stringify(rec));
    }
    appendJsonlSafe(this.file, lines);
    if (this._loaded) {
      for (let i = 0; i < recs.length; i++) this._idx.indexRecord(recs[i]);
      this._totalSeenCount += recs.length;
      this._enforceHotWindow();
      try {
        const st = fs.statSync(this.file);
        this._idx.fileSize = st.size;
        this._idx.fileMtime = st.mtimeMs;
        this._idx.fileIno = Number(st.ino) || 0;
      } catch (e) {}
    }
    return recs;
  }

  all() {
    this._syncIndex();
    return this._idx.records.slice();
  }

  find(id, opts) {
    this._syncIndex();
    const includeTomb = Boolean(opts && opts.includeTombstoned);
    if (!includeTomb && this._tombstones && this._tombstones.has(String(id || ''))) return null;
    const idx = this._idx.idToIdx.get(id);
    if (idx != null) return this._idx.records[idx] || null;
    const inHot = this._idx.records.find(x => x.id === id);
    if (inHot) return inHot;
    // Cold-history seamless fallback to ShardedBlockStore when VaultIndex is hot-window bounded
    if (this._blockStore && typeof this._blockStore.findById === 'function') {
      const hit = this._blockStore.findById(id, opts);
      return hit ? hit.rec : null;
    }
    return null;
  }

  /**
   * 命中后「完整轮次恢复」+「相对时间绝对锚定」（零额外模型成本）：
   * 检索阶段仍用 400 字精准切块，但真正喂给大模型作答时，把被截断的长回复还原到更完整窗口
   * （以命中片断为中心向两侧展开至 maxChars），并顺手附上纯本地解析的相对时间绝对日期标签。
   */
  expandTurnContext(hit, opts) {
    opts = opts || {};
    this._syncIndex();
    if (!hit) return '';
    const maxChars = Math.max(180, Number(opts.maxChars) || 680);
    const rec = hit.id ? this.find(hit.id) : null;
    const fullText = String((rec && rec.text) || hit.text || '').trim();
    const segText = String(hit.text || '').trim();
    let body = fullText;
    if (fullText.length > maxChars) {
      // 以命中的 400 字切片为中心展开，保留其前后语境不拦腰截断
      const pos = segText ? fullText.indexOf(segText.slice(0, 60)) : -1;
      if (pos >= 0) {
        const pad = Math.floor((maxChars - Math.min(segText.length, maxChars)) / 2);
        const start = pad > 0 ? Math.max(0, pos - Math.max(80, pad)) : pos;
        body = (start > 0 ? '…' : '') + fullText.slice(start, start + maxChars) + (start + maxChars < fullText.length ? '…' : '');
      } else {
        body = fullText.slice(0, maxChars) + '…';
      }
    }
    const atMs = Number((rec && rec.at) || hit.at || 0);
    if (opts.annotateDates !== false && atMs > 0) {
      const rel = annotateRelativeDates(body, atMs);
      if (rel.suffix) body += rel.suffix;
    }
    return body;
  }

  /**
   * Kept 3.5 无损轮次对恢复（借鉴 p-0.io & LongMemEval 消融）：
   * 展开完整单条原话（默认可达 1,600 字符不拦腰截断助手长列表），并按需带出同场相邻上一句/下一句问答对。
   */
  expandTurnPair(hit, opts) {
    opts = opts || {};
    this._syncIndex();
    if (!hit) return '';
    const maxChars = Math.max(240, Number(opts.maxChars) || 1600);
    const includeNeighbor = opts.includeNeighbor !== false;
    const beforeAt = Number(opts.beforeAt) || 0;
    const since = Number(opts.since) || 0;
    const idx = (hit.id && this._idx.idToIdx.has(hit.id)) ? this._idx.idToIdx.get(hit.id) : null;
    const coldPair = (idx == null && hit.id && this._blockStore && typeof this._blockStore.findById === 'function')
      ? this._blockStore.findById(hit.id, { at: hit.at })
      : null;
    const rec = idx != null ? this._idx.records[idx] : (coldPair ? coldPair.rec : (hit.id ? this.find(hit.id) : null));
    const isAsstCenter = Boolean(rec && (rec.role === 'her' || rec.role === 'assistant'));
    const prevUserCap = Math.max(180, Number(opts.prevUserMaxChars) || 460);
    const nextAsstCap = Math.max(120, Number(opts.nextAssistantMaxChars) || 480);
    let coreBudget = includeNeighbor ? Math.floor(maxChars * 0.76) : maxChars;
    if (isAsstCenter && Number(opts.assistantBodyCap) > 0) {
      coreBudget = Math.min(coreBudget, Math.max(240, Number(opts.assistantBodyCap)));
    } else if (isAsstCenter && includeNeighbor) {
      // Reserve space so [Prev User] is never starved when Assistant reply is long
      coreBudget = Math.min(coreBudget, Math.max(260, maxChars - Math.min(prevUserCap, Math.floor(maxChars * 0.36)) - 24));
    }
    let body = this.expandTurnContext(hit, { maxChars: coreBudget, annotateDates: opts.annotateDates !== false });
    if (!includeNeighbor || !rec || (idx == null && !coldPair)) return body;

    const recs = this._idx.records;
    const prevRec = idx != null ? (idx > 0 ? recs[idx - 1] : null) : (coldPair ? coldPair.prevRec : null);
    const nextRec = idx != null ? (idx + 1 < recs.length ? recs[idx + 1] : null) : (coldPair ? coldPair.nextRec : null);
    const curAt = Number(rec.at) || 0;
    const sameSession = (other) => {
      if (!other || !other.text) return false;
      const oAt = Number(other.at) || 0;
      if (beforeAt && oAt >= beforeAt) return false;
      if (since && oAt < since) return false;
      if (curAt > 0 && oAt > 0) return Math.abs(oAt - curAt) <= NEIGHBOR_MAX_GAP_MS;
      return true;
    };
    const slack = Math.max(0, maxChars - body.length);
    if (slack < 100) return body;

    // Symmetric two-speaker dialogues (e.g., LoCoMo, symmetricPair=true): regardless of whether the speaker is stored as user or assistant,
    // 优先补齐相邻下一句答复（特别是当前句以问号结尾时），并在余量允许时同时带出上一句语境，杜绝问答腰斩！
    if (opts.symmetricPair) {
      const endsWithQ = /[?？]\s*(?:\[shared photo:[^\]]*\])?\s*$/i.test(String(rec.text || '').trim());
      let pTxt = '', nTxt = '';
      if (nextRec && nextRec.text && !this.isTombstoned(nextRec.id) && sameSession(nextRec)) {
        const rawN = String(nextRec.text).replace(/\s+/g, ' ').trim();
        const capN = Math.min(endsWithQ ? 420 : 320, Math.max(120, slack - 30));
        nTxt = rawN.length > capN ? (rawN.slice(0, capN) + '…') : rawN;
      }
      const remSlack = slack - (nTxt ? nTxt.length + 20 : 0);
      if (prevRec && remSlack >= 120 && prevRec.text && !this.isTombstoned(prevRec.id) && sameSession(prevRec)) {
        const rawP = String(prevRec.text).replace(/\s+/g, ' ').trim();
        const capP = Math.min(260, remSlack - 20);
        pTxt = rawP.length > capP ? (rawP.slice(0, capP) + '…') : rawP;
      }
      if (pTxt) body = `[Prev Turn]: ${pTxt}\n[Matched Turn]: ${body}`;
      if (nTxt) body = `${body}\n[Next Turn]: ${nTxt}`;
      return body;
    }

    // 非对称用户-AI长文对话：命中助手长回复时完整保留上一句用户提问（至 prevUserCap）；命中用户原话时附紧凑下一句助手预览（至 nextAsstCap）
    if (isAsstCenter && prevRec) {
      if (prevRec.role !== 'her' && prevRec.role !== 'assistant' && !this.isTombstoned(prevRec.id) && sameSession(prevRec)) {
        const rawP = String(prevRec.text).replace(/\s+/g, ' ').trim();
        const cap = Math.min(prevUserCap, slack - 20);
        const pTxt = rawP.length > cap ? (rawP.slice(0, cap) + '…') : rawP;
        if (pTxt) body = `[Prev User]: ${pTxt}\n[Matched Reply]: ${body}`;
      }
    } else if (!isAsstCenter && nextRec) {
      if ((nextRec.role === 'her' || nextRec.role === 'assistant') && !this.isTombstoned(nextRec.id) && sameSession(nextRec)) {
        const rawN = String(nextRec.text).replace(/\s+/g, ' ').trim();
        const cap = Math.min(nextAsstCap, slack - 20);
        const nTxt = rawN.length > cap ? (rawN.slice(0, cap) + '…') : rawN;
        if (nTxt) body = `${body}\n[Next Assistant]: ${nTxt}`;
      }
    }
    return body;
  }

  /**
   * Kept R1 / R1+ (M2, MemMachine-style Contextualized Neighborhood Expansion):
   * Expands a matched turn with its session-bounded [-radius, +radius] surrounding turns
   * so fragmented multi-turn replies preserve speaker flow, dates, and exact phrasing.
   */
  expandNeighborhoodWindow(hitOrId, opts) {
    opts = opts || {};
    this._syncIndex();
    const id = typeof hitOrId === 'string' ? hitOrId : (hitOrId && hitOrId.id);
    const radius = Math.max(1, Math.min(4, Number(opts.radius) || 2));
    const maxChars = Math.max(400, Number(opts.maxChars) || 1800);
    const beforeAt = Number(opts.beforeAt) || 0;
    const since = Number(opts.since) || 0;
    if (!id || !this._idx.idToIdx.has(id)) {
      return typeof hitOrId === 'object' && hitOrId ? String(hitOrId.text || '').slice(0, maxChars) : '';
    }
    const centerIdx = this._idx.idToIdx.get(id);
    const recs = this._idx.records;
    const center = recs[centerIdx];
    if (!center || this.isTombstoned(center.id)) return '';

    const curAt = Number(center.at) || 0;
    const curDate = formatDateTag(curAt);
    const sameSession = (other) => {
      if (!other || !other.text || this.isTombstoned(other.id)) return false;
      const oAt = Number(other.at) || 0;
      if (beforeAt && oAt >= beforeAt) return false;
      if (since && oAt < since) return false;
      if (curAt > 0 && oAt > 0) return Math.abs(oAt - curAt) <= NEIGHBOR_MAX_GAP_MS;
      return true;
    };

    const start = Math.max(0, centerIdx - radius);
    const end = Math.min(recs.length - 1, centerIdx + radius);
    const windowRecs = [];
    for (let i = start; i <= end; i++) {
      if (i === centerIdx || sameSession(recs[i])) {
        windowRecs.push({ idx: i, rec: recs[i], isCenter: i === centerIdx, dist: Math.abs(i - centerIdx) });
      }
    }

    // Center turn gets priority character budget; then immediate +1 / -1 before outer ±2..±4 neighbors
    const centerCap = Math.min(Math.floor(maxChars * 0.58), 1100);
    const neighborCap = Math.max(140, Math.floor((maxChars - centerCap) / Math.max(1, windowRecs.length - 1)));
    const priorityOrder = windowRecs.slice().sort((a, b) => {
      if (a.isCenter !== b.isCenter) return a.isCenter ? -1 : 1;
      if (a.dist !== b.dist) return a.dist - b.dist;
      // Prefer +delta (answer following question) over -delta at same distance
      return b.idx - a.idx;
    });

    const chosen = [];
    let used = 0;
    for (const item of priorityOrder) {
      const who = (item.rec.role === 'her' || item.rec.role === 'assistant') ? 'Assistant' : 'User';
      const cap = item.isCenter ? centerCap : neighborCap;
      let txt = String(item.rec.text || '').replace(/\s+/g, ' ').trim();
      if (txt.length > cap) txt = txt.slice(0, cap - 1) + '…';
      if (opts.annotateDates !== false && item.rec.at) {
        const rel = annotateRelativeDates(txt, item.rec.at);
        if (rel.suffix && txt.length + rel.suffix.length <= cap + 48) txt += rel.suffix;
      }
      const mark = item.isCenter ? '[MATCH] ' : '';
      const ln = `${mark}[${formatDateTag(item.rec.at) || curDate}] ${who}: ${txt}`;
      if (chosen.length > 0 && used + ln.length + 1 > maxChars && !item.isCenter) continue;
      chosen.push({ idx: item.idx, ln });
      used += ln.length + 1;
    }
    chosen.sort((a, b) => a.idx - b.idx);
    return chosen.map(x => x.ln).join('\n');
  }

  /**
   * Kept 3.5 整场对话无损通读（供 Agentic 侦探 `read_session` 工具调用）：
   * 支持按日期（YYYY-MM-DD / YYYY-MM）或按某条原话 id 定位并读取该场完整对话，严守 maxChars 预算。
   */
  readSessionByDate(target, opts) {
    opts = opts || {};
    this._syncIndex();
    const raw = String(target || '').trim();
    if (!raw) return { date: '', count: 0, total_in_session: 0, text: '', turns: [] };
    const beforeAt = Number(opts.beforeAt) || 0;
    const since = Number(opts.since) || 0;
    const maxChars = Math.max(400, Number(opts.maxChars) || 3200);
    const recs = this._idx.records;

    let targetDate = '';
    if (/^\d{4}-\d{2}(?:-\d{2})?$/.test(raw)) {
      targetDate = raw;
    } else if (this._idx.idToIdx.has(raw)) {
      const r = recs[this._idx.idToIdx.get(raw)];
      if (r && r.at) targetDate = formatDateTag(r.at);
    } else if (this._blockStore && typeof this._blockStore.findById === 'function') {
      const cold = this._blockStore.findById(raw);
      if (cold && cold.rec && cold.rec.at) targetDate = cold.rec.date || formatDateTag(cold.rec.at);
    }
    if (!targetDate) return { date: '', count: 0, total_in_session: 0, text: '', turns: [] };

    const matched = [];
    const candIdxs = [];
    if (targetDate.length === 10) {
      const arr = this._idx.dateToRecIdxs.get(targetDate);
      if (arr) for (let i = 0; i < arr.length; i++) candIdxs.push({ idx: arr[i], date: targetDate });
    } else if (targetDate.length === 7) {
      const monthKeys = Array.from(this._idx.dateToRecIdxs.keys()).filter(k => k.startsWith(targetDate)).sort();
      for (const dk of monthKeys) {
        const arr = this._idx.dateToRecIdxs.get(dk);
        if (arr) for (let i = 0; i < arr.length; i++) candIdxs.push({ idx: arr[i], date: dk });
      }
    }
    for (let i = 0; i < candIdxs.length; i++) {
      const item = candIdxs[i];
      const r = recs[item.idx];
      if (!r || !r.text || this.isTombstoned(r.id)) continue;
      const at = Number(r.at) || 0;
      if (beforeAt && at >= beforeAt) continue;
      if (since && at < since) continue;
      matched.push({ idx: item.idx, rec: r, date: item.date });
    }
    // Cold-history seamless fallback: when VaultIndex is hot-window bounded, pull cold turns for targetDate from ShardedBlockStore
    if (this._hotWindowTrimmed && this._blockStore && typeof this._blockStore.readSessionByDate === 'function') {
      const seenHot = new Set(matched.map(x => x.rec && x.rec.id).filter(Boolean));
      const coldTurns = this._blockStore.readSessionByDate(targetDate, { beforeAt, since, includeTombstoned: false });
      for (const cr of coldTurns) {
        if (!cr || !cr.id || seenHot.has(cr.id) || this.isTombstoned(cr.id)) continue;
        seenHot.add(cr.id);
        matched.push({ idx: -1, rec: cr, date: cr.date || formatDateTag(cr.at) || targetDate });
      }
      matched.sort((a, b) => (Number(a.rec.at) || 0) - (Number(b.rec.at) || 0));
    }
    if (!matched.length) return { date: targetDate, count: 0, total_in_session: 0, text: '', turns: [] };

    const fmtTurn = (m, perCap) => {
      const who = (m.rec.role === 'her' || m.rec.role === 'assistant') ? 'Assistant' : 'User';
      let txt = String(m.rec.text).replace(/\s+/g, ' ').trim();
      if (perCap && txt.length > perCap) txt = txt.slice(0, perCap) + '…';
      if (opts.annotateDates !== false && m.rec.at) {
        const rel = annotateRelativeDates(txt, m.rec.at);
        if (rel.suffix) txt += rel.suffix;
      }
      return `[${m.date}] ${who}: ${txt}`;
    };

    // 若整场能直接装进 maxChars，100% 无损全文返回（绝不截断助手长列表）！
    const fullLines = matched.map(m => fmtTurn(m, 0));
    const fullJoined = fullLines.join('\n');
    if (fullJoined.length <= maxChars) {
      return {
        date: targetDate,
        count: matched.length,
        total_in_session: matched.length,
        text: fullJoined,
        turns: matched.map(m => m.rec)
      };
    }

    // 超长场次：若有聚焦 query，按去重词元命中打分，并采用角色非对称配额（保用户原话不截断，限通用助手长文防挤占）
    const preferUser = opts.preferUserTurns === true;
    const qToks = opts.query ? new Set(tokenizeBilingual(opts.query)) : null;
    const hitCounts = matched.map((m) => {
      if (!qToks || !qToks.size) return 0;
      const uniqTurnToks = new Set(tokenizeBilingual(m.rec.text));
      let c = 0;
      for (const tk of uniqTurnToks) if (qToks.has(tk)) c++;
      return c;
    });
    const baseScores = matched.map((m, pos) => {
      const isAsst = (m.rec.role === 'her' || m.rec.role === 'assistant');
      let sc = (pos === 0 || pos === matched.length - 1) ? 1.5 : 0;
      if (qToks && qToks.size) sc += hitCounts[pos] * 2.0;
      else sc += 0.5;
      if (preferUser && !isAsst) sc += 1.2;
      return sc;
    });
    const scored = matched.map((m, pos) => {
      let sc = baseScores[pos];
      // 同场问答配对保全：用户高分轮带动下一句助手答复、助手高分轮带动上一句用户提问
      if (pos > 0 && baseScores[pos - 1] >= 2.0) sc += Math.min(2.2, baseScores[pos - 1] * 0.6);
      if (pos + 1 < matched.length && baseScores[pos + 1] >= 2.0) sc += Math.min(1.6, baseScores[pos + 1] * 0.45);
      return { m, pos, sc, hits: hitCounts[pos] };
    });
    scored.sort((a, b) => b.sc - a.sc || a.pos - b.pos);
    const chosen = [];
    const userPerCap = Math.min(1800, Math.floor(maxChars * 0.65));
    const asstPerCap = preferUser ? Math.min(360, Math.floor(maxChars * 0.28)) : userPerCap;
    let chars = 0;
    for (let i = 0; i < scored.length; i++) {
      const item = scored[i];
      const isAsst = (item.m.rec.role === 'her' || item.m.rec.role === 'assistant');
      const cap = (isAsst && preferUser && item.hits < 3) ? asstPerCap : userPerCap;
      const ln = fmtTurn(item.m, cap);
      if (chosen.length > 0 && chars + ln.length + 1 > maxChars) continue;
      chosen.push({ pos: item.pos, m: item.m, ln });
      chars += ln.length + 1;
    }
    chosen.sort((a, b) => a.pos - b.pos);
    return {
      date: targetDate,
      count: chosen.length,
      total_in_session: matched.length,
      text: chosen.map(x => x.ln).join('\n'),
      turns: chosen.map(x => x.m.rec)
    };
  }

  /**
   * 0 ms Asymmetric Role Verbosity Statistics (ARVB):
   * Automatically distinguishes verbose user-AI assistant corpora (avgAsst >= 550 chars & ratio >= 2.0x)
   * from symmetric two-human / peer / companion dialogues (ratio ~ 1.0x), with zero dataset hardcoding.
   */
  getRoleLengthStats() {
    this._syncIndex();
    const recs = this._idx.records || [];
    if (this._roleStatsCache && this._roleStatsCache.total === recs.length) {
      return this._roleStatsCache;
    }
    let uN = 0, uC = 0, aN = 0, aC = 0;
    for (let i = 0; i < recs.length; i++) {
      const r = recs[i];
      if (!r || !r.text) continue;
      const len = String(r.text).length;
      if (r.role === 'her' || r.role === 'assistant') { aN++; aC += len; }
      else { uN++; uC += len; }
    }
    const uAvg = uN > 0 ? (uC / uN) : 0;
    const aAvg = aN > 0 ? (aC / aN) : 0;
    const ratio = uAvg > 0 ? (aAvg / uAvg) : 0;
    const stats = {
      total: recs.length,
      userCount: uN,
      asstCount: aN,
      userAvgChars: Math.round(uAvg),
      asstAvgChars: Math.round(aAvg),
      asstToUserRatio: Number(ratio.toFixed(2)),
      isAsymmetricAssistant: Boolean(aN >= 8 && uN >= 8 && aAvg >= 550 && ratio >= 2.0)
    };
    this._roleStatsCache = stats;
    return stats;
  }

  // 第一阶段高速倒排取候选
  candidates(query, opts) {
    this._syncIndex();
    return this._idx.candidates(query, opts);
  }

  // 两级合体检索入口：
  // - 热窗未裁剪（小体量）时：VaultIndex 倒排粗排 -> memory.js 完整 11 维精排；
  // - 热窗已裁剪（大尺度 10k-1M 条且挂载 ShardedBlockStore）时：透明融合 BlockStore 全量微区块换页（内置同一套 11 维精排！）与热窗命中，内存严格封顶！
  search(query, opts) {
    opts = opts || {};
    this._syncIndex();
    this._loadRecalls();
    this._loadTombstones();
    const limit = Math.max(1, Number(opts.limit) || 6);
    const stage1 = this._idx.candidates(query, {
      beforeAt: opts.beforeAt,
      since: opts.since,
      topK: opts.coarseTopK || 80,
      recallsMap: this._recalls
    });
    const filteredItems = (opts.includeTombstoned || this._tombstones.size === 0)
      ? stage1.items
      : stage1.items.filter(it => it && !this._tombstones.has(String(it.id || '')));
    const M = require('./memory');
    const hotRanked = filteredItems.length
      ? M.rankVaultCandidates(filteredItems, {
          query: query,
          now: opts.now || Date.now(),
          stats: stage1.stats,
          emotionLevel: opts.emotionLevel,
          valence: opts.valence,
          relation: opts.relation
        }, opts)
      : [];
    if (!this._hotWindowTrimmed || !this._blockStore || typeof this._blockStore.query !== 'function' || opts.skipBlockStore) {
      return hotRanked;
    }
    // Cold-history seamless search via attached ShardedBlockStore (runs the exact same 11-dim ranker on paged blocks!)
    const bRes = this._blockStore.query(query, {
      limit: Math.max(limit, 8),
      since: opts.since || 0,
      beforeAt: opts.beforeAt || 0,
      nowMs: opts.now || Date.now(),
      ranker: 'full11',
      emotionLevel: opts.emotionLevel,
      valence: opts.valence,
      relation: opts.relation,
      dims: opts.dims,
      gravityWeight: opts.gravityWeight != null ? opts.gravityWeight : 0,
      reconsolidate: false
    });
    const merged = [];
    const seen = new Set();
    for (const h of hotRanked) {
      if (h && h.id && !seen.has(h.id)) { seen.add(h.id); merged.push(h); }
    }
    for (const bh of (bRes && bRes.hits) || []) {
      if (!bh || !bh.id || seen.has(bh.id)) continue;
      if (!opts.includeTombstoned && this._tombstones.has(String(bh.id))) continue;
      seen.add(bh.id);
      merged.push({
        id: bh.id,
        text: bh.text,
        at: bh.at,
        date: bh.date || formatDateTag(bh.at),
        who: (bh.role === 'assistant' || bh.role === 'her') ? 'her' : 'user',
        role: (bh.role === 'assistant' || bh.role === 'her') ? 'her' : 'user',
        S: bh.S,
        E: bh.E,
        valence: bh.valence,
        trauma: !!bh.trauma,
        score: (bh._r11 && bh._r11.score != null) ? bh._r11.score : Math.min(1, (bh.score || 0.3) / 3.0),
        _fromBlockStore: true
      });
    }
    merged.sort((a, b) => (b.score || 0) - (a.score || 0) || (b.at || 0) - (a.at || 0));
    return merged.slice(0, limit);
  }

  tail(n, opts) {
    const want = Math.max(1, Math.min(1000, Math.floor(Number(n) || 40)));
    const includeTomb = Boolean(opts && opts.includeTombstoned);
    this._loadTombstones();
    let fd = null;
    try {
      fd = fs.openSync(this.file, 'r');
      const size = fs.fstatSync(fd).size;
      if (size <= 0) return [];
      const CHUNK = 64 * 1024;
      let pos = size;
      let newlineCount = 0;
      const chunks = [];
      while (pos > 0 && newlineCount <= want + 1) {
        const len = Math.min(CHUNK, pos);
        pos -= len;
        const b = Buffer.alloc(len);
        let readTotal = 0;
        while (readTotal < len) {
          const r = fs.readSync(fd, b, readTotal, len - readTotal, pos + readTotal);
          if (r <= 0) break;
          readTotal += r;
        }
        const slice = readTotal === len ? b : b.subarray(0, readTotal);
        chunks.push(slice);
        for (let i = 0; i < slice.length; i++) if (slice[i] === 0x0A) newlineCount++;
      }
      // 合并原始 Buffer 后一次性 UTF-8 解码，彻底避免 3 字节中文字符跨 64KB 块边界被切裂成 \uFFFD
      const merged = Buffer.concat(chunks.reverse()).toString('utf8');
      let lines = merged.split('\n').filter(Boolean);
      if (pos > 0 && lines.length) lines = lines.slice(1);
      const recs = [];
      for (let i = lines.length - 1; i >= 0 && recs.length < want; i--) {
        try {
          const o = JSON.parse(lines[i]);
          if (o && (includeTomb || !this.isTombstoned(o.id))) recs.push(o);
        } catch (e) {}
      }
      return recs.reverse();
    } catch (e) {
      return [];
    } finally {
      if (fd !== null) { try { fs.closeSync(fd); } catch (e) {} }
    }
  }

  view(n) {
    const all = this.all();
    return { total: all.length, items: all.slice(-(n || 100)).reverse() };
  }
}

const MAX_LIMIT = 200;
const DEFAULT_LIMIT = 40;
function clampLimit(n) {
  const v = Number(n);
  if (!isFinite(v) || v <= 0) return DEFAULT_LIMIT;
  return Math.min(MAX_LIMIT, Math.floor(v));
}
function toView(recs) {
  return (recs || []).map(function (m) {
    return { id: m.id, at: m.at, role: m.role, text: m.text, kind: m.kind || null };
  });
}

module.exports = { Vault, VaultIndex, NEIGHBOR_MAX_GAP_MS, MAX_LIMIT, DEFAULT_LIMIT, clampLimit, toView };
