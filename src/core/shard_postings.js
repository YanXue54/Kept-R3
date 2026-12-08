'use strict';
/**
 * Kept R2 · M4 Disk-Paged Sparse-Fence Posting Index (Zero External Dependencies)
 *
 * Eliminates BOTH:
 *   1) Monolithic RAM Collapse (O(N) JS inverted index exploding to ~1 GB at 100k verbose turns)
 *   2) Cross-Turn Bloom Union Dilution (200-turn micro-block Bloom union letting scattered distractor
 *      words outscore genuine single-turn multi-term co-occurrence)
 *
 * Architecture (LSM-style Immutable Segments + RocksDB-style Sparse Fence Lexicon):
 *   - On SSD (`<baseDir>/postings/`):
 *       * `seg_<id>.post`   : Tight 8-byte binary posting entries [u32 blockIdx, u16 localIdx, u8 tf, u8 meta]
 *       * `seg_<id>.lex`    : Sorted UTF-8 lexicon blocks (64 terms/block: `term\tpostOff\tpostCount\n`)
 *       * `seg_<id>.fences` : Tiny sparse fence index (1 entry per 64 terms: `firstTerm\toff\tlen\n`)
 *       * `segments.json`   : Segment manifest & global corpus stats (totalDocs, totalWordLen)
 *   - In RAM:
 *       * ONLY the sparse fence arrays (~150-250 KB at 100,000 verbose turns, O(V/64) — NEVER O(N) postings!)
 *   - At Query Time:
 *       * Binary-search sparse fences in RAM (0.002 ms) -> fs.readSync ONLY the ~1 KB lexicon block per query token
 *         -> fs.readSync ONLY the exact binary posting slice per query token -> tight TypedArray Okapi BM25 scoring
 *         -> returns exact Top-K (blockIdx, localIdx) records + exact corpus-wide dfMap in ~3-8 ms!
 */
const fs = require('fs');
const path = require('path');
const { tokenizeBilingual, annotateRelativeDates } = require('./tokenize');
const { writeJsonAtomic } = require('./atomic_fs');

const FENCE_STRIDE = 64;
const ENTRY_BYTES = 8; // u32LE blockIdx + u16LE localIdx + u8 tf + u8 meta
const MAX_SEGMENTS_BEFORE_COMPACT = 8;

// Precomputed 128-entry log-quantized document length LUT (avoids Math.pow inside hot scoring loops)
const DL_LUT = new Float32Array(128);
for (let i = 0; i < 128; i++) {
  DL_LUT[i] = Math.max(1, Math.pow(2, i / 12) - 1);
}

function encodeMeta(isUser, wordLen) {
  const dlBucket = Math.min(127, Math.max(0, Math.round(Math.log2(1 + Math.max(0, wordLen)) * 12)));
  return ((dlBucket & 0x7F) << 1) | (isUser ? 1 : 0);
}

function binarySearchFence(fences, term) {
  let lo = 0;
  let hi = fences.length - 1;
  let ans = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const fTerm = fences[mid].t;
    if (fTerm <= term) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function extractRecordIndexTokens(rec) {
  const toks = tokenizeBilingual(String(rec.text || ''));
  if (rec.at) {
    const rel = annotateRelativeDates(rec.text, rec.at);
    if (rel && rel.dateTokens && rel.dateTokens.length) {
      for (let i = 0; i < rel.dateTokens.length; i++) toks.push(rel.dateTokens[i]);
    }
  }
  if (Array.isArray(rec.entities) && rec.entities.length) {
    for (let i = 0; i < rec.entities.length; i++) {
      const ek = String(rec.entities[i] || '').trim().toLowerCase();
      if (ek.length >= 2) toks.push(ek);
    }
  }
  return toks;
}

function loadFenceFile(fencePath) {
  if (!fs.existsSync(fencePath)) return [];
  const raw = fs.readFileSync(fencePath, 'utf8');
  const lines = raw.split('\n');
  const out = [];
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (!ln) continue;
    const p1 = ln.indexOf('\t');
    if (p1 < 0) continue;
    const p2 = ln.indexOf('\t', p1 + 1);
    if (p2 < 0) continue;
    out.push({
      t: ln.slice(0, p1),
      off: Number(ln.slice(p1 + 1, p2)),
      len: Number(ln.slice(p2 + 1))
    });
  }
  return out;
}

function writeSegmentFiles(dir, segId, sortedTerms, postingsMap) {
  fs.mkdirSync(dir, { recursive: true });
  const postFile = `seg_${segId}.post`;
  const lexFile = `seg_${segId}.lex`;
  const fenceFile = `seg_${segId}.fences`;
  const postPath = path.join(dir, postFile);
  const lexPath = path.join(dir, lexFile);
  const fencePath = path.join(dir, fenceFile);

  // Calculate exact posting bytes upfront for single clean write
  let totalEntries = 0;
  for (let i = 0; i < sortedTerms.length; i++) {
    totalEntries += (postingsMap.get(sortedTerms[i]).length >>> 2);
  }
  const postBuf = Buffer.allocUnsafe(totalEntries * ENTRY_BYTES);
  const lexChunks = [];
  const fences = [];
  const fenceLines = [];

  let postOff = 0;
  let lexOff = 0;
  let curLexLines = [];
  let curFirstTerm = '';

  const flushLexBlock = () => {
    if (!curLexLines.length) return;
    const blkBuf = Buffer.from(curLexLines.join('\n') + '\n', 'utf8');
    lexChunks.push(blkBuf);
    fences.push({ t: curFirstTerm, off: lexOff, len: blkBuf.length });
    fenceLines.push(`${curFirstTerm}\t${lexOff}\t${blkBuf.length}`);
    lexOff += blkBuf.length;
    curLexLines = [];
    curFirstTerm = '';
  };

  for (let i = 0; i < sortedTerms.length; i++) {
    const term = sortedTerms[i];
    const arr = postingsMap.get(term); // flat quads: [blockIdx, localIdx, tf, meta, ...]
    const count = arr.length >>> 2;
    const startPostOff = postOff;

    for (let j = 0; j < arr.length; j += 4) {
      postBuf.writeUInt32LE(arr[j] >>> 0, postOff);
      postBuf.writeUInt16LE(arr[j + 1] & 0xFFFF, postOff + 4);
      postBuf[postOff + 6] = Math.min(255, Math.max(1, arr[j + 2]));
      postBuf[postOff + 7] = arr[j + 3] & 0xFF;
      postOff += ENTRY_BYTES;
    }

    if (!curLexLines.length) curFirstTerm = term;
    curLexLines.push(`${term}\t${startPostOff}\t${count}`);
    if (curLexLines.length >= FENCE_STRIDE) flushLexBlock();
  }
  flushLexBlock();

  fs.writeFileSync(postPath, postBuf);
  const lexBuf = lexChunks.length ? Buffer.concat(lexChunks) : Buffer.alloc(0);
  fs.writeFileSync(lexPath, lexBuf);
  fs.writeFileSync(fencePath, fenceLines.length ? (fenceLines.join('\n') + '\n') : '', 'utf8');

  return {
    meta: {
      id: segId,
      postFile,
      lexFile,
      fenceFile,
      termCount: sortedTerms.length,
      entryCount: totalEntries,
      postBytes: postBuf.length,
      lexBytes: lexBuf.length,
      fenceCount: fences.length
    },
    fences
  };
}

class ShardedPostingIndex {
  constructor(dir) {
    this.dir = path.resolve(dir);
    this.manifestFile = path.join(this.dir, 'segments.json');
    this.nextSegId = 1;
    this.totalDocs = 0;
    this.totalWordLen = 0;
    this.segments = []; // [{ meta, fences, dir, blockIdxOffset }]
    this._overlays = []; // mounted read-only external segments
    this._overlayDocs = 0;
    this._overlayWordLen = 0;
    this._loaded = false;

    // Pending write buffer (flushed into immutable segment on flush() or threshold)
    this._pending = new Map(); // term -> [blockIdx, localIdx, tf, meta, ...]
    this._pendingDocs = 0;
    this._pendingWordLen = 0;
    this._pendingBlocks = 0;
  }

  _ensureLoaded() {
    if (this._loaded) return;
    this._loaded = true;
    try {
      if (!fs.existsSync(this.manifestFile)) return;
      const raw = JSON.parse(fs.readFileSync(this.manifestFile, 'utf8'));
      if (!raw || typeof raw !== 'object') return;
      this.nextSegId = Number(raw.nextSegId) || 1;
      this.totalDocs = Number(raw.totalDocs) || 0;
      this.totalWordLen = Number(raw.totalWordLen) || 0;
      if (Array.isArray(raw.segments)) {
        for (const m of raw.segments) {
          if (!m || !m.fenceFile) continue;
          const fences = loadFenceFile(path.join(this.dir, m.fenceFile));
          this.segments.push({ meta: m, fences, dir: this.dir, blockIdxOffset: 0 });
        }
      }
    } catch (_) {}
  }

  _saveManifest() {
    fs.mkdirSync(this.dir, { recursive: true });
    writeJsonAtomic(this.manifestFile, {
      schema: 'kept-r2-postings-v1',
      nextSegId: this.nextSegId,
      totalDocs: this.totalDocs,
      totalWordLen: this.totalWordLen,
      segments: this.segments.map(s => s.meta)
    });
  }

  segmentCount() {
    this._ensureLoaded();
    return this.segments.length + this._overlays.length;
  }

  /**
   * Indexes one sealed micro-block's records into the pending write buffer.
   * Auto-flushes every 80 blocks (~16,000 turns) so ingest RAM remains strictly bounded even at 1M records.
   */
  addSealedBlock(blockIdx, records) {
    this._ensureLoaded();
    if (!Array.isArray(records) || !records.length) return;
    for (let localIdx = 0; localIdx < records.length; localIdx++) {
      const rec = records[localIdx];
      if (!rec || !rec.text) continue;
      const toks = extractRecordIndexTokens(rec);
      const wordLen = toks.length;
      const isUser = !(rec.role === 'assistant' || rec.role === 'her');
      const meta = encodeMeta(isUser, wordLen);
      this._pendingDocs++;
      this._pendingWordLen += wordLen;

      if (!wordLen) continue;
      const tfMap = new Map();
      for (let i = 0; i < wordLen; i++) {
        const tk = toks[i];
        if (tk.length < 2 || tk.length > 48) continue;
        tfMap.set(tk, (tfMap.get(tk) || 0) + 1);
      }
      for (const [term, tf] of tfMap.entries()) {
        let arr = this._pending.get(term);
        if (!arr) { arr = []; this._pending.set(term, arr); }
        arr.push(blockIdx, localIdx, Math.min(255, tf), meta);
      }
    }
    this._pendingBlocks++;
    if (this._pendingBlocks >= 80) {
      this.flush();
    }
  }

  flush() {
    this._ensureLoaded();
    if (this._pendingDocs === 0 && this._pending.size === 0) return false;
    const sortedTerms = Array.from(this._pending.keys()).sort();
    const segId = this.nextSegId++;
    const built = writeSegmentFiles(this.dir, segId, sortedTerms, this._pending);
    this.segments.push({ meta: built.meta, fences: built.fences, dir: this.dir, blockIdxOffset: 0 });
    this.totalDocs += this._pendingDocs;
    this.totalWordLen += this._pendingWordLen;
    this._pending.clear();
    this._pendingDocs = 0;
    this._pendingWordLen = 0;
    this._pendingBlocks = 0;

    if (this.segments.length > MAX_SEGMENTS_BEFORE_COMPACT) {
      this.compact();
    } else {
      this._saveManifest();
    }
    return true;
  }

  /**
   * Merges all base segments into one clean sorted segment (keeps query segment fan-out O(1)).
   */
  compact() {
    this._ensureLoaded();
    if (this.segments.length <= 1) return false;
    const merged = new Map();
    const oldSegs = this.segments.slice();
    for (const seg of oldSegs) {
      const lexPath = path.join(seg.dir, seg.meta.lexFile);
      const postPath = path.join(seg.dir, seg.meta.postFile);
      if (!fs.existsSync(lexPath) || !fs.existsSync(postPath)) continue;
      const lexLines = fs.readFileSync(lexPath, 'utf8').split('\n');
      const postBuf = fs.readFileSync(postPath);
      for (let i = 0; i < lexLines.length; i++) {
        const ln = lexLines[i];
        if (!ln) continue;
        const p1 = ln.indexOf('\t');
        const p2 = ln.indexOf('\t', p1 + 1);
        if (p1 < 0 || p2 < 0) continue;
        const term = ln.slice(0, p1);
        const off = Number(ln.slice(p1 + 1, p2));
        const cnt = Number(ln.slice(p2 + 1));
        let arr = merged.get(term);
        if (!arr) { arr = []; merged.set(term, arr); }
        let p = off;
        for (let k = 0; k < cnt; k++) {
          arr.push(
            postBuf.readUInt32LE(p),
            postBuf.readUInt16LE(p + 4),
            postBuf[p + 6],
            postBuf[p + 7]
          );
          p += ENTRY_BYTES;
        }
      }
    }
    const sortedTerms = Array.from(merged.keys()).sort();
    const segId = this.nextSegId++;
    const built = writeSegmentFiles(this.dir, segId, sortedTerms, merged);
    this.segments = [{ meta: built.meta, fences: built.fences, dir: this.dir, blockIdxOffset: 0 }];
    this._saveManifest();
    // Clean up superseded segment files safely
    for (const seg of oldSegs) {
      for (const f of [seg.meta.postFile, seg.meta.lexFile, seg.meta.fenceFile]) {
        try { fs.unlinkSync(path.join(seg.dir, f)); } catch (_) {}
      }
    }
    return true;
  }

  /**
   * Mounts a read-only external ShardedPostingIndex (e.g. isolated per-question overlay or secondary archive)
   * with a blockIdx offset. Zero mutation to base segment files!
   */
  mountOverlay(otherIdx, blockIdxOffset) {
    this._ensureLoaded();
    if (!otherIdx) return null;
    otherIdx._ensureLoaded();
    const offset = Number(blockIdxOffset) || 0;
    const handle = {
      segs: otherIdx.segments.map(s => ({
        meta: s.meta,
        fences: s.fences,
        dir: s.dir,
        blockIdxOffset: offset
      })),
      totalDocs: otherIdx.totalDocs,
      totalWordLen: otherIdx.totalWordLen
    };
    for (const s of handle.segs) this._overlays.push(s);
    this._overlayDocs += handle.totalDocs;
    this._overlayWordLen += handle.totalWordLen;
    return handle;
  }

  unmountOverlay(handle) {
    if (!handle || !Array.isArray(handle.segs)) return;
    const set = new Set(handle.segs);
    this._overlays = this._overlays.filter(s => !set.has(s));
    this._overlayDocs = Math.max(0, this._overlayDocs - (handle.totalDocs || 0));
    this._overlayWordLen = Math.max(0, this._overlayWordLen - (handle.totalWordLen || 0));
  }

  /**
   * Exact Record-Level Disk-Paged Okapi BM25 + Coverage Search across ALL sealed blocks (100k-10M records):
   *   - Reads ONLY the ~1 KB lexicon block and binary posting slice for each query token!
   *   - Returns exact Top-K `{ blockIdx, localIdx, score, bm25, coverage, matchedTerms }` + exact corpus `dfMap`.
   */
  search(queryTokens, opts) {
    this._ensureLoaded();
    opts = opts || {};
    const qToks = Array.from(new Set((Array.isArray(queryTokens) ? queryTokens : []).filter(t => t && t.length >= 2)));
    const allSegs = this._overlays.length ? this.segments.concat(this._overlays) : this.segments;
    let N = this.totalDocs + this._overlayDocs;
    let totalW = this.totalWordLen + this._overlayWordLen;
    if (opts.extraDocs) N += Number(opts.extraDocs);
    if (opts.extraWordLen) totalW += Number(opts.extraWordLen);
    if (!qToks.length || !allSegs.length || N <= 0) {
      return { hits: [], dfMap: new Map(), N, avgdl: 20, diskReadBytes: 0, segmentsScanned: 0 };
    }

    const avgdl = Math.max(1, totalW / Math.max(1, N));
    const topK = Math.max(8, Number(opts.topK) || 64);
    const blockFilter = typeof opts.blockFilter === 'function' ? opts.blockFilter : null;
    const k1 = 1.5;
    const b = 0.75;

    // Open each segment's lex & post FDs for this query and guarantee close in finally (Windows-safe)
    const opened = [];
    let diskReadBytes = 0;
    try {
      for (let si = 0; si < allSegs.length; si++) {
        const seg = allSegs[si];
        if (!seg.fences || !seg.fences.length) continue;
        const lexFd = fs.openSync(path.join(seg.dir, seg.meta.lexFile), 'r');
        const postFd = fs.openSync(path.join(seg.dir, seg.meta.postFile), 'r');
        opened.push({ seg, lexFd, postFd });
      }
      if (!opened.length) {
        return { hits: [], dfMap: new Map(), N, avgdl, diskReadBytes: 0, segmentsScanned: 0 };
      }

      // Phase 1: Look up exact (postOff, postCount) in every segment's sparse fence lexicon
      const dfMap = new Map();
      const termLookups = []; // [{ term, totalDf, slices: [{ op, off, count }] }]
      let maxPossibleIdf = 0;

      for (let qi = 0; qi < qToks.length; qi++) {
        const term = qToks[qi];
        let totalDf = 0;
        const slices = [];
        for (let oi = 0; oi < opened.length; oi++) {
          const op = opened[oi];
          const fi = binarySearchFence(op.seg.fences, term);
          if (fi < 0) continue;
          const fence = op.seg.fences[fi];
          const lBuf = Buffer.allocUnsafe(fence.len);
          const nRead = fs.readSync(op.lexFd, lBuf, 0, fence.len, fence.off);
          diskReadBytes += nRead;
          const lines = lBuf.subarray(0, nRead).toString('utf8').split('\n');
          for (let li = 0; li < lines.length; li++) {
            const ln = lines[li];
            if (!ln) continue;
            const p1 = ln.indexOf('\t');
            if (p1 < 0) continue;
            const tStr = ln.slice(0, p1);
            if (tStr === term) {
              const p2 = ln.indexOf('\t', p1 + 1);
              if (p2 > p1) {
                const pOff = Number(ln.slice(p1 + 1, p2));
                const pCnt = Number(ln.slice(p2 + 1));
                if (pCnt > 0) {
                  totalDf += pCnt;
                  slices.push({ op, off: pOff, count: pCnt });
                }
              }
              break;
            }
            if (tStr > term) break;
          }
        }
        dfMap.set(term, totalDf);
        const idf = Math.log(1 + (N - totalDf + 0.5) / (totalDf + 0.5));
        maxPossibleIdf += idf;
        if (totalDf > 0) termLookups.push({ term, totalDf, idf, slices });
      }

      if (!termLookups.length) {
        return { hits: [], dfMap, N, avgdl, diskReadBytes, segmentsScanned: opened.length };
      }

      // Phase 2: Read ONLY the exact binary posting slices for query tokens and score records in a tight loop!
      const bm25Scores = new Map();
      const matchedCnt = new Map();

      for (let ti = 0; ti < termLookups.length; ti++) {
        const tl = termLookups[ti];
        const idf = tl.idf;
        for (let si = 0; si < tl.slices.length; si++) {
          const sl = tl.slices[si];
          const byteLen = sl.count * ENTRY_BYTES;
          const pBuf = Buffer.allocUnsafe(byteLen);
          let got = 0;
          while (got < byteLen) {
            const n = fs.readSync(sl.op.postFd, pBuf, got, byteLen - got, sl.off + got);
            if (n <= 0) break;
            got += n;
          }
          diskReadBytes += got;
          const blkOff = sl.op.seg.blockIdxOffset || 0;
          const entries = Math.floor(got / ENTRY_BYTES);

          for (let e = 0, p = 0; e < entries; e++, p += ENTRY_BYTES) {
            const blockIdx = pBuf.readUInt32LE(p) + blkOff;
            if (blockFilter && !blockFilter(blockIdx)) continue;
            const localIdx = pBuf.readUInt16LE(p + 4);
            const tf = pBuf[p + 6];
            const meta = pBuf[p + 7];
            const dl = DL_LUT[meta >>> 1];
            const sc = idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgdl))));
            const key = blockIdx * 65536 + localIdx;
            bm25Scores.set(key, (bm25Scores.get(key) || 0) + sc);
            matchedCnt.set(key, (matchedCnt.get(key) || 0) + 1);
          }
        }
      }

      if (!bm25Scores.size) {
        return { hits: [], dfMap, N, avgdl, diskReadBytes, segmentsScanned: opened.length };
      }

      const bm25Scale = Math.max(1.5, maxPossibleIdf * 1.45);
      const qLen = qToks.length;
      const scored = [];
      for (const [key, rawBm25] of bm25Scores.entries()) {
        const normBm25 = Math.min(1, rawBm25 / bm25Scale);
        const cov = (matchedCnt.get(key) || 0) / qLen;
        const score = 0.80 * normBm25 + 0.20 * cov;
        const localIdx = key & 0xFFFF;
        const blockIdx = (key - localIdx) / 65536;
        scored.push({ blockIdx, localIdx, score, bm25: rawBm25, normBm25, coverage: cov });
      }
      scored.sort((a, b2) => b2.score - a.score || b2.bm25 - a.bm25);
      return {
        hits: scored.slice(0, topK),
        dfMap,
        N,
        avgdl,
        diskReadBytes,
        segmentsScanned: opened.length
      };
    } finally {
      for (let i = 0; i < opened.length; i++) {
        try { fs.closeSync(opened[i].lexFd); } catch (_) {}
        try { fs.closeSync(opened[i].postFd); } catch (_) {}
      }
    }
  }

  stats() {
    this._ensureLoaded();
    let postBytes = 0, lexBytes = 0, fenceEntries = 0, terms = 0;
    for (const s of this.segments) {
      postBytes += s.meta.postBytes || 0;
      lexBytes += s.meta.lexBytes || 0;
      fenceEntries += s.fences.length;
      terms += s.meta.termCount || 0;
    }
    return {
      segments: this.segments.length,
      total_docs: this.totalDocs,
      total_terms: terms,
      fence_entries: fenceEntries,
      est_fence_ram_kb: Math.round((fenceEntries * 96) / 1024),
      post_disk_mb: Number((postBytes / 1048576).toFixed(2)),
      lex_disk_kb: Math.round(lexBytes / 1024)
    };
  }
}

module.exports = {
  ShardedPostingIndex,
  extractRecordIndexTokens
};
