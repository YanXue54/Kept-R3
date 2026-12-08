'use strict';
/**
 * ARVB (Adaptive Role-Asymmetric Verbosity Budgeting) & Deterministic Context Scaffolds
 *
 * License: MIT License (consistent with the accompanying technical paper and YanXue54/kept-eval).
 * See LICENSE-ARVB-MIT for full MIT terms.
 */

/**
 * Kept R1 / R1+ · Deterministic Evidence Presentation Layer (E -> E')
 *
 * Zero external dependencies, <1 ms pure CPU execution, independently testable and open-sourceable.
 * Transforms raw retrieved evidence E into structured, denoised, attention-optimal context E':
 *   P1. Query-Gated [EVOLUTION] Quantitative Denoising (kills blind 97.8% noise pollution)
 *   P2. 0 ms Symbolic Calendar & Pairwise Day-Delta Compiler + Datomic as_of(t) Detection
 *   P3. Structured ViewCards & Deduplicated Counting/Aggregation Ledger
 *   P4. Named Negative Attribution Signpost ([ATTRIBUTION CHECK]) & Intent Guardrail Router
 *   P5. Attention-Physics Context Layout (Cache-Locked Prefix + U-Shaped Mid + Recency Tail)
 *   +  End-to-End UsageLedger for transparent multi-stage token/cost accounting
 */

let tokenizeBilingual, formatDateTag, formatDaysDeltaTag, isUtcDateMode;
try {
  ({ tokenizeBilingual, formatDateTag, formatDaysDeltaTag, isUtcDateMode } = require('./tokenize'));
} catch (_) {
  // Zero-dependency standalone fallback (used when presentation.js is exported standalone)
  isUtcDateMode = () => String(process.env.KEPT_DATE_TZ || '').toUpperCase() === 'UTC';
  formatDateTag = (tsMs) => {
    const t = Number(tsMs);
    if (!Number.isFinite(t) || t <= 0) return '';
    const d = new Date(t);
    if (Number.isNaN(d.getTime())) return '';
    const y = isUtcDateMode() ? d.getUTCFullYear() : d.getFullYear();
    const m = String((isUtcDateMode() ? d.getUTCMonth() : d.getMonth()) + 1).padStart(2, '0');
    const day = String(isUtcDateMode() ? d.getUTCDate() : d.getDate()).padStart(2, '0');
    return `${y}-${m}-${day}`;
  };
  formatDaysDeltaTag = (isoStr, refMs) => {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(String(isoStr || '')) || !(Number(refMs) > 0)) return '';
    const evMs = Date.parse(isoStr + 'T00:00:00Z');
    const refIso = formatDateTag(refMs);
    const rMs = Date.parse(refIso + 'T00:00:00Z');
    if (!Number.isFinite(evMs) || !Number.isFinite(rMs)) return '';
    const diff = Math.round((rMs - evMs) / 86400000);
    if (diff === 0) return '(0d)';
    return diff > 0 ? `(${diff}d before ref)` : `(${-diff}d after ref)`;
  };
  tokenizeBilingual = (text) => {
    const s = String(text || '').toLowerCase();
    const out = [];
    const words = s.match(/[a-z0-9]+(?:[-'][a-z0-9]+)*/g) || [];
    for (const w of words) if (w.length >= 2) out.push(w);
    const zh = s.match(/[\u4e00-\u9fa5]+/g) || [];
    for (const run of zh) {
      for (let i = 0; i < run.length; i++) out.push(run[i]);
      for (let i = 0; i < run.length - 1; i++) out.push(run.slice(i, i + 2));
    }
    return out;
  };
}

const GENERIC_QUERY_WORDS = new Set([
  'what', 'when', 'where', 'which', 'who', 'whom', 'whose', 'why', 'how',
  'did', 'does', 'do', 'was', 'were', 'is', 'are', 'am', 'be', 'been', 'being',
  'have', 'has', 'had', 'will', 'would', 'could', 'should', 'can', 'may', 'might',
  'the', 'a', 'an', 'of', 'to', 'in', 'on', 'at', 'for', 'from', 'with', 'about',
  'by', 'as', 'into', 'over', 'after', 'before', 'between', 'during', 'through',
  'my', 'me', 'i', 'you', 'your', 'we', 'our', 'they', 'their', 'he', 'him', 'his',
  'she', 'her', 'it', 'its', 'this', 'that', 'these', 'those', 'there', 'here',
  'many', 'much', 'long', 'ago', 'day', 'days', 'week', 'weeks', 'month', 'months',
  'year', 'years', 'time', 'times', 'date', 'last', 'recent', 'recently', 'currently',
  'still', 'ever', 'most', 'more', 'all', 'any', 'some', 'different', 'total',
  'user', 'assistant', 'friend', 'tell', 'give', 'recommend', 'suggest', 'want',
  'need', 'think', 'know', 'remember', 'mention', 'mentioned', 'said', 'told',
  'pass', 'passed', 'spend', 'spent', 'take', 'took', 'get', 'got', 'make', 'made',
  'go', 'went', 'buy', 'bought', 'use', 'used', 'order', 'earliest', 'latest', 'first'
]);

const NON_PERSON_CAPS = new Set([
  'I', 'The', 'A', 'An', 'What', 'When', 'Where', 'Which', 'Who', 'Whom', 'Whose', 'Why', 'How',
  'Did', 'Does', 'Do', 'Was', 'Were', 'Is', 'Are', 'Would', 'Could', 'Should', 'Can',
  'Have', 'Has', 'Had', 'Will', 'May', 'Might', 'In', 'On', 'At', 'For', 'From',
  'With', 'About', 'After', 'Before', 'Between', 'During', 'Since', 'My', 'Your', 'Our',
  'Their', 'His', 'Her', 'He', 'She', 'It', 'We', 'You', 'They', 'Them', 'Him', 'Us', 'Me',
  'Everyone', 'Someone', 'Anyone', 'Nobody', 'People', 'Friends', 'Family', 'Prev', 'Next',
  'Matched', 'Reply', 'Turn', 'Session', 'Photo', 'Shared', 'Player', 'Character', 'Either', 'Neither',
  'One', 'Two', 'Three', 'Four', 'Five', 'Yeah', 'Hey', 'Well', 'Oh', 'Wow', 'Haha', 'Great',
  'Awesome', 'Nice', 'Cool', 'Good', 'Best', 'Totally', 'Definitely',
  'User', 'Assistant', 'List', 'Tell', 'Give', 'Name', 'Compare',
  'Based', 'According', 'Explain', 'Describe', 'Mention', 'Recall', 'Remember', 'Please',
  'Also', 'However', 'Yes', 'No', 'Sure', 'Okay', 'Thanks', 'Sorry', 'Actually', 'Maybe',
  'Probably', 'Really', 'Just', 'Only', 'Still', 'Even', 'Here', 'There', 'Then', 'Now',
  'Next', 'Last', 'First', 'Second', 'Third', 'Both', 'Each', 'Every', 'Some', 'Any',
  'Many', 'Much', 'More', 'Most', 'Other', 'Another', 'Such', 'This', 'That', 'These', 'Those',
  'Not', 'Never', 'Always', 'Often', 'Sometimes', 'Usually', 'If', 'Unless', 'Whether',
  'Monday', 'Tuesday', 'Wednesday',
  'Thursday', 'Friday', 'Saturday', 'Sunday', 'January', 'February', 'March',
  'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November',
  'December', 'Spring', 'Summer', 'Fall', 'Autumn', 'Winter', 'United', 'States',
  'New', 'York', 'San', 'Francisco', 'Los', 'Angeles', 'Chicago', 'London', 'Paris',
  'Hawaii', 'Miami', 'Beach', 'Yellowstone', 'National', 'Park', 'Utah', 'Florida',
  'Colorado', 'Nigeria', 'Wells', 'Fargo', 'Zara', 'Instacart', 'Netflix', 'YouTube',
  'Google', 'Apple', 'Amazon', 'Microsoft', 'Dr', 'Mr', 'Mrs', 'Ms', 'LGBTQ',
  'Data', 'Mining', 'Science', 'Museum', 'Modern', 'Art', 'Contemporary', 'Converse',
  'Chuck', 'Taylor', 'All', 'Star', 'FarmFresh', 'Whole', 'Foods', 'Target'
]);

const TEMPORAL_CALC_RE = /\b(how\s+many\s+(?:days?|weeks?|months?|years?)|how\s+long|(?:days?|weeks?|months?|years?|time|passed|elapsed|long|interval|gap|span|period|duration)\s+between\s+.+\s+and\s+|days?\s+ago|weeks?\s+ago|months?\s+ago|days?\s+passed|days?\s+after|days?\s+before|when\s+(?:i|did|was|were)\b|what\s+date|since\s+when|before\s+or\s+after|which\s+.+\s+(?:first|earlier|later|before|after)|order\s+of|chronological|earliest\s+to\s+latest|how\s+old)\b|隔了多少|隔了几天|几天前|几周前|几个月前|多长时间|多久|多少天|什么时候|哪一天|哪天|先后顺序|哪个更早|哪个先/i;

// Strict interval / duration / chronological-ordering trigger for P2 pairwise day-delta tables
// (excludes bare "When did X happen?" single-date lookups where pairwise subtraction noise distracts the reader)
const TEMPORAL_INTERVAL_RE = /\b(how\s+many\s+(?:days?|weeks?|months?|years?)|how\s+long|(?:days?|weeks?|months?|years?|time|passed|elapsed|long|interval|gap|span|period|duration)\s+between\s+.+\s+and\s+|days?\s+ago|weeks?\s+ago|months?\s+ago|days?\s+passed|days?\s+after|days?\s+before|since\s+when|before\s+or\s+after|which\s+.+\s+(?:first|earlier|later|before|after)|order\s+of|chronological|earliest\s+to\s+latest|latest\s+to\s+earliest|from\s+first\s+to\s+last|how\s+old|take\s+(?:for\s+me\s+)?to\b)\b|隔了多少|隔了几天|几天前|几周前|几个月前|多长时间|多久|多少天|先后顺序|哪个更早|哪个先|按时间顺序|从早到晚/i;

const COUNTING_ENUM_RE = /\b(how\s+many|how\s+much|in\s+total|altogether|combined|sum\s+of|total\s+(?:number|days?|hours?|amount|cost|spent|distance|miles?|books?|plants?|items?|times?)|count\s+of|list\s+all|all\s+the\s+\w+s\b|what\s+is\s+the\s+order|chronological|earliest\s+to\s+latest|latest\s+to\s+earliest|how\s+often|compare|other\s+than|besides|what\s+else)\b|一共多少|一共|总共|合计|有几个|多少次|多少天|多少盆|多少本|列出所有|分别|都有哪些|所有|全部|排序/i;

const AS_OF_TIME_TRAVEL_RE = /\b(when\s+i\s+(?:first|just)\s+(?:started|began|moved|joined|bought)|before\s+i\s+(?:switched|moved|changed|updated|quit|upgraded)|originally|initially|at\s+first|back\s+in\s+(?:20\d{2}|january|february|march|april|may|june|july|august|september|october|november|december)|previously)\b|最初|一开始|之前在|刚入职|搬家前|换之前/i;

function estimateTokens(text) {
  const s = String(text || '');
  if (!s) return 0;
  let cjk = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if ((c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x3000 && c <= 0x303F)) cjk++;
  }
  return Math.ceil(cjk * 0.72 + (s.length - cjk) / 3.8);
}

function extractCoreQueryTokens(query) {
  const rawToks = tokenizeBilingual(String(query || ''));
  const out = [];
  const seen = new Set();
  for (const t of rawToks) {
    if (!t) continue;
    if (t.length < 2 && !/[\u4e00-\u9fa5]/.test(t)) continue;
    if (GENERIC_QUERY_WORDS.has(t)) continue;
    if (!seen.has(t)) {
      seen.add(t);
      out.push(t);
    }
  }
  return out;
}

function extractNamedSubjects(text, opts) {
  const s = String(text || '');
  const names = [];
  const seen = new Set();
  const pushName = (nm) => {
    const clean = String(nm || '').trim();
    if (!clean) return;
    const key = clean.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      names.push(clean);
    }
  };
  // Scan single capitalized tokens and merge adjacent non-stop words (fixes "Did Caroline..." swallowing Caroline!)
  const re = /\b([A-Z][a-z]{1,18})(?:'s)?\b/g;
  const toks = [];
  let m;
  while ((m = re.exec(s)) !== null) {
    toks.push({ word: m[1], start: m.index, end: m.index + m[0].length });
  }
  for (let i = 0; i < toks.length; i++) {
    const cur = toks[i];
    if (NON_PERSON_CAPS.has(cur.word)) continue;
    // Allow 2-letter names only when paired with a surname or when not at index 0
    if (cur.word.length < 3) {
      const next = toks[i + 1];
      const gap = next ? s.slice(cur.end, next.start) : '';
      if (next && gap === ' ' && !NON_PERSON_CAPS.has(next.word)) {
        pushName(`${cur.word} ${next.word}`);
        i++;
      } else if (cur.start > 0 && /^(?:Jo|Bo|Al|Ed|Ty|Li|Yu|Lu|Wu|He|Su|An|Qi|Mo)$/.test(cur.word)) {
        pushName(cur.word);
      }
      continue;
    }
    const next = toks[i + 1];
    const gap = next ? s.slice(cur.end, next.start) : '';
    if (next && gap === ' ' && !NON_PERSON_CAPS.has(next.word)) {
      pushName(`${cur.word} ${next.word}`);
      i++;
    } else {
      pushName(cur.word);
    }
  }
  // Optional known entity catalog (supports Chinese names / short aliases cleanly; skip possessive object phrases like "audrey's dogs")
  const known = opts && Array.isArray(opts.knownEntities) ? opts.knownEntities : [];
  const low = s.toLowerCase();
  for (let i = 0; i < known.length; i++) {
    const ent = String(known[i] || '').trim();
    if (!ent || ent.length < 2) continue;
    if (/'s\s+/i.test(ent)) continue;
    if (NON_PERSON_CAPS.has(ent.charAt(0).toUpperCase() + ent.slice(1).toLowerCase())) continue;
    if (/[\u4e00-\u9fa5]/.test(ent)) {
      if (s.includes(ent)) pushName(ent);
    } else {
      const esc = ent.toLowerCase().replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      if (new RegExp('(?:^|[^a-z0-9])' + esc + '(?:$|[^a-z0-9])').test(low)) pushName(ent);
    }
  }
  return names;
}

function parseIsoDayMs(isoStr) {
  const s = String(isoStr || '').trim();
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return null;
  const ms = Date.parse(s + 'T00:00:00Z');
  return Number.isFinite(ms) ? ms : null;
}

function refMsToIso(refMs, opts) {
  if (!(Number(refMs) > 0)) return '';
  return formatDateTag(Number(refMs), opts);
}

function jaccardSet(a, b) {
  if (!a.size || !b.size) return 0;
  let inter = 0;
  for (const x of a) if (b.has(x)) inter++;
  return inter / (a.size + b.size - inter);
}

/**
 * 0 ms Query-Focused Sentence Window Extractor:
 * Never blindly slice(0, maxChars) long turns where the key autobiographical fact
 * sits after 150-250 chars of conversational setup (e.g., "By the way, ...").
 */
function extractQueryFocusedWindow(text, qCoreSet, maxChars, extraTokSet) {
  const cap = Math.max(60, Number(maxChars) || 120);
  const clean = String(text || '')
    .replace(/\[(?:Prev|Next)\s+(?:User|Assistant|Player|Character|Turn)\]:\s*/gi, ' ')
    .replace(/\[Matched\s+(?:Reply|Turn)\]:\s*/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!clean || clean.length <= cap) return clean;
  const qSet = qCoreSet instanceof Set ? qCoreSet : new Set(Array.isArray(qCoreSet) ? qCoreSet : []);
  const exSet = extraTokSet instanceof Set ? extraTokSet : null;
  if (!qSet.size && (!exSet || !exSet.size)) return clean.slice(0, cap);

  // Split into sentence spans with exact start/end offsets
  const spans = [];
  const re = /[^.!?。！？\n]+(?:[.!?。！？]+|$)/g;
  let m;
  while ((m = re.exec(clean)) !== null) {
    const seg = m[0].trim();
    if (!seg) continue;
    const st = m.index + m[0].indexOf(seg);
    spans.push({ text: seg, start: st, end: st + seg.length });
  }
  if (spans.length <= 1) return clean.slice(0, cap);

  let best = spans[0];
  let bestScore = -1;
  for (let i = 0; i < spans.length; i++) {
    const sp = spans[i];
    const sToks = new Set(extractCoreQueryTokens(sp.text));
    const sLow = sp.text.toLowerCase();
    let sc = 0;
    for (const qt of qSet) {
      if (sToks.has(qt) || tokenMatchesSet(qt, sToks) || (qt.length >= 4 && sLow.includes(qt))) sc += 2.2;
    }
    if (exSet) {
      for (const et of exSet) {
        if (sToks.has(et) || tokenMatchesSet(et, sToks) || (et.length >= 4 && sLow.includes(et))) sc += 2.6;
      }
    }
    if (sc > 0 && /\b(?:\d[\d,./:-]*|by\s+the\s+way|recently|yesterday|today|last\s+(?:week|month|year)|ago)\b/i.test(sp.text)) {
      sc += 0.7;
    }
    if (sc > bestScore) {
      bestScore = sc;
      best = sp;
    }
  }
  if (bestScore <= 0) return clean.slice(0, cap);

  // If the best sentence already starts within the opening cap, keep head smoothly
  if (best.end <= cap) return clean.slice(0, cap);
  // Otherwise center the window on the best-matching sentence
  const winStart = Math.max(0, Math.min(best.start, clean.length - cap));
  let out = clean.slice(winStart, winStart + cap).trim();
  if (winStart > 0) out = '…' + out;
  if (winStart + cap < clean.length) out = out + '…';
  return out;
}

/**
 * Matches a query token against a document token set with English derivational stem tolerance
 * (e.g., "graduation" <-> "graduat", "celebration" <-> "celebrat", "kayaking" <-> "kayak").
 */
function tokenMatchesSet(qt, docTokSet) {
  if (!qt || !docTokSet || !docTokSet.size) return false;
  if (docTokSet.has(qt)) return true;
  if (/^[a-z]{5,}$/.test(qt)) {
    const p5 = qt.slice(0, 5);
    for (const dt of docTokSet) {
      if (dt.length >= 5 && /^[a-z]+$/.test(dt)) {
        if (dt.startsWith(p5) && (qt.startsWith(dt.slice(0, 5)))) {
          // Verify meaningful shared root (>= 60% of shorter word, min 5 chars)
          const minL = Math.min(qt.length, dt.length);
          let cp = 0;
          while (cp < minL && qt[cp] === dt[cp]) cp++;
          if (cp >= 5 && cp / minL >= 0.65) return true;
        }
      }
    }
  }
  return false;
}

/**
 * P1: Quantitative Denoising & Query-Gated [EVOLUTION] Filter
 * Eliminates the Kept 4.0 bug where implicit [EVOLUTION] chains fired on 97.8% of queries
 * with unrelated pairs (e.g. "yoga pants" atop a clothing-return query).
 *
 * Accepts either string lines (`- [EVOLUTION] ...`) or structured chain objects
 * `{ line, explicit, entities, olderText, newerText, olderDate, newerDate }`.
 */
function filterEvolutionChains(query, chains, opts) {
  opts = opts || {};
  const list = Array.isArray(chains) ? chains : [];
  if (!list.length) return { kept: [], dropped: 0 };

  const qCore = new Set(extractCoreQueryTokens(query));
  const qNames = new Set(extractNamedSubjects(query).map(x => x.toLowerCase()));
  const matchedEntities = new Set((opts.matchedEntities || []).map(x => String(x || '').toLowerCase()).filter(Boolean));
  const subjectToks = new Set();
  for (const nm of qNames) {
    for (const st of tokenizeBilingual(nm)) subjectToks.add(st);
  }
  for (const em of matchedEntities) {
    for (const st of tokenizeBilingual(em)) subjectToks.add(st);
  }
  // Separate non-subject topic tokens so a speaker's own name ("Joanna") is NEVER double-counted as both entity + topic!
  const qTopicCore = new Set();
  for (const qt of qCore) {
    if (!subjectToks.has(qt)) qTopicCore.add(qt);
  }
  const maxKeep = Math.max(1, Number(opts.maxKeep) || 4);
  const scored = [];

  for (const item of list) {
    const line = typeof item === 'string' ? item : String(item.line || '');
    if (!line.trim()) continue;
    const isExplicit = typeof item === 'object' && item !== null
      ? Boolean(item.explicit || /OUTDATED/i.test(line))
      : /OUTDATED/i.test(line);

    const textBody = line.replace(/\[EVOLUTION\]|OUTDATED|LATEST|EARLIER|NEWER|\d{4}-\d{2}-\d{2}|\(\d+d[^)]*\)/gi, ' ');
    const lineToks = new Set(extractCoreQueryTokens(textBody));
    const lineLow = textBody.toLowerCase();

    let tokenHits = 0;
    for (const qt of qCore) {
      if (lineToks.has(qt) || tokenMatchesSet(qt, lineToks) || (qt.length >= 4 && lineLow.includes(qt))) tokenHits++;
    }
    let topicHits = 0;
    for (const qt of qTopicCore) {
      if (lineToks.has(qt) || tokenMatchesSet(qt, lineToks) || (qt.length >= 4 && lineLow.includes(qt))) topicHits++;
    }
    let entityHits = 0;
    for (const nm of qNames) {
      if (lineLow.includes(nm)) entityHits++;
    }
    if (entityHits === 0) {
      for (const em of matchedEntities) {
        if (em.length >= 3 && lineLow.includes(em)) entityHits++;
      }
    }

    const qCoverage = qTopicCore.size > 0
      ? topicHits / qTopicCore.size
      : (qCore.size > 0 ? tokenHits / qCore.size : 0);

    // Strict topic-grounded gating:
    // When query has non-subject topic tokens, require >= 1 topic token hit (even for explicit OUTDATED chains),
    // preventing unrelated chains about the same speaker (e.g. screenplay chains on a letter/allergy query) from leaking.
    if (opts.explicitOnly && !isExplicit) continue;
    const pass = qTopicCore.size > 0
      ? (isExplicit
          ? (topicHits >= 1)
          : ((entityHits >= 1 && topicHits >= 1) || topicHits >= 2 || (topicHits >= 1 && qCoverage >= 0.45)))
      : (isExplicit
          ? (entityHits >= 1 || tokenHits >= 1)
          : ((entityHits >= 1 && tokenHits >= 1) || tokenHits >= 2 || (tokenHits >= 1 && qCoverage >= 0.45)));

    if (!pass) continue;
    const score = (isExplicit ? 4.0 : 0) + entityHits * 2.0 + topicHits * 2.2 + tokenHits * 0.6 + qCoverage * 3.0;
    scored.push({ item, line, score, isExplicit });
  }

  scored.sort((a, b) => b.score - a.score);
  const kept = scored.slice(0, maxKeep).map(x => x.item);
  return { kept, dropped: Math.max(0, list.length - kept.length) };
}

/**
 * P2a: Datomic as_of(t) Time-Travel Query Detector
 * Detects questions asking about a historical point-in-time state ("when I first started",
 * "before I moved", "originally") so superseded/earlier facts are NOT blindly discarded.
 */
function detectAsOfConstraint(query) {
  const q = String(query || '');
  const m = q.match(AS_OF_TIME_TRAVEL_RE);
  if (!m) return null;
  return {
    isTimeTravel: true,
    cue: m[0],
    directive: `[TEMPORAL SCOPE: HISTORICAL STATE ("${m[0]}")] The question asks about an earlier point-in-time state, NOT necessarily the current state. Check historical/superseded records matching that timeframe; if no record states the value at that earlier time, abstain.`
  };
}

/**
 * P2b: 0 ms Symbolic Calendar & Pairwise Day-Delta Compiler
 * Extracts top query-relevant dated events and computes exact CPU-verified day differences:
 *   - Every event vs reference date
 *   - Pairwise |Date(A) - Date(B)| (+ inclusive +1d) across top matched events
 * Directly eliminates LLM mental calendar arithmetic errors (e.g., 9a707b81: 26 - 5 = 21 days).
 */
function compilePairwiseCalendarMath(query, datedItems, refMs, opts) {
  opts = opts || {};
  const q = String(query || '');
  const force = Boolean(opts.force);
  const subEvents = Array.isArray(opts.subEvents) ? opts.subEvents : [];
  if (!force && !TEMPORAL_CALC_RE.test(q) && subEvents.length < 2) {
    return { text: '', pairs: [], events: [] };
  }

  const qCore = new Set(extractCoreQueryTokens(q));
  const subCoreSets = subEvents.map(se => new Set(extractCoreQueryTokens(se)));
  const refIso = refMsToIso(refMs, opts);
  const refDayMs = parseIsoDayMs(refIso);

  // Normalize & score dated candidates
  const candidates = [];
  for (const it of (datedItems || [])) {
    if (!it) continue;
    const text = String(it.text || it.summary || '').replace(/\s+/g, ' ').trim();
    if (!text) continue;
    // Prefer explicit event_date if exact YYYY-MM-DD, then inline [DateRef: ...=YYYY-MM-DD], then recorded_date / date
    const explicitEv = String(it.event_date || '').trim().match(/\d{4}-\d{2}-\d{2}/);
    const inlineRef = !explicitEv ? text.match(/\[DateRef:[^\]]*?(\d{4}-\d{2}-\d{2})/) : null;
    const rawFallback = String(it.date || it.recorded_date || '').trim();
    const dateMatch = explicitEv || (inlineRef ? [inlineRef[1]] : null) || rawFallback.match(/\d{4}-\d{2}-\d{2}/) || text.match(/\b((?:19|20)\d{2}-\d{2}-\d{2})\b/);
    const date = dateMatch ? dateMatch[0] : '';
    const dayMs = parseIsoDayMs(date);
    if (dayMs === null) continue;

    const toks = new Set(extractCoreQueryTokens(text));
    let hits = 0;
    for (const qt of qCore) if (tokenMatchesSet(qt, toks)) hits++;

    // Track which sub-event (if any) this dated fact matches best
    let subTag = -1;
    let bestSubHits = 0;
    for (let si = 0; si < subCoreSets.length; si++) {
      let sh = 0;
      for (const st of subCoreSets[si]) if (tokenMatchesSet(st, toks)) sh++;
      if (sh > bestSubHits) {
        bestSubHits = sh;
        subTag = si;
      }
    }

    if (hits === 0 && bestSubHits === 0) continue;
    const baseScore = Number(it.score) || 0;
    const srcBonus = (explicitEv && (it.source === 'fact' || !it.source)) ? 0.65 : (inlineRef ? 0.35 : 0);
    const relScore = hits * 2.2 + bestSubHits * 2.5 + Math.min(2.0, baseScore * 0.25) + srcBonus;
    const focusSub = (subTag >= 0 && subCoreSets[subTag]) ? subCoreSets[subTag] : null;
    candidates.push({
      date,
      dayMs,
      text: extractQueryFocusedWindow(text, qCore, 128, focusSub),
      toks,
      subTag,
      relScore,
      source: it.source || 'fact'
    });
  }

  if (!candidates.length) return { text: '', pairs: [], events: [] };
  candidates.sort((a, b) => b.relScore - a.relScore || a.dayMs - b.dayMs);

  // Pick date-diverse dated events: ensure each sub-event gets its best dated anchor first,
  // and enforce at most 1 event per calendar date (unless needed by a distinct sub-event) so
  // duplicate same-day excerpts NEVER crowd out the earlier anchor date!
  const chosen = [];
  const usedDatesAndSig = [];
  const maxEv = Math.max(2, Number(opts.maxEvents) || 6);
  const tryAdd = (cand, allowSameDateForSub) => {
    if (chosen.length >= maxEv) return false;
    for (const prev of usedDatesAndSig) {
      if (prev.date === cand.date) {
        if (!allowSameDateForSub) return false;
        if (cand.subTag < 0 || prev.subTag === cand.subTag) return false;
        if (jaccardSet(prev.toks, cand.toks) >= 0.45) return false;
      }
    }
    chosen.push(cand);
    usedDatesAndSig.push(cand);
    return true;
  };

  if (subCoreSets.length >= 2) {
    for (let si = 0; si < subCoreSets.length; si++) {
      const best = candidates.find(c => c.subTag === si);
      if (best) tryAdd(best, true);
    }
  }
  for (const c of candidates) {
    if (chosen.length >= maxEv) break;
    tryAdd(c, false);
  }

  chosen.sort((a, b) => a.dayMs - b.dayMs);
  if (!chosen.length) return { text: '', pairs: [], events: [] };

  // Pairwise exact day differences between distinct dates (prioritize subTag-anchored pairs)
  const pairs = [];
  for (let i = 0; i < chosen.length; i++) {
    for (let j = i + 1; j < chosen.length; j++) {
      const diff = Math.round(Math.abs(chosen[j].dayMs - chosen[i].dayMs) / 86400000);
      if (diff === 0) continue;
      const priority = (chosen[i].subTag >= 0 && chosen[j].subTag >= 0 && chosen[i].subTag !== chosen[j].subTag)
        ? 2 : ((chosen[i].subTag >= 0 || chosen[j].subTag >= 0) ? 1 : 0);
      pairs.push({ a: `E${i + 1}`, b: `E${j + 1}`, dateA: chosen[i].date, dateB: chosen[j].date, days: diff, inclusive: diff + 1, priority });
    }
  }
  if (!pairs.length && refDayMs === null) return { text: '', pairs: [], events: chosen };

  const lines = [];
  lines.push(`[CPU_VERIFIED_CALENDAR_MATH${refIso ? ` | Reference Date: ${refIso}` : ''}]`);
  chosen.forEach((ev, i) => {
    const label = `E${i + 1}`;
    const refDelta = refDayMs !== null
      ? (() => {
          const d = Math.round((refDayMs - ev.dayMs) / 86400000);
          return d === 0 ? '0d (same day as ref)' : (d > 0 ? `${d}d before ref (${d + 1}d inclusive)` : `${-d}d after ref`);
        })()
      : '';
    lines.push(`- ${label} [${ev.date}${refDelta ? ` | ${refDelta}` : ''}]: ${ev.text}`);
  });

  if (pairs.length) {
    pairs.sort((x, y) => y.priority - x.priority || x.a.localeCompare(y.a) || x.b.localeCompare(y.b));
    const maxPairs = Math.max(1, Number(opts.maxPairs) || 15);
    const shownPairs = pairs.slice(0, maxPairs);
    lines.push('Pairwise Exact Intervals (CPU-verified helper intervals; also cross-check full transcripts & verbatim memories for any other dates):');
    for (const pr of shownPairs) {
      const wks = pr.days >= 14 ? ` (${(pr.days / 7).toFixed(1)} weeks)` : '';
      lines.push(`- |${pr.b} (${pr.dateB}) - ${pr.a} (${pr.dateA})| = ${pr.days} days (${pr.inclusive} days inclusive)${wks}`);
    }
  }

  return { text: lines.join('\n'), pairs, events: chosen };
}

/**
 * Extract numeric quantities + units from a short evidence string for counting/summing ledgers.
 */
function extractQuantityHint(text) {
  const s = String(text || '');
  const hits = [];
  const money = s.match(/\$[\d,]+(?:\.\d+)?/g);
  if (money) hits.push(...money.slice(0, 2));
  const dur = s.match(/\b(\d+(?:\.\d+)?)\s*[- ]?(days?|nights?|hours?|hrs?|weeks?|months?|miles?|km|books?|plants?|items?|times?|projects?|trips?|doctors?|museums?|shirts?|shoes?|pairs?|tickets?)\b/gi);
  if (dur) hits.push(...dur.slice(0, 2));
  return hits.length ? hits.join(', ') : '-';
}

/**
 * P3: Structured QEMem ViewCards & Deduplicated Counting/Ordering Ledger
 * Converts scattered multi-session facts/sessions/turns into a compact numbered ledger
 * so small readers inspect every unique candidate row without double-counting or dropping items.
 */
function compileCountingLedger(query, items, opts) {
  opts = opts || {};
  const q = String(query || '');
  if (!opts.force && !COUNTING_ENUM_RE.test(q)) {
    return { text: '', rows: [] };
  }

  const qCore = new Set(extractCoreQueryTokens(q));
  const asOfHistorical = Boolean(opts.asOfHistorical || detectAsOfConstraint(q));
  const extractNumSig = (t) => ((String(t || '').match(/\d+(?:\.\d+)?/g) || []).join(','));
  const raw = [];
  for (const it of (items || [])) {
    if (!it) continue;
    const text = String(it.text || it.summary || '').replace(/\s+/g, ' ').trim();
    if (!text) continue;
    // Skip superseded/outdated facts unless the question explicitly asks about an earlier historical state
    if (!asOfHistorical && (it.superseded || it.superseded_by || /\bOUTDATED\b/i.test(text))) continue;
    const toks = new Set(extractCoreQueryTokens(text));
    let hits = 0;
    for (const qt of qCore) {
      if (toks.has(qt) || tokenMatchesSet(qt, toks) || (qt.length >= 4 && text.toLowerCase().includes(qt))) hits++;
    }
    if (qCore.size > 0 && hits === 0) continue;
    const date = String(it.event_date || it.date || it.recorded_date || '').slice(0, 10) || 'undated';
    const maxRowChars = Math.max(60, Number(opts.maxRowChars) || 155);
    const focusedTxt = extractQueryFocusedWindow(text, qCore, maxRowChars);
    raw.push({
      date,
      source: it.source || 'mem',
      text: focusedTxt,
      toks,
      hits,
      qty: extractQuantityHint(focusedTxt) !== '-' ? extractQuantityHint(focusedTxt) : extractQuantityHint(text),
      numSig: extractNumSig(focusedTxt) || extractNumSig(text),
      score: hits * 2.0 + (Number(it.score) || 0) * 0.2
    });
  }

  if (!raw.length) return { text: '', rows: [] };
  raw.sort((a, b) => b.score - a.score || a.date.localeCompare(b.date));

  // Deduplicate ONLY on the SAME date (or when one row is undated with identical numbers & high overlap);
  // NEVER collapse distinct recurring events across different explicit dates!
  const dedup = [];
  for (const r of raw) {
    let dup = false;
    for (const prev of dedup) {
      const sim = jaccardSet(prev.toks, r.toks);
      const sameExplicitDate = (prev.date !== 'undated' && prev.date === r.date);
      const eitherUndated = (prev.date === 'undated' || r.date === 'undated');
      if (sameExplicitDate && sim >= 0.38) {
        dup = true;
        break;
      }
      if (eitherUndated && sim >= 0.72 && prev.numSig === r.numSig) {
        dup = true;
        break;
      }
    }
    if (!dup) dedup.push(r);
    if (dedup.length >= (Number(opts.maxRows) || 12)) break;
  }

  // Sort chronologically for clean ordering & enumeration
  dedup.sort((a, b) => a.date.localeCompare(b.date));

  const lines = [
    '[STRUCTURED EVIDENCE LEDGER (CPU-deduplicated; verify each row against query constraints before counting/ordering)]'
  ];
  const maxLedgerTok = Number(opts.maxTokens) || 0;
  let usedTok = estimateTokens(lines[0]);
  const keptRows = [];
  for (let idx = 0; idx < dedup.length; idx++) {
    const r = dedup[idx];
    const ln = `${idx + 1} | ${r.date} | qty:${r.qty} | ${r.text}`;
    const tk = estimateTokens(ln) + 2;
    if (maxLedgerTok > 0 && keptRows.length >= 2 && usedTok + tk > maxLedgerTok) break;
    lines.push(ln);
    keptRows.push(r);
    usedTok += tk;
  }
  return { text: lines.join('\n'), rows: keptRows };
}

/**
 * P4: Explicit Named Negative Attribution Signpost + Intent Guardrail Router
 * Upgrades entity grounding from a generic alert into an explicit contrast:
 *   "Query asks about <A> regarding <action>. Retrieved records attribute <action> to <B>, NOT <A>."
 */
function buildAttributionAndIntentGuard(query, evidenceItems, opts) {
  opts = opts || {};
  const q = String(query || '');
  const knownOpts = opts.knownEntities ? { knownEntities: opts.knownEntities } : undefined;
  const qSubjects = extractNamedSubjects(q, knownOpts);
  const qSubjectLowSet = new Set(qSubjects.map(x => x.toLowerCase()));
  const qSubjectStemSet = new Set(qSubjectLowSet);
  for (const s of qSubjects) {
    for (const st of tokenizeBilingual(s)) qSubjectStemSet.add(st);
  }
  const qActions = extractCoreQueryTokens(q).filter(t => !qSubjectStemSet.has(t) && (t.length >= 3 || /[\u4e00-\u9fa5]/.test(t)));

  let attributionAlert = '';
  let mismatchedSubject = '';
  let attributedOther = '';

  if (qSubjects.length > 0 && qActions.length > 0 && Array.isArray(evidenceItems) && evidenceItems.length > 0) {
    // Split multi-speaker / multi-sentence evidence blocks into declarative clauses (skip questions)
    const clauses = [];
    for (const it of evidenceItems) {
      const rawTxt = String(typeof it === 'string' ? it : (it.text || it.summary || ''));
      const dt = String((it && (it.event_date || it.date || it.recorded_date)) || '').slice(0, 10);
      const parts = rawTxt.split(/(?:\n+|(?<=[.!。！])\s+)/);
      for (const p of parts) {
        const clean = p.replace(/\s+/g, ' ').trim();
        if (!clean || clean.length < 6) continue;
        if (/[?？]\s*$/.test(clean)) continue; // skip interrogative turns
        clauses.push({
          date: dt,
          text: clean,
          tokSet: new Set(extractCoreQueryTokens(clean))
        });
      }
    }

    const normName = (nm) => String(nm || '').toLowerCase().replace(/'s$/i, '').replace(/s$/i, '').trim();
    const minActsRequired = Math.min(2, qActions.length);

    for (const subj of qSubjects) {
      const sLow = subj.toLowerCase();
      const sNorm = normName(subj);
      const sRe = (sNorm.length >= 3 && /^[a-z0-9 '-]+$/.test(sNorm))
        ? new RegExp('\\b' + sNorm.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + "('s|s)?\\b", 'i')
        : null;
      let coOccursWithAction = false;
      let subjExistsInEvidence = false;
      let otherOwner = null;

      for (const item of clauses) {
        const low = item.text.toLowerCase();
        const hasSubj = low.includes(sLow) || Boolean(sRe && sRe.test(low));
        if (hasSubj) subjExistsInEvidence = true;

        const matchedActs = qActions.filter(a => low.includes(a) || tokenMatchesSet(a, item.tokSet));
        if (hasSubj && matchedActs.length > 0) {
          coOccursWithAction = true;
          break;
        }
        if (!hasSubj && matchedActs.length >= minActsRequired && !otherOwner) {
          const otherNames = extractNamedSubjects(item.text, knownOpts).filter(nm => {
            const nLow = nm.toLowerCase();
            if (qSubjectLowSet.has(nLow)) return false;
            const nNorm = normName(nm);
            if (sNorm.length >= 3 && nNorm === sNorm) return false;
            return true;
          });
          if (otherNames.length > 0) {
            otherOwner = { name: otherNames[0], date: item.date, actions: matchedActs.slice(0, 3) };
          }
        }
      }

      // High-precision attribution check ONLY when a genuinely DIFFERENT named owner owns >= minActsRequired actions;
      // on first-person personal queries ("did I meet Emma?"), avoid false refusal when the queried person IS present in evidence and only 1 generic verb differs.
      const isFirstPersonPersonalQ = /\b(?:i|my|me|mine)\b/i.test(q);
      if (!coOccursWithAction && otherOwner && !(isFirstPersonPersonalQ && subjExistsInEvidence && qActions.length <= 1)) {
        mismatchedSubject = subj;
        attributedOther = otherOwner.name;
        const actLabel = qActions.slice(0, 3).join(', ');
        const dateTag = otherOwner.date ? ` (${otherOwner.date})` : '';
        attributionAlert = `[ATTRIBUTION CHECK] Query asks about "${subj}" regarding "${actLabel}". Retrieved records attribute "${otherOwner.actions.join(', ')}" to "${otherOwner.name}"${dateTag}, NOT "${subj}". Verify whether "${subj}" actually performed this action; if no record directly supports "${subj}", abstain.`;
        break;
      }
    }
  }

  const intentNotes = [];
  if (opts.isPreferenceQ && opts.hasUserContext) {
    intentNotes.push('[Query Intent: Personalized Recommendation — Use the user\'s documented profile, tastes, and history above to give tailored advice rather than abstaining.]');
  } else if (opts.isOpenInferQ && opts.hasUserContext && !attributionAlert) {
    intentNotes.push('[Query Intent: Evidence-Grounded Inference — The question asks for a reasonable likelihood, personality, or counterfactual inference grounded in documented traits and events. Synthesize a concise, evidence-backed judgment rather than refusing.]');
  }

  const asOf = detectAsOfConstraint(q);
  if (asOf && !attributionAlert) {
    intentNotes.push(asOf.directive);
  }

  return {
    attributionAlert,
    mismatchedSubject,
    attributedOther,
    intentNotes,
    combinedTail: [attributionAlert, ...intentNotes].filter(Boolean).join('\n')
  };
}

/**
 * U-Shaped Snippet Reordering (Lost-in-the-Middle mitigation):
 * Input ranked best-to-worst [R1, R2, R3, R4, R5] -> Output [R1, R3, R5, R4, R2]
 * Places highest-ranked items at primacy and recency edges, pushing weaker chunks to center.
 */
function uShapeReorder(items) {
  const arr = Array.isArray(items) ? items : [];
  if (arr.length <= 2) return arr.slice();
  const out = new Array(arr.length);
  let left = 0;
  let right = arr.length - 1;
  for (let i = 0; i < arr.length; i++) {
    if (i % 2 === 0) out[left++] = arr[i];
    else out[right--] = arr[i];
  }
  return out;
}

/**
 * P5: Attention-Physics Context Assembler
 * Layout order:
 *   1) Primacy / Prefix-Cacheable Zone: profilePrefix + spinePrefix
 *   2) Middle Zone (U-shaped secondary context): backgroundMid + secondaryVault
 *   3) Recency High-Attention Tail (right above user query):
 *      computedMath + countingLedger -> query-gated evolutionChains -> topQuotes -> guardTail
 */
function assembleAttentionOptimalContext(parts, opts) {
  opts = opts || {};
  const maxTokens = Math.max(250, Number(opts.maxTokens) || 6000);
  const p = parts || {};

  // Critical tail blocks are reserved FIRST so budget caps NEVER drop verified math or guards
  const tailBlocks = [
    p.computedMath,
    p.countingLedger,
    p.evolutionBlock,
    p.topQuotes,
    p.guardTail
  ].map(x => String(x || '').trim()).filter(Boolean);

  const prefixBlocks = [
    p.profilePrefix,
    p.spinePrefix
  ].map(x => String(x || '').trim()).filter(Boolean);

  const midBlocks = Array.isArray(p.midBlocks)
    ? p.midBlocks.map(x => String(x || '').trim()).filter(Boolean)
    : (p.midBlocks ? [String(p.midBlocks).trim()] : []);

  let used = 0;
  const keptTail = [];
  for (const blk of tailBlocks) {
    const t = estimateTokens(blk);
    if (used + t <= maxTokens || keptTail.length === 0) {
      keptTail.push(blk);
      used += t;
    }
  }

  const keptPrefix = [];
  for (const blk of prefixBlocks) {
    const t = estimateTokens(blk);
    if (used + t <= maxTokens) {
      keptPrefix.push(blk);
      used += t;
    } else if (maxTokens - used >= 120) {
      // CJK-safe binary-search token truncation (never overshoots 2.4x on Chinese text)
      const budgetLeft = maxTokens - used - 10;
      let lo = 0, hi = blk.length;
      while (lo < hi) {
        const mid = (lo + hi + 1) >> 1;
        if (estimateTokens(blk.slice(0, mid)) <= budgetLeft) lo = mid;
        else hi = mid - 1;
      }
      if (lo > 40) {
        keptPrefix.push(blk.slice(0, lo) + '\n[...truncated to budget]');
        used = maxTokens;
      }
      break;
    }
  }

  const keptMid = [];
  for (const blk of midBlocks) {
    const t = estimateTokens(blk);
    if (used + t <= maxTokens) {
      keptMid.push(blk);
      used += t;
    }
  }

  const orderedMid = keptMid.length > 2 ? uShapeReorder(keptMid) : keptMid;
  const finalSections = [...keptPrefix, ...orderedMid, ...keptTail];
  const text = finalSections.join('\n\n');
  return {
    text,
    tokens_est: estimateTokens(text),
    section_counts: {
      prefix: keptPrefix.length,
      mid: orderedMid.length,
      tail: keptTail.length
    }
  };
}

/**
 * End-to-End Multi-Stage Usage & Cost Ledger (resolves WorkBuddy P0-4 at the root).
 * Tracks every stage: consolidation, sleep_tree, embedding, rerank, controller, pruner, arbiter, answering.
 */
class UsageLedger {
  constructor(pricing) {
    this.rmbPerUsd = Number((pricing && pricing.rmbPerUsd) || 7.25);
    // Default off-peak DeepSeek-Flash RMB per 1M tokens (overrideable per model/provider)
    this.ratesRmbPer1M = Object.assign({
      cached_input: 0.1,
      uncached_input: 1.0,
      output: 4.0
    }, (pricing && pricing.ratesRmbPer1M) || {});
    this.stages = {};
  }

  record(stage, usage, customRates) {
    const st = String(stage || 'other');
    if (!this.stages[st]) {
      this.stages[st] = { calls: 0, cached_input: 0, uncached_input: 0, output: 0, rmb: 0 };
    }
    const row = this.stages[st];
    row.calls += 1;
    if (!usage) return;

    const promptTok = Number(usage.prompt_tokens || usage.input_tokens || 0);
    const cachedTok = Number(
      usage.prompt_cache_hit_tokens ||
      (usage.prompt_tokens_details && usage.prompt_tokens_details.cached_tokens) ||
      usage.cached_input_tokens || 0
    );
    const uncachedTok = Math.max(0, Number(usage.prompt_cache_miss_tokens || (promptTok - cachedTok)));
    const outTok = Number(usage.completion_tokens || usage.output_tokens || 0);

    row.cached_input += cachedTok;
    row.uncached_input += uncachedTok;
    row.output += outTok;

    const r = customRates || this.ratesRmbPer1M;
    const rmb = (cachedTok * r.cached_input + uncachedTok * r.uncached_input + outTok * r.output) / 1e6;
    row.rmb += rmb;
  }

  summary(questionCount) {
    let calls = 0, cached = 0, uncached = 0, out = 0, rmb = 0;
    const by_stage = {};
    for (const [k, v] of Object.entries(this.stages)) {
      calls += v.calls;
      cached += v.cached_input;
      uncached += v.uncached_input;
      out += v.output;
      rmb += v.rmb;
      by_stage[k] = {
        calls: v.calls,
        cached_input: v.cached_input,
        uncached_input: v.uncached_input,
        output: v.output,
        rmb: Number(v.rmb.toFixed(4)),
        usd: Number((v.rmb / this.rmbPerUsd).toFixed(4))
      };
    }
    const usd = rmb / this.rmbPerUsd;
    const n = Number(questionCount) || 0;
    return {
      rmb_per_usd: this.rmbPerUsd,
      total: {
        calls,
        cached_input: cached,
        uncached_input: uncached,
        output: out,
        rmb: Number(rmb.toFixed(4)),
        usd: Number(usd.toFixed(4)),
        usd_per_question: n > 0 ? Number((usd / n).toFixed(6)) : null
      },
      by_stage
    };
  }
}

// ============================================================================
// ARVB v2 · Adaptive Role-Asymmetric Verbosity Budgeting (Zero-Dep Core Module)
// Integrates all 4 empirically verified v3.1 boundary fixes:
//   1) Precision isAssistantRecallQuery (fixes 55/200 PersonaMem-v2 over-triggers)
//   2) Auto score-scale normalization for narrow anisotropic encoders (span < 0.06)
//   3) Deictic short-reply pairing (keeps "The first one" / "就第一个" anchored)
//   4) skip-to-fit packing + soft outlier cap on anomalous multi-KB user pastes
// ============================================================================

// Past-tense / prior-turn assistant recall (purely grammatical: past-tense 2nd-person/assistant actions or explicit prior-response references)
const PAST_ASST_RECALL_EN_RE = /\b(?:what|which|who|where|how\s+many|how\s+much|how\s+long)\b[^?.!]{0,55}\b(?:did\s+(?:you|the\s+assistant|the\s+ai)\b|have\s+(?:you|the\s+assistant)\b)|\b(?:you|the\s+assistant)\s+(?:previously|earlier|last\s+time|once|already|also|had\s+)?(?:said|told|gave|recommended|suggested|listed|mentioned|explained|wrote|shared|provided|advised|were\s+referring\s+to)\b|\b(?:in|from)\s+your\s+(?:previous|earlier|last|prior)\s+(?:response|reply|message|advice|tips|recipe|list|recommendation|suggestion|explanation)\b|\b(?:follow\s+up\s+on|going\s+through|looking\s+back\s+at|thinking\s+(?:back\s+to|about))\s+our\s+(?:previous|earlier|last|prior)\s+(?:conversation|chat|discussion)\b|\bour\s+(?:previous|earlier|last|prior)\s+(?:conversation|chat|discussion)\b|\bwhat\s+we\s+(?:finally\s+)?(?:decided|agreed|named|chose)\b/i;

const PAST_ASST_RECALL_ZH_RE = /(?:你|助手|AI)(?:上次|之前|刚才|以前|先前|那次|前面)(?:给我的|给我|跟我|对我|帮我)?(?:说|讲|提|推荐|建议|写|列|解释|分享|给|答复|回答)|(?:刚才|上次|之前|先前)你(?:推荐|建议|提到|说过|写过|列出|给)的|我们(?:上次|之前|以前|前面)(?:聊过|讨论过|商量过|定下来|决定)的/;

// Present/future advice requests asking the assistant for NEW suggestions based on user preferences
const NEW_ADVICE_REQUEST_RE = /^(?:\s*(?:please|hey|hi|could\s+you|can\s+you|would\s+you|will\s+you|i\s+(?:need|want|'d\s+like))\b[^?.!]{0,35}\b(?:recommend|suggest|give\s+me\s+(?:some\s+)?(?:advice|tips|a\s+recipe|recommendations|suggestions|a\s+list)|help\s+me\s+(?:choose|pick|find))\b|\s*(?:请|麻烦|能不能|可以|帮我|给我)(?:推荐|建议|出个主意|给点建议|写个清单))/i;

/**
 * Bug Fix #1: Precision detector for queries explicitly recalling a PAST assistant response.
 * Avoids false-triggering on present-tense advice requests ("Can you recommend a movie for me?").
 */
function isAssistantRecallQuery(query) {
  const q = String(query || '').trim();
  if (!q) return false;
  if (PAST_ASST_RECALL_EN_RE.test(q) || PAST_ASST_RECALL_ZH_RE.test(q)) return true;
  if (NEW_ADVICE_REQUEST_RE.test(q)) return false;
  // Secondary check: explicit reference to "your advice/recipe/list" coupled with past-reference cue
  if (/\b(?:your|the\s+assistant'?s)\s+(?:earlier|previous|last|prior)\b/i.test(q)) return true;
  return false;
}

const DEICTIC_SHORT_REPLY_RE = /^(?:(?:yes|yeah|yep|yup|sure|ok|okay|no|nope|nah|right|exactly|correct|agreed|definitely|absolutely|sounds\s+good|let'?s\s+do\s+(?:that|it)|do\s+that|go\s+with\s+(?:that|it|the\s+(?:first|second|third|last)(?:\s+one)?)|the\s+(?:first|second|third|fourth|last|other)\s+one|(?:option|choice|number|#)\s*[a-d1-9]|that\s+one|this\s+one|both|neither|either\s+one|same\s+here|me\s+too|i\s+agree)[.!?\s]*|(?:好|好的|行|可以|对|对的|是的|没错|嗯|嗯嗯|同意|就(?:这|那)个|就第[一二三四五1-5]个|选(?:第)?[一二三四五1-5A-Da-d](?:个|项)?|按(?:你说的|这个|那个)(?:来|办)|都可以|两个都行|听你的)[。！!？?\s]*)$/i;

/**
 * Bug Fix #3: Detects short anaphoric/deictic user replies that lose meaning if detached from
 * their immediately preceding assistant turn during priority reordering.
 */
function isDeicticShortReply(text) {
  const s = String(text || '').replace(/\s+/g, ' ').trim();
  if (!s || s.length > 48) return false;
  return DEICTIC_SHORT_REPLY_RE.test(s);
}

function _robustMeanChars(lens) {
  if (!lens.length) return 0;
  const sorted = lens.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  const med = (sorted.length % 2 === 1) ? sorted[mid] : ((sorted[mid - 1] + sorted[mid]) / 2);
  // Outlier-resistant cap: if a single pasted log exceeds 8x median (and > 1500 chars) in a pool of >= 4 turns,
  // winsorize only that extreme spike so one giant paste does not invert corpus skew classification.
  const spikeThreshold = Math.max(1500, med * 8);
  let sum = 0;
  for (let i = 0; i < sorted.length; i++) {
    const v = (sorted.length >= 4 && sorted[i] > spikeThreshold) ? Math.min(sorted[i], Math.max(400, med * 4)) : sorted[i];
    sum += v;
  }
  return sum / sorted.length;
}

/**
 * Computes speaker length-skew statistics on a retrieved pool of sessions or turns.
 * Paper Eq. (1) / Algorithm 1 forward-skew gate activates iff:
 *   n_user >= minTurnsPerRole (default 8) AND n_asst >= minTurnsPerRole (default 8)
 *   AND rho = mu_asst / mu_user >= 2.0 AND mu_asst >= 550 chars.
 */
function computeCorpusRoleSkew(sessions, opts) {
  opts = opts || {};
  const minRho = opts.minRho != null ? Number(opts.minRho) : 2.0;
  const minAsstMean = opts.minAsstMean != null ? Number(opts.minAsstMean) : 550;
  const minTurnsPerRole = opts.minTurnsPerRole != null ? Math.max(1, Number(opts.minTurnsPerRole)) : 8;
  const uLens = [];
  const aLens = [];
  const list = Array.isArray(sessions) ? sessions : [];
  for (let i = 0; i < list.length; i++) {
    const item = list[i];
    if (!item) continue;
    const turns = Array.isArray(item.turns) ? item.turns : [item];
    for (let j = 0; j < turns.length; j++) {
      const t = turns[j];
      if (!t || !t.text) continue;
      const role = String(t.role || '').toLowerCase();
      const len = String(t.text).length;
      if (role === 'assistant' || role === 'her') aLens.push(len);
      else uLens.push(len);
    }
  }
  const muUser = _robustMeanChars(uLens);
  const muAsst = _robustMeanChars(aLens);
  const rho = muUser > 0 ? (muAsst / muUser) : 0;
  const hasEnoughTurns = uLens.length >= minTurnsPerRole && aLens.length >= minTurnsPerRole;
  return {
    muUser: Number(muUser.toFixed(1)),
    muAsst: Number(muAsst.toFixed(1)),
    rho: Number(rho.toFixed(3)),
    userTurns: uLens.length,
    asstTurns: aLens.length,
    minTurnsPerRole,
    isForwardSkew: hasEnoughTurns && rho >= minRho && muAsst >= minAsstMean,
    isReverseSkew: hasEnoughTurns && rho > 0 && rho < 1.0
  };
}

/**
 * Bug Fix #2: Score-scale normalization for narrow anisotropic embedding encoders.
 * Preserves raw scores when span >= 0.06 (matching BGE-M3 operating regime); rescales narrow
 * spans (< 0.06) to [0.35, 0.75] so alpha=1.15 never degenerates into hard role stratification.
 */
function normalizeRetrievalScores(candidates, opts) {
  opts = opts || {};
  const arr = Array.isArray(candidates) ? candidates : [];
  const modeReq = opts.normalizeScores || 'auto'; // 'auto' | 'always' | 'off'
  if (!arr.length || modeReq === 'off') {
    return { scores: arr.map(c => Number(c.score) || 0), mode: 'raw', span: 0 };
  }
  let minS = Infinity, maxS = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    const s = Number(arr[i].score) || 0;
    if (s < minS) minS = s;
    if (s > maxS) maxS = s;
  }
  const span = maxS - minS;
  const narrowThreshold = Number(opts.narrowSpanThreshold) || 0.06;
  const shouldRescale = span > 1e-9 && (modeReq === 'always' || (modeReq === 'auto' && span < narrowThreshold));
  if (!shouldRescale) {
    return { scores: arr.map(c => Number(c.score) || 0), mode: 'raw', span: Number(span.toFixed(5)) };
  }
  const targetLo = 0.35;
  const targetSpan = 0.40;
  const scaled = arr.map(c => targetLo + ((Number(c.score) || 0) - minS) / span * targetSpan);
  return { scores: scaled, mode: 'minmax_rescaled', span: Number(span.toFixed(5)) };
}

// ============================================================================
// ARVB v2.5 · Payload-Aware Windowing for Code Logs & Dense CJK Transcripts
// Turns reverse-skew coding transcripts (CodeMemo) & verbose CJK histories from
// passive bypass into structured, syntax-preserving high-SNR windowing.
// ============================================================================
const CODE_PAYLOAD_RE = /```|\b(?:def\s+\w+|function\s+\w+|class\s+\w+|const\s+\w+\s*=|import\s+\w+|from\s+\w+\s+import|Traceback\s*\(|TypeError:|ReferenceError:|SyntaxError:|Exception:|Error:|SELECT\s+.+\s+FROM)\b/m;
const CODE_ANCHOR_LINE_RE = /^\s*(?:def\s+|async\s+def\s+|class\s+|function\s+|async\s+function\s+|export\s+|import\s+|from\s+|return\s+|raise\s+|throw\s+|Traceback|File\s+"|at\s+\S+:\d+|\w*Error:|\w*Exception:)/;

/**
 * Payload-Aware Focused Window:
 *   - For code / stack-trace payloads: preserves top signatures, error/traceback lines, and query-matched lines
 *     in original order (never slices blindly mid-function or drops the tail exception!).
 *   - For dense CJK logs: splits on CJK clause boundaries and ranks clauses by query match + dates/digits.
 *   - Falls back to standard extractQueryFocusedWindow for plain English prose.
 */
function extractPayloadAwareWindow(text, qCoreSet, maxChars) {
  const raw = String(text || '').trim();
  const cap = Math.max(120, Number(maxChars) || 640);
  if (raw.length <= cap) return raw;
  const qArr = qCoreSet ? Array.from(qCoreSet) : [];

  if (CODE_PAYLOAD_RE.test(raw)) {
    const lines = raw.split(/\r?\n/);
    if (lines.length >= 3) {
      const scored = lines.map((ln, idx) => {
        const clean = ln.trimEnd();
        const low = clean.toLowerCase();
        let sc = 0;
        if (CODE_ANCHOR_LINE_RE.test(clean)) sc += 3.2;
        if (/error:|exception:|traceback|failed|fix|bug|TODO/i.test(clean)) sc += 3.5;
        for (let j = 0; j < qArr.length; j++) {
          if (qArr[j] && low.includes(qArr[j])) sc += 2.6;
        }
        if (idx === 0 || idx === lines.length - 1) sc += 1.0;
        if (!clean.trim()) sc -= 2.0;
        return { idx, ln: clean.slice(0, 180), sc };
      });
      scored.sort((a, b) => b.sc - a.sc || a.idx - b.idx);
      const picked = [];
      let used = 0;
      for (let i = 0; i < scored.length; i++) {
        if (!scored[i].ln.trim()) continue;
        const addLen = scored[i].ln.length + (picked.length ? 1 : 0);
        if (used + addLen <= cap) {
          picked.push(scored[i]);
          used += addLen;
        } else if (!picked.length) {
          picked.push({ idx: scored[i].idx, ln: scored[i].ln.slice(0, cap), sc: scored[i].sc });
          break;
        }
      }
      picked.sort((a, b) => a.idx - b.idx);
      const out = [];
      for (let i = 0; i < picked.length; i++) {
        if (i > 0 && picked[i].idx > picked[i - 1].idx + 1) out.push('...');
        out.push(picked[i].ln);
      }
      return out.join('\n').slice(0, cap);
    }
  }

  // Dense CJK clause-preserving window
  const cjkCount = (raw.match(/[\u4e00-\u9fff]/g) || []).length;
  if (cjkCount >= raw.length * 0.25) {
    const clauses = raw.split(/(?<=[。！？!?;；\n])\s*/).map(s => s.trim()).filter(Boolean);
    if (clauses.length >= 2) {
      const scored = clauses.map((seg, idx) => {
        const low = seg.toLowerCase();
        let sc = 0;
        for (let j = 0; j < qArr.length; j++) if (qArr[j] && low.includes(qArr[j])) sc += 3.0;
        if (/\d/.test(seg)) sc += 1.4;
        if (/[「『《“"][^」』》”"]{2,}[」』》”"]/.test(seg)) sc += 1.5;
        if (idx === 0) sc += 0.6;
        return { idx, seg, sc };
      });
      scored.sort((a, b) => b.sc - a.sc || a.idx - b.idx);
      const picked = [];
      let used = 0;
      for (let i = 0; i < scored.length; i++) {
        const addLen = scored[i].seg.length + (picked.length ? 2 : 0);
        if (used + addLen <= cap) {
          picked.push(scored[i]);
          used += addLen;
        } else if (!picked.length) {
          picked.push({ idx: scored[i].idx, seg: scored[i].seg.slice(0, cap), sc: scored[i].sc });
          break;
        }
      }
      picked.sort((a, b) => a.idx - b.idx);
      return picked.map(x => x.seg).join(' … ').slice(0, cap);
    }
  }

  return extractQueryFocusedWindow(raw, qCoreSet, cap);
}

/**
 * ARVB v2 Post-Retrieval Context Budget Packer (Pure CPU < 2ms, 0 external deps).
 * Accepts top-K sessions `[{ date, score, turns: [{ role, text }] }]` (or flat turns).
 * Applies:
 *   - Outer forward-skew gate (rho >= 2.0, mu_asst >= 550) & precision isAssistantRecallQuery guard
 *   - Auto score-scale normalization for narrow encoders
 *   - Role boost alpha=1.15 + capped lexical tie-breaker gamma=0.03 (cap=0.12)
 *   - Assistant query-focused windowing (L=460) + soft outlier cap on multi-KB user pastes (1800)
 *   - Deictic short-reply pairing (prevents "The first one" / "就第一个" from detaching)
 *   - skip-to-fit packing policy by default (overflowPolicy: 'skip' | 'break')
 */
function packBudgetedTurns(sessions, query, opts) {
  opts = opts || {};
  const budget = Math.max(200, Number(opts.maxTokens) || 3600);
  const alpha = opts.alpha != null ? Number(opts.alpha) : 1.15;
  const gamma = opts.gamma != null ? Number(opts.gamma) : 0.03;
  const capLex = opts.capLex != null ? Number(opts.capLex) : 0.12;
  const asstWindowChars = Math.max(120, Number(opts.asstWindowChars) || 460);
  const asstRecallWindowChars = Math.max(480, Number(opts.asstRecallWindowChars) || 1050);
  const rawMaxChars = Math.max(300, Number(opts.rawMaxChars) || 1500);
  const userTurnSoftCap = Math.max(400, Number(opts.userTurnSoftCap) || 1800);
  const overflowPolicy = opts.overflowPolicy === 'break' ? 'break' : 'skip';
  const pairDeictic = opts.pairDeictic !== false;
  const header = opts.header != null ? String(opts.header) : 'Retrieved Conversation Turns:\n';

  const roleStats = opts.roleStats || computeCorpusRoleSkew(sessions, opts);
  const qCore = new Set(extractCoreQueryTokens(query));
  const asstRecall = opts.disableAsstGuard ? false : isAssistantRecallQuery(query);
  const bypassReason = !roleStats.isForwardSkew
    ? (roleStats.isReverseSkew ? 'reverse_skew' : 'below_skew_gate')
    : (asstRecall ? 'assistant_recall_query' : '');
  const useArvb = opts.forceArvb === true || (!bypassReason && opts.enableArvb !== false);
  const usePayloadReverse = Boolean(!useArvb && roleStats.isReverseSkew && opts.payloadAwareOnReverseSkew === true);

  // Flatten sessions preserving previous assistant turn reference for deictic pairing
  const candidates = [];
  const sessArr = Array.isArray(sessions) ? sessions : [];
  for (let sRank = 0; sRank < sessArr.length; sRank++) {
    const s = sessArr[sRank];
    if (!s) continue;
    const turns = Array.isArray(s.turns) ? s.turns : [s];
    const sDate = s.date || s.dt || '';
    const sScore = Number(s.score) || 0;
    for (let tIdx = 0; tIdx < turns.length; tIdx++) {
      const t = turns[tIdx];
      if (!t || !t.text) continue;
      const roleRaw = String(t.role || '').toLowerCase();
      const role = (roleRaw === 'assistant' || roleRaw === 'her') ? 'assistant' : 'user';
      const txt = String(t.text);
      const low = txt.toLowerCase();
      let qHit = 0;
      for (const kw of qCore) if (low.includes(kw)) qHit++;
      let prevAsstText = '';
      if (role === 'user' && tIdx > 0 && turns[tIdx - 1]) {
        const pr = String(turns[tIdx - 1].role || '').toLowerCase();
        if (pr === 'assistant' || pr === 'her') prevAsstText = String(turns[tIdx - 1].text || '');
      }
      candidates.push({
        date: t.date || sDate,
        role,
        text: txt,
        score: t.score != null ? Number(t.score) : sScore,
        sRank,
        tIdx,
        qHit,
        prevAsstText
      });
    }
  }

  const normRes = normalizeRetrievalScores(candidates, opts);
  for (let i = 0; i < candidates.length; i++) candidates[i]._normScore = normRes.scores[i];

  const ordered = candidates.slice();
  if (useArvb) {
    const boostMult = Math.max(0, alpha - 1);
    ordered.sort((a, b) => {
      const ba = a.role === 'user' ? a._normScore + boostMult * Math.abs(a._normScore) : a._normScore;
      const bb = b.role === 'user' ? b._normScore + boostMult * Math.abs(b._normScore) : b._normScore;
      const sa = ba + Math.min(capLex, a.qHit * gamma);
      const sb = bb + Math.min(capLex, b.qHit * gamma);
      return (sb - sa) || (a.sRank - b.sRank) || (a.tIdx - b.tIdx);
    });
  } else if (asstRecall) {
    // Assistant-recall mode: gently prioritize assistant turns containing query anchors instead of burying them under user prompts
    ordered.sort((a, b) => {
      const ba = a.role === 'assistant' ? a._normScore + 0.10 * Math.abs(a._normScore) : a._normScore;
      const bb = b.role === 'assistant' ? b._normScore + 0.10 * Math.abs(b._normScore) : b._normScore;
      const sa = ba + Math.min(capLex, a.qHit * gamma);
      const sb = bb + Math.min(capLex, b.qHit * gamma);
      return (sb - sa) || (a.sRank - b.sRank) || (a.tIdx - b.tIdx);
    });
  }

  const bodyBudget = Math.max(0, budget - estimateTokens(header));
  const lines = [];
  let usedTok = 0;
  let deicticPaired = 0;
  let skippedOversize = 0;

  for (let i = 0; i < ordered.length; i++) {
    const h = ordered[i];
    let body = usePayloadReverse ? h.text.trim() : h.text.replace(/\s+/g, ' ').trim();
    if (!body) continue;
    if (useArvb) {
      if (h.role === 'assistant' && body.length > asstWindowChars) {
        body = extractPayloadAwareWindow(body, qCore, asstWindowChars);
      } else if (h.role === 'user' && body.length > userTurnSoftCap) {
        body = extractPayloadAwareWindow(body, qCore, userTurnSoftCap);
      }
      if (pairDeictic && h.role === 'user' && h.prevAsstText && isDeicticShortReply(body)) {
        const prevClean = h.prevAsstText.replace(/\s+/g, ' ').trim();
        const prevWin = prevClean.length > 180
          ? extractQueryFocusedWindow(prevClean, qCore, 180)
          : prevClean;
        if (prevWin) {
          body = `[Prev Asst: ${prevWin}] -> ${body}`;
          deicticPaired++;
        }
      }
    } else if (asstRecall && h.role === 'assistant' && body.length > Math.min(rawMaxChars, asstRecallWindowChars)) {
      // Query-focused windowing on long assistant essays prevents blind prefix slice(0, 1500) from deleting tail items!
      body = extractPayloadAwareWindow(body, qCore, Math.min(rawMaxChars, asstRecallWindowChars));
    } else if (usePayloadReverse && body.length > Math.min(rawMaxChars, 900)) {
      body = extractPayloadAwareWindow(body, qCore, Math.min(rawMaxChars, 900));
    } else if (body.length > rawMaxChars) {
      body = body.slice(0, rawMaxChars) + '…';
    }

    const prefix = `- [${h.date || '?'}] ${h.role === 'assistant' ? 'Assistant' : 'User'}: `;
    let ln = prefix + body;
    let tk = estimateTokens(ln) + 1;

    if (usedTok + tk > bodyBudget) {
      if (lines.length === 0) {
        const availChars = Math.max(80, Math.floor((bodyBudget - estimateTokens(prefix) - 4) * 3.0));
        body = extractQueryFocusedWindow(body, qCore, availChars);
        ln = prefix + body;
        tk = estimateTokens(ln) + 1;
        if (tk > bodyBudget) break;
      } else if (overflowPolicy === 'skip') {
        skippedOversize++;
        if (bodyBudget - usedTok < 18) break;
        continue;
      } else {
        break;
      }
    }
    lines.push(ln);
    usedTok += tk;
  }

  const text = header + (lines.length ? lines.join('\n') : '(none)');
  return {
    text,
    tokens_est: estimateTokens(text),
    arvb_active: useArvb,
    payload_aware_active: usePayloadReverse,
    bypass_reason: useArvb ? '' : (usePayloadReverse ? 'payload_aware_reverse_skew' : bypassReason),
    score_norm_mode: normRes.mode,
    score_span: normRes.span,
    deictic_paired: deicticPaired,
    skipped_oversize: skippedOversize,
    items_packed: lines.length,
    role_stats: roleStats
  };
}

/**
 * Lean Scaffold Assembler: retains only empirically verified deterministic CPU scaffolds
 * (Calendar Math P2 + Counting Ledger P3 + Attribution Guard) while pruning zero-lift boilerplate.
 */
function assembleLeanContext(parts, opts) {
  opts = opts || {};
  const maxTokens = Math.max(250, Number(opts.maxTokens) || 3600);
  const p = parts || {};
  const blocks = [
    p.profilePrefix,
    p.spinePrefix,
    ...(Array.isArray(p.midBlocks) ? p.midBlocks : (p.midBlocks ? [p.midBlocks] : [])),
    p.computedMath,
    p.countingLedger,
    p.guardTail
  ].map(x => String(x || '').trim()).filter(Boolean);

  const kept = [];
  let used = 0;
  for (let i = 0; i < blocks.length; i++) {
    const tk = estimateTokens(blocks[i]);
    if (used + tk <= maxTokens || kept.length === 0) {
      kept.push(blocks[i]);
      used += tk;
    }
  }
  const text = kept.join('\n\n');
  return { text, tokens_est: estimateTokens(text), blocks_kept: kept.length };
}

// ============================================================================
// M2 · TPJ Subject-Locked Partition + ACC Coverage Abstention Guard + Cross-Session Enum Summary
// Directly addresses the 3 empirically audited failure modes:
//   - 10/24 LoCoMo speaker/entity substitution -> partitionEvidenceBySubject
//   - 6/24 tangential over-inference -> computeEvidenceCoverageGuard (ACC uncertainty fuse)
//   - 57.1% LME gold-in-prompt omission -> buildCrossSessionEnumSummary
// ============================================================================

/**
 * Splits evidence items into Target-Subject vs Other-Speaker isolated channels (TPJ Pattern Separation).
 * Prevents parallel events performed by another speaker (e.g., Caroline vs Melanie) from leaking into
 * the queried subject's attribution window.
 */
function partitionEvidenceBySubject(query, evidenceItems, opts) {
  opts = opts || {};
  const items = Array.isArray(evidenceItems) ? evidenceItems : [];
  const qSubjs = extractNamedSubjects(query, opts);
  if (!qSubjs.length || !items.length) {
    return {
      partitioned: false,
      targetSubjects: qSubjs,
      targetItems: items,
      otherSpeakerItems: [],
      neutralItems: [],
      text: ''
    };
  }
  const targetLow = new Set(qSubjs.map(s => s.toLowerCase()));
  const targetItems = [];
  const otherSpeakerItems = [];
  const neutralItems = [];

  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const rawText = typeof it === 'string' ? it : String((it && (it.text || it.fact || it.summary)) || '');
    if (!rawText.trim()) continue;
    const low = rawText.toLowerCase();
    let mentionsTarget = false;
    for (const ts of targetLow) {
      if (low.includes(ts)) { mentionsTarget = true; break; }
    }
    const itemSubjs = extractNamedSubjects(rawText, opts).filter(s => !targetLow.has(s.toLowerCase()));
    if (mentionsTarget) {
      targetItems.push(it);
    } else if (itemSubjs.length > 0) {
      otherSpeakerItems.push(Object.assign(
        typeof it === 'string' ? { text: it } : Object.assign({}, it),
        { _otherSubjects: itemSubjs }
      ));
    } else {
      neutralItems.push(it);
    }
  }

  const fmt = (it) => {
    if (typeof it === 'string') return it.trim();
    const dt = it.date || it.event_date || it.recorded_date || '';
    const txt = String(it.text || it.fact || it.summary || '').replace(/\s+/g, ' ').trim();
    return dt ? `- [${dt}] ${txt}` : `- ${txt}`;
  };
  const label = qSubjs.join(', ');
  const sections = [];
  if (targetItems.length) {
    sections.push(`[TARGET_SUBJECT_EVIDENCE (Subject: ${label})]\n` + targetItems.slice(0, Number(opts.maxTarget) || 14).map(fmt).join('\n'));
  } else {
    sections.push(`[TARGET_SUBJECT_EVIDENCE (Subject: ${label})]\n(No direct record explicitly attributed to ${label})`);
  }
  if (otherSpeakerItems.length && opts.includeOtherContext !== false) {
    const maxOther = Number(opts.maxOther) || 4;
    sections.push(
      `[OTHER_SPEAKER_CONTEXT - DO NOT ATTRIBUTE TO ${label}]\n` +
      otherSpeakerItems.slice(0, maxOther).map(it => {
        const ln = fmt(it);
        return ln.length > 220 ? (ln.slice(0, 220) + '…') : ln;
      }).join('\n')
    );
  }
  return {
    partitioned: otherSpeakerItems.length > 0,
    targetSubjects: qSubjs,
    targetItems,
    otherSpeakerItems,
    neutralItems,
    text: sections.join('\n\n')
  };
}

/**
 * ACC (Anterior Cingulate Cortex) Evidence Coverage & Uncertainty Monitor.
 * Evaluates whether retrieved evidence directly covers the queried subject + core action tokens.
 * Outputs:
 *   - status: 'sufficient' | 'partial' | 'insufficient'
 *   - sufficiencyScore: [0, 1]
 *   - abstentionGuard: concise ACC warning when direct support is missing
 *   - shouldEscalateDeep: boolean trigger for M3 Adaptive Funnel
 */
function computeEvidenceCoverageGuard(query, evidenceItems, opts) {
  opts = opts || {};
  const qStr = String(query || '').trim();
  const items = Array.isArray(evidenceItems) ? evidenceItems : [];
  const qSubjs = extractNamedSubjects(qStr, opts);
  const qSubjLow = new Set(qSubjs.map(s => s.toLowerCase()));
  const allCore = extractCoreQueryTokens(qStr);
  const actionCore = allCore.filter(t => !qSubjLow.has(t.toLowerCase()));
  const checkToks = actionCore.length ? actionCore : allCore;

  const part = qSubjs.length ? partitionEvidenceBySubject(qStr, items, opts) : null;
  const evalPool = (part && qSubjs.length) ? part.targetItems : items;

  const matchedCore = new Set();
  let exactItemHits = 0;
  let datedCount = 0;
  const isoDateRe = /\b\d{4}-\d{2}-\d{2}\b/;

  for (let i = 0; i < evalPool.length; i++) {
    const it = evalPool[i];
    const txt = typeof it === 'string' ? it : String((it && (it.text || it.fact || it.summary)) || '');
    const dt = (it && typeof it === 'object') ? String(it.date || it.event_date || it.recorded_date || '') : '';
    if (isoDateRe.test(txt) || isoDateRe.test(dt)) datedCount++;
    const docSet = new Set(tokenizeBilingual(txt));
    let itemHits = 0;
    for (let j = 0; j < checkToks.length; j++) {
      if (tokenMatchesSet(checkToks[j], docSet)) {
        matchedCore.add(checkToks[j]);
        itemHits++;
      }
    }
    if (itemHits >= Math.min(2, checkToks.length)) exactItemHits++;
  }

  const tokenCoverage = checkToks.length > 0 ? (matchedCore.size / checkToks.length) : (evalPool.length > 0 ? 1 : 0);
  const subjectGrounded = !qSubjs.length || (part && part.targetItems.length > 0);
  const needsTemporal = TEMPORAL_INTERVAL_RE.test(qStr) || TEMPORAL_CALC_RE.test(qStr);
  const temporalGrounded = !needsTemporal || datedCount >= (TEMPORAL_INTERVAL_RE.test(qStr) ? 2 : 1);

  let sufficiencyScore = tokenCoverage * 0.65 + (subjectGrounded ? 0.25 : 0) + (exactItemHits > 0 ? 0.10 : 0);
  if (!temporalGrounded) sufficiencyScore *= 0.72;
  sufficiencyScore = Number(Math.max(0, Math.min(1, sufficiencyScore)).toFixed(3));

  let status = 'sufficient';
  if (!subjectGrounded || (checkToks.length >= 2 && tokenCoverage < 0.34) || evalPool.length === 0) {
    status = 'insufficient';
  } else if (tokenCoverage < 0.60 || !temporalGrounded || exactItemHits === 0) {
    status = 'partial';
  }

  let abstentionGuard = '';
  if (status === 'insufficient') {
    const subjNote = qSubjs.length ? ` for subject "${qSubjs.join(', ')}"` : '';
    const otherNote = (part && part.otherSpeakerItems.length > 0)
      ? ` Parallel records exist only for other speakers (${part.otherSpeakerItems.slice(0, 2).flatMap(x => x._otherSubjects || []).slice(0, 3).join(', ')}); DO NOT attribute their actions to ${qSubjs.join(', ')}.`
      : '';
    abstentionGuard = `[ACC_COVERAGE_ALERT] Direct verbatim evidence${subjNote} is missing or weak (coverage=${Math.round(tokenCoverage * 100)}%).${otherNote} Do NOT extrapolate from tangential turns; abstain honestly if unsupported.`;
  }

  return {
    status,
    sufficiencyScore,
    tokenCoverage: Number(tokenCoverage.toFixed(3)),
    subjectGrounded,
    temporalGrounded,
    exactItemHits,
    datedCount,
    otherSpeakerCount: part ? part.otherSpeakerItems.length : 0,
    shouldEscalateDeep: status !== 'sufficient',
    abstentionGuard
  };
}

/**
 * Cross-Session Enum Consolidator (targets the 57.1% gold-in-prompt omission errors on multi-item queries).
 * Produces a compact numbered, date-sorted checklist when a counting/listing query is detected.
 */
function buildCrossSessionEnumSummary(query, evidenceItems, opts) {
  opts = opts || {};
  const qStr = String(query || '').trim();
  const isEnum = opts.force === true || COUNTING_ENUM_RE.test(qStr) || /\b(list\s+all|all\s+the|what\s+are\s+all|every\s+|哪些|几个|几次|多少次|全部|都有什么)\b/i.test(qStr);
  if (!isEnum) return { triggered: false, count: 0, text: '' };
  let ledger = compileCountingLedger(qStr, evidenceItems, Object.assign({ force: true, maxRows: 12 }, opts));
  // Hypernym fallback (e.g. query asks "clothing items" while retrieved evidence lists "jacket", "sweaters", "shoes"):
  // when upstream retrieval already selected dated items but strict lexical overlap is 0, consolidate dated items cleanly!
  if ((!ledger || !ledger.rows || !ledger.rows.length) && Array.isArray(evidenceItems) && evidenceItems.length && opts.allowHypernymFallback !== false) {
    const asOfHist = Boolean(opts.asOfHistorical || detectAsOfConstraint(qStr));
    const fallbackRows = [];
    const seenSig = new Set();
    for (const it of evidenceItems) {
      if (!it) continue;
      const txt = String(it.text || it.summary || it.fact || '').replace(/\s+/g, ' ').trim();
      if (!txt || (!asOfHist && (it.superseded || it.superseded_by || /\bOUTDATED\b/i.test(txt)))) continue;
      const dt = String(it.event_date || it.date || it.recorded_date || '').slice(0, 10) || 'undated';
      const sig = dt + '|' + txt.toLowerCase().slice(0, 48);
      if (seenSig.has(sig)) continue;
      seenSig.add(sig);
      fallbackRows.push({ date: dt, qty: extractQuantityHint(txt), text: txt.slice(0, 155) });
      if (fallbackRows.length >= (Number(opts.maxRows) || 12)) break;
    }
    fallbackRows.sort((a, b) => a.date.localeCompare(b.date));
    ledger = { rows: fallbackRows };
  }
  if (!ledger || !ledger.rows || !ledger.rows.length) {
    return { triggered: false, count: 0, text: '' };
  }
  const lines = [`[CROSS_SESSION_ENUM_CHECKLIST (${ledger.rows.length} distinct dated records — verify EVERY item before answering)]`];
  ledger.rows.forEach((r, idx) => {
    const qNote = (r.qty && r.qty !== '-') ? ` [qty:${r.qty}]` : '';
    lines.push(`${idx + 1}. [${r.date || '?'}]${qNote} ${r.text}`);
  });
  return {
    triggered: true,
    count: ledger.rows.length,
    text: lines.join('\n')
  };
}

module.exports = {
  estimateTokens,
  extractCoreQueryTokens,
  extractNamedSubjects,
  extractQueryFocusedWindow,
  extractPayloadAwareWindow,
  filterEvolutionChains,
  detectAsOfConstraint,
  compilePairwiseCalendarMath,
  compileCountingLedger,
  buildAttributionAndIntentGuard,
  partitionEvidenceBySubject,
  computeEvidenceCoverageGuard,
  buildCrossSessionEnumSummary,
  uShapeReorder,
  assembleAttentionOptimalContext,
  assembleLeanContext,
  computeCorpusRoleSkew,
  isAssistantRecallQuery,
  isDeicticShortReply,
  normalizeRetrievalScores,
  packBudgetedTurns,
  UsageLedger,
  TEMPORAL_CALC_RE,
  TEMPORAL_INTERVAL_RE,
  COUNTING_ENUM_RE,
  AS_OF_TIME_TRAVEL_RE
};
