'use strict';
/**
 * Shared zero-dependency bilingual (Chinese + English + alphanumeric) tokenizer & text helpers
 * used across Vault, MemoryStore, ShardedBlockStore, and R3 Materialized Views.
 */

const ZH_STOP_CHARS = new Set(
  '我你他她它的了是吗呢吧啊呀这那有个一在和就都也还又要会说不没很嘛哦嗯对把被让给向从到过着地得上下里来去次事么样只但而或却为以与于太最更挺真什哪怎谁'.split('')
);

const EN_STOP_WORDS = new Set([
  'a','an','the','and','or','but','if','in','on','at','to','for','of','with','by','from','as','is','was','are','were',
  'be','been','being','have','has','had','do','does','did','will','would','shall','should','can','could','might',
  'must','this','that','these','those','i','you','he','she','it','we','they','me','him','her','us','them','my','your',
  'his','its','our','their','mine','yours','hers','ours','theirs','what','which','who','whom','whose','where','when',
  'why','how','all','any','both','each','few','more','most','other','some','such','no','nor','not','only','own','same',
  'so','than','too','very','just','also','about','into','over','after','before','between','out','up','down','off','then',
  'once','here','there','because','while','during','through','above','below','again','further','am','im','ive','dont',
  'didnt','doesnt','cant','wont','isnt','arent','wasnt','werent','thats','youre','theyre','weve','really','like','got',
  'get','going','know','think','thing','things','much','many','still','even','well','back','now','way','one','two','ok',
  'okay','yeah','yes','hey','hi','hello','thanks','thank','please','sure','actually','probably','maybe','pretty'
]);

// Compact irregular verb & plural lemma table (resolves meet/met, buy/bought, go/went, children/child, etc.)
const IRREGULAR_LEMMA = Object.freeze({
  met: 'meet', bought: 'buy', went: 'go', gone: 'go', ate: 'eat', eaten: 'eat',
  saw: 'see', seen: 'see', wrote: 'writ', written: 'writ', spent: 'spend',
  took: 'tak', taken: 'tak', gave: 'giv', given: 'giv', made: 'mak',
  ran: 'run', won: 'win', taught: 'teach', caught: 'catch', brought: 'bring',
  built: 'build', sent: 'send', sold: 'sell', told: 'tell', found: 'find',
  paid: 'pay', kept: 'keep', left: 'leav', felt: 'feel', began: 'begin',
  begun: 'begin', came: 'com', drank: 'drink', drunk: 'drink', drove: 'driv',
  driven: 'driv', flew: 'fly', flown: 'fly', grew: 'grow', grown: 'grow',
  held: 'hold', heard: 'hear', knew: 'know', known: 'know', lost: 'los',
  rode: 'rid', ridden: 'rid', spoke: 'speak', spoken: 'speak', swam: 'swim',
  swum: 'swim', wore: 'wear', worn: 'wear', chose: 'choos', chosen: 'choos',
  broke: 'break', broken: 'break', forgot: 'forget', forgotten: 'forget',
  children: 'child', women: 'woman', men: 'man', mice: 'mous', teeth: 'tooth', feet: 'foot'
});

// Protect common 4-letter -e minimal pairs from collapsing into unrelated words (care!=car, wine!=win, note!=not)
const KEEP_FINAL_E = new Set([
  'note', 'care', 'wine', 'plane', 'made', 'site', 'hate', 'cane', 'pane', 'pine', 'line',
  'fine', 'mine', 'bone', 'cone', 'tone', 'zone', 'code', 'mode', 'node', 'role', 'hole',
  'pole', 'sole', 'rule', 'sale', 'tale', 'male', 'pale', 'cake', 'lake', 'bake', 'sake',
  'wake', 'date', 'gate', 'late', 'mate', 'rate', 'fate', 'base', 'case', 'vase', 'rose',
  'nose', 'pose', 'hose', 'pipe', 'ripe', 'type', 'wipe', 'core', 'more', 'sore', 'wore',
  'bare', 'dare', 'fare', 'hare', 'mare', 'rare', 'ware', 'file', 'mile', 'pile', 'tile',
  'home', 'dome', 'rome', 'name', 'fame', 'game', 'same', 'tame', 'page', 'cage', 'rage', 'sage'
]);

function stemEn(w) {
  if (Object.prototype.hasOwnProperty.call(IRREGULAR_LEMMA, w)) return IRREGULAR_LEMMA[w];
  if (w.length <= 3) return w;
  if (w.endsWith('ations') && w.length > 8 && w !== 'vacations') return w.slice(0, -4);
  if (w.endsWith('ation') && w.length > 7 && w !== 'vacation') return w.slice(0, -3);
  // Unify -ie / -ies / -ied (movie/movies -> movi, cookie/cookies -> cooki, studied -> studi)
  if (w.endsWith('ied') && w.length > 4) return w.slice(0, -3) + 'i';
  if (w.endsWith('ies') && w.length > 4) return w.slice(0, -3) + 'i';
  if (w.endsWith('ie') && w.length > 4) return w.slice(0, -1);
  if (w.endsWith('ing') && w.length > 5) {
    let base = w.slice(0, -3);
    // Do NOT strip natural double l/f/s/z or short 3-letter roots (call/fill/add/tell/install)
    if (base.length >= 4 && /([bcdghkmnpqrtvwx])\1$/.test(base)) base = base.slice(0, -1);
    return base;
  }
  if (w.endsWith('ed') && w.length > 4) {
    let base = w.slice(0, -2);
    if (base.length >= 4 && /([bcdghkmnpqrtvwx])\1$/.test(base)) base = base.slice(0, -1);
    return base;
  }
  if (w.endsWith('es') && w.length > 4 && !/(ss|us)$/.test(w)) {
    const base = /(ches|shes|xes|zes|ses)$/.test(w) ? w.slice(0, -2) : w.slice(0, -1);
    if (base.length >= 4 && base.endsWith('e') && !KEEP_FINAL_E.has(base) && !/(ee|ie|ye|oe)$/.test(base)) return base.slice(0, -1);
    return base;
  }
  if (w.endsWith('s') && w.length > 3 && !/(ss|us|is)$/.test(w)) {
    const base = w.slice(0, -1);
    if (base.endsWith('ie') && base.length > 4) return base.slice(0, -1);
    if (base.length >= 4 && base.endsWith('e') && !KEEP_FINAL_E.has(base) && !/(ee|ie|ye|oe)$/.test(base)) return base.slice(0, -1);
    return base;
  }
  // Normalize silent trailing -e (hike/hiking/hiked, move/moving/moved) while protecting minimal pairs
  if (w.length >= 4 && w.endsWith('e') && !KEEP_FINAL_E.has(w) && !/(ee|ie|ye|oe)$/.test(w)) return w.slice(0, -1);
  // Normalize consonant + y -> i (study/studied -> studi, hobby/hobbies -> hobbi)
  if (w.length >= 4 && /[bcdfghjklmnpqrstvwxz]y$/.test(w)) return w.slice(0, -1) + 'i';
  return w;
}

/**
 * Extract stemmed lowercase English / alphanumeric content tokens (stop-words removed).
 * Also preserves compact date keys (ymdYYYYMMDD / ymYYYYMM) so anchored dates match cleanly.
 */
function extractEnTokens(text) {
  const s = String(text || '').toLowerCase();
  const out = [];
  // Emit compact ISO date keys for YYYY-MM-DD / YYYY-MM before punctuation splitting
  const isoRe = /\b(20\d{2})-(0[1-9]|1[0-2])(?:-(0[1-9]|[12]\d|3[01]))?\b/g;
  let dm;
  while ((dm = isoRe.exec(s)) !== null) {
    out.push('ym' + dm[1] + dm[2]);
    if (dm[3]) out.push('ymd' + dm[1] + dm[2] + dm[3]);
  }
  const raw = s.match(/[a-z0-9]+/g);
  if (!raw) return out;
  for (let i = 0; i < raw.length; i++) {
    const w = raw[i];
    if (w.length < 2) continue;
    if (EN_STOP_WORDS.has(w)) continue;
    const st = stemEn(w);
    // Only filter stopwords BEFORE stemming (prevents deleting note->not, evening->even, outing->out!)
    if (st.length >= 2) out.push(st);
  }
  return out;
}

/**
 * Extract Chinese non-stop unigrams + non-stop bigrams.
 */
function extractZhTokens(text) {
  const s = String(text || '');
  const runs = s.match(/[\u4e00-\u9fa5]+/g);
  if (!runs) return [];
  const out = [];
  for (let r = 0; r < runs.length; r++) {
    const run = runs[r];
    for (let i = 0; i < run.length; i++) {
      const ch = run[i];
      if (!ZH_STOP_CHARS.has(ch)) out.push(ch);
      if (i + 1 < run.length) {
        const ch2 = run[i + 1];
        if (!ZH_STOP_CHARS.has(ch) && !ZH_STOP_CHARS.has(ch2)) out.push(ch + ch2);
      }
    }
  }
  return out;
}

/**
 * Unified bilingual word/subword tokenizer for BM25 / TF-IDF indexing.
 */
function tokenizeBilingual(text) {
  const en = extractEnTokens(text);
  const zh = extractZhTokens(text);
  return en.length && zh.length ? en.concat(zh) : (en.length ? en : zh);
}

/**
 * Character n-gram tokenizer (CJK non-stop bigrams + English content word 3-grams)
 * for typo/morphology resilience (e.g. "educaton" <-> "education").
 */
function tokenizeCharNgrams(text, n) {
  n = n || 3;
  const parts = String(text || '').toLowerCase().match(/[\u4e00-\u9fa5]+|[a-z0-9]+/g);
  if (!parts || !parts.length) return [];
  const out = [];
  for (let p = 0; p < parts.length; p++) {
    const w = parts[p];
    if (!w) continue;
    if (/^[\u4e00-\u9fa5]+$/.test(w)) {
      if (w.length === 1) {
        if (!ZH_STOP_CHARS.has(w)) out.push(w);
      } else {
        for (let i = 0; i <= w.length - 2; i++) {
          const g = w.slice(i, i + 2);
          if (!ZH_STOP_CHARS.has(g[0]) && !ZH_STOP_CHARS.has(g[1])) out.push(g);
        }
      }
    } else {
      if (w.length < 2 || EN_STOP_WORDS.has(w)) continue;
      if (w.length <= n) out.push(w);
      else {
        for (let i = 0; i <= w.length - n; i++) out.push(w.slice(i, i + n));
      }
    }
  }
  return out;
}

/**
 * Split long text into overlapping segments so facts past 400 chars are never truncated away.
 */
function chunkMessage(text, maxChars, stride) {
  const s = String(text || '').trim();
  maxChars = maxChars || 400;
  stride = stride || 320;
  if (!s) return [];
  if (s.length <= maxChars) return [s];
  const chunks = [];
  for (let pos = 0; pos < s.length; pos += stride) {
    const seg = s.slice(pos, pos + maxChars).trim();
    if (seg) chunks.push(seg);
    if (pos + maxChars >= s.length) break;
  }
  return chunks;
}

function isUtcDateMode(opts) {
  if (opts && typeof opts === 'object' && typeof opts.utc === 'boolean') return opts.utc;
  if (typeof opts === 'boolean') return opts;
  const env = String(process.env.KEPT_DATE_TZ || '').toUpperCase().trim();
  return env === 'UTC' || env === 'GMT' || env === 'Z';
}

function _calendarNoonUtcMs(ms, opts) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n <= 0) return 0;
  const d = new Date(n);
  if (isUtcDateMode(opts)) {
    return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate(), 12, 0, 0, 0);
  }
  return Date.UTC(d.getFullYear(), d.getMonth(), d.getDate(), 12, 0, 0, 0);
}

function formatDateTag(ms, opts) {
  const n = Number(ms);
  if (!Number.isFinite(n) || n <= 0) return '';
  const d = new Date(n);
  const p2 = (x) => (x < 10 ? '0' + x : String(x));
  if (isUtcDateMode(opts)) {
    return d.getUTCFullYear() + '-' + p2(d.getUTCMonth() + 1) + '-' + p2(d.getUTCDate());
  }
  return d.getFullYear() + '-' + p2(d.getMonth() + 1) + '-' + p2(d.getDate());
}

const EN_MONTH_NAMES = ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'];
const CN_NUM_MAP = { '一': 1, '两': 2, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10 };
const EN_NUM_MAP = { a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10 };

function parseCnInt(s) {
  const raw = String(s || '').trim();
  if (!raw) return NaN;
  if (/^\d+$/.test(raw)) return Number(raw);
  if (CN_NUM_MAP[raw] != null) return CN_NUM_MAP[raw];
  // Handle Chinese 11..99 (e.g. 十二, 二十, 二十三)
  const m = raw.match(/^([一两二三四五六七八九])?十([一二三四五六七八九])?$/);
  if (m) {
    const tens = m[1] ? (CN_NUM_MAP[m[1]] || 0) : 1;
    const ones = m[2] ? (CN_NUM_MAP[m[2]] || 0) : 0;
    return tens * 10 + ones;
  }
  return NaN;
}

function shiftDateMs(baseMs, deltaDays, deltaMonths, deltaYears) {
  const src = new Date(baseMs);
  const origDay = src.getUTCDate();
  const totalMonths = src.getUTCFullYear() * 12 + src.getUTCMonth() + (Number(deltaYears) || 0) * 12 + (Number(deltaMonths) || 0);
  const ty = Math.floor(totalMonths / 12);
  const tm = ((totalMonths % 12) + 12) % 12;
  const maxDayInMonth = new Date(Date.UTC(ty, tm + 1, 0)).getUTCDate();
  const clampedDay = Math.min(origDay, maxDayInMonth);
  let ms = Date.UTC(ty, tm, clampedDay, 12, 0, 0);
  if (deltaDays) ms += Number(deltaDays) * 86400000;
  return new Date(ms);
}

function isValidIsoDate(s) {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(s)) return false;
  const ms = Date.parse(s + 'T00:00:00Z');
  return Number.isFinite(ms) && fmtUtcYmd(new Date(ms)) === s;
}

function fmtUtcYmd(d) {
  const p2 = (x) => (x < 10 ? '0' + x : String(x));
  return d.getUTCFullYear() + '-' + p2(d.getUTCMonth() + 1) + '-' + p2(d.getUTCDate());
}

function fmtUtcYm(d) {
  const p2 = (x) => (x < 10 ? '0' + x : String(x));
  return d.getUTCFullYear() + '-' + p2(d.getUTCMonth() + 1);
}

/**
 * 写入/展示期纯本地相对时间锚定（零 LLM 成本，绝不修改原文）：
 * 根据消息时间戳 atMs，把文本中的「昨天 / 上周 / last month / 3 days ago」等相对时间解析成绝对日期，
 * 返回：
 *   - anchors: ["yesterday=2023-05-07", ...]（供召回上下文附注）
 *   - dateTokens: ["ymd20230507", "ym202305", "may", "2023"]（与 extractEnTokens 完全一致，可 100% 命中！）
 *   - suffix: 可直接拼接到展示文本末尾的简短锚定标签
 */
function annotateRelativeDates(text, atMs, opts) {
  const rawBase = Number(atMs);
  const src = String(text || '');
  if (!src || !Number.isFinite(rawBase) || rawBase <= 0) {
    return { anchors: [], dateTokens: [], suffix: '' };
  }
  const base = _calendarNoonUtcMs(rawBase, opts);
  const anchors = [];
  const seenAnchor = new Set();
  const tokSet = new Set();

  const addAnchor = (label, d, grain) => {
    const val = grain === 'y' ? String(d.getUTCFullYear()) : grain === 'm' ? fmtUtcYm(d) : fmtUtcYmd(d);
    const pair = label + '=' + val;
    if (seenAnchor.has(pair)) return;
    seenAnchor.add(pair);
    anchors.push(pair);
    const yStr = String(d.getUTCFullYear());
    const mStr = String(d.getUTCMonth() + 1).padStart(2, '0');
    const dStr = String(d.getUTCDate()).padStart(2, '0');
    tokSet.add(yStr);
    if (grain !== 'y') {
      tokSet.add('ym' + yStr + mStr);
      tokSet.add(stemEn(EN_MONTH_NAMES[d.getUTCMonth()]));
    }
    if (grain === 'd') tokSet.add('ymd' + yStr + mStr + dStr);
  };

  // 中文相对时间
  if (/大前天/.test(src)) addAnchor('大前天', shiftDateMs(base, -3, 0, 0), 'd');
  else if (/前天/.test(src)) addAnchor('前天', shiftDateMs(base, -2, 0, 0), 'd');
  if (/昨天|昨日/.test(src)) addAnchor('昨天', shiftDateMs(base, -1, 0, 0), 'd');
  if (/明天|明日/.test(src)) addAnchor('明天', shiftDateMs(base, 1, 0, 0), 'd');
  if (/后天/.test(src)) addAnchor('后天', shiftDateMs(base, 2, 0, 0), 'd');
  if (/上上周/.test(src)) addAnchor('上上周', shiftDateMs(base, -14, 0, 0), 'd');
  else if (/上周|上星期/.test(src)) addAnchor('上周', shiftDateMs(base, -7, 0, 0), 'd');
  if (/下周|下星期/.test(src)) addAnchor('下周', shiftDateMs(base, 7, 0, 0), 'd');
  if (/上个月|上月/.test(src)) addAnchor('上个月', shiftDateMs(base, 0, -1, 0), 'm');
  if (/下个月|下月/.test(src)) addAnchor('下个月', shiftDateMs(base, 0, 1, 0), 'm');
  if (/前年/.test(src)) addAnchor('前年', shiftDateMs(base, 0, 0, -2), 'y');
  else if (/去年/.test(src)) addAnchor('去年', shiftDateMs(base, 0, 0, -1), 'y');
  if (/明年/.test(src)) addAnchor('明年', shiftDateMs(base, 0, 0, 1), 'y');

  let m;
  const cnDaysAgoRe = /(?:^|[^\d])(\d{1,2}|[一两二三四五六七八九十]{1,3})天前/g;
  while ((m = cnDaysAgoRe.exec(src)) !== null) {
    const n = parseCnInt(m[1]);
    if (n >= 1 && n <= 60) addAnchor(m[1] + '天前', shiftDateMs(base, -n, 0, 0), 'd');
  }
  const cnWeeksAgoRe = /(?:^|[^\d])(\d{1,2}|[一两二三四五六七八九十]{1,3})(?:个)?(?:周|星期|礼拜)前/g;
  while ((m = cnWeeksAgoRe.exec(src)) !== null) {
    const n = parseCnInt(m[1]);
    if (n >= 1 && n <= 24) addAnchor(m[1] + '周前', shiftDateMs(base, -n * 7, 0, 0), 'd');
  }
  const cnMonthsAgoRe = /(?:^|[^\d])(\d{1,2}|[一两二三四五六七八九十]{1,3})个月前/g;
  while ((m = cnMonthsAgoRe.exec(src)) !== null) {
    const n = parseCnInt(m[1]);
    if (n >= 1 && n <= 24) addAnchor(m[1] + '个月前', shiftDateMs(base, 0, -n, 0), 'm');
  }
  const cnYearsAgoRe = /(?:^|[^\d])(\d{1,2}|[一两二三四五六七八九十]{1,3})年前/g;
  while ((m = cnYearsAgoRe.exec(src)) !== null) {
    const n = parseCnInt(m[1]);
    if (n >= 1 && n <= 20) addAnchor(m[1] + '年前', shiftDateMs(base, 0, 0, -n), 'y');
  }

  // 英文相对时间
  const low = src.toLowerCase();
  if (/\byesterday\b/.test(low)) addAnchor('yesterday', shiftDateMs(base, -1, 0, 0), 'd');
  if (/\btomorrow\b/.test(low)) addAnchor('tomorrow', shiftDateMs(base, 1, 0, 0), 'd');
  if (/\blast\s+week\b/.test(low)) addAnchor('last week', shiftDateMs(base, -7, 0, 0), 'd');
  if (/\bnext\s+week\b/.test(low)) addAnchor('next week', shiftDateMs(base, 7, 0, 0), 'd');
  if (/\blast\s+month\b/.test(low)) addAnchor('last month', shiftDateMs(base, 0, -1, 0), 'm');
  if (/\bnext\s+month\b/.test(low)) addAnchor('next month', shiftDateMs(base, 0, 1, 0), 'm');
  if (/\blast\s+year\b/.test(low)) addAnchor('last year', shiftDateMs(base, 0, 0, -1), 'y');
  if (/\bnext\s+year\b/.test(low)) addAnchor('next year', shiftDateMs(base, 0, 0, 1), 'y');
  if (/\blast\s+weekend\b/.test(low)) {
    const dow = new Date(base).getUTCDay();
    const back = dow === 0 ? 8 : (dow === 6 ? 7 : dow + 1);
    addAnchor('last weekend', shiftDateMs(base, -back, 0, 0), 'd');
  }

  const enDaysAgoRe = /\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+days?\s+ago\b/g;
  while ((m = enDaysAgoRe.exec(low)) !== null) {
    const n = EN_NUM_MAP[m[1]] || Number(m[1]);
    if (n >= 1 && n <= 60) addAnchor(m[0], shiftDateMs(base, -n, 0, 0), 'd');
  }
  const enWeeksAgoRe = /\b(\d{1,2}|a|an|one|two|three|four|five|six)\s+weeks?\s+ago\b/g;
  while ((m = enWeeksAgoRe.exec(low)) !== null) {
    const n = EN_NUM_MAP[m[1]] || Number(m[1]);
    if (n >= 1 && n <= 24) addAnchor(m[0], shiftDateMs(base, -n * 7, 0, 0), 'd');
  }
  const enMonthsAgoRe = /\b(\d{1,2}|a|an|one|two|three|four|five|six)\s+months?\s+ago\b/g;
  while ((m = enMonthsAgoRe.exec(low)) !== null) {
    const n = EN_NUM_MAP[m[1]] || Number(m[1]);
    if (n >= 1 && n <= 24) addAnchor(m[0], shiftDateMs(base, 0, -n, 0), 'm');
  }
  const enYearsAgoRe = /\b(\d{1,2}|a|an|one|two|three|four|five)\s+years?\s+ago\b/g;
  while ((m = enYearsAgoRe.exec(low)) !== null) {
    const n = EN_NUM_MAP[m[1]] || Number(m[1]);
    if (n >= 1 && n <= 20) addAnchor(m[0], shiftDateMs(base, 0, 0, -n), 'y');
  }

  const trimmed = anchors.slice(0, 3);
  const suffix = trimmed.length ? (' [DateRef: ' + trimmed.join(', ') + ']') : '';
  return { anchors: trimmed, dateTokens: Array.from(tokSet), suffix };
}

// ---------------- Kept 3.5: 显式时间区间解析器（借鉴 Hindsight TEMPR，0ms 纯本地双语） ----------------
const MONTH_PARSE_MAP = {
  january: 0, jan: 0, february: 1, feb: 1, march: 2, mar: 2, april: 3, apr: 3,
  may: 4, june: 5, jun: 5, july: 6, jul: 6, august: 7, aug: 7,
  september: 8, sep: 8, sept: 8, october: 9, oct: 9, november: 10, nov: 10, december: 11, dec: 11
};
const NUM_WORD_EXT = Object.assign({}, EN_NUM_MAP, {
  couple: 2, few: 3, several: 3, dozen: 12, half: 0.5,
  eleven: 11, twelve: 12, fortnight: 14
});

function _utcDayStart(y, m, d) { return Date.UTC(y, m, d, 0, 0, 0, 0); }
function _utcDayEnd(y, m, d) { return Date.UTC(y, m, d, 23, 59, 59, 999); }
function _monthRange(y, m) {
  const s = _utcDayStart(y, m, 1);
  const e = Date.UTC(y, m + 1, 0, 23, 59, 59, 999);
  return { startMs: s, endMs: e };
}

function _mkRange(startMs, endMs, label, coreStartMs, coreEndMs) {
  const sn = startMs instanceof Date ? startMs.getTime() : Number(startMs);
  const en = endMs instanceof Date ? endMs.getTime() : Number(endMs);
  if (!Number.isFinite(sn) || !Number.isFinite(en)) return null;
  const s = Math.min(sn, en);
  const e = Math.max(sn, en);
  const cs = coreStartMs != null ? (coreStartMs instanceof Date ? coreStartMs.getTime() : Number(coreStartMs)) : s;
  const ce = coreEndMs != null ? (coreEndMs instanceof Date ? coreEndMs.getTime() : Number(coreEndMs)) : e;
  return {
    startMs: s,
    endMs: e,
    startDate: fmtUtcYmd(new Date(s)),
    endDate: fmtUtcYmd(new Date(e)),
    coreStartDate: fmtUtcYmd(new Date(Math.min(cs, ce))),
    coreEndDate: fmtUtcYmd(new Date(Math.max(cs, ce))),
    label: label || ''
  };
}

/**
 * 将自然语言问句中的显式或相对时间条件解析为硬时间窗 [startDate, endDate]（0ms，零 API 调用）。
 * 作为 Kept 3.5 的第 4 路正交检索通道（语义 + BM25 + PPR图 + 时间区间），专治时间推理与时间窗内计数漏项。
 */
function parseTemporalRange(query, refMs, opts) {
  const raw = String(query || '').trim();
  if (!raw) return null;
  const low = raw.toLowerCase();
  const base = Number(refMs) > 0 ? _calendarNoonUtcMs(refMs, opts) : 0;
  const refDate = base > 0 ? new Date(base) : null;
  const refYear = refDate ? refDate.getUTCFullYear() : 0;
  const refMonth = refDate ? refDate.getUTCMonth() : -1;
  const DAY = 86400000;

  // 1) 相对时间窗："in the past/last N days/weeks/months/years" / "过去N天/周/月" / "最近N天/周/月"
  if (base > 0) {
    let m = low.match(/\b(?:in\s+the\s+)?(?:past|last|over\s+the\s+last|over\s+the\s+past|within\s+the\s+(?:last|past))\s+(\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple(?:\s+of)?|few|several)\s+(days?|weeks?|months?|years?)\b/);
    if (m) {
      const w = m[1].replace(/\s+of$/, '');
      const n = NUM_WORD_EXT[w] || Number(w);
      if (n > 0 && n <= 60) {
        const u = m[2];
        let s, coreS;
        if (u.startsWith('day')) { coreS = shiftDateMs(base, -Math.ceil(n), 0, 0); s = shiftDateMs(base, -Math.ceil(n) - 1, 0, 0); }
        else if (u.startsWith('week')) { coreS = shiftDateMs(base, -Math.ceil(n * 7), 0, 0); s = shiftDateMs(base, -Math.ceil(n * 7) - 1, 0, 0); }
        else if (u.startsWith('month')) { coreS = shiftDateMs(base, 0, -Math.ceil(n), 0); s = shiftDateMs(base, -2, -Math.ceil(n), 0); }
        else { coreS = shiftDateMs(base, 0, 0, -Math.ceil(n)); s = shiftDateMs(base, -2, 0, -Math.ceil(n)); }
        return _mkRange(s, base + DAY, m[0], coreS, base);
      }
    }
    m = raw.match(/(?:过去|最近|近)\s*(\d{1,2}|[一两二三四五六七八九十]{1,3})\s*(天|日|周|星期|个月|月|年)/);
    if (m) {
      const n = parseCnInt(m[1]);
      if (n > 0 && n <= 60) {
        const u = m[2];
        let s, coreS;
        if (u === '天' || u === '日') { coreS = shiftDateMs(base, -n, 0, 0); s = shiftDateMs(base, -n - 1, 0, 0); }
        else if (u === '周' || u === '星期') { coreS = shiftDateMs(base, -n * 7, 0, 0); s = shiftDateMs(base, -n * 7 - 1, 0, 0); }
        else if (u.includes('月')) { coreS = shiftDateMs(base, 0, -n, 0); s = shiftDateMs(base, -2, -n, 0); }
        else { coreS = shiftDateMs(base, 0, 0, -n); s = shiftDateMs(base, -2, 0, -n); }
        return _mkRange(s, base + DAY, m[0], coreS, base);
      }
    }
    // "N days/weeks/months ago"
    m = low.match(/\b(\d{1,2}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|couple(?:\s+of)?)\s+(days?|weeks?|months?|years?)\s+ago\b/);
    if (m) {
      const w = m[1].replace(/\s+of$/, '');
      const n = NUM_WORD_EXT[w] || Number(w);
      if (n > 0 && n <= 36) {
        const u = m[2];
        let center, padDays;
        if (u.startsWith('day')) { center = shiftDateMs(base, -n, 0, 0).getTime(); padDays = Math.max(2, Math.ceil(n * 0.25)); }
        else if (u.startsWith('week')) { center = shiftDateMs(base, -n * 7, 0, 0).getTime(); padDays = Math.max(4, Math.ceil(n * 2)); }
        else if (u.startsWith('month')) { center = shiftDateMs(base, 0, -n, 0).getTime(); padDays = Math.max(12, Math.ceil(n * 8)); }
        else { center = shiftDateMs(base, 0, 0, -n).getTime(); padDays = 45; }
        return _mkRange(center - padDays * DAY, center + padDays * DAY, m[0]);
      }
    }
    // Specific forms BEFORE coarse ones: 今年N月 / 去年N月 / 上周六 / 上上周
    m = raw.match(/(今年|去年)\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*[日号])?/);
    if (m) {
      const y = m[1] === '去年' ? refYear - 1 : refYear;
      const mon = Number(m[2]) - 1;
      const day = m[3] ? Number(m[3]) : 0;
      if (mon >= 0 && mon <= 11) {
        if (day >= 1 && day <= 31) return _mkRange(_utcDayStart(y, mon, day) - 2 * DAY, _utcDayEnd(y, mon, day) + 2 * DAY, m[0], _utcDayStart(y, mon, day), _utcDayEnd(y, mon, day));
        const r = _monthRange(y, mon);
        return _mkRange(r.startMs - DAY, r.endMs + DAY, m[0], r.startMs, r.endMs);
      }
    }
    const zhWd = { '日': 0, '天': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6 };
    m = raw.match(/上(?:周|星期|礼拜)([日天一二三四五六])/);
    if (m) {
      const targetDow = zhWd[m[1]];
      const refDow = refDate.getUTCDay();
      let back = (refDow - targetDow + 7) % 7;
      if (back === 0) back = 7;
      const center = shiftDateMs(base, -back, 0, 0).getTime();
      return _mkRange(center - 3 * DAY, center + 3 * DAY, m[0]);
    }
    if (/上上周/.test(raw)) return _mkRange(base - 18 * DAY, base - 10 * DAY, '上上周');
    if (/\byesterday\b|昨天|昨日/.test(low)) return _mkRange(base - 2 * DAY, base, 'yesterday');
    if (/\blast\s+week\b|上周|上星期/.test(low)) return _mkRange(base - 11 * DAY, base - 2 * DAY, 'last week');
    if (/\bthis\s+week\b|这周|本周/.test(low)) return _mkRange(base - 7 * DAY, base + DAY, 'this week');
    if (/\blast\s+month\b|上个月|上月/.test(low)) {
      const d = shiftDateMs(base, 0, -1, 0);
      const r = _monthRange(d.getUTCFullYear(), d.getUTCMonth());
      return _mkRange(r.startMs - 2 * DAY, r.endMs + 2 * DAY, 'last month', r.startMs, r.endMs);
    }
    if (/\bthis\s+month\b|这个月|本月/.test(low)) {
      const r = _monthRange(refDate.getUTCFullYear(), refDate.getUTCMonth());
      return _mkRange(r.startMs, base + DAY, 'this month', r.startMs, base);
    }
    if (/\blast\s+year\b|去年/.test(low)) {
      const y = refYear - 1;
      return _mkRange(_utcDayStart(y, 0, 1), _utcDayEnd(y, 11, 31), 'last year');
    }
    if (/\b(?:in\s+)?this\s+year\b|今年/.test(low)) {
      return _mkRange(_utcDayStart(refYear, 0, 1), base + DAY, 'this year', _utcDayStart(refYear, 0, 1), base);
    }
    // "last Monday / last Saturday"
    const wdMap = { sunday: 0, sun: 0, monday: 1, mon: 1, tuesday: 2, tue: 2, tues: 2, wednesday: 3, wed: 3, thursday: 4, thu: 4, thurs: 4, friday: 5, fri: 5, saturday: 6, sat: 6 };
    m = low.match(/\blast\s+(sunday|monday|tuesday|wednesday|thursday|friday|saturday)\b/);
    if (m) {
      const targetDow = wdMap[m[1]];
      const refDow = refDate.getUTCDay();
      let back = (refDow - targetDow + 7) % 7;
      if (back === 0) back = 7;
      const center = shiftDateMs(base, -back, 0, 0).getTime();
      return _mkRange(center - 3 * DAY, center + 3 * DAY, m[0]);
    }
  }

  // 2) 显式起止月份区间："between Jan and Mar 2023" / "between Dec 2022 and Feb" / "2023年1月到3月"
  let m = raw.match(/(20\d{2})\s*年\s*(\d{1,2})\s*月\s*(?:到|至|-|~)\s*(?:(20\d{2})\s*年\s*)?(\d{1,2})\s*月/);
  if (m) {
    const y1 = Number(m[1]), m1 = Number(m[2]) - 1, m2 = Number(m[4]) - 1;
    const y2 = m[3] ? Number(m[3]) : (m1 > m2 ? y1 + 1 : y1);
    if (m1 >= 0 && m1 <= 11 && m2 >= 0 && m2 <= 11) {
      const cs = _utcDayStart(y1, m1, 1), ce = _monthRange(y2, m2).endMs;
      return _mkRange(cs - DAY, ce + DAY, m[0], cs, ce);
    }
  }
  m = low.match(/\b(?:between|from)\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?(?:,?\s*(20\d{2}))?\s+(?:and|to|through|until|-)\s+(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?(?:,?\s*(20\d{2}))?\b/);
  if (m) {
    const m1 = MONTH_PARSE_MAP[m[1]], d1 = m[2] ? Number(m[2]) : 1;
    const m2 = MONTH_PARSE_MAP[m[4]], d2 = m[5] ? Number(m[5]) : 0;
    let y1, y2;
    if (m[3] && !m[6]) {
      y1 = Number(m[3]);
      y2 = m1 > m2 ? y1 + 1 : y1;
    } else {
      y2 = Number(m[6] || m[3] || refYear || 0);
      y1 = Number(m[3] || (m1 > m2 && y2 ? y2 - 1 : y2));
    }
    if (y1 >= 2000 && y2 >= 2000) {
      const cs = _utcDayStart(y1, m1, d1);
      const ce = d2 > 0 ? _utcDayEnd(y2, m2, d2) : _monthRange(y2, m2).endMs;
      return _mkRange(cs - DAY, ce + DAY, m[0], cs, ce);
    }
  }

  // 3) 显式 YYYY-MM-DD（±2天缓冲）
  const isoDates = raw.match(/\b(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b/g);
  if (isoDates && isoDates.length >= 2) {
    const msList = isoDates.filter(isValidIsoDate).map(s => Date.parse(s + 'T00:00:00Z'));
    if (msList.length >= 2) return _mkRange(Math.min(...msList) - 2 * DAY, Math.max(...msList) + 2 * DAY, isoDates[0] + '..' + isoDates[isoDates.length - 1], Math.min(...msList), Math.max(...msList));
  } else if (isoDates && isoDates.length === 1 && isValidIsoDate(isoDates[0])) {
    const ms = Date.parse(isoDates[0] + 'T00:00:00Z');
    if (Number.isFinite(ms)) return _mkRange(ms - 2 * DAY, ms + 2 * DAY, isoDates[0], ms, ms);
  }

  // 4) 季节 + 年份："summer of 2023" / "spring 2023"
  m = low.match(/\b(spring|summer|fall|autumn|winter)\s+(?:of\s+)?(20\d{2})\b/);
  if (m) {
    const y = Number(m[2]);
    const sm = m[1] === 'spring' ? [2, 4] : m[1] === 'summer' ? [5, 7] : (m[1] === 'winter' ? [11, 1] : [8, 10]);
    if (m[1] === 'winter') return _mkRange(_utcDayStart(y - 1, 11, 1), _monthRange(y, 1).endMs, m[0]);
    return _mkRange(_utcDayStart(y, sm[0], 1), _monthRange(y, sm[1]).endMs, m[0]);
  }

  // 5) 显式月份 + 年份："in May 2023" / "May, 2023" / "2023年5月"
  m = low.match(/\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?,?\s+(20\d{2})\b/);
  if (m) {
    const mon = MONTH_PARSE_MAP[m[1]];
    const day = m[2] ? Number(m[2]) : 0;
    const y = Number(m[3]);
    if (day >= 1 && day <= 31) return _mkRange(_utcDayStart(y, mon, day) - 2 * DAY, _utcDayEnd(y, mon, day) + 2 * DAY, m[0], _utcDayStart(y, mon, day), _utcDayEnd(y, mon, day));
    const r = _monthRange(y, mon);
    return _mkRange(r.startMs - DAY, r.endMs + DAY, m[0], r.startMs, r.endMs);
  }
  m = raw.match(/(20\d{2})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*[日号])?/);
  if (m) {
    const y = Number(m[1]), mon = Number(m[2]) - 1, day = m[3] ? Number(m[3]) : 0;
    if (mon >= 0 && mon <= 11) {
      if (day >= 1 && day <= 31) return _mkRange(_utcDayStart(y, mon, day) - 2 * DAY, _utcDayEnd(y, mon, day) + 2 * DAY, m[0], _utcDayStart(y, mon, day), _utcDayEnd(y, mon, day));
      const r = _monthRange(y, mon);
      return _mkRange(r.startMs - DAY, r.endMs + DAY, m[0], r.startMs, r.endMs);
    }
  }

  // 6) 纯年份："in 2022" / "2022年"
  m = raw.match(/(?:\bin\s+(20\d{2})\b|(20\d{2})\s*年)/i);
  if (m) {
    const y = Number(m[1] || m[2]);
    if (y >= 2015 && y <= 2035) return _mkRange(_utcDayStart(y, 0, 1), _utcDayEnd(y, 11, 31), String(y));
  }

  // 7) 无年份单月（"in January" / "during March" / "1月"），按参考时间自动推断最近已过年份
  if (refYear > 0) {
    m = low.match(/\b(?:in|during|for)\s+(january|february|march|april|may|june|july|august|september|october|november|december)\b/);
    if (m) {
      const mon = MONTH_PARSE_MAP[m[1]];
      const y = (refMonth >= 0 && mon > refMonth) ? (refYear - 1) : refYear;
      const r = _monthRange(y, mon);
      return _mkRange(r.startMs - DAY, r.endMs + DAY, m[0] + ' ' + y, r.startMs, r.endMs);
    }
    m = raw.match(/(?:^|[^\d])(1[0-2]|[1-9])\s*月份?(?:里|中|内|看|去|买|做|发生|的)/);
    if (m) {
      const mon = Number(m[1]) - 1;
      if (mon >= 0 && mon <= 11) {
        const y = (refMonth >= 0 && mon > refMonth) ? (refYear - 1) : refYear;
        const r = _monthRange(y, mon);
        return _mkRange(r.startMs - DAY, r.endMs + DAY, y + '-' + String(mon + 1).padStart(2, '0'), r.startMs, r.endMs);
      }
    }
  }

  return null;
}

/**
 * 判断 YYYY-MM-DD 或 YYYY-MM 日期字符串是否落入 temporalRange（粗粒度年月使用未加 ±1d 缓冲的 core 边界防漏进邻月/邻年！）
 */
function dateStrInRange(dateStr, range) {
  if (!dateStr || !range || !range.startDate || !range.endDate) return false;
  const s = String(dateStr).trim();
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) {
    return s >= range.startDate && s <= range.endDate;
  }
  const cStart = range.coreStartDate || range.startDate;
  const cEnd = range.coreEndDate || range.endDate;
  if (/^\d{4}-\d{2}$/.test(s)) {
    return (s + '-31') >= cStart && (s + '-01') <= cEnd;
  }
  if (/^\d{4}$/.test(s)) {
    return (s + '-12-31') >= cStart && (s + '-01-01') <= cEnd;
  }
  return false;
}

/**
 * Kept 3.6: 0ms 精确天数差预计算（校验合法日历日期，拒绝 2023-02-30 等非法溢出日期）
 */
function formatDaysDeltaTag(dateStr, refMs, opts) {
  if (!dateStr || !(Number(refMs) > 0)) return '';
  const s = String(dateStr).trim();
  if (!isValidIsoDate(s)) return '';
  const evMs = Date.parse(s + 'T00:00:00Z');
  if (!Number.isFinite(evMs)) return '';
  const rd = new Date(Number(refMs));
  const refDayMs = isUtcDateMode(opts)
    ? Date.UTC(rd.getUTCFullYear(), rd.getUTCMonth(), rd.getUTCDate())
    : Date.UTC(rd.getFullYear(), rd.getMonth(), rd.getDate());
  const days = Math.round((refDayMs - evMs) / 86400000);
  if (Math.abs(days) > 36500) return '';
  if (days === 0) return 'same day';
  if (days > 0) {
    const wks = days >= 14 ? `, ${(days / 7).toFixed(1)}w` : '';
    return `${days}d${wks} before ref`;
  }
  return `${-days}d after ref`;
}

const WORD_NUM_MAP = {
  a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7,
  eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12, couple: 2, few: 3,
  一: 1, 两: 2, 二: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10
};

function _parseSmallInt(tok) {
  if (!tok) return NaN;
  const s = String(tok).trim().toLowerCase();
  if (/^\d+$/.test(s)) return Number(s);
  return Object.prototype.hasOwnProperty.call(WORD_NUM_MAP, s) ? WORD_NUM_MAP[s] : NaN;
}

/**
 * Kept R1 / R1+ (M1): 0 ms Deterministic JS Relative-Time Grounder
 * Converts verbatim relative expressions ("yesterday", "two weeks ago", "last Saturday",
 * "in January", "3天前", "上周六", "上个月") anchored at sessionDateIso (YYYY-MM-DD)
 * into exact YYYY-MM-DD or YYYY-MM without relying on LLM mental calendar arithmetic.
 */
function resolveRelativeTimeExpr(rawTimeExpr, sessionDateIso, opts) {
  opts = opts || {};
  const expr = String(rawTimeExpr || '').trim();
  const baseIso = String(sessionDateIso || '').trim().slice(0, 10);
  if (!expr || !isValidIsoDate(baseIso)) return null;
  const ok = (iso, confidence, isRelative) => {
    if (!iso) return null;
    if (/^\d{4}-\d{2}-\d{2}$/.test(iso) && !isValidIsoDate(iso)) return null;
    return { iso, confidence: confidence || 'high', isRelative: Boolean(isRelative) };
  };

  // Already explicit ISO date or month
  const explicitIso = expr.match(/\b(20\d{2}-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01]))?)\b/);
  if (explicitIso) return ok(explicitIso[1], 'high', false);

  const baseMs = Date.parse(baseIso + 'T12:00:00Z');
  if (!Number.isFinite(baseMs)) return null;
  const baseDate = new Date(baseMs);
  const low = expr.toLowerCase();
  const fmt = (d) => fmtUtcYmd(d);
  const fmtYm = (y, m0) => `${y}-${String(m0 + 1).padStart(2, '0')}`;
  const shiftDays = (n) => shiftDateMs(baseMs, n, 0, 0);
  const shiftMonths = (n) => shiftDateMs(baseMs, 0, n, 0);

  if (/\b(?:today|tonight|this\s+(?:morning|afternoon|evening))\b|今天|今晚|今早/.test(low)) return ok(baseIso, 'high', true);
  if (/大前天/.test(expr)) return ok(fmt(shiftDays(-3)), 'high', true);
  if (/\b(?:day\s+before\s+yesterday|two\s+days\s+ago)\b|前天/.test(low)) return ok(fmt(shiftDays(-2)), 'high', true);
  if (/\byesterday\b|昨天|昨日/.test(low)) return ok(fmt(shiftDays(-1)), 'high', true);
  if (/\b(?:day\s+after\s+tomorrow)\b|后天/.test(low)) return ok(fmt(shiftDays(2)), 'high', true);
  if (/\btomorrow\b|明天|明日/.test(low)) return ok(fmt(shiftDays(1)), 'high', true);

  // "N days/weeks/months/years ago" / "N days earlier/before"
  let m = low.match(/\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|couple(?:\s+of)?)\s+(day|days|week|weeks|month|months|year|years)\s+(?:ago|earlier|before|back)\b/);
  if (m) {
    const n = _parseSmallInt(m[1].replace(/\s+of$/, ''));
    if (Number.isFinite(n) && n > 0 && n <= 3650) {
      if (m[2].startsWith('day')) return ok(fmt(shiftDays(-n)), 'high', true);
      if (m[2].startsWith('week')) return ok(fmt(shiftDays(-n * 7)), 'high', true);
      if (m[2].startsWith('month')) return ok(fmtYm(shiftMonths(-n).getUTCFullYear(), shiftMonths(-n).getUTCMonth()), 'medium', true);
      if (m[2].startsWith('year')) return ok(String(baseDate.getUTCFullYear() - n), 'medium', true);
    }
  }
  // Chinese "N天前 / N周前 / N个月前 / N年前" (full multi-char numeral support: 十二天前 -> -12d)
  m = expr.match(/(?:^|[^\d])(\d{1,3}|[一两二三四五六七八九十]{1,3})\s*(?:个)?(天|日|周|星期|礼拜|月|年)(?:前|以前|之前)/);
  if (m) {
    const n = parseCnInt(m[1]);
    if (Number.isFinite(n) && n > 0 && n <= 3650) {
      if (m[2] === '天' || m[2] === '日') return ok(fmt(shiftDays(-n)), 'high', true);
      if (m[2] === '周' || m[2] === '星期' || m[2] === '礼拜') return ok(fmt(shiftDays(-n * 7)), 'high', true);
      if (m[2] === '月') return ok(fmtYm(shiftMonths(-n).getUTCFullYear(), shiftMonths(-n).getUTCMonth()), 'medium', true);
      if (m[2] === '年') return ok(String(baseDate.getUTCFullYear() - n), 'medium', true);
    }
  }
  // Chinese future "N天后 / N周后 / N个月后"
  m = expr.match(/(?:^|[^\d])(\d{1,3}|[一两二三四五六七八九十]{1,3})\s*(?:个)?(天|日|周|星期|礼拜|月|年)(?:后|以后|之后)/);
  if (m) {
    const n = parseCnInt(m[1]);
    if (Number.isFinite(n) && n > 0 && n <= 365) {
      if (m[2] === '天' || m[2] === '日') return ok(fmt(shiftDays(n)), 'high', true);
      if (m[2] === '周' || m[2] === '星期' || m[2] === '礼拜') return ok(fmt(shiftDays(n * 7)), 'high', true);
      if (m[2] === '月') return ok(fmtYm(shiftMonths(n).getUTCFullYear(), shiftMonths(n).getUTCMonth()), 'medium', true);
      if (m[2] === '年') return ok(String(baseDate.getUTCFullYear() + n), 'medium', true);
    }
  }

  // "in N days/weeks" (future planned event)
  m = low.match(/\bin\s+(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|days|week|weeks|month|months)\b/);
  if (m) {
    const n = _parseSmallInt(m[1]);
    if (Number.isFinite(n) && n > 0 && n <= 365) {
      if (m[2].startsWith('day')) return ok(fmt(shiftDays(n)), 'high', true);
      if (m[2].startsWith('week')) return ok(fmt(shiftDays(n * 7)), 'high', true);
      if (m[2].startsWith('month')) return ok(fmtYm(shiftMonths(n).getUTCFullYear(), shiftMonths(n).getUTCMonth()), 'medium', true);
    }
  }

  // "last/this/next <weekday>" (fixed: "this <weekday>" stays within current Mon-Sun week!)
  const wdMap = { sunday: 0, sun: 0, monday: 1, mon: 1, tuesday: 2, tue: 2, tues: 2, wednesday: 3, wed: 3, thursday: 4, thu: 4, thurs: 4, friday: 5, fri: 5, saturday: 6, sat: 6 };
  const refDow = baseDate.getUTCDay();
  m = low.match(/\b(last|previous|past|next|this)\s+(sunday|sun|monday|mon|tuesday|tue|tues|wednesday|wed|thursday|thu|thurs|friday|fri|saturday|sat)\b/);
  if (m) {
    const targetDow = wdMap[m[2]];
    if (m[1] === 'this') {
      const refMon = (refDow + 6) % 7;
      const tgtMon = (targetDow + 6) % 7;
      return ok(fmt(shiftDays(tgtMon - refMon)), 'high', true);
    }
    if (m[1] === 'next') {
      const refMon = (refDow + 6) % 7;
      const tgtMon = (targetDow + 6) % 7;
      const delta = (tgtMon - refMon) + 7;
      return ok(fmt(shiftDays(delta)), 'high', true);
    }
    let back = (refDow - targetDow + 7) % 7;
    if (back === 0) back = 7;
    return ok(fmt(shiftDays(-back)), 'high', true);
  }
  const zhWd = { '日': 0, '天': 0, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6 };
  m = expr.match(/(上|下|这|本)(?:周|星期|礼拜)([日天一二三四五六])/);
  if (m) {
    const targetDow = zhWd[m[2]];
    const refMon = (refDow + 6) % 7;
    const tgtMon = (targetDow + 6) % 7;
    if (m[1] === '这' || m[1] === '本') return ok(fmt(shiftDays(tgtMon - refMon)), 'high', true);
    if (m[1] === '下') return ok(fmt(shiftDays((tgtMon - refMon) + 7)), 'high', true);
    let back = (refDow - targetDow + 7) % 7;
    if (back === 0) back = 7;
    return ok(fmt(shiftDays(-back)), 'high', true);
  }

  if (/\blast\s+weekend\b|上周末/.test(low)) {
    const back = refDow === 0 ? 8 : (refDow === 6 ? 7 : refDow + 1);
    return ok(fmt(shiftDays(-back)), 'medium', true);
  }
  if (/上上周/.test(expr)) return ok(fmt(shiftDays(-14)), 'medium', true);
  if (/\blast\s+week\b|上周|上星期/.test(low)) return ok(fmt(shiftDays(-7)), 'medium', true);
  if (/\bnext\s+week\b|下周|下星期/.test(low)) return ok(fmt(shiftDays(7)), 'medium', true);
  if (/\blast\s+month\b|上个月|上月/.test(low)) {
    const d = shiftMonths(-1);
    return ok(fmtYm(d.getUTCFullYear(), d.getUTCMonth()), 'medium', true);
  }
  if (/\bnext\s+month\b|下个月|下月/.test(low)) {
    const d = shiftMonths(1);
    return ok(fmtYm(d.getUTCFullYear(), d.getUTCMonth()), 'medium', true);
  }
  if (/\blast\s+year\b|去年/.test(low)) return ok(String(baseDate.getUTCFullYear() - 1), 'medium', true);
  if (/\bnext\s+year\b|明年/.test(low)) return ok(String(baseDate.getUTCFullYear() + 1), 'medium', true);

  // Explicit Chinese date "2023年5月12日" / "5月12日"
  m = expr.match(/(?:(20\d{2})\s*年\s*)?(\d{1,2})\s*月(?:\s*(\d{1,2})\s*[日号])?/);
  if (m) {
    const mon = Number(m[2]) - 1;
    const day = m[3] ? Number(m[3]) : 0;
    if (mon >= 0 && mon <= 11) {
      let y = m[1] ? Number(m[1]) : baseDate.getUTCFullYear();
      if (!m[1] && !opts.preferFuture && (mon > baseDate.getUTCMonth() || (mon === baseDate.getUTCMonth() && day > baseDate.getUTCDate() + 2))) {
        y -= 1;
      }
      if (day >= 1 && day <= 31) return ok(`${y}-${String(mon + 1).padStart(2, '0')}-${String(day).padStart(2, '0')}`, m[1] ? 'high' : 'medium', false);
      return ok(fmtYm(y, mon), m[1] ? 'high' : 'medium', false);
    }
  }

  // Explicit "Month Day(, Year)" or "in Month" (undated Month Day gets 'medium' + isRelative=false so future LLM dates aren't shifted -1y!)
  m = low.match(/\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|august|aug|september|sep|sept|october|oct|november|nov|december|dec)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(20\d{2}))?\b/);
  if (m) {
    const mon = MONTH_PARSE_MAP[m[1]];
    const day = Number(m[2]);
    let y = m[3] ? Number(m[3]) : baseDate.getUTCFullYear();
    if (!m[3] && !opts.preferFuture && (mon > baseDate.getUTCMonth() || (mon === baseDate.getUTCMonth() && day > baseDate.getUTCDate() + 2))) y -= 1;
    if (day >= 1 && day <= 31) return ok(`${y}-${String(mon + 1).padStart(2, '0')}-${String(day).padStart(2, '0')}`, m[3] ? 'high' : 'medium', false);
  }
  m = low.match(/\b(?:in|during)\s+(january|february|march|april|may|june|july|august|september|october|november|december)(?:,?\s*(20\d{2}))?\b/);
  if (m) {
    const mon = MONTH_PARSE_MAP[m[1]];
    let y = m[2] ? Number(m[2]) : baseDate.getUTCFullYear();
    if (!m[2] && !opts.preferFuture && mon > baseDate.getUTCMonth()) y -= 1;
    return ok(fmtYm(y, mon), m[2] ? 'high' : 'medium', false);
  }
  return null;
}

module.exports = {
  ZH_STOP_CHARS,
  EN_STOP_WORDS,
  stemEn,
  extractEnTokens,
  extractZhTokens,
  tokenizeBilingual,
  tokenizeCharNgrams,
  chunkMessage,
  isUtcDateMode,
  formatDateTag,
  annotateRelativeDates,
  parseTemporalRange,
  dateStrInRange,
  formatDaysDeltaTag,
  resolveRelativeTimeExpr,
  parseCnInt,
  isValidIsoDate
};
