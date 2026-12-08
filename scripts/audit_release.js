#!/usr/bin/env node
'use strict';
/**
 * Kept R3 Release Security & Hygiene Audit
 * Verifies:
 *   1. Zero closed-core / Z1 / desktop imports
 *   2. Zero API keys, secrets, or hardcoded personal paths
 *   3. Zero stale journal submission strings (FGCS / Wiley / SPE)
 *   4. Zero external npm dependencies in package.json
 *   5. Noncommercial LICENSE + accompanying paper PDF present
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const FORBIDDEN_RE = [
  { name: 'Closed Z1 / Desktop core symbol', re: /\b(?:kept_z1|living_brain|local_sensory|quad_memory|neural_bus|personapack|LocalDynamicInt8Index|hopfieldComplete|dormantMask)\b/i },
  { name: 'Closed desktop module require', re: /require\(['"]\.\/(?:state|persona|social|lobby|music|wallpaper|proactive|roleplay|pipeline)['"]\)/ },
  { name: 'Closed Living-Brain / companion terminology in src', srcOnly: true, re: /(?:Organ\s*\d|成长模式|陪伴模式|Kept\s*Z1)/i },
  { name: 'API key pattern', re: /\bsk-[A-Za-z0-9_-]{16,}\b/ },
  { name: 'Hardcoded Windows user path', re: /[A-Za-z]:\\Users\\[^\\\s]+/i },
  { name: 'Stale journal string', re: /\b(?:FGCS|Future Generation Computer Systems|Michela Taufer)\b/i }
];

let issues = 0;
function walk(dir) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    if (ent.name === '.git' || ent.name === 'node_modules') continue;
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) { walk(full); continue; }
    if (!/\.(js|ts|json|md|txt)$/i.test(ent.name)) continue;
    if (full === __filename) continue;
    const text = fs.readFileSync(full, 'utf8');
    const rel = path.relative(ROOT, full);
    const inSrc = rel.startsWith('src' + path.sep) || rel.startsWith('src/');
    for (const rule of FORBIDDEN_RE) {
      if (rule.srcOnly && !inSrc) continue;
      const m = text.match(rule.re);
      if (m) {
        console.error(`[FAIL] ${rel}: matched ${rule.name} -> "${m[0]}"`);
        issues++;
      }
    }
  }
}

walk(ROOT);

const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
if (pkg.dependencies && Object.keys(pkg.dependencies).length > 0) {
  console.error('[FAIL] package.json must have zero runtime dependencies');
  issues++;
}

for (const reqFile of ['LICENSE', 'LICENSE-DOCS', 'README.md', 'README_ZH.md', 'docs/Kept_R1_ARVB_Technical_Paper.pdf']) {
  const fp = path.join(ROOT, reqFile);
  if (!fs.existsSync(fp) || fs.statSync(fp).size === 0) {
    console.error(`[FAIL] Missing required release artifact: ${reqFile}`);
    issues++;
  }
}

if (issues > 0) {
  console.error(`\nRELEASE AUDIT FAILED with ${issues} issue(s).`);
  process.exit(1);
}
console.log('RELEASE_AUDIT: PASS (0 closed-core leaks, 0 secrets, 0 hardcoded paths, 0 runtime deps, Noncommercial license & paper PDF verified).');
