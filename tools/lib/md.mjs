// A small, dependency-free Markdown renderer covering the GitHub-flavoured subset used by
// this course (see FORMAT.md): headings, paragraphs, nested and task lists, fenced code,
// tables, block quotes, <details>/<summary>, links, images, emphasis, code spans, autolinks.
// Raw HTML other than <details>, <summary> and <br> is escaped, never passed through.

export function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// GitHub heading anchors: lowercase, drop punctuation, spaces become hyphens, duplicates get -1, -2.
export function githubSlug(text) {
  return String(text)
    .trim()
    .toLowerCase()
    .replace(/<[^>]+>/g, '')
    .replace(/[^\p{L}\p{M}\p{N}\p{Pc} -]/gu, '')
    .replace(/ /g, '-');
}

export function createSlugger() {
  const seen = new Map();
  return (text) => {
    const base = githubSlug(text);
    const n = seen.get(base) || 0;
    seen.set(base, n + 1);
    return n === 0 ? base : `${base}-${n}`;
  };
}

// Strip Markdown inline syntax to plain text (for slugs, titles, search).
export function inlineToText(s) {
  return String(s)
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/`([^`]*)`/g, '$1')
    .replace(/(\*\*|__)(.+?)\1/g, '$2')
    .replace(/(\*|_)(.+?)\1/g, '$2')
    .replace(/~~(.+?)~~/g, '$1')
    .replace(/<[^>]+>/g, '');
}

const RE = {
  fence: /^( {0,3})(`{3,}|~{3,})\s*([^`\s]*)\s*$/,
  heading: /^ {0,3}(#{1,6})(?:\s+(.*?))?\s*#*\s*$/,
  hr: /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/,
  quote: /^ {0,3}>\s?/,
  list: /^( *)([-*+]|\d{1,9}[.)])( +|$)(.*)$/,
  tableSep: /^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$/,
  comment: /^\s*<!--/,
  detailsOpen: /^\s*<details(\s+open)?\s*>\s*$/i,
  detailsClose: /^\s*<\/details>\s*$/i,
  summary: /^\s*<summary>(.*)<\/summary>\s*$/i,
};

function isBlockStart(line) {
  return (
    RE.fence.test(line) ||
    RE.heading.test(line) ||
    RE.hr.test(line) ||
    RE.quote.test(line) ||
    RE.detailsOpen.test(line) ||
    RE.detailsClose.test(line) ||
    RE.summary.test(line) ||
    RE.comment.test(line) ||
    (RE.list.test(line) && /^ {0,3}\S/.test(line))
  );
}

const indentOf = (line) => line.match(/^ */)[0].length;
const isBlank = (line) => /^\s*$/.test(line);

/**
 * Render Markdown to HTML.
 * options.link(href) -> { href, html? } lets the caller rewrite or replace links.
 * options.slugger: shared slugger for heading ids (headings get ids when provided).
 * options.headingOffset: add to heading levels (e.g. 1 turns ## into h3).
 */
export function renderMarkdown(src, options = {}) {
  const lines = String(src).replace(/\r\n?/g, '\n').replace(/\t/g, '    ').split('\n');
  return renderBlocks(lines, options).trim();
}

function renderBlocks(lines, opts) {
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (isBlank(line)) { i++; continue; }

    let m;
    if ((m = line.match(RE.fence))) {
      const fence = m[2];
      const lang = m[3];
      const body = [];
      i++;
      while (i < lines.length && !new RegExp(`^ {0,3}${fence[0]}{${fence.length},}\\s*$`).test(lines[i])) {
        body.push(lines[i].slice(Math.min(m[1].length, indentOf(lines[i]))));
        i++;
      }
      i++;
      const cls = lang ? ` class="language-${escapeHtml(lang)}"` : '';
      out.push(`<pre><code${cls}>${escapeHtml(body.join('\n'))}${body.length ? '\n' : ''}</code></pre>`);
      continue;
    }
    if (RE.comment.test(line)) {
      while (i < lines.length && !lines[i].includes('-->')) i++;
      i++;
      continue;
    }
    if ((m = line.match(RE.heading))) {
      const level = Math.min(6, m[1].length + (opts.headingOffset || 0));
      const text = m[2] || '';
      const id = opts.slugger ? ` id="${escapeHtml(opts.slugger(inlineToText(text)))}"` : '';
      out.push(`<h${level}${id}>${renderInline(text, opts)}</h${level}>`);
      i++;
      continue;
    }
    if (RE.hr.test(line)) { out.push('<hr>'); i++; continue; }
    if (RE.detailsOpen.test(line)) { out.push('<details>'); i++; continue; }
    if (RE.detailsClose.test(line)) { out.push('</details>'); i++; continue; }
    if ((m = line.match(RE.summary))) { out.push(`<summary>${renderInline(m[1], opts)}</summary>`); i++; continue; }
    if (RE.quote.test(line)) {
      const body = [];
      while (i < lines.length && !isBlank(lines[i]) && (RE.quote.test(lines[i]) || !isBlockStart(lines[i]))) {
        body.push(lines[i].replace(RE.quote, ''));
        i++;
      }
      out.push(`<blockquote>${renderBlocks(body, opts)}</blockquote>`);
      continue;
    }
    if (line.includes('|') && i + 1 < lines.length && RE.tableSep.test(lines[i + 1])) {
      i = renderTable(lines, i, out, opts);
      continue;
    }
    if ((m = line.match(RE.list)) && m[1].length <= 3) {
      i = renderList(lines, i, out, opts);
      continue;
    }
    // Paragraph
    const para = [line.trim()];
    i++;
    while (i < lines.length && !isBlank(lines[i]) && !isBlockStart(lines[i])) {
      para.push(lines[i].trim());
      i++;
    }
    out.push(`<p>${renderInline(para.join('\n'), opts)}</p>`);
  }
  return out.join('\n');
}

function splitRow(row) {
  let r = row.trim();
  if (r.startsWith('|')) r = r.slice(1);
  if (r.endsWith('|') && !r.endsWith('\\|')) r = r.slice(0, -1);
  const cells = [];
  let cur = '';
  let inCode = false;
  for (let k = 0; k < r.length; k++) {
    const c = r[k];
    if (c === '`') inCode = !inCode;
    if (c === '\\' && r[k + 1] === '|') { cur += '|'; k++; continue; }
    if (c === '|' && !inCode) { cells.push(cur.trim()); cur = ''; continue; }
    cur += c;
  }
  cells.push(cur.trim());
  return cells;
}

function renderTable(lines, i, out, opts) {
  const head = splitRow(lines[i]);
  const aligns = splitRow(lines[i + 1]).map((c) =>
    c.startsWith(':') && c.endsWith(':') ? 'center' : c.endsWith(':') ? 'right' : c.startsWith(':') ? 'left' : '');
  i += 2;
  const rows = [];
  while (i < lines.length && !isBlank(lines[i]) && lines[i].includes('|')) {
    rows.push(splitRow(lines[i]));
    i++;
  }
  const al = (k) => (aligns[k] ? ` style="text-align:${aligns[k]}"` : '');
  const th = head.map((c, k) => `<th scope="col"${al(k)}>${renderInline(c, opts)}</th>`).join('');
  const tb = rows
    .map((r) => `<tr>${head.map((_, k) => `<td${al(k)}>${renderInline(r[k] || '', opts)}</td>`).join('')}</tr>`)
    .join('\n');
  out.push(`<div class="table-wrap"><table>\n<thead><tr>${th}</tr></thead>\n<tbody>\n${tb}\n</tbody>\n</table></div>`);
  return i;
}

function renderList(lines, i, out, opts) {
  const first = lines[i].match(RE.list);
  const baseIndent = first[1].length;
  const ordered = /\d/.test(first[2]);
  const start = ordered ? parseInt(first[2], 10) : 1;
  const items = [];
  let loose = false;
  let sawBlankBetween = false;

  while (i < lines.length) {
    const m = lines[i].match(RE.list);
    if (!m || m[1].length !== baseIndent || /\d/.test(m[2]) !== ordered) break;
    const contentIndent = baseIndent + m[2].length + Math.min(m[3].length || 1, 4);
    const body = [m[4]];
    i++;
    let blankRun = false;
    while (i < lines.length) {
      const l = lines[i];
      if (isBlank(l)) { body.push(''); blankRun = true; i++; continue; }
      if (indentOf(l) >= contentIndent) {
        body.push(l.slice(contentIndent));
        if (blankRun) loose = loose || !RE.list.test(l.slice(contentIndent)) || false;
        blankRun = false;
        i++;
        continue;
      }
      if (!blankRun && !isBlockStart(l) && !RE.list.test(l)) {
        body.push(l.trim()); // lazy continuation
        i++;
        continue;
      }
      break;
    }
    // trailing blank lines belong between items
    while (body.length && body[body.length - 1] === '') { body.pop(); sawBlankBetween = true; }
    items.push(body);
    if (i < lines.length && sawBlankBetween) {
      const nm = lines[i].match(RE.list);
      if (nm && nm[1].length === baseIndent) loose = true;
    }
    sawBlankBetween = false;
  }

  const tag = ordered ? 'ol' : 'ul';
  let hasTask = false;
  const html = items.map((body) => {
    let task = null;
    const tm = body[0].match(/^\[([ xX])\]\s+(.*)$/);
    if (tm) { task = tm[1] !== ' '; body[0] = tm[2]; hasTask = true; }
    let inner = renderBlocks(body, opts);
    if (!loose) inner = inner.replace(/^<p>([\s\S]*?)<\/p>/, '$1');
    const box = task === null ? '' : `<input type="checkbox" disabled${task ? ' checked' : ''} aria-label="${task ? 'Done' : 'Not done'}"> `;
    return `<li${task === null ? '' : ' class="task"'}>${box}${inner}</li>`;
  });
  const startAttr = ordered && start !== 1 ? ` start="${start}"` : '';
  const cls = hasTask ? ' class="tasks"' : '';
  out.push(`<${tag}${startAttr}${cls}>\n${html.join('\n')}\n</${tag}>`);
  return i;
}

export function renderInline(src, opts = {}) {
  const slots = [];
  const hold = (html) => `\u0000${slots.push(html) - 1}\u0000`;
  let s = String(src);

  // code spans
  s = s.replace(/(`+)([\s\S]*?[^`])\1(?!`)/g, (_, __, code) => hold(`<code>${escapeHtml(code.replace(/^ (.*) $/, '$1'))}</code>`));
  // backslash escapes
  s = s.replace(/\\([\\`*_{}\[\]()#+\-.!|<>~])/g, (_, c) => hold(escapeHtml(c)));
  // allowed inline html
  s = s.replace(/<br\s*\/?>/gi, () => hold('<br>'));
  // autolinks <https://...>
  s = s.replace(/<(https?:\/\/[^\s>]+)>/g, (_, url) => hold(linkHtml(url, escapeHtml(url), opts)));
  // images
  s = s.replace(/!\[([^\]]*)\]\(\s*<?([^)\s>]+)>?(?:\s+"([^"]*)")?\s*\)/g, (_, alt, url) => {
    if (/^[a-z]+:/i.test(url)) return hold(linkHtml(url, escapeHtml(alt || url), opts));
    const r = opts.link ? opts.link(url, { image: true }) : { href: url };
    return hold(`<img src="${escapeHtml(r.href)}" alt="${escapeHtml(alt)}" loading="lazy">`);
  });
  // links (one level of nested brackets in text)
  s = s.replace(/\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*<?([^)\s>]+)>?(?:\s+"([^"]*)")?\s*\)/g, (_, text, url) =>
    hold(linkHtml(url, renderInline(text, { ...opts, noLinks: true }), opts)));
  // bare URLs (GFM autolink)
  if (!opts.noLinks) {
    s = s.replace(/\bhttps?:\/\/[^\s<>"'\u0000]+[^\s<>"'\u0000.,;:!?)\]]/g, (url) => hold(linkHtml(url, escapeHtml(url), opts)));
  }

  s = escapeHtml(s);
  s = s
    .replace(/(\*\*|__)(?=\S)([\s\S]*?\S)\1/g, '<strong>$2</strong>')
    .replace(/(^|[^\w*])\*(?=\S)([\s\S]*?\S)\*(?!\*)/g, '$1<em>$2</em>')
    .replace(/(^|[^\w])_(?=\S)([\s\S]*?\S)_(?![\w])/g, '$1<em>$2</em>')
    .replace(/~~(?=\S)([\s\S]*?\S)~~/g, '<del>$1</del>')
    .replace(/ {2,}\n/g, '<br>\n');

  // restore placeholders (they may nest)
  for (let k = 0; k < 4 && s.includes('\u0000'); k++) s = s.replace(/\u0000(\d+)\u0000/g, (_, n) => slots[+n]);
  return s;
}

function linkHtml(url, textHtml, opts) {
  const r = opts.link ? opts.link(url, { textHtml }) : { href: url };
  if (r.html) return r.html;
  const external = /^https?:/i.test(r.href);
  if (!external) return `<a href="${escapeHtml(r.href)}">${textHtml}</a>`;
  return `<a href="${escapeHtml(r.href)}" target="_blank" rel="noopener noreferrer" class="ext">${textHtml}<span class="sr-only"> (opens in a new tab)</span></a>`;
}
