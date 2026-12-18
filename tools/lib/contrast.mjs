// WCAG 2.2 contrast checks for the site's colour tokens.
// Tokens are declared in app.css as `--name: light-dark(#light, #dark);` (or a plain hex).
// Pairs to verify are declared next to them as comments:
//   /* contrast: --text on --bg 4.5 */
// The checker evaluates every pair in both themes.

function hexToRgb(hex) {
  let h = hex.replace('#', '');
  if (h.length === 3 || h.length === 4) h = h.split('').map((c) => c + c).join('');
  return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16) / 255);
}

function luminance(hex) {
  const [r, g, b] = hexToRgb(hex).map((c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

export function ratio(a, b) {
  const [x, y] = [luminance(a), luminance(b)].sort((m, n) => n - m);
  return (x + 0.05) / (y + 0.05);
}

export function parseTokens(css) {
  const tokens = {};
  for (const m of css.matchAll(/--([\w-]+)\s*:\s*light-dark\(\s*(#[0-9a-fA-F]{3,8})\s*,\s*(#[0-9a-fA-F]{3,8})\s*\)/g)) {
    tokens[m[1]] = { light: m[2], dark: m[3] };
  }
  for (const m of css.matchAll(/--([\w-]+)\s*:\s*(#[0-9a-fA-F]{3,8})\s*;/g)) {
    if (!tokens[m[1]]) tokens[m[1]] = { light: m[2], dark: m[2] };
  }
  return tokens;
}

export function contrastReport(css) {
  const tokens = parseTokens(css);
  const out = [];
  for (const m of css.matchAll(/contrast:\s*--([\w-]+)\s+on\s+--([\w-]+)\s+([\d.]+)/g)) {
    const [, fg, bg, min] = m;
    for (const theme of ['light', 'dark']) {
      if (!tokens[fg] || !tokens[bg]) {
        out.push({ fg: `--${fg}`, bg: `--${bg}`, theme, ratio: 0, min: +min, ok: false });
        continue;
      }
      const r = ratio(tokens[fg][theme], tokens[bg][theme]);
      out.push({ fg: `--${fg}`, bg: `--${bg}`, theme, ratio: r, min: +min, ok: r >= +min });
    }
  }
  return out;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const fs = await import('node:fs');
  for (const r of contrastReport(fs.readFileSync(process.argv[2], 'utf8'))) {
    console.log(`${r.ok ? 'ok  ' : 'FAIL'} ${r.theme.padEnd(5)} ${r.fg} on ${r.bg}: ${r.ratio.toFixed(2)}:1 (min ${r.min})`);
  }
}
