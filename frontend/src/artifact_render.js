// Pure formatting, JSON pretty-printing, and strictly XSS-safe Markdown
// parsing/rendering helpers for the Observatory Run Artifacts viewer.
// Every function here is DOM-optional (DOM rendering accepts a Document) so the
// entire module can be unit-tested directly under Node.

const finite = (value) => typeof value === "number" && Number.isFinite(value);

const HTML_ESCAPES = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => HTML_ESCAPES[ch]);
}

const ALLOWED_URL_PROTOCOLS = new Set(["http:", "https:", "mailto:"]);
// Reject any ASCII control character (including tabs/newlines/NUL) anywhere in
// a URL so obfuscated schemes like "java\tscript:" or "\x00javascript:" never pass.
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

/**
 * Strictly validate a link URL to http:, https:, or mailto: only.
 * Returns the canonicalized safe href string, or null if disallowed/invalid.
 */
export function sanitizeUrl(rawUrl) {
  if (typeof rawUrl !== "string") return null;
  if (CONTROL_CHAR_RE.test(rawUrl)) return null;
  const trimmed = rawUrl.trim();
  if (!trimmed || trimmed.startsWith("//")) return null;
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return null;
  }
  if (!ALLOWED_URL_PROTOCOLS.has(parsed.protocol)) return null;
  return parsed.href;
}

export function formatBytes(bytes) {
  if (!finite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${Math.round(bytes)} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function formatExactBytes(bytes) {
  if (!finite(bytes) || bytes < 0) return "—";
  return `${Math.trunc(bytes).toLocaleString("en-US")} B`;
}

/**
 * Format an artifact timestamp from either an ISO string or epoch seconds.
 * Returns { display, title, epochMs }.
 */
export function formatTimestamp(value) {
  let date = null;
  if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
    // Support seconds (Unix mtime) or milliseconds if > 1e12.
    const ms = value > 1e12 ? value : value * 1000;
    date = new Date(ms);
  } else if (typeof value === "string" && value.trim()) {
    const parsed = Date.parse(value);
    if (Number.isFinite(parsed)) date = new Date(parsed);
  }
  if (!date || Number.isNaN(date.getTime())) {
    return { display: "—", title: "", epochMs: null };
  }
  const iso = date.toISOString();
  const display = `${iso.slice(0, 10)} ${iso.slice(11, 19)} UTC`;
  return { display, title: iso, epochMs: date.getTime() };
}

export function inferArtifactKind(entry) {
  if (!entry || typeof entry !== "object") return "other";
  const declared = typeof entry.kind === "string" ? entry.kind.toLowerCase() : "";
  if (declared === "json") return "json";
  if (declared === "markdown" || declared === "md") return "markdown";
  const extRaw =
    typeof entry.extension === "string" && entry.extension
      ? entry.extension
      : String(entry.path || entry.name || "");
  const lower = extRaw.toLowerCase();
  if (lower === ".json" || lower === "json" || lower.endsWith(".json")) return "json";
  if (lower === ".md" || lower === "md" || lower.endsWith(".md")) return "markdown";
  return "other";
}

export function isPreviewableArtifact(entry) {
  if (!entry || typeof entry !== "object") return false;
  if (typeof entry.previewable === "boolean") return entry.previewable;
  const kind = inferArtifactKind(entry);
  return kind === "json" || kind === "markdown";
}

export function artifactBadgeLabel(entry) {
  const kind = inferArtifactKind(entry);
  if (kind === "json") return "JSON";
  if (kind === "markdown") return "MD";
  const ext =
    typeof entry?.extension === "string" && entry.extension
      ? entry.extension
      : (() => {
          const name = String(entry?.name || entry?.path || "");
          const dot = name.lastIndexOf(".");
          return dot > 0 && dot < name.length - 1 ? name.slice(dot) : "";
        })();
  const cleaned = ext.replace(/^\./, "").toUpperCase().slice(0, 8);
  return cleaned || "FILE";
}

/**
 * Format a JSON artifact preview.
 * Pretty-prints valid non-truncated JSON; gracefully falls back to raw text
 * when truncated or when the JSON is invalid/incomplete.
 */
export function formatJsonPreview(content, { truncated = false } = {}) {
  const raw = typeof content === "string" ? content : "";
  if (!raw.length) {
    return {
      text: "",
      raw: "",
      pretty: false,
      truncated: Boolean(truncated),
      empty: true,
      parseError: null,
    };
  }
  if (truncated) {
    return {
      text: raw,
      raw,
      pretty: false,
      truncated: true,
      empty: false,
      parseError: null,
    };
  }
  try {
    const parsed = JSON.parse(raw);
    return {
      text: JSON.stringify(parsed, null, 2),
      raw,
      pretty: true,
      truncated: false,
      empty: false,
      parseError: null,
    };
  } catch (err) {
    return {
      text: raw,
      raw,
      pretty: false,
      truncated: false,
      empty: false,
      parseError: err instanceof Error ? err.message : "Invalid JSON",
    };
  }
}

export function formatTruncationMessage({ previewBytes, sizeBytes }) {
  const shown = finite(previewBytes)
    ? `${formatBytes(previewBytes)} (${formatExactBytes(previewBytes)})`
    : "a prefix";
  const total = finite(sizeBytes)
    ? `${formatBytes(sizeBytes)} (${formatExactBytes(sizeBytes)})`
    : "a larger file";
  return `Preview truncated: showing ${shown} of ${total}. Use Download to inspect the complete file.`;
}

// ---------------------------------------------------------------------------
// Strictly XSS-safe Markdown parser & renderer (linear-time, no raw HTML)
// ---------------------------------------------------------------------------

const MAX_INLINE_DEPTH = 8;
const MAX_BLOCKQUOTE_DEPTH = 6;
const WORD_CHAR_RE = /[A-Za-z0-9]/;
const ESCAPABLE_PUNCT = new Set("\\`*_{}[]()#+-.!~|<>\"'");

function isWordChar(ch) {
  return Boolean(ch) && WORD_CHAR_RE.test(ch);
}

function pushText(nodes, text) {
  if (!text) return;
  const last = nodes[nodes.length - 1];
  if (last && last.type === "text") last.value += text;
  else nodes.push({ type: "text", value: text });
}

function findMatchingBracket(text, openIndex) {
  let depth = 0;
  for (let i = openIndex; i < text.length; i++) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length) {
      i++;
      continue;
    }
    if (ch === "`") {
      // Skip inline code spans inside link labels.
      let ticks = 1;
      while (i + ticks < text.length && text[i + ticks] === "`") ticks++;
      const close = findClosingBackticks(text, i + ticks, ticks);
      if (close !== -1) {
        i = close + ticks - 1;
        continue;
      }
      i += ticks - 1;
      continue;
    }
    if (ch === "[") depth++;
    else if (ch === "]") {
      depth--;
      if (depth === 0) return i;
    }
  }
  return -1;
}

function findClosingBackticks(text, startIndex, tickCount) {
  let i = startIndex;
  while (i < text.length) {
    if (text[i] === "`") {
      let run = 1;
      while (i + run < text.length && text[i + run] === "`") run++;
      if (run === tickCount) return i;
      i += run;
    } else {
      i++;
    }
  }
  return -1;
}

/**
 * Parse a Markdown link destination starting at '(' and return
 * { rawUrl, endIndex } where endIndex is the index of the closing ')'.
 */
function parseLinkDestination(text, openParenIndex) {
  let i = openParenIndex + 1;
  while (i < text.length && (text[i] === " " || text[i] === "\t")) i++;
  if (i >= text.length) return null;

  let rawUrl = "";
  if (text[i] === "<") {
    const closeAngle = text.indexOf(">", i + 1);
    if (closeAngle === -1) return null;
    rawUrl = text.slice(i + 1, closeAngle);
    i = closeAngle + 1;
  } else {
    let parenDepth = 0;
    const start = i;
    while (i < text.length) {
      const ch = text[i];
      if (ch === "\\" && i + 1 < text.length) {
        i += 2;
        continue;
      }
      if (ch === "(") {
        parenDepth++;
        i++;
      } else if (ch === ")") {
        if (parenDepth === 0) break;
        parenDepth--;
        i++;
      } else if (ch === " " || ch === "\t" || ch === "\n") {
        break;
      } else {
        i++;
      }
    }
    rawUrl = text.slice(start, i);
  }

  // Skip optional whitespace and optional title ("..." or '...') before ')'.
  while (i < text.length && (text[i] === " " || text[i] === "\t")) i++;
  if (i < text.length && (text[i] === '"' || text[i] === "'")) {
    const quote = text[i];
    i++;
    while (i < text.length && text[i] !== quote) {
      if (text[i] === "\\" && i + 1 < text.length) i += 2;
      else i++;
    }
    if (i >= text.length) return null;
    i++; // consume closing quote
    while (i < text.length && (text[i] === " " || text[i] === "\t")) i++;
  }

  if (i >= text.length || text[i] !== ")") return null;
  return { rawUrl, endIndex: i };
}

function findClosingDelimiter(text, fromIndex, delim, { wordBoundary = false } = {}) {
  let pos = fromIndex;
  while (pos < text.length) {
    const idx = text.indexOf(delim, pos);
    if (idx === -1) return -1;
    // Skip escaped delimiters.
    let backslashes = 0;
    for (let k = idx - 1; k >= fromIndex && text[k] === "\\"; k--) backslashes++;
    if (backslashes % 2 === 1) {
      pos = idx + 1;
      continue;
    }
    const prev = idx > 0 ? text[idx - 1] : "";
    const afterIdx = idx + delim.length;
    const next = afterIdx < text.length ? text[afterIdx] : "";
    // Avoid matching a 2-char delimiter with a 3-char run when single char is wanted,
    // and ensure closing delimiter is not preceded by whitespace.
    const validContent = idx > fromIndex && prev !== " " && prev !== "\t" && prev !== "\n";
    const validBoundary = !wordBoundary || !isWordChar(next);
    if (validContent && validBoundary) return idx;
    pos = idx + 1;
  }
  return -1;
}

export function parseInlineMarkdown(text, depth = 0, { inLink = false } = {}) {
  const input = String(text ?? "");
  if (!input) return [];
  if (depth >= MAX_INLINE_DEPTH) return [{ type: "text", value: input }];

  const nodes = [];
  const noClosing = new Set();
  let i = 0;

  while (i < input.length) {
    const ch = input[i];

    // Hard line break: two+ spaces before newline, or explicit \n within paragraph.
    if (ch === "\n") {
      nodes.push({ type: "br" });
      i++;
      continue;
    }

    // Backslash escape for ASCII punctuation.
    if (ch === "\\" && i + 1 < input.length && ESCAPABLE_PUNCT.has(input[i + 1])) {
      pushText(nodes, input[i + 1]);
      i += 2;
      continue;
    }

    // Inline code span: `...` or ``...``
    if (ch === "`") {
      let ticks = 1;
      while (i + ticks < input.length && input[i + ticks] === "`") ticks++;
      const close = findClosingBackticks(input, i + ticks, ticks);
      if (close !== -1) {
        let code = input.slice(i + ticks, close);
        if (code.length >= 2 && code.startsWith(" ") && code.endsWith(" ") && /[^ ]/.test(code)) {
          code = code.slice(1, -1);
        }
        nodes.push({ type: "code", value: code });
        i = close + ticks;
        continue;
      }
      pushText(nodes, input.slice(i, i + ticks));
      i += ticks;
      continue;
    }

    // Strict autolink: <https://...>, <http://...>, <mailto:...>
    // Any raw HTML tag (<script>, <img onerror=...>, <a href=...>) fails sanitizeUrl
    // and falls through as literal text!
    if (ch === "<" && !inLink) {
      const close = input.indexOf(">", i + 1);
      if (close !== -1) {
        const inner = input.slice(i + 1, close);
        if (inner && !/[\s<>"']/.test(inner)) {
          const safeHref = sanitizeUrl(inner);
          if (safeHref) {
            nodes.push({
              type: "link",
              href: safeHref,
              children: [{ type: "text", value: inner }],
            });
            i = close + 1;
            continue;
          }
        }
      }
      pushText(nodes, ch);
      i++;
      continue;
    }

    // Image syntax ![alt](url) -> never renders <img>; emits safe placeholder text.
    if (ch === "!" && input[i + 1] === "[") {
      if (!noClosing.has("[")) {
        if (input.indexOf("]", i + 2) === -1) {
          noClosing.add("[");
        } else {
          const closeBracket = findMatchingBracket(input, i + 1);
          if (closeBracket !== -1 && input[closeBracket + 1] === "(") {
            const dest = parseLinkDestination(input, closeBracket + 1);
            if (dest) {
              const alt = input.slice(i + 2, closeBracket).trim();
              nodes.push({ type: "image", alt });
              i = dest.endIndex + 1;
              continue;
            }
          }
        }
      }
      pushText(nodes, ch);
      i++;
      continue;
    }

    // Link syntax [label](url)
    if (ch === "[" && !inLink) {
      if (!noClosing.has("[")) {
        if (input.indexOf("]", i + 1) === -1) {
          noClosing.add("[");
        } else {
          const closeBracket = findMatchingBracket(input, i);
          if (closeBracket !== -1 && input[closeBracket + 1] === "(") {
            const dest = parseLinkDestination(input, closeBracket + 1);
            if (dest) {
              const label = input.slice(i + 1, closeBracket);
              const children = parseInlineMarkdown(label, depth + 1, { inLink: true });
              const safeHref = sanitizeUrl(dest.rawUrl);
              if (safeHref) {
                nodes.push({ type: "link", href: safeHref, children });
              } else {
                nodes.push({ type: "blocked_link", children });
              }
              i = dest.endIndex + 1;
              continue;
            }
          }
        }
      }
      pushText(nodes, ch);
      i++;
      continue;
    }

    // Strikethrough: ~~text~~
    if (ch === "~" && input[i + 1] === "~" && !noClosing.has("~~")) {
      const next = input[i + 2];
      if (next && next !== " " && next !== "\t" && next !== "\n") {
        const close = findClosingDelimiter(input, i + 2, "~~");
        if (close !== -1) {
          nodes.push({
            type: "del",
            children: parseInlineMarkdown(input.slice(i + 2, close), depth + 1, { inLink }),
          });
          i = close + 2;
          continue;
        }
        noClosing.add("~~");
      }
      pushText(nodes, "~~");
      i += 2;
      continue;
    }

    // Strong: **text** or __text__
    if ((ch === "*" && input[i + 1] === "*") || (ch === "_" && input[i + 1] === "_")) {
      const delim = ch + ch;
      const wordBoundary = ch === "_";
      const prev = i > 0 ? input[i - 1] : "";
      const next = input[i + 2];
      if (
        !noClosing.has(delim) &&
        (!wordBoundary || !isWordChar(prev)) &&
        next &&
        next !== " " &&
        next !== "\t" &&
        next !== "\n"
      ) {
        const close = findClosingDelimiter(input, i + 2, delim, { wordBoundary });
        if (close !== -1) {
          nodes.push({
            type: "strong",
            children: parseInlineMarkdown(input.slice(i + 2, close), depth + 1, { inLink }),
          });
          i = close + 2;
          continue;
        }
        noClosing.add(delim);
      }
      pushText(nodes, delim);
      i += 2;
      continue;
    }

    // Emphasis: *text* or _text_
    if (ch === "*" || ch === "_") {
      const wordBoundary = ch === "_";
      const prev = i > 0 ? input[i - 1] : "";
      const next = input[i + 1];
      if (
        !noClosing.has(ch) &&
        (!wordBoundary || !isWordChar(prev)) &&
        next &&
        next !== ch &&
        next !== " " &&
        next !== "\t" &&
        next !== "\n"
      ) {
        const close = findClosingDelimiter(input, i + 1, ch, { wordBoundary });
        if (close !== -1) {
          nodes.push({
            type: "em",
            children: parseInlineMarkdown(input.slice(i + 1, close), depth + 1, { inLink }),
          });
          i = close + 1;
          continue;
        }
        noClosing.add(ch);
      }
      pushText(nodes, ch);
      i++;
      continue;
    }

    pushText(nodes, ch);
    i++;
  }

  return nodes;
}

function splitTableCells(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|") && !trimmed.endsWith("\\|")) trimmed = trimmed.slice(0, -1);
  const cells = [];
  let current = "";
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      current += "|";
      i++;
    } else if (trimmed[i] === "|") {
      cells.push(current.trim());
      current = "";
    } else {
      current += trimmed[i];
    }
  }
  cells.push(current.trim());
  return cells;
}

function parseTableDelimiter(line, expectedColumns) {
  if (!line || !line.includes("|")) return null;
  const cells = splitTableCells(line);
  if (cells.length !== expectedColumns || cells.length === 0) return null;
  const alignments = [];
  for (const cell of cells) {
    if (!/^:?-{1,}:?$/.test(cell)) return null;
    const left = cell.startsWith(":");
    const right = cell.endsWith(":");
    alignments.push(left && right ? "center" : right ? "right" : left ? "left" : null);
  }
  return alignments;
}

const HEADING_RE = /^[ ]{0,3}(#{1,6})(?:[ \t]+(.*?))?[ \t]*$/;
const FENCE_RE = /^[ ]{0,3}(`{3,}|~{3,})[ \t]*([^\s`~]*).*$/;
const HR_RE = /^[ ]{0,3}(?:(\*[ \t]*){3,}|(-[ \t]*){3,}|(_[ \t]*){3,})$/;
const BLOCKQUOTE_RE = /^[ ]{0,3}>[ ]?(.*)$/;
const UL_ITEM_RE = /^[ ]{0,3}[-*+][ \t]+(.*)$/;
const OL_ITEM_RE = /^[ ]{0,3}(\d{1,9})[.)][ \t]+(.*)$/;

function isBlockStart(lines, index) {
  const line = lines[index];
  if (!line || !line.trim()) return true;
  if (HEADING_RE.test(line) || FENCE_RE.test(line) || HR_RE.test(line)) return true;
  if (BLOCKQUOTE_RE.test(line) || UL_ITEM_RE.test(line) || OL_ITEM_RE.test(line)) return true;
  if (line.includes("|") && index + 1 < lines.length) {
    const headerCells = splitTableCells(line);
    if (headerCells.length >= 2 && parseTableDelimiter(lines[index + 1], headerCells.length)) {
      return true;
    }
  }
  return false;
}

function parseMarkdownLines(lines, bqDepth = 0) {
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Fenced code block (``` or ~~~)
    const fenceMatch = FENCE_RE.exec(line);
    if (fenceMatch) {
      const fenceChar = fenceMatch[1][0];
      const fenceLen = fenceMatch[1].length;
      const lang = fenceMatch[2] || "";
      const codeLines = [];
      i++;
      while (i < lines.length) {
        const closeLine = lines[i];
        const trimmed = closeLine.trim();
        if (
          closeLine.search(/\S/) <= 3 &&
          trimmed.length >= fenceLen &&
          [...trimmed].every((c) => c === fenceChar)
        ) {
          i++;
          break;
        }
        codeLines.push(closeLine);
        i++;
      }
      blocks.push({ type: "code_block", lang, value: codeLines.join("\n") });
      continue;
    }

    // Horizontal rule (check before list items so "---" or "* * *" isn't a list)
    if (HR_RE.test(line)) {
      blocks.push({ type: "hr" });
      i++;
      continue;
    }

    // ATX heading
    const headingMatch = HEADING_RE.exec(line);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const rawText = (headingMatch[2] || "").replace(/[ \t]+#+[ \t]*$/, "").trim();
      blocks.push({
        type: "heading",
        level,
        children: parseInlineMarkdown(rawText),
      });
      i++;
      continue;
    }

    // Blockquote
    const bqMatch = BLOCKQUOTE_RE.exec(line);
    if (bqMatch) {
      const innerLines = [];
      while (i < lines.length) {
        const m = BLOCKQUOTE_RE.exec(lines[i]);
        if (!m) break;
        innerLines.push(m[1]);
        i++;
      }
      const innerBlocks =
        bqDepth < MAX_BLOCKQUOTE_DEPTH
          ? parseMarkdownLines(innerLines, bqDepth + 1)
          : [{ type: "paragraph", children: parseInlineMarkdown(innerLines.join("\n")) }];
      blocks.push({ type: "blockquote", blocks: innerBlocks });
      continue;
    }

    // GFM pipe table
    if (line.includes("|") && i + 1 < lines.length) {
      const headerCells = splitTableCells(line);
      const alignments =
        headerCells.length >= 1 ? parseTableDelimiter(lines[i + 1], headerCells.length) : null;
      if (alignments) {
        const rows = [];
        i += 2;
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          if (FENCE_RE.test(lines[i]) || HEADING_RE.test(lines[i])) break;
          const rowCells = splitTableCells(lines[i]);
          const normalized = [];
          for (let c = 0; c < headerCells.length; c++) {
            normalized.push(parseInlineMarkdown(rowCells[c] ?? ""));
          }
          rows.push(normalized);
          i++;
        }
        blocks.push({
          type: "table",
          headers: headerCells.map((cell) => parseInlineMarkdown(cell)),
          alignments,
          rows,
        });
        continue;
      }
    }

    // Unordered list
    const ulMatch = UL_ITEM_RE.exec(line);
    if (ulMatch) {
      const items = [];
      while (i < lines.length) {
        if (HR_RE.test(lines[i])) break;
        const m = UL_ITEM_RE.exec(lines[i]);
        if (!m) break;
        items.push(parseInlineMarkdown(m[1].trim()));
        i++;
      }
      blocks.push({ type: "list", ordered: false, start: 1, items });
      continue;
    }

    // Ordered list
    const olMatch = OL_ITEM_RE.exec(line);
    if (olMatch) {
      const start = Math.max(1, Number.parseInt(olMatch[1], 10) || 1);
      const items = [];
      while (i < lines.length) {
        const m = OL_ITEM_RE.exec(lines[i]);
        if (!m) break;
        items.push(parseInlineMarkdown(m[2].trim()));
        i++;
      }
      blocks.push({ type: "list", ordered: true, start, items });
      continue;
    }

    // Paragraph (consume lines until blank line or next block construct)
    const paraLines = [line];
    i++;
    while (i < lines.length && !isBlockStart(lines, i)) {
      paraLines.push(lines[i]);
      i++;
    }
    const paraText = paraLines
      .map((l, idx) => {
        if (idx < paraLines.length - 1 && l.endsWith("  ")) return `${l.trimEnd()}\n`;
        return idx < paraLines.length - 1 ? `${l.trimEnd()} ` : l.trimEnd();
      })
      .join("");
    blocks.push({ type: "paragraph", children: parseInlineMarkdown(paraText) });
  }

  return blocks;
}

export function parseMarkdown(markdown) {
  const normalized = String(markdown ?? "").replace(/\r\n?/g, "\n");
  if (!normalized.trim()) return [];
  return parseMarkdownLines(normalized.split("\n"), 0);
}

// ---------------------------------------------------------------------------
// Safe DOM rendering (textContent + createElement only; ZERO innerHTML!)
// ---------------------------------------------------------------------------

function appendInlineNodes(parent, nodes, doc) {
  for (const token of nodes) {
    if (token.type === "text") {
      parent.appendChild(doc.createTextNode(token.value));
    } else if (token.type === "br") {
      parent.appendChild(doc.createElement("br"));
    } else if (token.type === "code") {
      const code = doc.createElement("code");
      code.textContent = token.value;
      parent.appendChild(code);
    } else if (token.type === "strong" || token.type === "em" || token.type === "del") {
      const el = doc.createElement(token.type);
      appendInlineNodes(el, token.children, doc);
      parent.appendChild(el);
    } else if (token.type === "link") {
      const safeHref = sanitizeUrl(token.href);
      if (safeHref) {
        const a = doc.createElement("a");
        a.href = safeHref;
        a.target = "_blank";
        a.rel = "noopener noreferrer";
        appendInlineNodes(a, token.children, doc);
        parent.appendChild(a);
      } else {
        appendInlineNodes(parent, token.children, doc);
      }
    } else if (token.type === "blocked_link") {
      const span = doc.createElement("span");
      span.className = "md-blocked-link";
      appendInlineNodes(span, token.children, doc);
      parent.appendChild(span);
    } else if (token.type === "image") {
      const span = doc.createElement("span");
      span.className = "md-image-placeholder";
      span.textContent = token.alt ? `[Image: ${token.alt}]` : "[Image]";
      parent.appendChild(span);
    }
  }
}

function appendBlockNodes(parent, blocks, doc) {
  for (const block of blocks) {
    if (block.type === "heading") {
      const level = Math.min(6, Math.max(1, block.level));
      const h = doc.createElement(`h${level}`);
      appendInlineNodes(h, block.children, doc);
      parent.appendChild(h);
    } else if (block.type === "paragraph") {
      const p = doc.createElement("p");
      appendInlineNodes(p, block.children, doc);
      parent.appendChild(p);
    } else if (block.type === "hr") {
      parent.appendChild(doc.createElement("hr"));
    } else if (block.type === "code_block") {
      const pre = doc.createElement("pre");
      pre.className = "md-code-block";
      const code = doc.createElement("code");
      if (block.lang) code.setAttribute("data-lang", block.lang);
      code.textContent = block.value;
      pre.appendChild(code);
      parent.appendChild(pre);
    } else if (block.type === "blockquote") {
      const bq = doc.createElement("blockquote");
      appendBlockNodes(bq, block.blocks, doc);
      parent.appendChild(bq);
    } else if (block.type === "list") {
      const list = doc.createElement(block.ordered ? "ol" : "ul");
      if (block.ordered && block.start !== 1) list.setAttribute("start", String(block.start));
      for (const itemChildren of block.items) {
        const li = doc.createElement("li");
        appendInlineNodes(li, itemChildren, doc);
        list.appendChild(li);
      }
      parent.appendChild(list);
    } else if (block.type === "table") {
      const wrap = doc.createElement("div");
      wrap.className = "table-scroll md-table-scroll";
      const table = doc.createElement("table");
      table.className = "md-table";
      const thead = doc.createElement("thead");
      const headRow = doc.createElement("tr");
      block.headers.forEach((cellChildren, idx) => {
        const th = doc.createElement("th");
        th.setAttribute("scope", "col");
        if (block.alignments[idx]) th.className = `md-align-${block.alignments[idx]}`;
        appendInlineNodes(th, cellChildren, doc);
        headRow.appendChild(th);
      });
      thead.appendChild(headRow);
      table.appendChild(thead);
      if (block.rows.length) {
        const tbody = doc.createElement("tbody");
        for (const row of block.rows) {
          const tr = doc.createElement("tr");
          row.forEach((cellChildren, idx) => {
            const td = doc.createElement("td");
            if (block.alignments[idx]) td.className = `md-align-${block.alignments[idx]}`;
            appendInlineNodes(td, cellChildren, doc);
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        }
        table.appendChild(tbody);
      }
      wrap.appendChild(table);
      parent.appendChild(wrap);
    }
  }
}

export function renderMarkdownToFragment(markdown, doc = document) {
  const fragment = doc.createDocumentFragment();
  appendBlockNodes(fragment, parseMarkdown(markdown), doc);
  return fragment;
}

// ---------------------------------------------------------------------------
// Strictly escaped HTML serializer (mirrors the exact same AST)
// ---------------------------------------------------------------------------

function serializeInlineHtml(nodes) {
  let out = "";
  for (const token of nodes) {
    if (token.type === "text") {
      out += escapeHtml(token.value);
    } else if (token.type === "br") {
      out += "<br>";
    } else if (token.type === "code") {
      out += `<code>${escapeHtml(token.value)}</code>`;
    } else if (token.type === "strong" || token.type === "em" || token.type === "del") {
      out += `<${token.type}>${serializeInlineHtml(token.children)}</${token.type}>`;
    } else if (token.type === "link") {
      const safeHref = sanitizeUrl(token.href);
      if (safeHref) {
        out += `<a href="${escapeHtml(safeHref)}" target="_blank" rel="noopener noreferrer">${serializeInlineHtml(token.children)}</a>`;
      } else {
        out += serializeInlineHtml(token.children);
      }
    } else if (token.type === "blocked_link") {
      out += `<span class="md-blocked-link">${serializeInlineHtml(token.children)}</span>`;
    } else if (token.type === "image") {
      const label = token.alt ? `[Image: ${token.alt}]` : "[Image]";
      out += `<span class="md-image-placeholder">${escapeHtml(label)}</span>`;
    }
  }
  return out;
}

function serializeBlocksHtml(blocks) {
  let out = "";
  for (const block of blocks) {
    if (block.type === "heading") {
      const level = Math.min(6, Math.max(1, block.level));
      out += `<h${level}>${serializeInlineHtml(block.children)}</h${level}>`;
    } else if (block.type === "paragraph") {
      out += `<p>${serializeInlineHtml(block.children)}</p>`;
    } else if (block.type === "hr") {
      out += "<hr>";
    } else if (block.type === "code_block") {
      const langAttr = block.lang ? ` data-lang="${escapeHtml(block.lang)}"` : "";
      out += `<pre class="md-code-block"><code${langAttr}>${escapeHtml(block.value)}</code></pre>`;
    } else if (block.type === "blockquote") {
      out += `<blockquote>${serializeBlocksHtml(block.blocks)}</blockquote>`;
    } else if (block.type === "list") {
      const tag = block.ordered ? "ol" : "ul";
      const startAttr = block.ordered && block.start !== 1 ? ` start="${block.start}"` : "";
      const items = block.items
        .map((item) => `<li>${serializeInlineHtml(item)}</li>`)
        .join("");
      out += `<${tag}${startAttr}>${items}</${tag}>`;
    } else if (block.type === "table") {
      const headCells = block.headers
        .map((cell, idx) => {
          const cls = block.alignments[idx] ? ` class="md-align-${block.alignments[idx]}"` : "";
          return `<th scope="col"${cls}>${serializeInlineHtml(cell)}</th>`;
        })
        .join("");
      const bodyRows = block.rows
        .map((row) => {
          const tds = row
            .map((cell, idx) => {
              const cls = block.alignments[idx] ? ` class="md-align-${block.alignments[idx]}"` : "";
              return `<td${cls}>${serializeInlineHtml(cell)}</td>`;
            })
            .join("");
          return `<tr>${tds}</tr>`;
        })
        .join("");
      const tbody = bodyRows ? `<tbody>${bodyRows}</tbody>` : "";
      out += `<div class="table-scroll md-table-scroll"><table class="md-table"><thead><tr>${headCells}</tr></thead>${tbody}</table></div>`;
    }
  }
  return out;
}

export function renderMarkdownToSafeHtml(markdown) {
  return serializeBlocksHtml(parseMarkdown(markdown));
}
