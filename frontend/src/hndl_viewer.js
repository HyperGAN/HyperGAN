// Combined inline HNDL source + layer tensor shapes + parameter counts viewer.
// Pure pairing & tokenization helpers stay DOM-free so they can be unit-tested
// directly under Node. Every run-owned string reaches textContent only (CSP-safe).

const finite = (value) => typeof value === "number" && Number.isFinite(value);
const compactFmt = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 });
const exactFmt = new Intl.NumberFormat("en-US");

export function formatParams(value) {
  if (!finite(value)) return "—";
  return value >= 10000 ? compactFmt.format(value) : exactFmt.format(value);
}

export function formatExactParams(value) {
  return finite(value) ? exactFmt.format(value) : "—";
}

export function shapeDims(value) {
  if (Array.isArray(value)) return value;
  if (value && typeof value === "object" && Array.isArray(value.shape)) return value.shape;
  return null;
}

export function formatTensorShape(dims) {
  const list = shapeDims(dims);
  if (!list) return dims === null || dims === undefined ? "—" : String(dims);
  return `[${list.map((d) => String(d)).join(", ")}]`;
}

export function summarizeOutputPorts(out) {
  const direct = shapeDims(out);
  if (direct) {
    const shapeText = formatTensorShape(direct);
    return {
      items: [{ port: "out", shapeText }],
      compactText: shapeText,
      sameShapes: true,
      count: 1,
      signature: shapeText,
    };
  }
  if (!out || typeof out !== "object" || Array.isArray(out)) {
    return { items: [], compactText: "", sameShapes: true, count: 0, signature: "" };
  }
  const entries = Object.entries(out);
  if (!entries.length) {
    return { items: [], compactText: "", sameShapes: true, count: 0, signature: "" };
  }
  const items = entries.map(([port, dims]) => ({
    port,
    shapeText: formatTensorShape(dims),
  }));
  const firstShape = items[0].shapeText;
  const sameShapes = items.every((item) => item.shapeText === firstShape);
  let compactText;
  if (items.length === 1) {
    compactText = firstShape;
  } else if (sameShapes) {
    compactText = `${items.length}× ${firstShape}`;
  } else if (items.length === 2) {
    compactText = `${items[0].shapeText}, ${items[1].shapeText}`;
  } else {
    compactText = `${items[0].shapeText} +${items.length - 1}`;
  }
  const signature = items.map((item) => item.shapeText).join("|");
  return { items, compactText, sameShapes, count: items.length, signature };
}

export function isFrozenNode(item) {
  return item.trainable === false || (finite(item.params) && item.params > 0 && item.trainable_params === 0);
}

const KEY_ARCHITECTURAL_OPS = new Set([
  "loop", "moe_block",
  "attention", "cross_attention", "self_attention", "multi_head_attention",
  "transformer_block", "resblock", "residual_block",
  "conv", "conv2d", "conv1d", "conv_transpose", "conv_transpose2d",
  "linear", "dense", "embedding", "pos_embed", "feed_forward", "mlp",
  "pixel_shuffle", "upsample", "downsample", "avg_pool", "max_pool", "adaptive_avg_pool",
]);

export function isKeyNode(item) {
  if (finite(item.params) && item.params > 0) return true;
  if (item.category === "pretrained") return true;
  const op = String(item.op || "").toLowerCase();
  return KEY_ARCHITECTURAL_OPS.has(op);
}

// module_graph records each HNDL GraphModule separately, but a loop body
// and each block-MoE expert still use the enclosing source's line numbers.
// Only join a single tree of these modules. Independent graphs may refer
// to entirely different files, even when their line numbers overlap.
function sourceGraph(graph) {
  const subgraphs = graph?.subgraphs || [];
  if (subgraphs.length <= 1) return subgraphs[0] || null;
  const modules = new Map();
  let root = null;
  let count = 0;
  const nodes = [];
  // Parents have shorter paths. Keep the original order among siblings.
  const ordered = [...subgraphs].sort((a, b) => String(a.module_path).length - String(b.module_path).length);
  for (const sub of ordered) {
    const path = sub.module_path;
    if (!path || modules.has(path)) return null;
    const child = /^(?:(.+)\.)?nodes\.n_([^.]+)\.(body|experts\.(\d+))$/.exec(path);
    let scope = "";
    let owner;
    if (child) {
      const [, parentPath = "(root)", id, kind, index] = child;
      owner = modules.get(parentPath)?.find((item) => item.id === id);
      if (owner?.op !== (kind === "body" ? "loop" : "moe_block")) return null;
      const label = kind === "body" ? id : `${id}[${index}]`;
      scope = [owner.scope, label].filter(Boolean).join(" / ");
    } else {
      if (root) return null;
      root = sub;
    }
    const rows = (sub.nodes || []).map((item) => ({ ...item, scope, ownerLine: owner?.line }));
    if (owner) owner.childLine ??= rows.find((item) => item.line > 0)?.line;
    modules.set(path, rows);
    nodes.push(...rows);
    count += sub.node_count ?? rows.length;
  }
  // Parent operators already own the body/expert weights. The child rows
  // explain those costs and must never increase the network total.
  const total = graph.parameters?.total ?? root.parameters?.total ??
    (root.nodes || []).reduce((sum, item) => sum + (item.params || 0), 0);
  return { ...root, nodes, node_count: count, parameters: { total },
    nodes_truncated: subgraphs.some((sub) => sub.nodes_truncated), nested: true };
}

export function resolveSourceAndSubgraph(entry) {
  const subgraph = sourceGraph(entry?.graph);
  if (!subgraph && entry?.graph?.subgraphs?.length) return null;
  const templates = entry?.templates || [];
  if (entry?.source?.text !== undefined) {
    return {
      source: entry.source,
      subgraph,
      sourceKind: "source",
      label: entry.source.file || "inline HNDL",
      consumedTemplateIndex: -1,
    };
  }
  if (templates.length === 1) {
    return {
      source: templates[0],
      subgraph,
      sourceKind: "template",
      label: templates[0].file || `template: ${templates[0].name || "HNDL"}`,
      consumedTemplateIndex: 0,
    };
  }
  return null;
}

const KEYWORDS = new Set([
  "for", "in", "range", "if", "else", "elif", "return", "def",
  "True", "False", "None", "and", "or", "not",
]);

function isIdentStart(ch) {
  return (ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_";
}

function isIdentChar(ch) {
  return isIdentStart(ch) || (ch >= "0" && ch <= "9");
}

function isDigit(ch) {
  return ch >= "0" && ch <= "9";
}

function scanParenDelta(line, initialDepth) {
  let depth = initialDepth;
  let i = 0;
  const len = line.length;
  while (i < len) {
    const ch = line[i];
    if (ch === "#") break;
    if (ch === '"' || ch === "'") {
      const quote = ch;
      i += 1;
      while (i < len) {
        if (line[i] === "\\" && i + 1 < len) {
          i += 2;
          continue;
        }
        if (line[i] === quote) {
          i += 1;
          break;
        }
        i += 1;
      }
      continue;
    }
    if (ch === "(" || ch === "[" || ch === "{") depth += 1;
    else if (ch === ")" || ch === "]" || ch === "}") depth = Math.max(0, depth - 1);
    i += 1;
  }
  return depth;
}

// Single-pass linear tokenizer for HNDL lines (pure data, zero HTML escaping hazards).
export function tokenizeHndlLine(lineText, initialParenDepth = 0) {
  const text = String(lineText ?? "");
  const tokens = [];
  const push = (type, value) => {
    if (!value) return;
    if (tokens.length && tokens[tokens.length - 1].type === type && type === "plain") {
      tokens[tokens.length - 1].text += value;
    } else {
      tokens.push({ type, text: value });
    }
  };

  // Detect whether this line has a top-level assignment `lhs = rhs` outside parens/strings.
  let topEqIdx = -1;
  if (initialParenDepth === 0) {
    let d = 0;
    for (let j = 0; j < text.length; j += 1) {
      const c = text[j];
      if (c === "#") break;
      if (c === '"' || c === "'") {
        const q = c;
        j += 1;
        while (j < text.length) {
          if (text[j] === "\\" && j + 1 < text.length) { j += 2; continue; }
          if (text[j] === q) break;
          j += 1;
        }
        continue;
      }
      if (c === "(" || c === "[" || c === "{") d += 1;
      else if (c === ")" || c === "]" || c === "}") d = Math.max(0, d - 1);
      else if (c === "=" && d === 0 && text[j + 1] !== "=" && text[j - 1] !== "!" && text[j - 1] !== "<" && text[j - 1] !== ">") {
        topEqIdx = j;
        break;
      }
    }
  }

  let i = 0;
  let parenDepth = initialParenDepth;
  const len = text.length;
  while (i < len) {
    const ch = text[i];
    // Comment to end of line
    if (ch === "#") {
      push("comment", text.slice(i));
      break;
    }
    // Template placeholder ${name}
    if (ch === "$" && text[i + 1] === "{") {
      const end = text.indexOf("}", i + 2);
      if (end !== -1) {
        push("template", text.slice(i, end + 1));
        i = end + 1;
        continue;
      }
    }
    // String literal
    if (ch === '"' || ch === "'") {
      const quote = ch;
      let j = i + 1;
      while (j < len) {
        if (text[j] === "\\" && j + 1 < len) { j += 2; continue; }
        if (text[j] === quote) { j += 1; break; }
        j += 1;
      }
      push("string", text.slice(i, j));
      i = j;
      continue;
    }
    // Number literal (including optional leading minus when not preceded by ident/close-paren)
    if (
      isDigit(ch) ||
      (ch === "-" && isDigit(text[i + 1] || "") && (i === 0 || !isIdentChar(text[i - 1]) && text[i - 1] !== ")"))
    ) {
      let j = i + (ch === "-" ? 1 : 0);
      while (j < len && isDigit(text[j])) j += 1;
      if (text[j] === "." && isDigit(text[j + 1] || "")) {
        j += 1;
        while (j < len && isDigit(text[j])) j += 1;
      }
      if ((text[j] === "e" || text[j] === "E") && (isDigit(text[j + 1] || "") || ((text[j + 1] === "+" || text[j + 1] === "-") && isDigit(text[j + 2] || "")))) {
        j += 1;
        if (text[j] === "+" || text[j] === "-") j += 1;
        while (j < len && isDigit(text[j])) j += 1;
      }
      push("number", text.slice(i, j));
      i = j;
      continue;
    }
    // Identifier: keyword, op call, kwarg name, LHS target, or variable
    if (isIdentStart(ch)) {
      let j = i + 1;
      while (j < len && isIdentChar(text[j])) j += 1;
      const word = text.slice(i, j);
      let k = j;
      while (k < len && text[k] === " ") k += 1;
      if (KEYWORDS.has(word)) {
        push("keyword", word);
      } else if (text[k] === "(") {
        push("op", word);
      } else if (parenDepth > 0 && text[k] === "=" && text[k + 1] !== "=") {
        push("param", word);
      } else if (topEqIdx !== -1 && j <= topEqIdx) {
        push("target", word);
      } else {
        push("plain", word);
      }
      i = j;
      continue;
    }
    if (ch === "(" || ch === "[" || ch === "{") {
      parenDepth += 1;
      push("punct", ch);
      i += 1;
      continue;
    }
    if (ch === ")" || ch === "]" || ch === "}") {
      parenDepth = Math.max(0, parenDepth - 1);
      push("punct", ch);
      i += 1;
      continue;
    }
    if ("=,:+-*/".includes(ch)) {
      push("punct", ch);
      i += 1;
      continue;
    }
    push("plain", ch);
    i += 1;
  }
  return tokens;
}

function summarizeLineNodes(nodes) {
  const primary = nodes[nodes.length - 1];
  let params = 0;
  let trainableParams = 0;
  let hasParamsField = false;
  let allFrozen = true;
  let anyFrozen = false;
  for (const item of nodes) {
    if (finite(item.params)) {
      hasParamsField = true;
      params += item.params;
      const tr = finite(item.trainable_params)
        ? item.trainable_params
        : isFrozenNode(item)
          ? 0
          : item.params;
      trainableParams += tr;
    }
    if (isFrozenNode(item)) anyFrozen = true;
    else allFrozen = false;
  }
  const frozenParams = Math.max(0, params - trainableParams);
  const isFrozen = (params > 0 && trainableParams === 0) || (nodes.length > 0 && allFrozen && anyFrozen);
  const isPartialFrozen = params > 0 && frozenParams > 0 && trainableParams > 0;

  let multiKind = "single";
  if (nodes.length > 1) {
    const firstOp = nodes[0].op;
    const sameOp = nodes.every((n) => n.op === firstOp);
    const instances = new Set(nodes.map((n) => `${n.scope || ""}/${n.id}`));
    multiKind = sameOp && instances.size === nodes.length ? "repeat" : "nested";
  }

  // Pick the most informative category when multiple ops share a line (e.g., adaptive_norm + linear).
  let category = primary.category || "other";
  if (nodes.length > 1) {
    const pretrained = nodes.find((n) => n.category === "pretrained");
    const heaviest = [...nodes].sort((a, b) => (finite(b.params) ? b.params : 0) - (finite(a.params) ? a.params : 0))[0];
    if (pretrained) category = "pretrained";
    else if (heaviest && finite(heaviest.params) && heaviest.params > 0) category = heaviest.category || category;
  }

  const outputPorts = summarizeOutputPorts(primary.out);
  const isKey = nodes.some(isKeyNode);
  return {
    nodes,
    primary,
    params: hasParamsField ? params : null,
    trainableParams: hasParamsField ? trainableParams : null,
    frozenParams: hasParamsField ? frozenParams : null,
    isFrozen,
    isPartialFrozen,
    multiKind,
    category,
    outputPorts,
    isKey,
  };
}

export function buildAnnotatedModel(sourceText, subgraph, { sections = [] } = {}) {
  const rawLines = String(sourceText ?? "").replace(/\r\n/g, "\n").replace(/\r/g, "\n").split("\n");
  // Trim a single trailing empty line produced by a trailing newline at EOF.
  if (rawLines.length > 1 && rawLines[rawLines.length - 1] === "") {
    rawLines.pop();
  }

  const sectionLineSet = new Set((sections || []).map((s) => s.line).filter(finite));
  const allNodes = subgraph?.nodes || [];
  const byLine = new Map();
  const unmappedNodes = [];
  for (const item of allNodes) {
    const ln = item.line;
    if (Number.isInteger(ln) && ln >= 1 && ln <= rawLines.length) {
      if (!byLine.has(ln)) byLine.set(ln, []);
      byLine.get(ln).push(item);
    } else {
      unmappedNodes.push(item);
    }
  }

  const lines = [];
  let parenDepth = 0;
  let activeStatement = null;
  let prevShapeSig = null;
  let lastOpRowIdx = -1;
  let mappedNodeCount = 0;
  let hasShapes = false;
  let hasParams = false;
  let maxTrainableLineParams = 0;
  let maxFrozenLineParams = 0;
  let totalLineParams = 0;

  for (let idx = 0; idx < rawLines.length; idx += 1) {
    const lineNo = idx + 1;
    const text = rawLines[idx];
    const trimmed = text.trim();
    const isBlank = trimmed.length === 0;
    const isComment = trimmed.startsWith("#");
    const isControl = /^(?:for|if|elif|else|def)\b/.test(trimmed);
    const isSectionComment = isComment && (sectionLineSet.has(lineNo) || idx === 0 || rawLines[idx - 1].trim() === "");
    const lineNodes = byLine.get(lineNo) || [];

    let kind = "plain";
    let summary = null;
    let continuationOf = null;
    let continuationIndex = 0;

    if (lineNodes.length > 0) {
      kind = "op";
      summary = summarizeLineNodes(lineNodes);
      mappedNodeCount += lineNodes.length;
      if (summary.outputPorts.count > 0) hasShapes = true;
      if (finite(summary.params)) {
        hasParams = true;
        totalLineParams += summary.params;
        if (summary.isFrozen) {
          maxFrozenLineParams = Math.max(maxFrozenLineParams, summary.frozenParams || summary.params);
        } else {
          maxTrainableLineParams = Math.max(maxTrainableLineParams, summary.trainableParams || 0);
        }
      }
      lastOpRowIdx = idx;
    } else if (parenDepth > 0 && activeStatement && !isBlank && !isComment) {
      kind = "continuation";
      continuationOf = activeStatement.lineNo;
      activeStatement.continuationLines.push(idx);
      continuationIndex = activeStatement.continuationLines.length;
    } else if (isBlank) {
      kind = "blank";
    } else if (isComment) {
      kind = isSectionComment ? "section" : "comment";
    } else if (isControl) {
      kind = "control";
    }

    let shapeChanged = false;
    if (summary && summary.outputPorts.count > 0) {
      shapeChanged = prevShapeSig === null || summary.outputPorts.signature !== prevShapeSig;
      prevShapeSig = summary.outputPorts.signature;
    }

    const row = {
      lineNo,
      text,
      kind,
      startParenDepth: parenDepth,
      summary,
      shapeChanged,
      continuationOf,
      continuationIndex,
      continuationLines: [],
      displayShape: summary ? summary.outputPorts.compactText : "",
      displayShapeLines: null,
      displayShapePort: "",
      displaySubLabel: "",
      isStatementStart: false,
      isStatementEnd: false,
      groupLineNo: kind === "op" ? lineNo : continuationOf,
      category: summary ? summary.category : (continuationOf ? lines[continuationOf - 1].category : null),
      isKey: summary ? summary.isKey : false,
      barPct: 0,
      sharePct: 0,
      barKind: "none",
    };

    const nextDepth = isComment || isBlank ? parenDepth : scanParenDelta(text, parenDepth);
    if (kind === "op") {
      activeStatement = nextDepth > 0 ? row : null;
      if (nextDepth > 0) row.isStatementStart = true;
    } else if (kind === "continuation" && nextDepth === 0) {
      row.isStatementEnd = true;
      activeStatement = null;
    }
    parenDepth = nextDepth;
    lines.push(row);
  }

  // Distribute distinct multi-port shapes cleanly across multi-line call statements
  // (e.g. 3-line pretrained(...) returning layer1, layer2, layer3 -> 1 shape per line!),
  // and stack wide 2-port single-line shapes vertically so the shape column stays compact.
  for (const row of lines) {
    if (row.kind !== "op" || !row.summary) continue;
    const ports = row.summary.outputPorts;
    if (row.continuationLines.length) {
      const spanRows = [row, ...row.continuationLines.map((i) => lines[i])];
      if (ports.count > 1 && !ports.sameShapes && ports.count <= spanRows.length) {
        for (let p = 0; p < ports.count; p += 1) {
          spanRows[p].displayShape = ports.items[p].shapeText;
          spanRows[p].displayShapePort = ports.items[p].port;
          spanRows[p].shapeChanged = row.shapeChanged;
        }
      }
      if (row.summary.isFrozen && spanRows.length >= 2) {
        spanRows[1].displaySubLabel = "frozen";
      }
    } else if (ports.count === 2 && !ports.sameShapes && ports.compactText.length > 22) {
      row.displayShapeLines = ports.items.map((item) => item.shapeText);
    }
  }

  // Always preserve the final op line in Key ops mode so the network output is always visible.
  if (lastOpRowIdx >= 0) {
    lines[lastOpRowIdx].isFinalOp = true;
  }

  const totalParams = finite(subgraph?.parameters?.total) ? subgraph.parameters.total : totalLineParams;
  for (const row of lines) {
    if (!row.summary || !finite(row.summary.params) || row.summary.params <= 0) continue;
    row.sharePct = totalParams > 0 ? (row.summary.params / totalParams) * 100 : 0;
    if (row.summary.isFrozen) {
      row.barKind = "frozen";
      row.barPct = maxFrozenLineParams > 0 ? Math.max(4, (row.summary.params / maxFrozenLineParams) * 100) : 100;
    } else {
      row.barKind = "train";
      row.barPct = maxTrainableLineParams > 0 ? Math.max(3, ((row.summary.trainableParams || row.summary.params) / maxTrainableLineParams) * 100) : 0;
    }
  }

  const keyLineCount = lines.filter((r) => r.kind === "op" && (r.isKey || r.isFinalOp)).length;
  const opLineCount = lines.filter((r) => r.kind === "op").length;
  const canFilterKey = opLineCount > 10 && keyLineCount > 0 && keyLineCount < opLineCount;

  return {
    lines,
    unmappedNodes,
    mappedNodeCount,
    totalNodeCount: subgraph?.node_count ?? allNodes.length,
    nodesTruncated: Boolean(subgraph?.nodes_truncated),
    hasShapes,
    hasParams,
    totalParams,
    keyLineCount,
    opLineCount,
    canFilterKey,
  };
}

// Group lines for Key-ops view: keeps key/weighted ops (+ their continuation lines),
// final op, enclosing control headers, and section comments that introduce kept ops;
// folds contiguous non-key lines into expandable fold entries.
export function buildFilteredDisplayItems(annotated, { keyOnly = false, expandedFolds = new Set() } = {}) {
  const { lines } = annotated;
  if (!keyOnly) {
    return lines.map((row) => ({ type: "line", row }));
  }

  const keep = new Array(lines.length).fill(false);
  for (let i = 0; i < lines.length; i += 1) {
    const row = lines[i];
    if (row.kind === "op" && (row.isKey || row.isFinalOp)) {
      keep[i] = true;
      for (const cIdx of row.continuationLines) keep[cIdx] = true;
    }
  }
  // Keep control lines (like `for _ in range(2):`) if an indented kept line follows them.
  for (let i = 0; i < lines.length; i += 1) {
    if (lines[i].kind !== "control") continue;
    const baseIndent = lines[i].text.match(/^\s*/)[0].length;
    for (let j = i + 1; j < lines.length; j += 1) {
      if (lines[j].kind === "blank") continue;
      const ind = lines[j].text.match(/^\s*/)[0].length;
      if (ind <= baseIndent) break;
      if (keep[j]) {
        keep[i] = true;
        break;
      }
    }
  }
  // Keep section headings if a kept op occurs before the next section heading.
  for (let i = 0; i < lines.length; i += 1) {
    if (lines[i].kind !== "section") continue;
    for (let j = i + 1; j < lines.length; j += 1) {
      if (lines[j].kind === "section") break;
      if (keep[j]) {
        keep[i] = true;
        break;
      }
    }
  }

  const items = [];
  let i = 0;
  while (i < lines.length) {
    if (keep[i]) {
      items.push({ type: "line", row: lines[i] });
      i += 1;
      continue;
    }
    const start = i;
    while (i < lines.length && !keep[i]) i += 1;
    const chunk = lines.slice(start, i);
    const opRows = chunk.filter((r) => r.kind === "op");
    // Drop pure blank/comment runs unless they contain skipped ops.
    if (opRows.length === 0) {
      if (items.length && items[items.length - 1].type === "line" && chunk.some((r) => r.kind === "blank")) {
        items.push({ type: "spacer" });
      }
      continue;
    }
    const nonBlank = chunk.filter((r) => r.kind !== "blank");
    const foldId = `${chunk[0].lineNo}-${chunk[chunk.length - 1].lineNo}`;
    // Don't replace a single non-key line with a 1-line "1 op folded" banner (saves 0 height).
    if (nonBlank.length <= 1 || expandedFolds.has(foldId)) {
      for (const r of nonBlank) {
        items.push({ type: "line", row: r, fromFold: expandedFolds.has(foldId) ? foldId : null, mutedContext: nonBlank.length <= 1 });
      }
    } else {
      const opsSample = [...new Set(opRows.map((r) => r.summary.primary.op))].slice(0, 3);
      items.push({
        type: "fold",
        id: foldId,
        opCount: opRows.length,
        lineCount: nonBlank.length,
        startLine: nonBlank[0].lineNo,
        endLine: nonBlank[nonBlank.length - 1].lineNo,
        opsSample,
      });
    }
  }
  while (items.length && items[items.length - 1].type === "spacer") items.pop();
  return items;
}

// ---------------------------------------------------------------- DOM renderer

const el = (tag, text, className) => {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
};

function renderTokens(lineText, category, initialParenDepth = 0) {
  const frag = document.createDocumentFragment();
  const tokens = tokenizeHndlLine(lineText, initialParenDepth);
  if (!tokens.length) {
    frag.append(document.createTextNode(" "));
    return frag;
  }
  const catClass = category ? ` hndl-cat-${String(category).replace(/[^a-z]/g, "")}` : "";
  for (const tok of tokens) {
    if (tok.type === "plain") {
      frag.append(document.createTextNode(tok.text));
    } else {
      const span = el("span", tok.text, `hndl-tok-${tok.type}${tok.type === "op" ? catClass : ""}`);
      frag.append(span);
    }
  }
  return frag;
}

function formatPortsDetail(portMap) {
  if (!portMap || typeof portMap !== "object") return "—";
  const entries = Object.entries(portMap);
  if (!entries.length) return "—";
  if (entries.length === 1) return formatTensorShape(entries[0][1]);
  return entries.map(([k, v]) => `${k}: ${formatTensorShape(v)}`).join("  ·  ");
}

function buildLineTooltip(row, totalParams) {
  const s = row.summary;
  if (!s) return "";
  const parts = [];
  if (s.nodes.length === 1) {
    const n = s.nodes[0];
    parts.push(`${n.id} (${n.op}${n.category ? ` · ${n.category}` : ""})`);
  } else if (s.multiKind === "repeat") {
    parts.push(`${s.nodes.length}× ${s.primary.op}: ${s.nodes.map((n) => n.id).join(", ")}`);
  } else {
    parts.push(s.nodes.map((n) => `${n.id}:${n.op}`).join(" → "));
  }
  if (s.outputPorts.count) {
    parts.push(`out: ${formatPortsDetail(s.primary.out)}`);
  }
  if (finite(s.params) && s.params > 0) {
    const share = totalParams > 0 ? ` (${((s.params / totalParams) * 100).toFixed(1)}%)` : "";
    const status = s.isFrozen ? " frozen" : s.isPartialFrozen ? ` (${formatExactParams(s.trainableParams)} train / ${formatExactParams(s.frozenParams)} frozen)` : "";
    parts.push(`${formatExactParams(s.params)} params${share}${status}`);
  }
  return parts.join(" · ");
}

function renderInspector(row, totalParams, formatKeyArgs, onClose, onJump, lines) {
  const bar = el("div", undefined, "hndl-inspector");
  const head = el("div", undefined, "hndl-inspector-head");
  const s = row.summary;
  const titleParts = [`Line ${row.lineNo}`];
  if (s.nodes.length === 1) {
    titleParts.push(`${s.primary.id} · ${s.primary.op}`);
    if (s.primary.category && s.primary.category !== s.primary.op) titleParts.push(s.primary.category);
  } else if (s.multiKind === "repeat") {
    titleParts.push(`${s.nodes.length}× ${s.primary.op}`);
  } else {
    titleParts.push(`${s.nodes.length} ops on line`);
  }
  head.append(el("strong", titleParts.join("  ·  "), "hndl-inspector-title"));
  const closeBtn = el("button", "×", "hndl-inspector-close");
  closeBtn.type = "button";
  closeBtn.setAttribute("aria-label", "Close line inspector");
  closeBtn.addEventListener("click", onClose);
  head.append(closeBtn);
  bar.append(head);

  const jumps = new Map();
  const list = el("div", undefined, "hndl-inspector-nodes");
  for (const item of s.nodes) {
    const itemRow = el("div", undefined, "hndl-inspector-node");
    const cat = String(item.category || "other").replace(/[^a-z]/g, "");
    if (item.scope) itemRow.append(el("span", item.scope, "hndl-scope"));
    if (item.ownerLine) jumps.set(item.ownerLine, "Caller");
    if (item.childLine) jumps.set(item.childLine, item.op === "loop" ? "Loop body" : "Expert");
    itemRow.append(
      el("span", item.id, "hndl-inspector-id"),
      el("span", item.op, `hndl-inspector-op model-op model-op-${cat}`),
    );
    const inText = item.in ? formatPortsDetail(item.in) : "";
    const outText = item.out ? formatPortsDetail(item.out) : "";
    if (inText || outText) {
      itemRow.append(el("span", inText && outText ? `${inText} → ${outText}` : outText || inText, "hndl-inspector-shape"));
    }
    if (finite(item.params) && item.params > 0) {
      const share = totalParams > 0 ? ` · ${((item.params / totalParams) * 100).toFixed(1)}%` : "";
      const frozen = isFrozenNode(item) ? " · frozen" : "";
      itemRow.append(
        el(
          "span",
          `${formatExactParams(item.params)} params${share}${frozen}`,
          `hndl-inspector-params${isFrozenNode(item) ? " is-frozen" : ""}`,
        ),
      );
    } else if (finite(item.params)) {
      itemRow.append(el("span", "0 params", "hndl-inspector-params is-zero"));
    }
    if (formatKeyArgs) {
      const { text: argText, full: argFull } = formatKeyArgs(item);
      if (argText && argText !== "—") {
        const argSpan = el("span", argFull || argText, "hndl-inspector-args");
        itemRow.append(argSpan);
      }
    }
    list.append(itemRow);
  }
  bar.append(list);
  if (jumps.size) {
    const nav = el("div", undefined, "hndl-jumps");
    for (const [line, label] of jumps) {
      if (!Number.isInteger(line) || !lines[line - 1]?.summary) continue;
      const btn = el("button", `${label} · line ${line}`, "hndl-tool-btn");
      btn.type = "button";
      btn.addEventListener("click", () => onJump(line));
      nav.append(btn);
    }
    if (nav.childElementCount) bar.append(nav);
  }
  return bar;
}

function buildInlineTable(entry, subgraph, { formatKeyArgs, showAllDefault = false }) {
  const nodes = subgraph.nodes || [];
  const keyNodes = nodes.filter(isKeyNode);
  const canFilter = nodes.length > 16 && keyNodes.length > 0 && keyNodes.length < nodes.length;
  let showAll = showAllDefault || !canFilter;
  const shapes = nodes.some((n) => n.out);

  const wrap = el("div", undefined, "hndl-table-view");
  const bar = canFilter ? el("div", undefined, "hndl-table-bar") : null;
  const info = canFilter ? el("span", undefined, "model-layers-count") : null;
  const toggle = canFilter ? el("button", undefined, "secondary small-button model-layers-toggle") : null;
  if (toggle) toggle.type = "button";

  const scroll = el("div", undefined, "table-scroll hndl-table-scroll");
  scroll.tabIndex = 0;
  const tableEl = el("table", undefined, "model-table");
  tableEl.append(el("caption", `${entry.name} layers`, "sr-only"));
  const thead = el("thead");
  const headRow = el("tr");
  for (const col of ["Line", "Node", "Op", "Key args", "Output shape", "Parameters", "Trainable"]) {
    const th = el("th", col);
    th.scope = "col";
    headRow.append(th);
  }
  thead.append(headRow);
  const tbody = el("tbody");
  tableEl.append(thead, tbody);
  scroll.append(tableEl);

  const renderRows = () => {
    tbody.replaceChildren();
    const visible = showAll ? nodes : keyNodes;
    for (const item of visible) {
      const tr = el("tr");
      const nameSpan = el("span", item.id);
      if (item.scope) nameSpan.prepend(el("span", `${item.scope} / `, "hndl-scope"));
      if (item.explicit?.length) nameSpan.title = `explicit: ${item.explicit.join(", ")}`;
      const opSpan = el("span", item.op, `model-op model-op-${String(item.category || "other").replace(/[^a-z]/g, "")}`);
      if (item.category) opSpan.title = item.category;
      const { text: argText, full: argFull } = formatKeyArgs(item);
      const argEl = el("span", argText, "model-args");
      if (argFull) argEl.title = argFull;
      const shapeCell = shapes && item.out ? summarizeOutputPorts(item.out).compactText || "—" : "—";
      const cells = [
        finite(item.line) ? String(item.line) : "—",
        nameSpan,
        opSpan,
        argEl,
        shapeCell,
        finite(item.params) ? formatParams(item.params) : "—",
        isFrozenNode(item) ? "frozen" : finite(item.params) && item.params > 0 ? "yes" : "—",
      ];
      for (const cell of cells) {
        const td = el("td");
        if (cell instanceof Node) td.append(cell);
        else td.textContent = cell ?? "—";
        tr.append(td);
      }
      tbody.append(tr);
    }
    if (subgraph.nodes_truncated) {
      const tr = el("tr");
      const td = el("td", `The recording includes ${nodes.length} of ${subgraph.node_count} nodes.`);
      td.colSpan = 7;
      tr.append(td);
      tbody.append(tr);
    }
  };

  if (canFilter) {
    const syncBar = () => {
      info.textContent = showAll
        ? `Showing all ${exactFmt.format(nodes.length)} nodes`
        : `Showing ${exactFmt.format(keyNodes.length)} key layers of ${exactFmt.format(nodes.length)} nodes`;
      toggle.textContent = showAll
        ? `Key layers only (${exactFmt.format(keyNodes.length)})`
        : `Show all ${exactFmt.format(nodes.length)} nodes`;
      toggle.setAttribute("aria-pressed", String(showAll));
    };
    toggle.addEventListener("click", () => {
      showAll = !showAll;
      syncBar();
      renderRows();
    });
    syncBar();
    bar.append(info, toggle);
    wrap.append(bar);
  }
  renderRows();
  wrap.append(scroll);
  return wrap;
}

export function renderInlineHndlViewer(entry, resolved, { formatKeyArgs, humanizeKey, show }) {
  const { source, subgraph, label } = resolved;
  const annotated = buildAnnotatedModel(source.text || "", subgraph, { sections: source.sections || [] });
  const hasNodes = Boolean(subgraph && (subgraph.nodes || []).length > 0);
  const allUnmapped = hasNodes && annotated.mappedNodeCount === 0;
  // Default to annotated HNDL code unless recorded nodes don't map onto source lines at all.
  let mode = allUnmapped ? "table" : "all"; // "all" | "key" | "table"
  let expanded = false;
  let selectedLineNo = null;
  let activeOpFilter = null;
  const expandedFolds = new Set();

  const container = el("div", undefined, "hndl-viewer");
  container.dataset.mode = mode;

  // Slim top bar: source provenance + stats on left; mode pills + Expand + Copy on right.
  const toolbar = el("div", undefined, "hndl-toolbar");
  const meta = el("div", undefined, "hndl-toolbar-meta");
  meta.append(el("span", label, "hndl-toolbar-file"));
  const statBits = [`${exactFmt.format(annotated.lines.length)} lines`];
  if (hasNodes) statBits.push(`${exactFmt.format(annotated.totalNodeCount)} ops`);
  if (source.truncated) statBits.push("truncated");
  meta.append(el("span", statBits.join(" · "), "hndl-toolbar-stats"));
  toolbar.append(meta);

  const controls = el("div", undefined, "hndl-toolbar-controls");
  const modeGroup = el("div", undefined, "hndl-seg");
  modeGroup.setAttribute("role", "group");
  modeGroup.setAttribute("aria-label", "Network viewer mode");

  const modeButtons = [];
  const addModeBtn = (id, text, title) => {
    const btn = el("button", text, "hndl-seg-btn");
    btn.type = "button";
    btn.dataset.viewMode = id;
    if (title) btn.title = title;
    btn.addEventListener("click", () => {
      resetFind();
      mode = id;
      selectedLineNo = null;
      syncView();
    });
    modeGroup.append(btn);
    modeButtons.push({ id, btn });
  };

  if (!allUnmapped) {
    addModeBtn("all", "HNDL", "Annotated HNDL source with inline shapes and parameters");
    if (annotated.canFilterKey) {
      addModeBtn("key", `Key ops (${annotated.keyLineCount})`, "Collapse multi-line zero-parameter glue blocks");
    }
  } else {
    addModeBtn("all", "Source", "Raw HNDL source");
  }
  if (hasNodes) {
    addModeBtn("table", "Table", "Tabular layer breakdown with node IDs and explicit args");
  }
  if (modeButtons.length > 1) controls.append(modeGroup);

  const expandLabel = "Expand";
  const expandBtn = el("button", expandLabel, "hndl-tool-btn");
  expandBtn.type = "button";
  expandBtn.setAttribute("aria-pressed", "false");
  expandBtn.hidden = annotated.lines.length <= 14 && (!hasNodes || (subgraph.nodes || []).length <= 14);
  expandBtn.addEventListener("click", () => {
    expanded = !expanded;
    container.classList.toggle("is-expanded", expanded);
    expandBtn.textContent = expanded ? "Compact" : expandLabel;
    expandBtn.setAttribute("aria-pressed", String(expanded));
    syncScrollFade();
  });
  controls.append(expandBtn);

  const copyBtn = el("button", "Copy", "hndl-tool-btn");
  copyBtn.type = "button";
  copyBtn.title = "Copy HNDL source";
  copyBtn.setAttribute("aria-label", "Copy HNDL source");
  const copyStatus = el("span", "", "hndl-copy-status");
  copyStatus.setAttribute("role", "status");
  const plainSource = el("textarea", undefined, "hndl-plain-source");
  plainSource.readOnly = true;
  plainSource.hidden = true;
  plainSource.setAttribute("aria-label", "HNDL source for manual copy");
  let feedbackTimer;
  copyBtn.addEventListener("click", async () => {
    clearTimeout(feedbackTimer);
    copyStatus.textContent = "";
    if (!plainSource.hidden) {
      plainSource.hidden = true;
      copyBtn.textContent = "Copy";
      copyBtn.setAttribute("aria-label", "Copy HNDL source");
      return;
    }
    try {
      await navigator.clipboard.writeText(String(source.text || ""));
      copyStatus.textContent = "Copied";
      feedbackTimer = setTimeout(() => { copyStatus.textContent = ""; }, 1600);
    } catch {
      // Clipboard API is often unavailable on a LAN over HTTP.
      plainSource.value = source.text || "";
      plainSource.hidden = false;
      plainSource.focus();
      plainSource.select();
      copyStatus.textContent = "Source selected. Press Ctrl+C or ⌘C to copy.";
      copyBtn.textContent = "Close";
      copyBtn.setAttribute("aria-label", "Close manual copy");
    }
  });
  controls.append(copyBtn);
  toolbar.append(controls);
  container.append(toolbar, copyStatus, plainSource);

  const findBar = el("div", undefined, "hndl-find");
  const find = el("input");
  find.type = "search";
  find.placeholder = "Find source or node ID";
  find.setAttribute("aria-label", `Find in ${entry.name} HNDL`);
  const position = el("span", "", "hndl-position");
  position.setAttribute("role", "status");
  const stepButton = (label, symbol, delta) => {
    const btn = el("button", symbol, "hndl-tool-btn");
    btn.type = "button";
    btn.title = label;
    btn.setAttribute("aria-label", label);
    btn.addEventListener("click", () => moveMatch(delta));
    return btn;
  };
  const prev = stepButton("Previous matching line", "↑", -1);
  const next = stepButton("Next matching line", "↓", 1);
  findBar.append(find, position, prev, next);
  container.append(findBar);
  if (subgraph?.nested) {
    container.append(el("p", "Loop and MoE totals include their nested layers. Shared weights count once.", "hndl-note"));
  }

  const scrollFrame = el("div", undefined, "hndl-scroll-frame");
  const body = el("div", undefined, "hndl-body");
  scrollFrame.append(body);
  const inspectorSlot = el("div", undefined, "hndl-inspector-slot");
  inspectorSlot.hidden = true;
  container.append(scrollFrame, inspectorSlot);

  const showShapeCol = annotated.hasShapes;
  const showParamCol = annotated.hasParams;

  const syncScrollFade = () => {
    const scroller = body.querySelector(".hndl-code-scroll, .hndl-table-scroll");
    if (!scroller) {
      scrollFrame.classList.remove("has-more-above", "has-more-below");
      return;
    }
    if (expanded) {
      scrollFrame.classList.remove("has-more-above", "has-more-below");
      expandBtn.hidden = false;
      return;
    }
    if (scroller.clientHeight === 0) return;
    const maxScroll = scroller.scrollHeight - scroller.clientHeight;
    const overflows = maxScroll > 4;
    expandBtn.hidden = !overflows;
    scrollFrame.classList.toggle("has-more-above", scroller.scrollTop > 4);
    scrollFrame.classList.toggle("has-more-below", overflows && scroller.scrollTop < maxScroll - 4);
  };

  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(syncScrollFade);
    ro.observe(scrollFrame);
  }

  const syncInspector = () => {
    inspectorSlot.replaceChildren();
    if (selectedLineNo === null || mode === "table") {
      inspectorSlot.hidden = true;
      return;
    }
    const row = annotated.lines[selectedLineNo - 1];
    if (!row?.summary) {
      inspectorSlot.hidden = true;
      return;
    }
    inspectorSlot.append(
      renderInspector(row, annotated.totalParams, formatKeyArgs, () => {
        body.querySelector(".hndl-row.is-selected")?.focus({ preventScroll: true });
        selectedLineNo = null;
        syncSelectionHighlight();
        syncInspector();
      }, (line) => {
        resetFind();
        selectedLineNo = line;
        if (mode === "key") {
          mode = "all";
          syncView();
        } else {
          syncSelectionHighlight();
          syncInspector();
        }
        const target = body.querySelector(`.hndl-row[data-line="${line}"]`);
        target?.focus({ preventScroll: true });
        target?.scrollIntoView({ block: "center" });
      }, annotated.lines),
    );
    inspectorSlot.hidden = false;
  };

  const rowMatchesOp = (row, opName) => {
    if (!opName || !row.groupLineNo) return false;
    const primaryRow = annotated.lines[row.groupLineNo - 1];
    return Boolean(primaryRow?.summary?.nodes?.some((n) => n.op === opName));
  };

  const syncSelectionHighlight = () => {
    for (const rowEl of body.querySelectorAll(".hndl-row")) {
      const groupLn = Number(rowEl.dataset.groupLine || 0);
      rowEl.classList.toggle("is-selected", selectedLineNo !== null && groupLn === selectedLineNo);
      if (groupLn) rowEl.setAttribute("aria-expanded", String(groupLn === selectedLineNo));
      const primaryRow = groupLn ? annotated.lines[groupLn - 1] : null;
      const matches = Boolean(activeOpFilter && primaryRow && rowMatchesOp(primaryRow, activeOpFilter));
      rowEl.classList.toggle("is-op-match", matches);
      rowEl.classList.toggle("is-op-dim", Boolean(activeOpFilter && !matches && rowEl.classList.contains("hndl-kind-op")));
    }
  };

  const renderCodeView = () => {
    const viewport = el("div", undefined, "hndl-code-scroll");
    viewport.setAttribute("role", "region");
    viewport.setAttribute("aria-label", `${entry.name} HNDL source`);
    viewport.tabIndex = 0;
    viewport.addEventListener("scroll", syncScrollFade, { passive: true });

    const grid = el(
      "div",
      undefined,
      `hndl-code-grid${showShapeCol ? " has-shape" : ""}${showParamCol ? " has-params" : ""}`,
    );

    // Sticky micro column header
    const colHead = el("div", undefined, "hndl-col-head");
    colHead.append(el("span", "#", "hndl-col-ln"), el("span", "HNDL", "hndl-col-code"));
    if (showShapeCol) colHead.append(el("span", "Output shape", "hndl-col-shape"));
    if (showParamCol) colHead.append(el("span", "Params", "hndl-col-params"));
    grid.append(colHead);

    const displayItems = buildFilteredDisplayItems(annotated, {
      keyOnly: mode === "key",
      expandedFolds,
    });

    for (const item of displayItems) {
      if (item.type === "spacer") {
        grid.append(el("div", undefined, "hndl-spacer"));
        continue;
      }
      if (item.type === "fold") {
        const foldBtn = el("button", undefined, "hndl-fold-row");
        foldBtn.type = "button";
        const opsHint = item.opsSample.length ? ` · ${item.opsSample.join(", ")}` : "";
        const foldText = item.opCount === 1
          ? `lines ${item.startLine}–${item.endLine} folded (${item.opsSample[0] || "0 params"})`
          : `${item.opCount} zero-param ops folded (lines ${item.startLine}–${item.endLine}${opsHint})`;
        foldBtn.append(
          el("span", "···", "hndl-fold-dots"),
          el("span", foldText, "hndl-fold-label"),
          el("span", "Show", "hndl-fold-action"),
        );
        foldBtn.addEventListener("click", () => {
          expandedFolds.add(item.id);
          renderCodeViewIntoBody();
        });
        grid.append(foldBtn);
        continue;
      }

      const { row } = item;
      const cat = row.category ? String(row.category).replace(/[^a-z]/g, "") : "";
      const isInteractive = Boolean(row.groupLineNo && annotated.lines[row.groupLineNo - 1]?.summary);
      const primaryGroupRow = row.groupLineNo ? annotated.lines[row.groupLineNo - 1] : null;
      const hasGroupWeight = Boolean(primaryGroupRow?.summary?.params > 0);
      const classes = ["hndl-row", `hndl-kind-${row.kind}`];
      if (cat) classes.push(`hndl-cat-${cat}`);
      if (primaryGroupRow?.summary?.isFrozen) classes.push("is-frozen");
      if (hasGroupWeight) classes.push("has-weight");
      if (item.mutedContext) classes.push("is-muted-context");
      if (isInteractive) classes.push("is-interactive");
      if (selectedLineNo !== null && row.groupLineNo === selectedLineNo) classes.push("is-selected");
      if (activeOpFilter && rowMatchesOp(row, activeOpFilter)) classes.push("is-op-match");
      else if (activeOpFilter && row.kind === "op") classes.push("is-op-dim");
      if (row.isStatementStart) classes.push("is-stmt-start");
      if (row.isStatementEnd) classes.push("is-stmt-end");

      const rowEl = el("div", undefined, classes.join(" "));
      rowEl.dataset.line = String(row.lineNo);
      if (row.groupLineNo) rowEl.dataset.groupLine = String(row.groupLineNo);

      if (isInteractive) {
        rowEl.tabIndex = row.summary ? 0 : -1;
        rowEl.setAttribute("role", "button");
        rowEl.setAttribute("aria-expanded", String(row.groupLineNo === selectedLineNo));
        const tip = buildLineTooltip(primaryGroupRow, annotated.totalParams);
        if (tip) rowEl.title = tip;
        const activate = () => {
          selectedLineNo = selectedLineNo === row.groupLineNo ? null : row.groupLineNo;
          syncSelectionHighlight();
          syncInspector();
        };
        rowEl.addEventListener("click", activate);
        rowEl.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            activate();
          }
        });
      }

      // Col 1: Line number
      rowEl.append(el("span", String(row.lineNo), "hndl-ln"));

      // Col 2: Syntax-highlighted HNDL code
      const codeCell = el("code", undefined, "hndl-code");
      if (row.kind === "section" || row.kind === "comment") {
        codeCell.append(el("span", row.text, row.kind === "section" ? "hndl-tok-section" : "hndl-tok-comment"));
      } else {
        codeCell.append(renderTokens(row.text, row.category, row.startParenDepth));
      }
      if (!isInteractive && row.text.length > 72) codeCell.title = row.text.trim();
      const loop = row.summary?.nodes.find((n) => n.op === "loop");
      if (finite(loop?.args?.steps)) {
        codeCell.append(el("span", `${loop.args.steps} ${loop.args.steps === 1 ? "step" : "steps"}`, "hndl-steps"));
      }
      rowEl.append(codeCell);

      // Col 3: Output tensor shape
      if (showShapeCol) {
        const hasShapeText = Boolean(row.displayShape || row.displayShapeLines);
        const shapeCell = el(
          "span",
          undefined,
          `hndl-shape${hasShapeText ? (row.shapeChanged ? " is-changed" : " is-same") : ""}${row.displayShapeLines ? " is-stacked" : ""}`,
        );
        if (row.displayShapeLines) {
          for (const part of row.displayShapeLines) {
            shapeCell.append(el("span", part, "hndl-shape-dims"));
          }
        } else if (row.displayShape) {
          if (row.displayShapePort && row.displayShapePort !== "out") {
            shapeCell.append(el("span", `${row.displayShapePort} `, "hndl-shape-port"));
          }
          shapeCell.append(el("span", row.displayShape, "hndl-shape-dims"));
        }
        rowEl.append(shapeCell);
      }

      // Col 4: Parameter count + micro proportional bar
      if (showParamCol) {
        const paramCell = el("span", undefined, "hndl-params");
        if (row.summary && finite(row.summary.params)) {
          if (row.summary.params > 0) {
            const metaWrap = el("span", undefined, "hndl-params-top");
            if (row.summary.multiKind === "repeat") {
              metaWrap.append(el("span", `×${row.summary.nodes.length}`, "hndl-multi-tag"));
            } else if (row.summary.nodes.length > 1) {
              metaWrap.append(el("span", `${row.summary.nodes.length} ops`, "hndl-multi-tag"));
            }
            if (row.summary.isFrozen && !row.continuationLines.length) {
              metaWrap.append(el("span", "frozen", "hndl-frozen-tag"));
            }
            metaWrap.append(
              el(
                "span",
                formatParams(row.summary.params),
                `hndl-param-num${row.summary.isFrozen ? " is-frozen" : ""}`,
              ),
            );
            paramCell.append(metaWrap);
            const barTrack = el("span", undefined, "hndl-param-bar");
            const barFill = el("span", undefined, `hndl-param-fill is-${row.barKind}`);
            barFill.style.width = `${Math.min(100, row.barPct).toFixed(1)}%`;
            barTrack.append(barFill);
            paramCell.append(barTrack);
          } else {
            const zeroWrap = el("span", undefined, "hndl-params-top");
            if (row.summary.multiKind === "repeat") {
              zeroWrap.append(el("span", `×${row.summary.nodes.length}`, "hndl-multi-tag is-quiet"));
            }
            zeroWrap.append(el("span", "·", "hndl-param-zero"));
            paramCell.append(zeroWrap);
          }
        } else if (row.displaySubLabel) {
          paramCell.append(el("span", row.displaySubLabel, "hndl-frozen-tag"));
        }
        rowEl.append(paramCell);
      }

      grid.append(rowEl);
    }

    viewport.append(grid);
    if (annotated.nodesTruncated) {
      viewport.append(el("p", `The recording includes ${subgraph.nodes.length} of ${subgraph.node_count} nodes.`, "hndl-note"));
    }
    if (annotated.unmappedNodes.length && annotated.mappedNodeCount > 0) {
      viewport.append(
        el(
          "p",
          `${annotated.unmappedNodes.length} additional ${annotated.unmappedNodes.length === 1 ? "node" : "nodes"} not mapped to a source line — switch to Table view for the complete list.`,
          "hndl-note",
        ),
      );
    }
    return viewport;
  };

  const renderCodeViewIntoBody = () => {
    body.replaceChildren(renderCodeView());
    syncInspector();
    window.requestAnimationFrame(syncScrollFade);
  };

  const syncView = () => {
    container.dataset.mode = mode;
    for (const { id, btn } of modeButtons) {
      const active = id === mode;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    }
    if (mode === "table" && hasNodes) {
      const tableWrap = buildInlineTable(entry, subgraph, { formatKeyArgs });
      const tableScroll = tableWrap.querySelector(".hndl-table-scroll");
      tableScroll?.addEventListener("scroll", syncScrollFade, { passive: true });
      body.replaceChildren(tableWrap);
      inspectorSlot.replaceChildren();
      inspectorSlot.hidden = true;
      window.requestAnimationFrame(syncScrollFade);
    } else {
      renderCodeViewIntoBody();
    }
  };

  let matches = [];
  let matchIndex = 0;
  const moveMatch = (delta) => {
    matches[matchIndex]?.classList.remove("is-current-match");
    if (!matches.length) return;
    matchIndex = (matchIndex + delta + matches.length) % matches.length;
    const target = matches[matchIndex];
    target.classList.add("is-current-match");
    position.textContent = `${matchIndex + 1} of ${matches.length}`;
    const viewport = body.querySelector(".hndl-code-scroll");
    if (expanded) target.scrollIntoView({ block: "center" });
    else viewport.scrollTop += target.getBoundingClientRect().top - viewport.getBoundingClientRect().top - 52;
  };

  const resetFind = (clearInput = true) => {
    matches[matchIndex]?.classList.remove("is-current-match");
    matches = [];
    matchIndex = 0;
    position.textContent = "";
    prev.hidden = next.hidden = true;
    if (clearInput) find.value = "";
    if (activeOpFilter) {
      activeOpFilter = null;
      syncSelectionHighlight();
      container.dispatchEvent(new CustomEvent("highlight-op", { detail: null }));
    }
  };

  const locate = (op = null) => {
    const query = find.value.trim().toLowerCase();
    resetFind(false);
    if (!query && !op) return;
    activeOpFilter = op;
    if (op) container.dispatchEvent(new CustomEvent("highlight-op", { detail: op }));
    if (mode !== "all") {
      mode = "all";
      syncView();
    } else if (op) {
      syncSelectionHighlight();
    }
    matches = [...body.querySelectorAll(".hndl-row")].filter((element) => {
      const row = annotated.lines[Number(element.dataset.line) - 1];
      if (op) return row.summary && rowMatchesOp(row, op);
      return row.text.toLowerCase().includes(query) ||
        row.summary?.nodes.some((n) => String(n.id).toLowerCase().includes(query));
    });
    prev.hidden = next.hidden = matches.length < 2;
    if (matches.length) moveMatch(0);
    else position.textContent = "No matches";
  };
  find.addEventListener("input", () => locate());
  find.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      moveMatch(event.shiftKey ? -1 : 1);
    }
  });
  container.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && (find.value || activeOpFilter)) {
      event.preventDefault();
      resetFind();
    } else if (event.key === "Escape" && selectedLineNo) {
      inspectorSlot.querySelector("button")?.click();
    }
  });
  resetFind();
  syncView();

  // Allow op-summary chips on the card to highlight & jump to matching ops inside the viewer.
  container.hasOp = (op) => annotated.lines.some((row) => row.summary && rowMatchesOp(row, op));
  container.highlightOp = (opName) => {
    const toggleOff = activeOpFilter === opName;
    find.value = toggleOff ? "" : opName;
    locate(toggleOff ? null : opName);
  };

  // Compact footer for template/source parameters (e.g. pretrained weights path & sha256)
  if (source.parameters && Object.keys(source.parameters).length) {
    const paramStrip = el("div", undefined, "hndl-source-params");
    paramStrip.append(el("span", "Vars", "hndl-source-params-label"));
    for (const [k, v] of Object.entries(source.parameters)) {
      const fullVal = show(v);
      const compactVal = fullVal.length > 48 ? `${fullVal.slice(0, 22)}…${fullVal.slice(-14)}` : fullVal;
      const pill = el("span", undefined, "hndl-var-pill");
      pill.title = `${k} = ${fullVal}`;
      pill.append(el("span", `${humanizeKey(k)}: `, "hndl-var-key"), el("code", compactVal));
      paramStrip.append(pill);
    }
    container.append(paramStrip);
  }

  return container;
}
