import assert from "node:assert/strict";
import { test } from "node:test";
import {
  buildAnnotatedModel,
  buildFilteredDisplayItems,
  formatParams,
  resolveSourceAndSubgraph,
  summarizeOutputPorts,
  tokenizeHndlLine,
} from "./src/hndl_viewer.js";

test("resolveSourceAndSubgraph handles inline source, single template, and multi-subgraph fallback", () => {
  const inlineEntry = {
    source: { text: "h = linear(x, 64)\n", file: "examples/networks/gen.hndl" },
    graph: { status: "built", subgraphs: [{ nodes: [{ id: "n0", op: "linear", line: 1 }] }] },
  };
  const r1 = resolveSourceAndSubgraph(inlineEntry);
  assert.equal(r1.sourceKind, "source");
  assert.equal(r1.label, "examples/networks/gen.hndl");
  assert.equal(r1.consumedTemplateIndex, -1);

  const templateEntry = {
    source: { status: "unavailable", reason: "Python constructor" },
    templates: [{ name: "image_encoder", text: "conv(32)\n", file: "hypergan/networks/image_encoder.hndl" }],
    graph: { status: "built", subgraphs: [{ nodes: [{ id: "c1", op: "conv", line: 1 }] }] },
  };
  const r2 = resolveSourceAndSubgraph(templateEntry);
  assert.equal(r2.sourceKind, "template");
  assert.equal(r2.consumedTemplateIndex, 0);
  assert.equal(r2.label, "hypergan/networks/image_encoder.hndl");

  const multiSgEntry = {
    source: { text: "h = linear(x, 64)\n" },
    graph: { status: "built", subgraphs: [{ nodes: [] }, { nodes: [] }] },
  };
  assert.equal(resolveSourceAndSubgraph(multiSgEntry), null);

  const aliasEntry = { reuse_of: "generator", graph: { status: "unavailable" } };
  assert.equal(resolveSourceAndSubgraph(aliasEntry), null);
});

test("structured loop and block-MoE scopes share a source, never add to the root cost", () => {
  const source = { text: [
    "def expert(h):", "    return linear(h, 8)", "def refine(h):",
    "    return moe(expert, h, experts=2)", "h = loop(refine, h, steps=5)",
  ].join("\n") };
  const body = "network.nodes.n_refine.body";
  const expert = (index) => ({
    module_path: `${body}.nodes.n_router.experts.${index}`,
    nodes: [{ id: "n0", op: "linear", line: 2, params: 72, out: { out: ["B", 8] } }],
  });
  const root = { module_path: "network", nodes: [
    { id: "refine", op: "loop", line: 5, params: 160, args: { steps: 5 } },
  ] };
  const graph = { subgraphs: [expert(0), root, expert(1), {
    module_path: body, nodes: [{ id: "router", op: "moe_block", line: 4, params: 160 }],
  }] };
  const before = structuredClone(graph);
  const { subgraph } = resolveSourceAndSubgraph({ source, graph });
  const model = buildAnnotatedModel(source.text, subgraph);
  assert.equal(model.totalParams, 160);
  assert.equal(model.mappedNodeCount, 4);
  assert.equal(model.lines[4].sharePct, 100);
  assert.equal(model.lines[4].summary.primary.childLine, 4);
  assert.equal(model.lines[3].summary.primary.childLine, 2);
  const detail = model.lines[1].summary;
  assert.equal(detail.multiKind, "repeat");
  assert.equal(detail.params, 144);
  assert.deepEqual(detail.nodes.map((n) => n.scope), ["refine / router[0]", "refine / router[1]"]);
  assert.equal(detail.primary.ownerLine, 4);
  assert.deepEqual(graph, before);
  graph.subgraphs.push({ module_path: "other", nodes: [] });
  assert.equal(resolveSourceAndSubgraph({ source, graph }), null);
});

test("a root GraphModule can have a truncated loop body and unmapped nodes", () => {
  const source = { text: "h = loop(step, h, steps=3)" };
  const graph = { parameters: { total: 64 }, subgraphs: [
    { module_path: "(root)", nodes: [{ id: "n0", op: "loop", line: 1 }] },
    { module_path: "nodes.n_n0.body", node_count: 10, nodes_truncated: true,
      nodes: [{ id: "n0", op: "linear", line: 9, params: 32 }] },
  ] };
  const { subgraph } = resolveSourceAndSubgraph({ templates: [source], graph });
  const model = buildAnnotatedModel(source.text, subgraph);
  assert.equal(model.totalNodeCount, 11);
  assert.equal(model.totalParams, 64);
  assert.equal(model.mappedNodeCount, 1);
  assert.equal(model.unmappedNodes[0].scope, "n0");
  assert.ok(model.nodesTruncated && model.lines[0].isKey);
});

test("summarizeOutputPorts compresses identical ports and handles distinct multi-port outputs", () => {
  const single = summarizeOutputPorts({ out: ["B", 64, 256] });
  assert.equal(single.compactText, "[B, 64, 256]");
  assert.equal(single.count, 1);

  const identicalChunk = summarizeOutputPorts({
    out0: ["B", 64, 16, 16],
    out1: ["B", 64, 16, 16],
  });
  assert.equal(identicalChunk.sameShapes, true);
  assert.equal(identicalChunk.compactText, "2× [B, 64, 16, 16]");

  const split = summarizeOutputPorts({
    first: ["2*B", 1, 64, 64],
    rest: ["2*B", 2, 64, 64],
  });
  assert.equal(split.sameShapes, false);
  assert.equal(split.compactText, "[2*B, 1, 64, 64], [2*B, 2, 64, 64]");

  const pyramid = summarizeOutputPorts({
    out0: ["2*B", 64, 16, 16],
    out1: ["2*B", 128, 8, 8],
    out2: ["2*B", 256, 4, 4],
  });
  assert.equal(pyramid.count, 3);
  assert.equal(pyramid.compactText, "[2*B, 64, 16, 16] +2");
});

test("tokenizeHndlLine round-trips source verbatim and classifies ops, kwargs, templates, and continuations", () => {
  const samples = [
    '# Section comment',
    'branch = attention(branch, 4, dropout=0.0, qkv_bias=True, name="block0")',
    'feature1, feature2 = pretrained(normalized, ${weights_path},',
    '    provider="torchvision_resnet18", sha256=${weights_sha256}, trainable=False)',
    'for _ in range(2):',
    'h = scale(x, -0.485e0)',
  ];
  for (const line of samples) {
    const tokens = tokenizeHndlLine(line);
    assert.equal(tokens.map((t) => t.text).join(""), line);
  }

  const assignToks = tokenizeHndlLine('branch = attention(branch, 4, dropout=0.0, qkv_bias=True, name="b0")');
  assert.equal(assignToks.find((t) => t.text === "branch")?.type, "target");
  assert.equal(assignToks.find((t) => t.text === "attention")?.type, "op");
  assert.equal(assignToks.find((t) => t.text === "dropout")?.type, "param");
  assert.equal(assignToks.find((t) => t.text === "0.0")?.type, "number");
  assert.equal(assignToks.find((t) => t.text === "True")?.type, "keyword");
  assert.equal(assignToks.find((t) => t.text === '"b0"')?.type, "string");

  const contToks = tokenizeHndlLine('    provider="resnet18", sha256=${weights_sha256}, trainable=False)', 1);
  assert.equal(contToks.find((t) => t.text === "provider")?.type, "param");
  assert.equal(contToks.find((t) => t.text === "sha256")?.type, "param");
  assert.equal(contToks.find((t) => t.text === "${weights_sha256}")?.type, "template");
  assert.equal(contToks.find((t) => t.text === "False")?.type, "keyword");
});

test("buildAnnotatedModel pairs lines, tracks shape transitions, distributes multi-line multi-port outputs, and aggregates loops/nested calls", () => {
  const source = [
    "# Feature critic + loop test",
    "h = linear(x, 256, name=\"proj\")",
    "h = leaky_relu(h, 0.2)",
    "r, gb = split(img, 1)",
    "f1, f2, f3 = pretrained(img, ${weights_path},",
    '    provider="resnet18",',
    '    layers=("l1", "l2", "l3"), trainable=False, name="resnet")',
    "for _ in range(2):",
    '    h = transformer_block(h, 4, name="blk")',
    'out = adaptive_norm(h, linear(z, name="style"), name="adain")',
    "",
  ].join("\n");

  const subgraph = {
    node_count: 8,
    parameters: { total: 12_973_824, trainable: 1_284_312, frozen: 11_689_512 },
    nodes: [
      { id: "proj", op: "linear", category: "core", line: 2, out: { out: ["B", 256] }, params: 16_640, trainable_params: 16_640, trainable: true },
      { id: "n1", op: "leaky_relu", category: "activation", line: 3, out: { out: ["B", 256] }, params: 0, trainable_params: 0, trainable: true },
      {
        id: "n2", op: "split", category: "shape", line: 4,
        out: { first: ["2*B", 1, 64, 64], rest: ["2*B", 2, 64, 64] },
        params: 0, trainable_params: 0, trainable: true,
      },
      {
        id: "resnet", op: "pretrained", category: "pretrained", line: 5,
        out: { out0: ["2*B", 64, 16, 16], out1: ["2*B", 128, 8, 8], out2: ["2*B", 256, 4, 4] },
        params: 11_689_512, trainable_params: 0, trainable: false,
      },
      { id: "blk0", op: "transformer_block", category: "sequence", line: 9, out: { out: ["B", 64, 256] }, params: 600_000, trainable_params: 600_000, trainable: true },
      { id: "blk1", op: "transformer_block", category: "sequence", line: 9, out: { out: ["B", 64, 256] }, params: 600_000, trainable_params: 600_000, trainable: true },
      { id: "style", op: "linear", category: "core", line: 10, out: { out: ["B", 512] }, params: 67_672, trainable_params: 67_672, trainable: true },
      { id: "adain", op: "adaptive_norm", category: "normalization", line: 10, out: { out: ["B", 256, 16, 16] }, params: 0, trainable_params: 0, trainable: true },
    ],
  };

  const model = buildAnnotatedModel(source, subgraph, { sections: [{ line: 1, title: "Feature critic + loop test" }] });
  // Trailing blank line trimmed
  assert.equal(model.lines.length, 10);
  assert.equal(model.mappedNodeCount, 8);
  assert.equal(model.unmappedNodes.length, 0);

  // Shape transition detection: line 2 changed (first), line 3 unchanged
  assert.equal(model.lines[1].shapeChanged, true);
  assert.equal(model.lines[2].shapeChanged, false);

  // Wide single-line 2-port split stacks vertically
  assert.deepEqual(model.lines[3].displayShapeLines, ["[2*B, 1, 64, 64]", "[2*B, 2, 64, 64]"]);

  // Multi-line pretrained distributes its 3 shapes across lines 5, 6, 7 + frozen sub-label on line 6
  assert.equal(model.lines[4].displayShape, "[2*B, 64, 16, 16]");
  assert.equal(model.lines[4].displayShapePort, "out0");
  assert.equal(model.lines[5].kind, "continuation");
  assert.equal(model.lines[5].displayShape, "[2*B, 128, 8, 8]");
  assert.equal(model.lines[5].displaySubLabel, "frozen");
  assert.equal(model.lines[6].displayShape, "[2*B, 256, 4, 4]");
  assert.equal(model.lines[4].barKind, "frozen");
  assert.equal(model.lines[4].barPct, 100);

  // Loop-unrolled line 9 aggregates both instances
  const loopRow = model.lines[8];
  assert.equal(loopRow.summary.multiKind, "repeat");
  assert.equal(loopRow.summary.params, 1_200_000);
  assert.equal(loopRow.barKind, "train");
  assert.equal(loopRow.barPct, 100); // largest trainable line

  // Nested line 10 uses outermost output shape + summed params + heaviest category
  const nestedRow = model.lines[9];
  assert.equal(nestedRow.summary.multiKind, "nested");
  assert.equal(nestedRow.displayShape, "[B, 256, 16, 16]");
  assert.equal(nestedRow.summary.params, 67_672);
  assert.equal(nestedRow.category, "core");
  assert.equal(nestedRow.isFinalOp, true);
});

test("buildFilteredDisplayItems collapses multi-line glue blocks without folding single lines and expands on demand", () => {
  const sourceLines = [
    "# Preprocessing",
    "a = scale(x, 0.5)",
    "b = constant(x, 3, 1, 1)",
    "c = broadcast_add(a, b)",
    "",
    "# Main",
    "h = conv(c, 64, kernel_size=3, padding=1)",
    "h = leaky_relu(h, 0.2)",
    "h = conv(h, 3, kernel_size=3, padding=1)",
    "out = tanh(h)",
  ];
  const nodes = [
    { id: "n0", op: "scale", category: "arithmetic", line: 2, out: { out: ["B", 3, 32, 32] }, params: 0 },
    { id: "n1", op: "constant", category: "arithmetic", line: 3, out: { out: ["B", 3, 1, 1] }, params: 0 },
    { id: "n2", op: "broadcast_add", category: "arithmetic", line: 4, out: { out: ["B", 3, 32, 32] }, params: 0 },
    { id: "c1", op: "conv", category: "convolution", line: 7, out: { out: ["B", 64, 32, 32] }, params: 1792 },
    { id: "a1", op: "leaky_relu", category: "activation", line: 8, out: { out: ["B", 64, 32, 32] }, params: 0 },
    { id: "c2", op: "conv", category: "convolution", line: 9, out: { out: ["B", 3, 32, 32] }, params: 1731 },
    { id: "o", op: "tanh", category: "activation", line: 10, out: { out: ["B", 3, 32, 32] }, params: 0 },
  ];
  const annotated = buildAnnotatedModel(sourceLines.join("\n"), { nodes });
  const keyItems = buildFilteredDisplayItems(annotated, { keyOnly: true });

  // Lines 1-4 (3 zero-param ops + empty section heading) collapse into ONE fold row
  const folds = keyItems.filter((item) => item.type === "fold");
  assert.equal(folds.length, 1);
  assert.equal(folds[0].opCount, 3);
  assert.equal(folds[0].startLine, 1);
  assert.equal(folds[0].endLine, 4);

  // "# Main" section heading (line 6) is preserved because kept ops follow it
  assert.ok(keyItems.some((item) => item.type === "line" && item.row.lineNo === 6));

  // Single isolated leaky_relu (line 8) stays inline dimmed rather than a pointless 1-line fold
  const line8 = keyItems.find((item) => item.type === "line" && item.row.lineNo === 8);
  assert.ok(line8);
  assert.equal(line8.mutedContext, true);

  // Final op tanh (line 10) is always retained
  assert.ok(keyItems.some((item) => item.type === "line" && item.row.lineNo === 10));

  // Expanding the fold restores lines 2-4
  const expanded = buildFilteredDisplayItems(annotated, { keyOnly: true, expandedFolds: new Set([folds[0].id]) });
  assert.equal(expanded.filter((item) => item.type === "fold").length, 0);
  assert.ok(expanded.some((item) => item.type === "line" && item.row.lineNo === 2));
});

test("formatParams formats small counts with commas and large counts compactly", () => {
  assert.equal(formatParams(512), "512");
  assert.equal(formatParams(8256), "8,256");
  assert.equal(formatParams(263168), "263.17K");
  assert.equal(formatParams(11689512), "11.69M");
  assert.equal(formatParams(null), "—");
});
