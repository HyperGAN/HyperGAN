import assert from "node:assert/strict";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

// Exercise the actual chart engine without a browser or image comparisons.
const bundle = await build({
  stdin: {
    contents: `export * from './src/chart.js';
      export { buildIdealMarkLine, resolveMetricIdeal } from './src/metric_ideals.js';
      import { use } from 'echarts/core';
      import { SVGRenderer } from 'echarts/renderers';
      use([SVGRenderer]);`,
    resolveDir: fileURLToPath(new URL("./", import.meta.url)),
  },
  bundle: true, platform: "node", format: "esm", write: false,
});
const { buildIdealMarkLine, chartOptions, init, palette, resolveMetricIdeal } = await import(
  "data:text/javascript;base64," + Buffer.from(bundle.outputFiles[0].contents).toString("base64")
);

for (const symlog of [false, true]) {
  test(`${symlog ? "symmetric log" : "linear"} includes zero and all observations`, () => {
    const chart = init(null, null, { renderer: "svg", ssr: true, width: 640, height: 300 });
    try {
      for (const values of [[98, 100], [0.001, 0.002], [5], [0, 0], [-5, -2], [-100, 0, 100]]) {
        const options = chartOptions([{ type: "line", data: values.map((y, x) => [x, y]) }], symlog);
        chart.setOption(options, true);
        const [min, max] = chart.getModel().getComponent("yAxis").axis.scale.getExtent();
        const plotted = options.series[0].data.map(p => (p.value || p)[1]);
        assert(min <= Math.min(0, ...plotted));
        assert(max >= Math.max(0, ...plotted));
        if (values.every(y => y >= 0)) assert.equal(min, 0);
        if (values.every(y => y <= 0) && values.some(y => y < 0)) assert.equal(max, 0);
      }
    } finally { chart.dispose(); }
  });
}

test("symmetric log preserves exact tooltip values, gaps, and original tick units", () => {
  const values = [-100, -0.123456789012345, 0, 0.0001, 100, null];
  const series = [{ type: "line", data: values.map((y, x) => [x, y]) }];
  const before = structuredClone(series);
  const options = chartOptions(series, true);
  options.series[0].data.forEach((data, index) => {
    const value = values[index];
    assert.equal(data.rawValue, value);
    assert.equal(options.tooltip.formatter([{ seriesName: "Metric", value: data.value, data }]),
      `Step ${index}\nMetric: ${String(value)}`);
    if (value === null) assert.equal(data.value[1], null);
    else {
      const label = Number(options.yAxis.axisLabel.formatter(data.value[1]));
      assert(Math.abs(label - value) <= Math.abs(value) * 0.001);
    }
  });
  assert.deepEqual(series, before);
  assert.deepEqual(chartOptions(series).series, before);
});

for (const symlog of [false, true]) {
  test(`horizontal ideal target markLine renders and expands yAxis in ${symlog ? "symlog" : "linear"} mode`, () => {
    const chart = init(null, null, { renderer: "svg", ssr: true, width: 640, height: 300 });
    try {
      const ideal = resolveMetricIdeal("loss/g_total", null, {
        run: { config: { recipe: { critic_formulation: "unified_v20", loss: "non_saturating" } } },
      });
      const markLines = buildIdealMarkLine(ideal, { palette });
      const series = [{ type: "line", data: [[1, 0.1], [2, 0.2]] }];
      const options = chartOptions(series, symlog, { markLines });
      const lineDatum = options.series[0].markLine.data[0];
      const expectedY = symlog ? Math.log1p(Math.LN2) : Math.LN2;
      assert(Math.abs(lineDatum.yAxis - expectedY) < 1e-12);
      if (symlog) {
        assert(Math.abs(lineDatum.rawValue - Math.LN2) < 1e-12);
      }
      assert.equal(options.tooltip.formatter({ data: lineDatum, name: lineDatum.name }), ideal.tooltip);
      chart.setOption(options, true);
      const [, max] = chart.getModel().getComponent("yAxis").axis.scale.getExtent();
      assert(max >= expectedY);
      const svg = chart.renderToSVGString();
      assert(svg.includes("Ideal 0.69"));
    } finally {
      chart.dispose();
    }
  });
}
