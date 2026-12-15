// One echarts registration and one chart style for the whole viewer, so the
// training curves, swarm analytics, and snapshot evaluation charts are read the same way.
import { init, use } from "echarts/core";
import { LineChart, ScatterChart, BarChart } from "echarts/charts";
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  MarkPointComponent,
} from "echarts/components";
import { CanvasRenderer } from "echarts/renderers";
use([
  LineChart,
  ScatterChart,
  BarChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkLineComponent,
  MarkPointComponent,
  CanvasRenderer,
]);
// Canvas cannot resolve CSS custom properties. Read once per theme change,
// keeping DOM-free defaults for the Node chart tests.
export const palette = {};
export let chartColors;
export function syncChartTheme() {
  const styles = typeof document === "undefined" ? null : getComputedStyle(document.documentElement);
  const token = (name, fallback) => styles?.getPropertyValue(`--${name}`).trim() || fallback;
  Object.assign(palette, {
    bg: token("bg", "#090a0b"), surface2: token("surface-2", "#202225"),
    line: token("line", "#2b2d31"), lineStrong: token("line-strong", "#747981"),
    ink: token("ink", "#f5f6f4"), muted: token("muted", "#a7abb1"),
    accent: token("accent", "#d7ff3f"), blue: token("blue", "#aacbfa"),
    lilac: token("lilac", "#d7bdf6"), live: token("live", "#b9e4a0"),
    warn: token("warn", "#f2d18b"), danger: token("danger", "#ffb4a6"),
  });
  chartColors = [palette.accent, palette.blue, palette.lilac, palette.warn, palette.live, palette.danger];
}
syncChartTheme();

const stepTooltip = (entries) => {
  if (!Array.isArray(entries)) {
    if (entries && typeof entries === "object") {
      return entries.data?.tooltipText || entries.name || "";
    }
    return "";
  }
  return entries.length
    ? `Step ${entries[0].value[0]}\n` +
      entries
        .filter((p) => p && Array.isArray(p.value))
        .map((p) => `${p.seriesName}: ${String(p.data?.rawValue ?? p.value[1])}`)
        .join("\n")
    : "";
};
// Everything except the series. Every y axis includes zero without hiding
// negative observations.
export function chartStyle(formatter) {
  return {
    animation: false,
    color: chartColors,
    grid: { left: 54, right: 20, top: 25, bottom: 36 },
    textStyle: { fontFamily: '"IBM Plex Mono", monospace' },
    tooltip: {
      trigger: "axis",
      renderMode: "richText",
      backgroundColor: palette.surface2,
      borderColor: palette.lineStrong,
      textStyle: { color: palette.ink, fontSize: 12 },
      formatter: formatter || stepTooltip,
    },
    xAxis: {
      type: "value",
      axisLabel: { color: palette.muted, fontSize: 11 },
      axisLine: { lineStyle: { color: palette.line } },
      splitLine: { show: false },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      scale: false,
      axisLabel: { color: palette.muted, fontSize: 11 },
      splitLine: { lineStyle: { color: palette.line } },
      axisLine: { show: false },
    },
  };
}

function attachOverlays(outSeries, { markLines, markPoints, symlog = false } = {}) {
  const hasLines = Array.isArray(markLines) && markLines.length > 0;
  const hasPoints = Array.isArray(markPoints) && markPoints.length > 0;
  if ((!hasLines && !hasPoints) || !outSeries.length) return outSeries;

  const first = { ...outSeries[0] };
  if (hasLines) {
    const mappedLines = symlog
      ? markLines.map((line) => {
          if (
            !line ||
            typeof line !== "object" ||
            typeof line.yAxis !== "number" ||
            !Number.isFinite(line.yAxis)
          ) {
            return line;
          }
          const y = line.yAxis;
          return {
            ...line,
            yAxis: Math.sign(y) * Math.log1p(Math.abs(y)),
            rawValue: y,
          };
        })
      : markLines;
    const existingData = Array.isArray(first.markLine?.data) ? first.markLine.data : [];
    first.markLine = {
      symbol: ["none", "none"],
      animation: false,
      silent: false,
      label: { show: false },
      emphasis: {
        label: {
          show: true,
          position: "insideEndTop",
          fontSize: 11,
          color: palette.ink,
          backgroundColor: palette.surface2,
          borderColor: palette.lineStrong,
          borderWidth: 1,
          padding: [2, 5],
          borderRadius: 3,
        },
      },
      ...(first.markLine || {}),
      data: [...existingData, ...mappedLines],
    };
  }
  if (hasPoints) {
    const mappedPoints = symlog
      ? markPoints.map((pt) => {
          if (!pt || !Array.isArray(pt.coord) || typeof pt.coord[1] !== "number") return pt;
          const y = pt.coord[1];
          return {
            ...pt,
            coord: [pt.coord[0], Math.sign(y) * Math.log1p(Math.abs(y))],
            rawValue: y,
          };
        })
      : markPoints;
    const existingData = Array.isArray(first.markPoint?.data) ? first.markPoint.data : [];
    first.markPoint = {
      animation: false,
      ...(first.markPoint || {}),
      data: [...existingData, ...mappedPoints],
    };
  }
  return [first, ...outSeries.slice(1)];
}

function applyIdealAxisBounds(options, markLines, symlog) {
  if (!Array.isArray(markLines) || !markLines.length) return;
  const targets = markLines
    .filter(
      (line) =>
        line &&
        line.isIdealTarget &&
        typeof line.yAxis === "number" &&
        Number.isFinite(line.yAxis),
    )
    .map((line) =>
      symlog ? Math.sign(line.yAxis) * Math.log1p(Math.abs(line.yAxis)) : line.yAxis,
    );
  if (!targets.length) return;
  const maxTarget = Math.max(...targets);
  const minTarget = Math.min(...targets);
  if (maxTarget > 0) {
    const padded = Number((maxTarget * 1.12).toPrecision(3));
    options.yAxis.max = (value) =>
      Number.isFinite(value.max) && value.max < maxTarget ? padded : null;
  }
  if (minTarget < 0) {
    const padded = Number((minTarget * 1.12).toPrecision(3));
    options.yAxis.min = (value) =>
      Number.isFinite(value.min) && value.min > minTarget ? padded : null;
  }
}

// Signed log1p is linear near zero and logarithmic farther away. Transform
// presentation coordinates only; tooltips and EMA retain the original values.
export function chartOptions(series, symlog = false, { markLines, markPoints } = {}) {
  const options = chartStyle();
  applyIdealAxisBounds(options, markLines, symlog);
  if (!symlog) {
    const finalSeries = attachOverlays(series, { markLines, markPoints, symlog: false });
    return { ...options, series: finalSeries };
  }
  options.yAxis.axisLabel.formatter = (value) => {
    const original = Math.sign(value) * Math.expm1(Math.abs(value));
    return Number.isFinite(original) ? String(Number(original.toPrecision(4))) : "";
  };
  const transformed = series.map((item) => ({
    ...item,
    data: item.data.map(([step, value]) => ({
      value: [step, value === null ? null : Math.sign(value) * Math.log1p(Math.abs(value))],
      rawValue: value,
    })),
  }));
  return {
    ...options,
    series: attachOverlays(transformed, { markLines, markPoints, symlog: true }),
  };
}
export { init };
