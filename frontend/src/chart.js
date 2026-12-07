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
export const chartColors = [
  "#d7ff3f", // Signal
  "#aacbfa", // Sky
  "#d7bdf6", // Lilac
  "#f0b28a", // Semantic warning / additional data series
  "#f1f2ea", // Paper
  "#a0a69a", // Stone
];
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
      backgroundColor: "#22251f",
      borderColor: "#7c8471",
      textStyle: { color: "#f1f2ea", fontSize: 10 },
      formatter: formatter || stepTooltip,
    },
    xAxis: {
      type: "value",
      axisLabel: { color: "#a0a69a", fontSize: 9 },
      axisLine: { lineStyle: { color: "#35392f" } },
      splitLine: { show: false },
      axisTick: { show: false },
    },
    yAxis: {
      type: "value",
      scale: false,
      axisLabel: { color: "#a0a69a", fontSize: 9 },
      splitLine: { lineStyle: { color: "#35392f" } },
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
          fontSize: 9,
          color: "#f1f2ea",
          backgroundColor: "#22251f",
          borderColor: "#7c8471",
          borderWidth: 1,
          padding: [2, 5],
          borderRadius: 3,
        },
      },
      ...(first.markLine || {}),
      data: [...existingData, ...markLines],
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

// Signed log1p is linear near zero and logarithmic farther away. Transform
// presentation coordinates only; tooltips and EMA retain the original values.
export function chartOptions(series, symlog = false, { markLines, markPoints } = {}) {
  const options = chartStyle();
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
