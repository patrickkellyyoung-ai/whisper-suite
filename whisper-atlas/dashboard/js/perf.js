/**
 * Whisper ATLAS Live Performance & Telemetry Charts (Tok/s, TTFT, VRAM, Queue).
 */
export class PerfTelemetryChart {
  constructor(maxPoints = 60) {
    this.maxPoints = maxPoints;
    this.series = {
      tokPerSec: [],
      ttftMs: [],
      vramUsedMb: [],
      queueDepth: [],
    };
  }

  pushTick(sample) {
    for (const key of Object.keys(this.series)) {
      const val = Number(sample?.[key] ?? 0);
      this.series[key].push(Number.isFinite(val) ? val : 0);
      if (this.series[key].length > this.maxPoints) {
        this.series[key].shift();
      }
    }
  }

  renderSvgPath(values, width = 320, height = 80) {
    if (!values || values.length === 0) return "";
    const maxV = Math.max(...values, 1);
    const stepX = values.length > 1 ? width / (values.length - 1) : width;
    return values
      .map((v, i) => {
        const x = (i * stepX).toFixed(1);
        const y = (height - (v / maxV) * (height - 8) - 4).toFixed(1);
        return `${i === 0 ? "M" : "L"}${x},${y}`;
      })
      .join(" ");
  }
}
