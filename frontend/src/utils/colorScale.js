import { scaleSequential } from 'd3-scale'
import { interpolateYlOrRd } from 'd3-scale-chromatic'

export const attentionColor = scaleSequential(interpolateYlOrRd).domain([0, 1])

export function makeStepScale(weights) {
  const max = Math.max(...weights, 0.001)
  return scaleSequential(interpolateYlOrRd).domain([0, max])
}

// blue (#3b82f6) → amber (#f59e0b) mapped to layer depth
export function layerDepthColor(layer, total) {
  const t = total > 1 ? layer / (total - 1) : 0.5
  const r = Math.round(59  + (245 - 59)  * t)
  const g = Math.round(130 + (158 - 130) * t)
  const b = Math.round(246 + (11  - 246) * t)
  return `rgb(${r},${g},${b})`
}
