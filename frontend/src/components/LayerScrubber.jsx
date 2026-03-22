import { useCallback, useEffect, useRef, useState } from 'react'
import { layerDepthColor } from '../utils/colorScale'

const LAYER_LABELS = [
  'early feature detection',
  'syntactic patterns',
  'local context',
  'phrase structure',
  'semantic roles',
  'coreference signals',
  'entity tracking',
  'long-range deps',
  'subject-verb agreement',
  'discourse structure',
  'high-level semantics',
  'output prediction',
]

function layerLabel(layer, total) {
  if (layer === 0) return LAYER_LABELS[0]
  if (layer === total - 1) return LAYER_LABELS[LAYER_LABELS.length - 1]
  const idx = Math.floor((layer / (total - 1)) * (LAYER_LABELS.length - 1))
  return LAYER_LABELS[Math.min(idx, LAYER_LABELS.length - 1)]
}

export default function LayerScrubber({ numLayers = 32, activeLayer = 0, onLayerChange, layerEntropies }) {
  const [playing, setPlaying] = useState(false)
  const intervalRef = useRef(null)

  const stopPlay = useCallback(() => {
    if (intervalRef.current) clearInterval(intervalRef.current)
    setPlaying(false)
  }, [])

  const startPlay = useCallback(() => {
    if (playing) { stopPlay(); return }
    setPlaying(true)
    let cur = activeLayer
    intervalRef.current = setInterval(() => {
      cur = (cur + 1) % numLayers
      onLayerChange?.(cur)
      if (cur === numLayers - 1) stopPlay()
    }, 200)
  }, [playing, activeLayer, numLayers, onLayerChange, stopPlay])

  useEffect(() => () => stopPlay(), [stopPlay])

  const trackFill = (activeLayer / Math.max(numLayers - 1, 1)) * 100
  const color = layerDepthColor(activeLayer, numLayers)

  const entropy = layerEntropies?.[activeLayer]
  const entropyLabel = entropy != null ? ` · ${entropy.toFixed(1)} bits` : ''

  // Mini entropy sparkline — one bar per layer, height = relative entropy
  const maxEntropy = layerEntropies
    ? Math.max(...Object.values(layerEntropies), 0.001)
    : 0

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-xs text-zinc-400 font-medium uppercase tracking-wider">Layer</span>
        <span className="text-xs font-mono" style={{ color }}>
          {activeLayer} / {numLayers - 1} — {layerLabel(activeLayer, numLayers)}{entropyLabel}
        </span>
      </div>

      <div className="flex items-center gap-3">
        <button
          className="shrink-0 w-7 h-7 rounded flex items-center justify-center border border-zinc-700 hover:border-zinc-500 transition-colors"
          style={{ background: playing ? '#1f1f23' : 'transparent' }}
          onClick={startPlay}
          title={playing ? 'Stop' : 'Play through layers'}
        >
          {playing ? (
            <svg className="w-3 h-3 text-amber-400" fill="currentColor" viewBox="0 0 8 8">
              <rect x="1" y="0" width="2.5" height="8" />
              <rect x="4.5" y="0" width="2.5" height="8" />
            </svg>
          ) : (
            <svg className="w-3 h-3 text-zinc-400" fill="currentColor" viewBox="0 0 8 8">
              <polygon points="1,0 7,4 1,8" />
            </svg>
          )}
        </button>

        <div className="relative flex-1 h-2 rounded-full bg-zinc-800">
          <div
            className="absolute top-0 left-0 h-full rounded-full transition-all duration-150"
            style={{ width: `${trackFill}%`, backgroundColor: color }}
          />
          <input
            type="range"
            min={0}
            max={Math.max(numLayers - 1, 0)}
            value={activeLayer}
            onChange={(e) => { stopPlay(); onLayerChange?.(Number(e.target.value)) }}
            className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
          />
          <div
            className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full border-2 border-zinc-900 shadow transition-all duration-150"
            style={{ left: `calc(${trackFill}% - 6px)`, backgroundColor: color }}
          />
        </div>
      </div>

      {layerEntropies && maxEntropy > 0 && (
        <div className="flex items-end gap-px" style={{ height: 20 }} title="Entropy per layer — lower = more focused attention">
          {Array.from({ length: numLayers }, (_, l) => {
            const e = layerEntropies[l] ?? 0
            const h = Math.max(2, Math.round((e / maxEntropy) * 18))
            const isActive = l === activeLayer
            return (
              <div
                key={l}
                className="flex-1 rounded-sm cursor-pointer transition-all duration-100"
                style={{
                  height: h,
                  backgroundColor: isActive ? color : layerDepthColor(l, numLayers),
                  opacity: isActive ? 1 : 0.35,
                }}
                onClick={() => { stopPlay(); onLayerChange?.(l) }}
                title={`layer ${l}: ${(layerEntropies[l] ?? 0).toFixed(2)} bits`}
              />
            )
          })}
        </div>
      )}
    </div>
  )
}
