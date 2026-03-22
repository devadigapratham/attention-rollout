import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { makeStepScale } from '../utils/colorScale'

const CELL = 14
const GAP = 1

export default function AttentionHeatmap({ tokens, promptTokens, attentionMap, activeStep, activeLayer, onCellClick }) {
  const scrollRef = useRef(null)
  const [tooltip, setTooltip] = useState(null)

  const allSourceTokens = useMemo(
    () => [...(promptTokens ?? []), ...(tokens ?? [])],
    [promptTokens, tokens]
  )
  const promptLen = promptTokens?.length ?? 0

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [tokens?.length])

  const getRowWeights = useCallback(
    (step) => attentionMap?.current?.get(step)?.avg?.get(activeLayer) ?? [],
    [attentionMap, activeLayer]
  )

  if (!tokens || tokens.length === 0) {
    return (
      <div className="flex items-center justify-center h-full text-zinc-500 text-sm italic">
        heatmap will render here…
      </div>
    )
  }

  return (
    <div className="relative flex flex-col h-full" style={{ minHeight: 0 }}>
      <div
        className="flex items-end shrink-0 px-2 pb-1 border-b border-zinc-800 overflow-x-auto"
        style={{ gap: GAP }}
      >
        <div style={{ width: 36, minWidth: 36 }} />
        {allSourceTokens.map((tok, i) => (
          <div
            key={i}
            className="flex items-end justify-center overflow-hidden"
            style={{ width: CELL, minWidth: CELL, height: 48 }}
            title={tok}
          >
            <span
              className="font-mono"
              style={{
                fontSize: 9,
                writingMode: 'vertical-rl',
                transform: 'rotate(180deg)',
                maxHeight: 48,
                overflow: 'hidden',
                color: i < promptLen ? '#52525b' : '#a1a1aa',
              }}
            >
              {tok.replace(/\n/g, '↵').slice(0, 8)}
            </span>
          </div>
        ))}
      </div>

      <div ref={scrollRef} className="overflow-y-auto overflow-x-auto flex-1" style={{ minHeight: 0 }}>
        {tokens.map((tok, step) => {
          const rowWeights = getRowWeights(step)
          const rowScale = makeStepScale(rowWeights)
          const isActive = step === activeStep

          return (
            <div
              key={step}
              className={`heatmap-row flex items-center ${isActive ? 'bg-zinc-800/60' : ''}`}
              style={{ gap: GAP, padding: '1px 8px' }}
            >
              <div
                className="text-zinc-600 font-mono shrink-0 text-right pr-1"
                style={{ width: 36, fontSize: 10 }}
              >
                {tok.replace(/\n/g, '↵').slice(0, 5)}
              </div>

              {allSourceTokens.map((srcTok, srcIdx) => {
                const w = rowWeights[srcIdx] ?? 0
                return (
                  <div
                    key={srcIdx}
                    className="heatmap-cell rounded-sm cursor-pointer shrink-0"
                    style={{
                      width: CELL,
                      height: CELL,
                      backgroundColor: w > 0.001 ? rowScale(w) : '#18181b',
                      opacity: srcIdx >= promptLen + step + 1 ? 0.08 : 1,
                    }}
                    onClick={() => onCellClick?.(step, srcIdx)}
                    onMouseEnter={(e) => setTooltip({
                      x: e.clientX,
                      y: e.clientY,
                      text: `step ${step} → token ${srcIdx}\n"${tok}" → "${srcTok}"\nweight: ${w.toFixed(4)}`,
                    })}
                    onMouseLeave={() => setTooltip(null)}
                  />
                )
              })}
            </div>
          )
        })}
      </div>

      {tooltip && (
        <div
          className="fixed z-50 pointer-events-none px-2 py-1 rounded text-xs font-mono bg-zinc-900 border border-zinc-700 text-zinc-200 shadow-xl"
          style={{ left: tooltip.x + 12, top: tooltip.y - 30, whiteSpace: 'pre-line', maxWidth: 280 }}
        >
          {tooltip.text}
        </div>
      )}
    </div>
  )
}
