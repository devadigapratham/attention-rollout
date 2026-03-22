import { useCallback, useMemo } from 'react'
import { makeStepScale } from '../utils/colorScale'

export default function TokenStream({ tokens, promptTokens, attention, activeStep, onScrub }) {
  const colorScale = useMemo(() => makeStepScale(attention ?? []), [attention])

  const maxWeight = useMemo(() => {
    if (!attention || attention.length === 0) return 0.001
    return Math.max(...attention, 0.001)
  }, [attention])

  const allTokens = useMemo(() => {
    const prompt = (promptTokens ?? []).map((t, i) => ({
      text: t,
      isPrompt: true,
      idx: -1 * ((promptTokens?.length ?? 0) - i),
    }))
    const generated = (tokens ?? []).map((t, i) => ({ text: t, isPrompt: false, idx: i }))
    return [...prompt, ...generated]
  }, [tokens, promptTokens])

  if (allTokens.length === 0) {
    return (
      <div className="flex items-center justify-center h-full text-zinc-500 text-sm italic">
        tokens will appear here…
      </div>
    )
  }

  return (
    <div className="flex flex-wrap gap-1 content-start p-3 overflow-y-auto" style={{ maxHeight: '180px' }}>
      {allTokens.map((item, i) => {
        const isActive = !item.isPrompt && item.idx === activeStep
        const weight = !item.isPrompt && attention ? (attention[item.idx] ?? 0) : 0
        const barColor = !item.isPrompt && weight > 0 ? colorScale(weight) : 'transparent'
        const barHeight = weight > 0 ? Math.max(2, Math.round((weight / maxWeight) * 40)) : 2

        return (
          <div
            key={i}
            className="token-chip flex flex-col items-center cursor-pointer select-none"
            onClick={() => !item.isPrompt && onScrub?.(item.idx)}
            title={item.isPrompt ? `[prompt] ${item.text}` : `step ${item.idx}: "${item.text}" weight=${weight.toFixed(4)}`}
          >
            <span
              className={`
                inline-block px-1.5 py-0.5 rounded text-xs font-mono whitespace-pre transition-all duration-150
                ${item.isPrompt
                  ? 'bg-zinc-800 text-zinc-500 border border-zinc-700'
                  : isActive
                    ? 'bg-amber-500/20 text-amber-300 ring-1 ring-amber-400 border border-amber-500/50'
                    : 'bg-zinc-800 text-zinc-300 border border-zinc-700 hover:border-zinc-500 hover:text-zinc-100'
                }
              `}
            >
              {item.text.replace(/\n/g, '↵').replace(/\t/g, '→') || '·'}
            </span>
            <div className="w-full flex justify-center mt-0.5" style={{ height: '44px', alignItems: 'flex-end' }}>
              {!item.isPrompt && (
                <div
                  className="attn-bar rounded-t"
                  style={{
                    width: '4px',
                    height: `${barHeight}px`,
                    backgroundColor: barColor,
                    opacity: barHeight <= 2 ? 0.2 : 1,
                  }}
                />
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}
