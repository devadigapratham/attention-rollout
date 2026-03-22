export default function Controls({ speed, onSpeedChange, numHeads, activeHead, onHeadChange, onReset, onStop, streaming, modelInfo, maxTokens, onMaxTokensChange, hasAttention = true }) {
  return (
    <div className="space-y-4">
      {modelInfo && (
        <div className="px-2 py-1.5 rounded bg-zinc-800/60 border border-zinc-700 text-xs text-zinc-400 font-mono">
          <span className="text-zinc-300">{modelInfo.model_name?.split('/')[1] ?? modelInfo.model_name}</span>
          <span className="mx-1.5 text-zinc-600">·</span>
          {modelInfo.num_layers}L × {modelInfo.num_heads}H
        </div>
      )}

      <div>
        <div className="text-xs text-zinc-400 mb-2 font-medium uppercase tracking-wider">Speed</div>
        <div className="flex gap-1">
          {['0.5x', '1x', '2x', 'max'].map((s) => (
            <button
              key={s}
              onClick={() => onSpeedChange?.(s)}
              className={`flex-1 px-2 py-1.5 rounded text-xs font-mono border transition-colors ${
                speed === s
                  ? 'bg-amber-500/20 border-amber-500/60 text-amber-300'
                  : 'bg-zinc-800 border-zinc-700 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200'
              }`}
            >
              {s}
            </button>
          ))}
        </div>
      </div>

      <div>
        <div className="flex items-center justify-between mb-2">
          <div className="text-xs text-zinc-400 font-medium uppercase tracking-wider">Max tokens</div>
          <span className="text-xs font-mono text-zinc-300">{maxTokens}</span>
        </div>
        <input
          type="range"
          min={10}
          max={300}
          step={10}
          value={maxTokens}
          onChange={(e) => onMaxTokensChange?.(Number(e.target.value))}
          className="w-full h-1.5 rounded-full appearance-none cursor-pointer bg-zinc-700 accent-amber-400"
        />
        <div className="flex justify-between text-zinc-600 font-mono mt-1" style={{ fontSize: 10 }}>
          <span>10</span><span>300</span>
        </div>
      </div>

      {hasAttention && (
        <div>
          <div className="text-xs text-zinc-400 mb-2 font-medium uppercase tracking-wider">Attention Head</div>
          <select
            value={activeHead}
            onChange={(e) => onHeadChange?.(e.target.value === 'avg' ? 'avg' : Number(e.target.value))}
            className="w-full px-2 py-1.5 rounded bg-zinc-800 border border-zinc-700 text-sm text-zinc-200 focus:outline-none focus:border-zinc-500"
          >
            <option value="avg">averaged (all heads)</option>
            {Array.from({ length: numHeads }, (_, i) => (
              <option key={i} value={i}>head {i}</option>
            ))}
          </select>
        </div>
      )}

      <div className="flex gap-2">
        <button
          onClick={onStop}
          disabled={!streaming}
          className="flex-1 py-2 px-3 rounded border text-sm font-medium transition-colors border-red-800/60 text-red-400 hover:border-red-600 hover:text-red-300 disabled:opacity-30 disabled:cursor-not-allowed"
        >
          stop
        </button>
        <button
          onClick={onReset}
          disabled={streaming}
          className="flex-1 py-2 px-3 rounded border border-zinc-700 text-sm text-zinc-400 hover:text-zinc-200 hover:border-zinc-500 transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
        >
          clear
        </button>
      </div>
    </div>
  )
}
