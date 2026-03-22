import { useCallback, useEffect, useRef, useState } from 'react'
import AttentionHeatmap from './components/AttentionHeatmap'
import Controls from './components/Controls'
import LayerScrubber from './components/LayerScrubber'
import PromptLibrary from './components/PromptLibrary'
import TokenStream from './components/TokenStream'
import { useAttention } from './hooks/useAttention'
import { useSSEStream } from './hooks/useSSEStream'

function makeSessionId() {
  return Math.random().toString(36).slice(2) + Date.now().toString(36)
}

const PROVIDER_LABELS = {
  local:      'MPS · Apple Silicon',
  openai:     'OpenAI',
  openrouter: 'OpenRouter',
  anthropic:  'Anthropic',
  custom:     'Custom API',
}

export default function App() {
  const [prompt, setPrompt] = useState('')
  const [speed, setSpeed] = useState('1x')
  const [maxTokens, setMaxTokens] = useState(80)
  const [activeHead, setActiveHead] = useState('avg')
  const [modelInfo, setModelInfo] = useState(null)
  const [healthOk, setHealthOk] = useState(null)
  const [error, setError] = useState(null)
  const sid = useRef(makeSessionId())

  const attention = useAttention({ sessionId: sid.current })

  // Whether the current provider exposes attention weights
  const hasAttention = modelInfo?.supports_attention !== false

  useEffect(() => {
    fetch('/health')
      .then((r) => r.json())
      .then((d) => setHealthOk(d.model_loaded))
      .catch(() => setHealthOk(false))

    fetch('/model_info')
      .then((r) => r.json())
      .then((info) => {
        setModelInfo(info)
        if (info.num_layers) attention.setLayer(Math.floor(info.num_layers / 2))
        if (info.num_heads)  attention.setNumHeads(info.num_heads)
      })
      .catch(() => {})
  }, []) // eslint-disable-line react-hooks/exhaustive-deps

  const onDone  = useCallback(() => setError(null), [])
  const onError = useCallback((err) => setError(`Stream error: ${err.message}`), [])

  const { connect, abort, streaming } = useSSEStream({
    prompt,
    maxTokens,
    layer: attention.currentLayer,
    sessionId: sid.current,
    speed,
    onToken: attention.ingestEvent,
    onDone,
    onError,
  })

  const handleGenerate = useCallback(() => {
    if (!prompt.trim()) return
    abort()
    attention.reset()
    setError(null)
    setTimeout(() => connect(prompt), 0)
  }, [prompt, abort, attention, connect])

  const handlePromptSelect = useCallback((p) => {
    setPrompt(p)
    abort()
    attention.reset()
    setError(null)
    setTimeout(() => connect(p), 0)
  }, [abort, attention, connect])

  const handleReset = useCallback(() => {
    abort()
    attention.reset()
    setError(null)
  }, [abort, attention])

  const handleStop = useCallback(() => {
    abort()
    setError(null)
  }, [abort])

  const providerLabel = PROVIDER_LABELS[modelInfo?.provider] ?? modelInfo?.provider ?? '…'

  return (
    <div className="flex flex-col h-screen" style={{ background: 'var(--bg)' }}>
      <header className="shrink-0 border-b border-zinc-800 px-6 py-3 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div
            className="w-2 h-2 rounded-full"
            style={{ background: healthOk ? '#22c55e' : healthOk === null ? '#fbbf24' : '#ef4444' }}
          />
          <h1 className="text-base font-semibold tracking-tight text-zinc-100">Attention Rollout Live</h1>
          <span className="text-xs text-zinc-500">transformer attention · token by token</span>
        </div>
        <div className="text-xs text-zinc-600 font-mono">{providerLabel}</div>
      </header>

      <div className="flex flex-1 min-h-0">
        <aside className="w-[38%] min-w-0 flex flex-col border-r border-zinc-800 overflow-y-auto">
          <div className="flex-1 p-5 space-y-5">
            <div>
              <label className="block text-xs text-zinc-400 mb-2 font-medium uppercase tracking-wider">Prompt</label>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => (e.metaKey || e.ctrlKey) && e.key === 'Enter' && handleGenerate()}
                placeholder="Type a prompt… (⌘↵ to generate)"
                rows={4}
                className="w-full px-3 py-2 rounded-lg bg-zinc-900 border border-zinc-700 text-sm text-zinc-100 placeholder-zinc-600 font-mono resize-none focus:outline-none focus:border-zinc-500 transition-colors"
              />
              <button
                onClick={handleGenerate}
                disabled={!prompt.trim() || streaming}
                className="mt-2 w-full py-2.5 px-4 rounded-lg text-sm font-medium transition-all bg-amber-500 text-zinc-900 hover:bg-amber-400 disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:bg-amber-500"
              >
                {streaming ? 'generating…' : 'Generate ⌘↵'}
              </button>
            </div>

            {error && (
              <div className="px-3 py-2 rounded bg-red-950/50 border border-red-800/50 text-red-400 text-xs">
                {error}
              </div>
            )}

            {hasAttention && (
              <LayerScrubber
                numLayers={attention.numLayers}
                activeLayer={attention.currentLayer}
                onLayerChange={attention.setLayer}
                layerEntropies={attention.layerEntropies}
              />
            )}

            <Controls
              speed={speed}
              onSpeedChange={setSpeed}
              numHeads={attention.numHeads}
              activeHead={activeHead}
              onHeadChange={setActiveHead}
              onReset={handleReset}
              onStop={handleStop}
              streaming={streaming}
              modelInfo={modelInfo}
              maxTokens={maxTokens}
              onMaxTokensChange={setMaxTokens}
              hasAttention={hasAttention}
            />

            <PromptLibrary onSelect={handlePromptSelect} />
          </div>
        </aside>

        <main className="flex-1 min-w-0 flex flex-col" style={{ background: 'var(--bg)' }}>
          <div className="shrink-0 border-b border-zinc-800" style={{ minHeight: 260, maxHeight: 260 }}>
            <div className="px-4 pt-3 pb-1 flex items-center justify-between">
              <span className="text-xs text-zinc-500 font-medium uppercase tracking-wider">Token Stream</span>
              {attention.tokens.length > 0 && (
                <span className="text-xs text-zinc-600 font-mono">
                  {attention.tokens.length} tokens · step {attention.currentStep}
                </span>
              )}
            </div>
            <TokenStream
              tokens={attention.tokens}
              promptTokens={attention.promptTokens}
              attention={
                hasAttention
                  ? (activeHead === 'avg'
                      ? attention.currentAttention
                      : attention.currentAttentionPerHead?.[Number(activeHead)] ?? [])
                  : []
              }
              activeStep={attention.currentStep}
              onScrub={attention.scrubTo}
            />
          </div>

          <div className="flex-1 min-h-0 flex flex-col">
            <div className="shrink-0 px-4 pt-3 pb-1 flex items-center justify-between border-b border-zinc-800">
              <span className="text-xs text-zinc-500 font-medium uppercase tracking-wider">Attention Heatmap</span>
              {hasAttention ? (
                <span className="text-xs text-zinc-600 font-mono">
                  layer {attention.currentLayer} · {activeHead === 'avg' ? 'avg heads' : `head ${activeHead}`}
                </span>
              ) : (
                <span className="text-xs text-zinc-600 font-mono">not available for {providerLabel}</span>
              )}
            </div>
            <div className="flex-1 min-h-0">
              {hasAttention ? (
                <AttentionHeatmap
                  tokens={attention.tokens}
                  promptTokens={attention.promptTokens}
                  attentionMap={attention.attentionMapRef}
                  activeStep={attention.currentStep}
                  activeLayer={attention.currentLayer}
                  onCellClick={(step) => attention.scrubTo(step)}
                />
              ) : (
                <div className="flex flex-col items-center justify-center h-full gap-2 text-center px-8">
                  <span className="text-zinc-400 text-sm">Attention weights are not exposed by {providerLabel}.</span>
                  <span className="text-zinc-600 text-xs">Use <code className="font-mono bg-zinc-800 px-1 rounded">PROVIDER=local</code> to visualize attention from a local model.</span>
                </div>
              )}
            </div>
          </div>
        </main>
      </div>
    </div>
  )
}
