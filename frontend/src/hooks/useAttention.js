import { useCallback, useMemo, useRef, useState } from 'react'

function shannonEntropy(weights) {
  const sum = weights.reduce((a, b) => a + b, 0)
  if (sum < 1e-9) return 0
  return -weights.reduce((acc, w) => {
    const p = w / sum
    return acc + (p > 1e-12 ? p * Math.log2(p) : 0)
  }, 0)
}

export function useAttention({ sessionId }) {
  const [tokens, setTokens] = useState([])
  const [promptTokens, setPromptTokens] = useState([])
  const [currentStep, setCurrentStep] = useState(-1)
  const [currentLayer, setCurrentLayer] = useState(0)
  const [numLayers, setNumLayers] = useState(32)
  const [numHeads, setNumHeads_] = useState(32)

  const attentionMapRef = useRef(new Map())

  const reset = useCallback(() => {
    setTokens([])
    setPromptTokens([])
    setCurrentStep(-1)
    attentionMapRef.current = new Map()
  }, [])

  const ingestEvent = useCallback((evt) => {
    if (evt.prompt_tokens && evt.step === 0) setPromptTokens(evt.prompt_tokens)
    if (evt.total_layers) setNumLayers(evt.total_layers)

    setTokens((prev) => [...prev, evt.token])
    setCurrentStep(evt.step)

    // API providers send null attention — skip storing to avoid polluting the map
    if (evt.attention_avg != null && evt.layer != null) {
      const stepData = attentionMapRef.current.get(evt.step) ?? { avg: new Map(), per_head: new Map() }
      stepData.avg.set(evt.layer, evt.attention_avg)
      stepData.per_head.set(evt.layer, evt.attention_per_head)
      attentionMapRef.current.set(evt.step, stepData)
    }
  }, [])

  const getAttention = useCallback(async (step, layer) => {
    const stepData = attentionMapRef.current.get(step)
    if (stepData?.avg.has(layer)) return stepData.avg.get(layer)

    try {
      const res = await fetch(`/layers?session_id=${sessionId}&step=${step}`)
      if (!res.ok) return null
      const json = await res.json()
      const existing = attentionMapRef.current.get(step) ?? { avg: new Map(), per_head: new Map() }
      for (const [l, weights] of Object.entries(json.layers)) {
        existing.avg.set(Number(l), weights)
      }
      attentionMapRef.current.set(step, existing)
      return existing.avg.get(layer) ?? null
    } catch {
      return null
    }
  }, [sessionId])

  const currentAttention = attentionMapRef.current.get(currentStep)?.avg?.get(currentLayer) ?? []
  const currentAttentionPerHead = attentionMapRef.current.get(currentStep)?.per_head?.get(currentLayer) ?? []

  // Entropy for every layer at the current step — lets the UI show which layers are "focused"
  const layerEntropies = useMemo(() => {
    const stepData = attentionMapRef.current.get(currentStep)
    if (!stepData) return null
    const result = {}
    for (const [layer, weights] of stepData.avg) {
      result[layer] = shannonEntropy(weights)
    }
    return result
  // currentLayer is included so this re-runs any time we get new data (via currentStep) or switch layers
  }, [currentStep, currentLayer]) // eslint-disable-line react-hooks/exhaustive-deps

  const scrubTo = useCallback((step) => setCurrentStep(step), [])
  const setLayer = useCallback((layer) => setCurrentLayer(layer), [])
  const setNumHeads = useCallback((n) => setNumHeads_(n), [])

  return {
    tokens,
    promptTokens,
    currentStep,
    currentLayer,
    numLayers,
    numHeads,
    currentAttention,
    currentAttentionPerHead,
    layerEntropies,
    attentionMapRef,
    ingestEvent,
    getAttention,
    scrubTo,
    setLayer,
    setNumHeads,
    reset,
  }
}
