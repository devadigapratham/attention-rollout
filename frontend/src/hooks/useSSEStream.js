import { useCallback, useEffect, useRef, useState } from 'react'

const SPEED_INTERVALS = {
  '0.5x': 400,
  '1x':   200,
  '2x':   80,
  'max':  0,
}

const MAX_RETRIES = 3
const BASE_BACKOFF = 1000

export function useSSEStream({ prompt, maxTokens, layer, sessionId, speed = '1x', onToken, onDone, onError }) {
  const [streaming, setStreaming] = useState(false)

  // Keep all mutable values in refs so the pump/drain closures never go stale
  const bufferRef   = useRef([])
  const abortRef    = useRef(null)
  const drainRef    = useRef(null)
  const retryRef    = useRef(0)

  // Latest callback refs — updated every render, always current inside async callbacks
  const onTokenRef  = useRef(onToken)
  const onDoneRef   = useRef(onDone)
  const onErrorRef  = useRef(onError)
  const speedRef    = useRef(speed)
  const promptRef   = useRef(prompt)
  const layerRef    = useRef(layer)
  const maxTokensRef = useRef(maxTokens)
  const sessionIdRef = useRef(sessionId)

  useEffect(() => { onTokenRef.current  = onToken  }, [onToken])
  useEffect(() => { onDoneRef.current   = onDone   }, [onDone])
  useEffect(() => { onErrorRef.current  = onError  }, [onError])
  useEffect(() => { speedRef.current    = speed    }, [speed])
  useEffect(() => { promptRef.current   = prompt   }, [prompt])
  useEffect(() => { layerRef.current    = layer    }, [layer])
  useEffect(() => { maxTokensRef.current = maxTokens }, [maxTokens])
  useEffect(() => { sessionIdRef.current = sessionId }, [sessionId])

  // Adjust drain speed without restarting the connection
  useEffect(() => {
    if (!streaming) return
    const interval = SPEED_INTERVALS[speed]
    if (drainRef.current) clearInterval(drainRef.current)
    if (interval === 0) { drainRef.current = null; return }
    drainRef.current = setInterval(() => {
      if (bufferRef.current.length > 0) onTokenRef.current?.(bufferRef.current.shift())
    }, interval)
  }, [speed, streaming])

  const abort = useCallback(() => {
    abortRef.current?.abort()
    if (drainRef.current) { clearInterval(drainRef.current); drainRef.current = null }
    bufferRef.current = []
    setStreaming(false)
  }, [])

  const connect = useCallback((overridePrompt) => {
    const currentPrompt = overridePrompt ?? promptRef.current
    if (!currentPrompt) return

    const controller = new AbortController()
    abortRef.current = controller
    bufferRef.current = []
    setStreaming(true)

    fetch('/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
      body: JSON.stringify({
        prompt:     currentPrompt,
        max_tokens: maxTokensRef.current,
        layer:      layerRef.current,
        session_id: sessionIdRef.current,
      }),
      signal: controller.signal,
    })
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        retryRef.current = 0

        // Start drain
        const interval = SPEED_INTERVALS[speedRef.current]
        if (interval > 0) {
          if (drainRef.current) clearInterval(drainRef.current)
          drainRef.current = setInterval(() => {
            if (bufferRef.current.length > 0) onTokenRef.current?.(bufferRef.current.shift())
          }, interval)
        }

        const reader  = res.body.getReader()
        const decoder = new TextDecoder()
        let partial   = ''

        const pump = () => {
          reader.read().then(({ done, value }) => {
            if (done) {
              // Flush remaining buffer, then signal completion
              const flush = setInterval(() => {
                if (bufferRef.current.length > 0) {
                  onTokenRef.current?.(bufferRef.current.shift())
                } else {
                  clearInterval(flush)
                  if (drainRef.current) { clearInterval(drainRef.current); drainRef.current = null }
                  setStreaming(false)
                  onDoneRef.current?.()
                }
              }, 30)
              return
            }

            partial += decoder.decode(value, { stream: true })
            const lines = partial.split('\n')
            partial = lines.pop() ?? ''

            let eventType = 'message'
            for (const line of lines) {
              if (line.startsWith('event:')) {
                eventType = line.slice(6).trim()
              } else if (line.startsWith('data:')) {
                try {
                  const payload = JSON.parse(line.slice(5).trim())
                  if (!payload.done && eventType !== 'done') {
                    if (interval === 0) onTokenRef.current?.(payload)
                    else bufferRef.current.push(payload)
                  }
                } catch { /* malformed chunk */ }
                eventType = 'message'
              }
            }
            pump()
          }).catch((err) => {
            if (err.name !== 'AbortError') handleError(err)
          })
        }
        pump()
      })
      .catch((err) => {
        if (err.name !== 'AbortError') handleError(err)
      })
  }, []) // stable — reads all dynamic values via refs

  function handleError(err) {
    if (drainRef.current) { clearInterval(drainRef.current); drainRef.current = null }
    setStreaming(false)
    if (retryRef.current < MAX_RETRIES) {
      const delay = Math.min(BASE_BACKOFF * 2 ** retryRef.current, 8000)
      retryRef.current += 1
      setTimeout(connect, delay)
    } else {
      onErrorRef.current?.(err)
    }
  }

  useEffect(() => () => abort(), [abort])

  return { connect, abort, streaming }
}
