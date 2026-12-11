import { useEffect, useEffectEvent, useState } from 'react'
import { getLog, listLogs } from './api.js'

const PAGE_SIZE = 25

// Each filter maps to the query parameters GET /logs understands.
const FILTERS = {
  all: { label: 'All', params: {} },
  answered: { label: 'Answered', params: { refused: false, failed: false } },
  refused: { label: 'Refused', params: { refused: true } },
  failed: { label: 'Failed', params: { failed: true } },
}

export default function LogsPage({ selectedId }) {
  return selectedId ? <LogDetail id={selectedId} /> : <LogList />
}

// ------------------------------------------------------------------ helpers

// Fetch data whenever `key` changes; `key` is a string describing what to load.
// - Whether we're loading is worked out during render (the stored result is for
//   an older key), instead of being set inside the effect.
// - `ignore` stops a slow, outdated response from overwriting a newer one
//   (e.g. clicking two filters quickly).
// - useEffectEvent lets the effect call the latest `load` without re-running
//   every time the caller creates a new `load` function.
function useLoad(load, key) {
  const [result, setResult] = useState({ key: null, data: null, error: null })
  const fetchLatest = useEffectEvent(load)

  useEffect(() => {
    let ignore = false
    fetchLatest()
      .then((data) => {
        if (!ignore) setResult({ key, data, error: null })
      })
      .catch((error) => {
        if (!ignore) setResult({ key, data: null, error })
      })
    return () => {
      ignore = true
    }
  }, [key])

  // While a new key loads, keep showing the previous data (dimmed) instead of a blank page.
  return { data: result.data, error: result.error, loading: result.key !== key }
}

const formatTime = (iso) =>
  new Date(iso).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' })
const formatCost = (usd) => `$${usd.toFixed(6)}`
const formatMs = (ms) => (ms == null ? '–' : `${Math.round(ms).toLocaleString()} ms`)
const formatScore = (s) => (s == null ? '–' : s.toFixed(3))

function Outcome({ log }) {
  if (log.status_code !== 200) return <span className="badge failed">Failed · {log.status_code}</span>
  if (log.refused) return <span className="badge refused">Refused · {log.refusal_reason}</span>
  return <span className="badge answered">Answered</span>
}

// ------------------------------------------------------------------ list

function LogList() {
  const [filter, setFilter] = useState('all')
  const [offset, setOffset] = useState(0)
  const [reloads, setReloads] = useState(0)

  const { data, error, loading } = useLoad(
    () => listLogs({ limit: PAGE_SIZE, offset, ...FILTERS[filter].params }),
    `${filter}:${offset}:${reloads}`,
  )

  function chooseFilter(key) {
    setFilter(key)
    setOffset(0) // a new filter starts on page 1
  }

  const total = data?.total ?? 0
  const first = total === 0 ? 0 : offset + 1
  const last = Math.min(offset + PAGE_SIZE, total)

  return (
    <div className="logs">
      <div className="logs-header">
        <h1>Request log</h1>
        <div className="filters">
          {Object.entries(FILTERS).map(([key, { label }]) => (
            <button
              key={key}
              className={filter === key ? 'active' : ''}
              onClick={() => chooseFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>
        <button className="secondary" onClick={() => setReloads((n) => n + 1)}>
          Refresh
        </button>
      </div>

      {error && <p className="notice error">{error.message}</p>}

      {data && data.items.length === 0 && (
        <p className="notice">No requests yet. Ask something on the Chat page.</p>
      )}

      {data && data.items.length > 0 && (
        <table className={`log-table ${loading ? 'loading' : ''}`}>
          <thead>
            <tr>
              <th>#</th>
              <th>Time</th>
              <th>Question</th>
              <th>Outcome</th>
              <th className="num">Best score</th>
              <th className="num">Cost</th>
              <th className="num">Total time</th>
            </tr>
          </thead>
          <tbody>
            {data.items.map((log) => (
              // The whole row opens the detail view.
              <tr key={log.id} onClick={() => (window.location.hash = `#/logs/${log.id}`)}>
                <td>
                  <a href={`#/logs/${log.id}`}>{log.id}</a>
                </td>
                <td className="nowrap">{formatTime(log.created_at)}</td>
                <td className="question">{log.question}</td>
                <td>
                  <Outcome log={log} />
                </td>
                <td className="num">{formatScore(log.best_similarity)}</td>
                <td className="num">{formatCost(log.cost_usd)}</td>
                <td className="num">{formatMs(log.total_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {total > 0 && (
        <div className="pager">
          <button
            className="secondary"
            disabled={offset === 0}
            onClick={() => setOffset(offset - PAGE_SIZE)}
          >
            ← Newer
          </button>
          <span>
            {first}–{last} of {total}
          </span>
          <button
            className="secondary"
            disabled={last >= total}
            onClick={() => setOffset(offset + PAGE_SIZE)}
          >
            Older →
          </button>
        </div>
      )}
    </div>
  )
}

// ------------------------------------------------------------------ detail

function LogDetail({ id }) {
  const { data: log, error } = useLoad(() => getLog(id), `log:${id}`)

  return (
    <div className="logs">
      <a className="back" href="#/logs">
        ← All requests
      </a>
      {error && <p className="notice error">{error.message}</p>}
      {log && <LogRecord log={log} />}
    </div>
  )
}

function LogRecord({ log }) {
  const cited = new Set(log.cited_chunk_ids)

  return (
    <article className="record">
      <header className="record-header">
        <h1>Request #{log.id}</h1>
        <Outcome log={log} />
        <span className="muted">{formatTime(log.created_at)}</span>
      </header>

      <section>
        <h2>Question</h2>
        <p className="box">{log.question}</p>
      </section>

      <section>
        <h2>{log.error ? 'Error' : 'Answer'}</h2>
        {log.error ? (
          <pre className="box error">{log.error}</pre>
        ) : (
          <p className="box">{log.answer}</p>
        )}
        {log.dropped_citation_ids.length > 0 && (
          <p className="notice warn">
            The model cited chunk IDs that weren't retrieved, so they were dropped:{' '}
            {log.dropped_citation_ids.join(', ')}
          </p>
        )}
      </section>

      <section>
        <h2>Retrieved chunks</h2>
        {log.retrieved.length === 0 ? (
          <p className="muted">None (the request failed before retrieval finished).</p>
        ) : (
          <table className="chunk-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Chunk</th>
                <th>Source › section</th>
                <th>Similarity</th>
                <th>Cited</th>
              </tr>
            </thead>
            <tbody>
              {log.retrieved.map((chunk, i) => (
                <tr key={chunk.chunk_id} className={cited.has(chunk.chunk_id) ? 'cited' : ''}>
                  <td>{i + 1}</td>
                  <td>{chunk.chunk_id}</td>
                  <td>
                    <span className="muted">{chunk.source_path}</span>
                    <br />
                    {chunk.heading}
                  </td>
                  <td>
                    {/* A bar makes the gap between scores easy to see at a glance. */}
                    <div className="score">
                      <div className="score-bar" style={{ width: `${chunk.similarity * 100}%` }} />
                      <span>{chunk.similarity.toFixed(3)}</span>
                    </div>
                  </td>
                  <td>{cited.has(chunk.chunk_id) ? '✓' : ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section>
        <h2>Models, tokens and cost</h2>
        <dl className="facts">
          <dt>Chat model</dt>
          <dd>{log.chat_model ?? 'not called'}</dd>
          <dt>Embedding model</dt>
          <dd>{log.embedding_model ?? '–'}</dd>
          <dt>Embedding tokens</dt>
          <dd>{log.embedding_tokens}</dd>
          <dt>Prompt tokens</dt>
          <dd>{log.prompt_tokens}</dd>
          <dt>Completion tokens</dt>
          <dd>{log.completion_tokens}</dd>
          <dt>Estimated cost</dt>
          <dd>{formatCost(log.cost_usd)}</dd>
        </dl>
      </section>

      <section>
        <h2>Timings</h2>
        <dl className="facts">
          <dt>Retrieval</dt>
          <dd>{formatMs(log.retrieval_ms)}</dd>
          <dt>Generation</dt>
          <dd>{formatMs(log.generation_ms)}</dd>
          <dt>Total</dt>
          <dd>{formatMs(log.total_ms)}</dd>
        </dl>
      </section>
    </article>
  )
}
