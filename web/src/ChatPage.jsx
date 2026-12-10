import { useEffect, useRef, useState } from 'react'
import { ask } from './api.js'

const MAX_LENGTH = 500 // same limit as the API
const EXAMPLES = [
  'How many bags can I check on a Flex fare?',
  'My flight is delayed 5 hours. Do I get food?',
  'Can I bring my cat in the cabin?',
  'Is there wifi on board?',
]

// Keep the conversation when switching to the Logs page and back (cleared when the tab closes).
function useStoredMessages() {
  const [messages, setMessages] = useState(() => {
    try {
      return JSON.parse(sessionStorage.getItem('chat')) ?? []
    } catch {
      return []
    }
  })
  useEffect(() => {
    sessionStorage.setItem('chat', JSON.stringify(messages))
  }, [messages])
  return [messages, setMessages]
}

export default function ChatPage() {
  const [messages, setMessages] = useStoredMessages()
  const [question, setQuestion] = useState('')
  const [loading, setLoading] = useState(false)
  const endRef = useRef(null)

  // Scroll to the newest message whenever one is added. Braces, not a one-liner:
  // an effect may only return a cleanup function, and scrollIntoView can return a Promise.
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  async function send(text) {
    const q = text.trim()
    if (!q || loading) return
    setQuestion('')
    setMessages((m) => [...m, { role: 'user', text: q }])
    setLoading(true)
    try {
      const reply = await ask(q)
      setMessages((m) => [...m, { role: 'assistant', ...reply }])
    } catch (err) {
      setMessages((m) => [...m, { role: 'error', text: err.message, request_id: err.requestId }])
    } finally {
      setLoading(false)
    }
  }

  function onKeyDown(event) {
    // Enter sends; Shift+Enter adds a new line.
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault()
      send(question)
    }
  }

  return (
    <div className="chat">
      <div className="messages">
        {messages.length === 0 && (
          <div className="empty">
            <h1>Ask about the airline's policies</h1>
            <p>Baggage, check-in, changes, refunds, disruptions, loyalty miles and more.</p>
            <div className="examples">
              {EXAMPLES.map((example) => (
                <button key={example} onClick={() => send(example)}>
                  {example}
                </button>
              ))}
            </div>
          </div>
        )}

        {messages.map((message, i) => (
          <Message key={i} message={message} />
        ))}

        {loading && <div className="bubble assistant pending">Looking through the policies…</div>}
        <div ref={endRef} />
      </div>

      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault()
          send(question)
        }}
      >
        <textarea
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={onKeyDown}
          placeholder="Ask a question…"
          maxLength={MAX_LENGTH}
          rows={2}
          autoFocus
        />
        <div className="composer-side">
          <span className="count">
            {question.length}/{MAX_LENGTH}
          </span>
          <button type="submit" disabled={loading || !question.trim()}>
            Send
          </button>
        </div>
      </form>
      {messages.length > 0 && (
        <button className="link clear" onClick={() => setMessages([])}>
          Clear conversation
        </button>
      )}
    </div>
  )
}

function Message({ message }) {
  if (message.role === 'user') {
    return <div className="bubble user">{message.text}</div>
  }

  if (message.role === 'error') {
    return (
      <div className="bubble error">
        <p>{message.text}</p>
        <LogLink id={message.request_id} />
      </div>
    )
  }

  return (
    <div className={`bubble assistant ${message.refused ? 'refused' : ''}`}>
      <p className="answer">{message.answer}</p>
      {message.citations.length > 0 && (
        <ol className="citations">
          {message.citations.map((c) => {
            // The heading is "Document > Section > ..."; a document's intro has no section.
            const section = c.heading.split(' > ').slice(1).join(' › ')
            return (
              <li key={c.chunk_id}>
                <span className="doc">{c.document_title}</span>
                {section && <span className="section">{section}</span>}
                <span className="meta">
                  {c.source_path} · chunk {c.chunk_id} · similarity {c.similarity.toFixed(2)}
                </span>
              </li>
            )
          })}
        </ol>
      )}
      <LogLink id={message.request_id} />
    </div>
  )
}

function LogLink({ id }) {
  if (id == null) return null
  return (
    <a className="log-link" href={`#/logs/${id}`}>
      Request #{id}
    </a>
  )
}
