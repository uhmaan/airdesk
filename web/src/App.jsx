import { useEffect, useState } from 'react'
import ChatPage from './ChatPage.jsx'
import LogsPage from './LogsPage.jsx'

// A tiny "router" using the part of the URL after #, so links like #/logs/2 work,
// the back button works, and no routing library is needed for two pages.
function useHashRoute() {
  const [hash, setHash] = useState(window.location.hash)
  useEffect(() => {
    const onChange = () => setHash(window.location.hash)
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  return hash.replace(/^#\/?/, '').split('/') // "#/logs/2" -> ["logs", "2"]
}

export default function App() {
  const [page, id] = useHashRoute()
  const onLogs = page === 'logs'

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#/">
          airdesk
        </a>
        <nav>
          <a href="#/" className={onLogs ? '' : 'active'}>
            Chat
          </a>
          <a href="#/logs" className={onLogs ? 'active' : ''}>
            Logs
          </a>
        </nav>
      </header>
      <main>{onLogs ? <LogsPage selectedId={id ? Number(id) : null} /> : <ChatPage />}</main>
    </div>
  )
}
