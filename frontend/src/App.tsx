import { useEffect, useRef, useState, type ReactNode } from 'react'

type Model = { id: string; version: string; classes: string[]; split_sizes?: Record<string, number>; dataset_digest?: string; test_metrics?: Record<string, any> }
type Result = { model_id: string; version: string; predicted_class: string; scores: Record<string, number> }
type HistoryEntry = { created_at: string; model_id: string; version: string; predicted_class: string; scores: Record<string, number>; image_sha256: string }
type Stats = { classes: Record<string, { base: number; new: number }>; uploads: Record<string, number>; pending: number }
type Tab = 'analyze' | 'history' | 'train'
type User = { id: number; email: string; name: string; picture: string | null }

const NAV: { id: Tab; label: string; icon: ReactNode }[] = [
  { id: 'analyze', label: 'Analyze scan', icon: <path d="M4 8V6a2 2 0 012-2h2M16 4h2a2 2 0 012 2v2M20 16v2a2 2 0 01-2 2h-2M8 20H6a2 2 0 01-2-2v-2M7 12h10" strokeLinecap="round" /> },
  { id: 'history', label: 'History', icon: <><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" strokeLinecap="round" strokeLinejoin="round" /></> },
  { id: 'train', label: 'Model training', icon: <><path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z" strokeLinejoin="round" /><path d="M12 12l8-4.5M12 12v9M12 12L4 7.5" /></> },
]

const TITLES: Record<Tab, { title: string; sub: string }> = {
  analyze: { title: 'Scan analysis', sub: 'Classify a CT slice with an installed model' },
  history: { title: 'Prediction history', sub: 'Audit log of analyses run on this machine' },
  train: { title: 'Model training', sub: 'Label contributed scans and train new model versions' },
}

function authHeaders(): Record<string, string> {
  const t = localStorage.getItem('auth_token')
  return t ? { Authorization: `Bearer ${t}` } : {}
}

function Icon({ children }: { children: ReactNode }) {
  return <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">{children}</svg>
}

function Logo({ dark = false }: { dark?: boolean }) {
  return <div className="flex items-center gap-3">
    <svg width="38" height="38" viewBox="0 0 38 38" aria-hidden="true">
      <rect width="38" height="38" rx="11" fill={dark ? '#2f7de1' : '#1f66c8'} />
      <path d="M10 20h5.5l2-6.5 3 13 2-6.5H28" stroke="white" strokeWidth="2.4" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
    <div>
      <p className={`text-[15px] font-bold leading-tight ${dark ? 'text-white' : 'text-slate-900 dark:text-white'}`}>PulmoScan</p>
      <p className={`text-[11px] ${dark ? 'text-slate-400' : 'text-slate-500'}`}>Radiology research AI</p>
    </div>
  </div>
}

function StatusBadge({ status }: { status?: string }) {
  const styles: Record<string, string> = {
    running: 'bg-sky-100 text-sky-800 dark:bg-sky-900/50 dark:text-sky-300', finished: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300',
    failed: 'bg-red-100 text-red-800 dark:bg-red-900/50 dark:text-red-300', interrupted: 'bg-amber-100 text-amber-800 dark:bg-amber-900/50 dark:text-amber-300', idle: 'bg-slate-100 text-slate-600 dark:bg-slate-700 dark:text-slate-300',
  }
  return <span className={`chip ${styles[status ?? 'idle'] ?? styles.idle}`}>{status ?? 'idle'}</span>
}

export default function App() {
  const [tab, setTab] = useState<Tab>('analyze')
  const [keep, setKeep] = useState(false)
  const [models, setModels] = useState<Model[] | null>(null)
  const [chosen, setChosen] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [url, setUrl] = useState('')
  const [results, setResults] = useState<Result[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [apiUp, setApiUp] = useState<boolean | null>(null)
  const [apiVersion, setApiVersion] = useState('')
  const [dark, setDark] = useState(() => localStorage.getItem('theme') === 'dark')
  const [user, setUser] = useState<User | null>(null)
  const [googleId, setGoogleId] = useState<string | null>(null)
  const [gsiReady, setGsiReady] = useState(false)
  const gsiBtn = useRef<HTMLDivElement>(null)

  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('theme', dark ? 'dark' : 'light')
  }, [dark])

  useEffect(() => {
    fetch('/api/auth/config').then(r => r.json()).then(c => setGoogleId(c.google_client_id)).catch(() => {})
    const t = localStorage.getItem('auth_token')
    if (t) fetch('/api/auth/me', { headers: { Authorization: `Bearer ${t}` } })
      .then(r => r.ok ? r.json() : Promise.reject()).then(setUser)
      .catch(() => localStorage.removeItem('auth_token'))
    const s = document.createElement('script')
    s.src = 'https://accounts.google.com/gsi/client'
    s.async = true
    s.onload = () => setGsiReady(true)
    document.head.appendChild(s)
  }, [])

  useEffect(() => {
    if (!gsiReady || !googleId || user || !gsiBtn.current) return
    const g = (window as any).google
    g.accounts.id.initialize({
      client_id: googleId,
      callback: async (resp: { credential: string }) => {
        const r = await fetch('/api/auth/google', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ credential: resp.credential }),
        })
        if (r.ok) {
          const data = await r.json()
          localStorage.setItem('auth_token', data.token)
          setUser(data.user)
        }
      },
    })
    g.accounts.id.renderButton(gsiBtn.current, { theme: dark ? 'filled_black' : 'outline', size: 'large', shape: 'pill', text: 'signin_with' })
  }, [gsiReady, googleId, user, dark])

  const signOut = async () => {
    await fetch('/api/auth/logout', { method: 'POST', headers: authHeaders() }).catch(() => {})
    localStorage.removeItem('auth_token')
    setUser(null)
  }

  const refresh = () => {
    setError('')
    fetch('/api/models').then(r => r.ok ? r.json() : Promise.reject()).then((m: Model[]) => { setModels(m); setChosen(m[0]?.id ?? ''); setApiUp(true) })
      .catch(() => { setApiUp(false); setError('Cannot reach the analysis server. Start the backend, then check again.') })
  }
  useEffect(refresh, [])
  useEffect(() => { fetch('/api/health').then(r => r.json()).then(h => setApiVersion(h.version ?? '')).catch(() => {}) }, [apiUp])
  useEffect(() => {
    if (!file) return setUrl('')
    const u = URL.createObjectURL(file); setUrl(u)
    return () => URL.revokeObjectURL(u)
  }, [file])

  const pick = (f?: File) => {
    if (!f) return
    setResults([]); setKeep(false)
    const ok = ['image/png', 'image/jpeg', 'image/bmp'].includes(f.type) && f.size <= 10 * 1024 * 1024
    setFile(ok ? f : null)
    setError(ok ? '' : 'Choose a PNG, JPEG or BMP file under 10 MB.')
  }

  const analyze = async () => {
    setBusy(true); setError(''); setResults([])
    try {
      const ids = chosen === 'all' ? models!.map(m => m.id) : [chosen]
      const out: Result[] = []
      for (const id of ids) {
        const body = new FormData(); body.append('file', file!)
        const r = await fetch(`/api/predict?model_id=${encodeURIComponent(id)}`, { method: 'POST', body, headers: authHeaders() })
        const data = await r.json()
        if (!r.ok) throw new Error(data.detail?.message ?? 'Analysis failed.')
        out.push(data)
      }
      setResults(out)
      if (keep) {
        const body = new FormData(); body.append('file', file!)
        const r = await fetch('/api/uploads', { method: 'POST', body, headers: authHeaders() })
        if (!r.ok) setError('Analyzed, but the scan could not be saved for training.')
        else setKeep(false)
      }
    } catch (e) { setError(e instanceof Error ? e.message : 'Analysis failed.') }
    finally { setBusy(false) }
  }

  const go = (t: Tab) => { setTab(t); if (t === 'analyze') refresh() }

  return <div className="min-h-screen lg:flex">
    {/* Sidebar — desktop */}
    <aside className="hidden w-60 shrink-0 flex-col bg-ink-900 lg:flex">
      <div className="px-5 pb-6 pt-6"><Logo dark /></div>
      <nav className="flex-1 space-y-1 px-3" aria-label="Main">
        {NAV.map(n => <button key={n.id} onClick={() => go(n.id)}
          className={`nav-item w-full ${tab === n.id ? 'nav-item-active' : ''}`}>
          <Icon>{n.icon}</Icon>{n.label}
        </button>)}
        <div className="my-3 border-t border-white/10" />
        <a href="/api/docs" target="_blank" rel="noreferrer" className="nav-item w-full">
          <Icon><path d="M7 4h7l5 5v11a1 1 0 01-1 1H7a1 1 0 01-1-1V5a1 1 0 011-1z" strokeLinejoin="round" /><path d="M14 4v5h5M9 13h6M9 17h4" strokeLinecap="round" /></Icon>API docs
          <svg className="ml-auto" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 01-1 1H5a1 1 0 01-1-1V7a1 1 0 011-1h5" strokeLinecap="round" strokeLinejoin="round" /></svg>
        </a>
      </nav>
      <div className="mx-3 mb-4 rounded-xl border border-white/10 bg-white/5 p-3">
        <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">Disclaimer</p>
        <p className="mt-1 text-[11px] leading-relaxed text-slate-400">Research prototype. Not a medical device. Do not use for diagnosis.</p>
        {apiVersion && <p className="mt-2 font-mono text-[10px] text-slate-500">API v{apiVersion}</p>}
      </div>
    </aside>

    <div className="flex min-w-0 flex-1 flex-col">
      {/* Mobile bar */}
      <div className="border-b border-slate-200 bg-white px-4 py-3 dark:border-slate-700/70 dark:bg-[#131c30] lg:hidden">
        <Logo />
        <nav className="mt-3 flex gap-1 overflow-x-auto" aria-label="Main">
          {NAV.map(n => <button key={n.id} onClick={() => go(n.id)}
            className={`flex items-center gap-2 whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium ${tab === n.id ? 'bg-brand-50 text-brand-700 dark:bg-brand-600/20 dark:text-brand-200' : 'text-slate-600 dark:text-slate-300'}`}>
            <Icon>{n.icon}</Icon>{n.label}
          </button>)}
        </nav>
      </div>

      {/* Page header */}
      <header className="flex flex-wrap items-center gap-3 border-b border-slate-200 bg-white px-6 py-4 dark:border-slate-700/70 dark:bg-[#131c30]">
        <div>
          <h1 className="text-lg font-bold text-slate-900 dark:text-white">{TITLES[tab].title}</h1>
          <p className="text-sm text-slate-500 dark:text-slate-400">{TITLES[tab].sub}</p>
        </div>
        <div className="ml-auto flex items-center gap-3">
          {user ? <div className="flex items-center gap-2">
            {user.picture && <img src={user.picture} alt="" className="h-7 w-7 rounded-full" referrerPolicy="no-referrer" />}
            <span className="hidden max-w-40 truncate text-sm font-medium text-slate-700 dark:text-slate-200 sm:inline">{user.name}</span>
            <button className="btn-secondary px-3 py-1.5 text-xs" onClick={signOut}>Sign out</button>
          </div> : googleId ? <div ref={gsiBtn} className="[&>div]:scale-90" /> : null}
          <button onClick={() => setDark(d => !d)} aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'}
            className="rounded-lg border border-slate-300 p-2 text-slate-500 hover:bg-slate-50 dark:border-slate-600 dark:text-slate-300 dark:hover:bg-slate-800">
            {dark
              ? <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4l1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" strokeLinecap="round" /></svg>
              : <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M21 12.8A9 9 0 1111.2 3a7 7 0 009.8 9.8z" strokeLinecap="round" strokeLinejoin="round" /></svg>}
          </button>
          <span className={`chip ${apiUp ? 'bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300' : apiUp === false ? 'bg-red-100 text-red-800 dark:bg-red-900/50 dark:text-red-300' : 'bg-slate-100 text-slate-500 dark:bg-slate-700 dark:text-slate-300'}`}>
            <span className={`mr-1.5 inline-block h-1.5 w-1.5 rounded-full ${apiUp ? 'bg-emerald-500' : apiUp === false ? 'bg-red-500' : 'bg-slate-400'}`} />
            {apiUp === null ? 'Connecting…' : apiUp ? 'API connected' : 'API offline'}
          </span>
          <span className="chip hidden bg-amber-100 text-amber-800 md:inline-flex dark:bg-amber-900/50 dark:text-amber-300">Not for diagnosis</span>
        </div>
      </header>

      <main className="flex-1 px-6 py-6">
        {tab === 'train' ? <Training /> : tab === 'history' ? <History user={user} /> : <>
          <section className="grid gap-5 xl:grid-cols-5">
            <div className="space-y-5 xl:col-span-2">
              <div className="card p-5">
                <h2 className="mb-1 text-sm font-semibold text-slate-900 dark:text-white">Upload scan</h2>
                <p className="mb-3 text-xs text-slate-500 dark:text-slate-400">PNG, JPEG or BMP · max 10 MB</p>
                <label onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); if (!busy) pick(e.dataTransfer.files[0]) }}
                  className={`flex min-h-52 cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed p-4 text-center transition-colors ${url ? 'border-brand-200 bg-brand-50/50 dark:border-brand-500/50 dark:bg-brand-600/10' : 'border-slate-300 bg-slate-50/60 hover:border-brand-400 hover:bg-brand-50/30 dark:border-slate-600 dark:bg-slate-800/40 dark:hover:border-brand-500 dark:hover:bg-brand-600/5'}`}>
                  {url
                    ? <img src={url} alt="Selected upload preview" className="max-h-52 rounded-lg object-contain" />
                    : <>
                        <span className="flex h-12 w-12 items-center justify-center rounded-full bg-brand-50 text-brand-600 dark:bg-brand-600/20 dark:text-brand-300">
                          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" aria-hidden="true">
                            <path d="M12 16V6m0 0l-4 4m4-4l4 4" strokeLinecap="round" strokeLinejoin="round" />
                            <path d="M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" strokeLinecap="round" />
                          </svg>
                        </span>
                        <span className="text-sm text-slate-600 dark:text-slate-300">Drop a scan here or <span className="font-semibold text-brand-700 dark:text-brand-300">browse files</span></span>
                      </>}
                  <input type="file" className="sr-only" disabled={busy} accept="image/png,image/jpeg,image/bmp" onChange={e => { pick(e.target.files?.[0]); e.target.value = '' }} />
                </label>
                {file && <p className="mt-2 truncate text-xs text-slate-500 dark:text-slate-400">{file.name} · {(file.size / 1024).toFixed(0)} KB
                  {' '}<button className="ml-1 font-medium text-brand-700 hover:underline dark:text-brand-300" disabled={busy} onClick={() => { setFile(null); setResults([]) }}>Remove</button></p>}
              </div>

              <div className="card space-y-4 p-5">
                <div>
                  <label className="label" htmlFor="model-select">Inference model</label>
                  {models === null
                    ? <p className="text-sm text-slate-500 dark:text-slate-400">Loading models…</p>
                    : models.length === 0
                      ? <p className="text-sm text-slate-600 dark:text-slate-300">No model installed. Train or import one on the <button className="font-medium text-brand-700 hover:underline dark:text-brand-300" onClick={() => go('train')}>training tab</button>.</p>
                      : <select id="model-select" className="input w-full" value={chosen} disabled={busy} onChange={e => { setChosen(e.target.value); setResults([]) }}>
                          {models.map(m => <option key={m.id} value={m.id}>{m.id}</option>)}
                          {models.length > 1 && <option value="all">All models (compare)</option>}
                        </select>}
                </div>
                <label className="flex items-start gap-2.5 text-sm text-slate-600 dark:text-slate-300">
                  <input type="checkbox" className="mt-0.5 accent-brand-600" checked={keep} onChange={e => setKeep(e.target.checked)} />
                  <span>Save this scan for future training. I confirm I may share it and it contains no patient identifiers.</span>
                </label>
                <div className="flex items-center gap-3">
                  <button className="btn-primary flex-1" disabled={!file || !models?.length || busy} onClick={analyze}>
                    {busy ? 'Analyzing…' : error && file ? 'Retry analysis' : 'Analyze image'}
                  </button>
                  {!models?.length && <button className="btn-secondary" onClick={refresh}>Check again</button>}
                </div>
                {error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800 dark:bg-red-900/30 dark:text-red-300">{error}</p>}
              </div>
            </div>

            <div className="xl:col-span-3">
              <div className="card min-h-96 p-5" aria-live="polite">
                <div className="mb-4 flex items-center justify-between">
                  <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Results</h2>
                  {!!results.length && <span className="chip bg-brand-50 text-brand-700 dark:bg-brand-600/20 dark:text-brand-200">{results.length} model{results.length > 1 ? 's' : ''}</span>}
                </div>
                {!results.length && <div className="flex h-72 flex-col items-center justify-center gap-3 text-center text-slate-400 dark:text-slate-500">
                  <span className="flex h-14 w-14 items-center justify-center rounded-full bg-slate-100 dark:bg-slate-800">
                    <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">
                      <rect x="3" y="3" width="18" height="18" rx="3" /><path d="M8 12h8M12 8v8" strokeLinecap="round" />
                    </svg>
                  </span>
                  <p className="text-sm">{busy ? 'Running inference…' : 'No results yet. Choose an image and run analysis.'}</p>
                </div>}
                <div className="space-y-4">
                  {results.map(r => {
                    const sorted = Object.entries(r.scores).sort((x, y) => y[1] - x[1])
                    const top = sorted[0]?.[1] ?? 0
                    return <article key={r.model_id} className="rounded-xl border border-slate-200 p-4 dark:border-slate-700/70">
                      <div className="mb-3 flex flex-wrap items-center gap-2">
                        <span className="text-base font-bold text-slate-900 dark:text-white">{r.predicted_class}</span>
                        <span className="chip bg-brand-100 font-semibold text-brand-800 dark:bg-brand-600/25 dark:text-brand-200">{(top * 100).toFixed(1)}% score</span>
                        <span className="ml-auto font-mono text-[11px] text-slate-400">{r.model_id} · v{r.version}</span>
                      </div>
                      <ul className="space-y-2">
                        {sorted.map(([c, v]) => <li key={c} className="flex items-center gap-3 text-sm">
                          <span className={`w-28 shrink-0 truncate ${c === r.predicted_class ? 'font-semibold text-slate-900 dark:text-white' : 'text-slate-500 dark:text-slate-400'}`}>{c}</span>
                          <span className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-700/60">
                            <span className={`score-fill block h-full rounded-full ${c === r.predicted_class ? 'bg-brand-500' : 'bg-slate-300 dark:bg-slate-600'}`}
                              style={{ width: `${Math.max(v * 100, 1)}%` }} />
                          </span>
                          <span className="w-14 text-right font-mono text-xs text-slate-500 dark:text-slate-400">{(v * 100).toFixed(1)}%</span>
                        </li>)}
                      </ul>
                    </article>
                  })}
                </div>
                {!!results.length && <div className="mt-4 flex gap-3 rounded-xl border border-sky-200 bg-sky-50 px-4 py-3 text-sm text-sky-900 dark:border-sky-800 dark:bg-sky-950/50 dark:text-sky-200">
                  <svg className="mt-0.5 shrink-0" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><circle cx="12" cy="12" r="9" /><path d="M12 8v4m0 4h.01" strokeLinecap="round" /></svg>
                  Scores are model outputs, not a patient’s probability of having a condition. These results are not a diagnosis and need qualified clinical review.
                </div>}
              </div>
            </div>
          </section>

          <section className="mt-6">
            <div className="card p-5">
              <h2 className="text-sm font-semibold text-slate-900 dark:text-white">Model registry & methodology</h2>
              <p className="mt-1 max-w-3xl text-sm text-slate-500 dark:text-slate-400">Image classifiers at 224×224. Data provenance has not been documented. There is no external or clinical validation, and unrelated images still receive a class. Intended for research and learning only.</p>
              <div className="mt-4 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
                {models?.map(m => <div key={m.id} className="rounded-xl border border-slate-200 p-4 dark:border-slate-700/70">
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="truncate font-semibold text-slate-900 dark:text-white">{m.id}</h3>
                    <span className="chip shrink-0 bg-slate-100 text-slate-600 dark:bg-slate-700 dark:text-slate-300">v{m.version}</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">Test images: {m.split_sizes?.test ?? 'not recorded'} · Patient-level separation not verified</p>
                  {m.dataset_digest && <p className="mt-0.5 truncate font-mono text-xs text-slate-400 dark:text-slate-500" title={m.dataset_digest}>dataset {m.dataset_digest.slice(0, 12)}…</p>}
                  <details className="mt-2">
                    <summary className="cursor-pointer text-xs font-medium text-brand-700 hover:underline dark:text-brand-300">Test metrics</summary>
                    <pre className="mt-2 max-h-64 overflow-auto rounded-lg bg-slate-50 p-3 text-xs dark:bg-slate-800/60 dark:text-slate-300">{JSON.stringify(m.test_metrics, null, 2)}</pre>
                  </details>
                </div>)}
                {models && !models.length && <p className="text-sm text-slate-500 dark:text-slate-400">No models installed yet.</p>}
              </div>
            </div>
          </section>
        </>}
      </main>

      <footer className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-slate-200 px-6 py-4 text-xs text-slate-500 dark:border-slate-700/70 dark:text-slate-400">
        <span>© {new Date().getFullYear()} PulmoScan · Research use only, not a medical device</span>
        <span className="ml-auto flex items-center gap-4">
          {apiVersion && <span className="font-mono">API v{apiVersion}</span>}
          <a className="hover:text-brand-700 hover:underline dark:hover:text-brand-300" href="/api/docs" target="_blank" rel="noreferrer">API docs</a>
          <a className="hover:text-brand-700 hover:underline dark:hover:text-brand-300" href="https://github.com/Ujjwalsi2/Lung-Cancer-Detection" target="_blank" rel="noreferrer">GitHub</a>
        </span>
      </footer>
    </div>
  </div>
}

function History({ user }: { user: User | null }) {
  const [entries, setEntries] = useState<HistoryEntry[] | null>(null)
  const [error, setError] = useState('')
  const load = () => fetch('/api/history', { headers: authHeaders() }).then(r => r.ok ? r.json() : Promise.reject()).then(setEntries).catch(() => setError('Cannot load history. Is the backend running?'))
  useEffect(() => { load() }, [])
  return <div className="card overflow-hidden">
    {user && <p className="border-b border-slate-100 px-4 py-2 text-xs text-slate-500 dark:border-slate-700/60 dark:text-slate-400">Showing predictions for <span className="font-medium">{user.email}</span></p>}
    {error && <p role="alert" className="m-4 rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800 dark:bg-red-900/30 dark:text-red-300">{error}</p>}
    {!entries?.length && <p className="p-6 text-sm text-slate-500 dark:text-slate-400">{entries ? (user ? 'No predictions yet for your account.' : 'No predictions yet.') : 'Loading…'}</p>}
    {!!entries?.length && <div className="overflow-x-auto">
      <table className="w-full text-left text-sm">
        <thead><tr className="border-b border-slate-200 bg-slate-50 text-xs uppercase tracking-wide text-slate-500 dark:border-slate-700/70 dark:bg-slate-800/50 dark:text-slate-400">
          <th className="px-4 py-3 font-semibold">Time (UTC)</th><th className="px-4 py-3 font-semibold">Model</th>
          <th className="px-4 py-3 font-semibold">Version</th><th className="px-4 py-3 font-semibold">Prediction</th>
          <th className="px-4 py-3 font-semibold">Top scores</th><th className="px-4 py-3 font-semibold">Image hash</th>
        </tr></thead>
        <tbody>{entries.map((h, i) => <tr key={i} className="border-b border-slate-100 last:border-0 hover:bg-slate-50 dark:border-slate-700/40 dark:hover:bg-slate-800/40">
          <td className="whitespace-nowrap px-4 py-3 text-slate-600 dark:text-slate-300">{h.created_at.replace('T', ' ').slice(0, 19)}</td>
          <td className="px-4 py-3 font-medium text-slate-800 dark:text-slate-200">{h.model_id}</td>
          <td className="px-4 py-3 text-slate-500 dark:text-slate-400">{h.version}</td>
          <td className="px-4 py-3"><span className="chip bg-brand-100 font-semibold text-brand-800 dark:bg-brand-600/25 dark:text-brand-200">{h.predicted_class}</span></td>
          <td className="px-4 py-3 text-slate-600 dark:text-slate-300">{Object.entries(h.scores).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([c, v]) => `${c} ${(v * 100).toFixed(1)}%`).join(', ')}</td>
          <td className="px-4 py-3 font-mono text-xs text-slate-400 dark:text-slate-500" title={h.image_sha256}>{h.image_sha256.slice(0, 10)}…</td>
        </tr>)}</tbody>
      </table>
    </div>}
  </div>
}

function adminHeaders(): Record<string, string> {
  const token = localStorage.getItem('admin_token')
  return { ...authHeaders(), ...(token ? { 'X-Admin-Token': token } : {}) }
}

function AdminImg({ id, className }: { id: string; className?: string }) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    let obj = ''
    fetch(`/api/admin/pending/${id}`, { headers: adminHeaders() })
      .then(r => r.ok ? r.blob() : Promise.reject())
      .then(b => { obj = URL.createObjectURL(b); setUrl(obj) })
      .catch(() => setUrl(''))
    return () => { if (obj) URL.revokeObjectURL(obj) }
  }, [id])
  return url ? <img src={url} alt="Scan waiting for a label" className={className} /> : null
}

function Training() {
  const [s, setS] = useState<{ classes: string[]; pending: string[]; status: string; started_at?: string; log: string } | null>(null)
  const [stats, setStats] = useState<Stats | null>(null)
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [bulkLabel, setBulkLabel] = useState('')
  const [error, setError] = useState('')
  const [needToken, setNeedToken] = useState(false)
  const [token, setToken] = useState('')
  const load = () => {
    fetch('/api/admin/state', { headers: adminHeaders() }).then(async r => {
      if (r.status === 403) { setNeedToken(true); throw new Error('forbidden') }
      if (!r.ok) throw new Error()
      setS(await r.json()); setNeedToken(false)
    }).catch(e => { if (e.message !== 'forbidden') setError('Cannot load training state. Is the backend running?') })
    fetch('/api/admin/stats', { headers: adminHeaders() }).then(r => r.ok ? r.json() : Promise.reject()).then(setStats).catch(() => {})
  }
  useEffect(() => { load(); const t = setInterval(load, 4000); return () => clearInterval(t) }, [])
  const call = async (path: string, method: string) => {
    const r = await fetch('/api/admin/' + path, { method, headers: adminHeaders() })
    if (r.status === 403) { setNeedToken(true); setError('Admin token required or incorrect.'); return }
    setError(r.ok ? '' : (await r.json()).detail?.message ?? 'Request failed.')
    load()
  }
  const saveToken = () => { localStorage.setItem('admin_token', token); setNeedToken(false); setError(''); load() }
  const bulk = async (action: 'label' | 'delete') => {
    for (const id of selected) {
      const r = await fetch(`/api/admin/pending/${id}${action === 'label' ? `?label=${encodeURIComponent(bulkLabel)}` : ''}`, { method: action === 'label' ? 'POST' : 'DELETE', headers: adminHeaders() })
      if (!r.ok) { setError((await r.json()).detail?.message ?? 'Request failed.'); break }
    }
    setSelected(new Set()); setBulkLabel(''); load()
  }
  const toggle = (id: string) => setSelected(prev => { const n = new Set(prev); n.has(id) ? n.delete(id) : n.add(id); return n })
  return <div className="space-y-5">
    {needToken && <div className="card flex flex-wrap items-center gap-3 p-4">
      <label className="text-sm font-medium text-slate-700 dark:text-slate-200">Admin token
        <input type="password" className="input ml-2" value={token} onChange={e => setToken(e.target.value)} /></label>
      <button className="btn-primary" onClick={saveToken}>Save</button>
      <button className="btn-secondary" onClick={() => { localStorage.removeItem('admin_token'); setToken('') }}>Forget</button>
    </div>}
    {error && <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-800 dark:bg-red-900/30 dark:text-red-300">{error}</p>}

    {stats && <div className="card p-5">
      <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Dataset overview</h2>
      <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {Object.entries(stats.classes).map(([c, n]) => {
          const total = n.base + n.new
          return <div key={c} className="rounded-xl border border-slate-200 p-3 dark:border-slate-700/70">
            <p className="truncate text-sm font-semibold text-slate-900 dark:text-white">{c}</p>
            <p className="mt-0.5 text-lg font-bold text-slate-900 dark:text-white">{total}<span className="ml-1 text-xs font-normal text-slate-400">images</span></p>
            <p className="text-xs text-slate-500 dark:text-slate-400">{n.base} base · {n.new} labeled</p>
            <div className="mt-2 flex h-1.5 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-700/60">
              <div className="bg-brand-500" style={{ width: `${(n.base / Math.max(total, 1)) * 100}%` }} />
            </div>
          </div>})}
        {!Object.keys(stats.classes).length && <p className="text-sm text-slate-500 dark:text-slate-400">No class folders in data/base yet.</p>}
      </div>
      <p className="mt-3 text-xs text-slate-500 dark:text-slate-400">Uploads: {Object.entries(stats.uploads).map(([k, v]) => `${v} ${k}`).join(', ') || 'none'}</p>
    </div>}

    <div className="card p-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Label queue</h2>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">Only label scans with a confirmed diagnosis, e.g. from a pathology report. Do not copy the model’s guess.</p>
        </div>
        {!s?.pending.length && <span className="chip bg-emerald-100 text-emerald-800 dark:bg-emerald-900/50 dark:text-emerald-300">Queue empty</span>}
      </div>
      {!!s?.pending.length && <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl bg-slate-50 p-3 dark:bg-slate-800/50">
        <select aria-label="Label selected scans" className="input" value={bulkLabel} onChange={e => setBulkLabel(e.target.value)}>
          <option value="" disabled>Confirmed diagnosis</option>{s.classes.map(c => <option key={c}>{c}</option>)}</select>
        <button className="btn-primary" disabled={!selected.size || !bulkLabel} onClick={() => bulk('label')}>Label {selected.size || ''} selected</button>
        <button className="btn-danger" disabled={!selected.size} onClick={() => bulk('delete')}>Delete selected</button>
        <span className="ml-auto text-xs text-slate-500 dark:text-slate-400">{selected.size} of {s.pending.length} selected</span>
      </div>}
      <div className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {s?.pending.map(id => <div key={id} className={`rounded-xl border p-3 transition-colors ${selected.has(id) ? 'border-brand-400 bg-brand-50/40 dark:border-brand-500 dark:bg-brand-600/10' : 'border-slate-200 dark:border-slate-700/70'}`}>
          <div className="mb-2 flex items-center gap-2">
            <input type="checkbox" aria-label={`Select scan ${id.slice(0, 8)}`} checked={selected.has(id)} onChange={() => toggle(id)} className="accent-brand-600" />
            <span className="font-mono text-xs text-slate-400">{id.slice(0, 8)}</span>
          </div>
          <div className="mb-2 flex h-40 items-center justify-center overflow-hidden rounded-lg bg-slate-100 dark:bg-slate-800">
            <AdminImg id={id} className="max-h-full max-w-full object-contain" />
          </div>
          <div className="flex gap-2">
            <select aria-label="Confirmed diagnosis" className="input flex-1" value="" onChange={e => call(`pending/${id}?label=${encodeURIComponent(e.target.value)}`, 'POST')}>
              <option value="" disabled>Confirmed diagnosis</option>{s.classes.map(c => <option key={c}>{c}</option>)}</select>
            <button className="btn-danger" onClick={() => call(`pending/${id}`, 'DELETE')}>Delete</button>
          </div>
        </div>)}
        {!s?.pending.length && <p className="text-sm text-slate-500 dark:text-slate-400">No scans waiting for a label.</p>}
      </div>
    </div>

    <div className="card p-5">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">Training run</h2>
        <StatusBadge status={s?.status} />
        <span className="text-xs text-slate-500 dark:text-slate-400">{s?.classes.length ? `${s.classes.length} classes` : 'no classes in data/base'}</span>
        {s?.started_at && <span className="text-xs text-slate-400">started {s.started_at.replace('T', ' ').slice(0, 16)}</span>}
        <button className="btn-primary ml-auto" disabled={!s || s.status === 'running' || s.classes.length < 2} onClick={() => call('train', 'POST')}>Start training</button>
      </div>
      {s?.status === 'interrupted' && <p className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-800 dark:bg-amber-900/30 dark:text-amber-300">The last training run was interrupted by a server restart. Check the log below.</p>}
      <pre className="mt-4 max-h-80 overflow-auto rounded-xl bg-ink-900 p-4 font-mono text-xs leading-relaxed text-slate-200">{s?.log || 'No training log yet.'}</pre>
    </div>
  </div>
}
