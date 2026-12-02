import React, { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import {
  Activity, ArrowRight, BarChart3, BookOpen, BrainCircuit, ChevronRight, Database,
  FlaskConical, GraduationCap, LayoutDashboard, Menu, Network, Search, ShieldAlert,
  Sparkles, UploadCloud, X,
} from 'lucide-react'
import '@fontsource-variable/inter'
import '@fontsource-variable/bricolage-grotesque'
import './styles.css'
import { useRemote } from './ui.jsx'
import { Overview, Analytics, Dataset } from './cohort.jsx'
import { Assessment, Batch } from './assessment.jsx'
import { Behaviour, Explainability, Laboratory } from './models.jsx'

const groups = [
  ['Workspace', [
    ['/', 'Overview', LayoutDashboard],
    ['/analytics', 'Student analytics', BarChart3],
    ['/dataset', 'Dataset explorer', Database],
  ]],
  ['Intelligence', [
    ['/prediction', 'Grade prediction', GraduationCap],
    ['/risk', 'Risk intelligence', ShieldAlert],
    ['/behaviour', 'Behaviour intelligence', Network],
    ['/explainability', 'Explainable AI', BrainCircuit],
    ['/recommendations', 'Smart recommendations', Sparkles],
  ]],
  ['Operations', [
    ['/batch', 'Batch prediction', UploadCloud],
    ['/models', 'Model laboratory', FlaskConical],
  ]],
]
const pages = groups.flatMap(([, items]) => items)

function WorkspaceSearch({ dialog }) {
  const [query, setQuery] = useState('')
  const matches = pages.filter(([, label]) => label.toLowerCase().includes(query.trim().toLowerCase()))
  return <dialog className="search-dialog" ref={dialog} onClose={() => setQuery('')} aria-label="Search workspace">
    <div className="search-entry">
      <Search size={20} />
      <input autoFocus aria-label="Search pages" placeholder="Search workspace pages…" value={query} onChange={event => setQuery(event.target.value)} />
      <button className="icon-button" type="button" aria-label="Close search" onClick={() => dialog.current.close()}><X size={18} /></button>
    </div>
    <div className="search-results">
      {matches.map(([path, label, Icon]) => <Link key={path} to={path} onClick={() => dialog.current.close()}><Icon size={17} />{label}<ArrowRight size={15} /></Link>)}
      {matches.length === 0 && <p>No pages match “{query}”.</p>}
    </div>
  </dialog>
}

function Workspace() {
  const { pathname } = useLocation()
  const [menu, setMenu] = useState(false)
  const [profile, setProfile] = useState({ inputs: {}, result: null })
  const health = useRemote('/api/health')
  const dialog = useRef(null)
  const title = pages.find(([path]) => path === pathname)?.[1] ?? 'Page unavailable'
  useEffect(() => {
    setMenu(false)
    window.scrollTo(0, 0)
    document.title = `${title} · STUDYWISE AI`
  }, [pathname, title])
  useEffect(() => {
    function searchShortcut(event) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        if (!dialog.current.open) dialog.current.showModal()
      }
      if (event.key === 'Escape') setMenu(false)
    }
    window.addEventListener('keydown', searchShortcut)
    return () => window.removeEventListener('keydown', searchShortcut)
  }, [])
  const assessment = { profile, setProfile }
  return <div className="workspace">
    <a className="skip-link" href="#main">Skip to content</a>
    {menu && <button className="menu-scrim" aria-label="Close navigation" onClick={() => setMenu(false)} />}
    <aside className={`sidebar ${menu ? 'sidebar-open' : ''}`} id="navigation">
      <Link className="brand" to="/" onClick={() => setMenu(false)} aria-label="Studywise AI home">
        <span className="brand-mark"><BookOpen size={21} strokeWidth={2.3} /><Sparkles size={12} strokeWidth={2.8} /></span>
        <span><strong>Studywise<span className="brand-ai"> AI</span></strong><small>Learning intelligence</small></span>
      </Link>
      <nav aria-label="Workspace navigation">
        {groups.map(([group, items]) => <div className="nav-group" key={group}>
          <h2>{group}</h2>
          {items.map(([path, label, Icon]) => <NavLink className="nav-link" key={path} to={path} end onClick={() => setMenu(false)}>
            <Icon size={17} strokeWidth={1.8} /><span>{label}</span>
          </NavLink>)}
        </div>)}
      </nav>
      <Link className="sidebar-source" to="/dataset" onClick={() => setMenu(false)}>
        <span className="source-icon"><Database size={16} /></span>
        <span><strong>UCI Mathematics</strong><small>{health.data?.dataset ? 'Dataset connected' : 'Dataset explorer'}</small></span>
        <ChevronRight size={15} className="source-arrow" />
      </Link>
    </aside>
    <div className="workspace-body">
      <header className="topbar">
        <div className="breadcrumbs">
          <button className="icon-button mobile-menu" aria-label={menu ? 'Close navigation' : 'Open navigation'} aria-expanded={menu} aria-controls="navigation" onClick={() => setMenu(!menu)}>{menu ? <X size={21} /> : <Menu size={21} />}</button>
          <Link to="/" className="workspace-crumb">Workspace</Link><ChevronRight size={14} className="workspace-crumb" /><span>{title}</span>
        </div>
        <div className="top-actions">
          <button className="search-button" onClick={() => dialog.current.showModal()} aria-label="Search workspace"><Search size={17} /><span>Search workspace</span><kbd>Ctrl K</kbd></button>
          <Link to="/models" className={`model-state ${health.data?.models ? 'online' : ''}`}>
            <Activity size={15} /><span>{health.loading ? 'Checking models' : health.data?.models ? 'Models online' : 'Models unavailable'}</span>
          </Link>
        </div>
      </header>
      <main className="main" id="main">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/analytics" element={<Analytics />} />
          <Route path="/dataset" element={<Dataset />} />
          <Route path="/prediction" element={<Assessment key="prediction" mode="prediction" {...assessment} />} />
          <Route path="/risk" element={<Assessment key="risk" mode="risk" {...assessment} />} />
          <Route path="/behaviour" element={<Behaviour />} />
          <Route path="/explainability" element={<Explainability profile={profile} />} />
          <Route path="/recommendations" element={<Assessment key="recommendations" mode="recommendations" {...assessment} />} />
          <Route path="/batch" element={<Batch />} />
          <Route path="/models" element={<Laboratory />} />
          <Route path="*" element={<div className="panel"><h1>Page unavailable</h1><Link className="button" to="/">Back to overview <ArrowRight size={16} /></Link></div>} />
        </Routes>
      </main>
    </div>
    <WorkspaceSearch dialog={dialog} />
  </div>
}

createRoot(document.getElementById('root')).render(<BrowserRouter><Workspace /></BrowserRouter>)
