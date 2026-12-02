import { useEffect, useState } from 'react'
import { AlertCircle, ChevronDown, CircleHelp, Download, LoaderCircle } from 'lucide-react'

export const PALETTE = ['#8c80ff', '#49c9f0', '#69e3b9', '#f2b56e', '#e78bca', '#75a5ff', '#d5db77', '#ed8799']
const integers = new Intl.NumberFormat('en-US')
export const count = value => value == null ? '—' : integers.format(value)
export const fixed = (value, digits = 2) => typeof value === 'number' ? value.toFixed(digits) : (value ?? '—')
export const percent = (value, digits = 1) => value == null ? '—' : `${(value * 100).toFixed(digits)}%`

export async function request(path, options) {
  const response = await fetch(path, options)
  const payload = await response.json()
  if (!response.ok) throw new Error(payload.error || 'The request could not be completed.')
  return payload
}

export function useRemote(path) {
  const [result, setResult] = useState(null)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    request(path, { signal: controller.signal })
      .then(data => setResult({ path, attempt, data }))
      .catch(error => {
        if (!controller.signal.aborted) setResult({ path, attempt, error: error.message })
      })
    return () => controller.abort()
  }, [path, attempt])
  return {
    loading: Boolean(path && (result?.path !== path || result.attempt !== attempt)),
    data: result?.path === path && result.attempt === attempt ? result.data : null,
    error: result?.path === path && result.attempt === attempt ? result.error : null,
    retry: () => setAttempt(value => value + 1),
  }
}

export function Loading({ label = 'Loading workspace data' }) {
  return <div className="feedback" role="status"><LoaderCircle size={18} className="spinner" />{label}…</div>
}

export function ErrorMessage({ message, retry }) {
  return <div className="feedback error" role="alert"><AlertCircle size={18} /><span>{message}</span>{retry && <button className="button compact" onClick={retry}>Retry</button>}</div>
}

export function Remote({ state, children }) {
  if (state.error) return <ErrorMessage message={state.error} retry={state.retry} />
  if (state.loading || !state.data) return <Loading />
  return children(state.data)
}

export function Heading({ title, description, action }) {
  return <div className="heading"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{action && <div className="heading-action">{action}</div>}</div>
}

export function Panel({ title, description, action, children, className = '' }) {
  return <section className={`panel ${className}`}>
    {(title || action) && <div className="panel-header"><div>{title && <h2>{title}</h2>}{description && <p>{description}</p>}</div>{action}</div>}
    {children}
  </section>
}

export function Metric({ label, value, unit, detail, icon: Icon, color = 'violet' }) {
  return <article className={`metric tone-${color}`}>
    <div className="metric-top">{Icon && <div className="metric-icon"><Icon size={19} strokeWidth={1.9} /></div>}<span>{label}</span></div>
    <div className="metric-value">{value}{unit && <small>{unit}</small>}</div>
    {detail && <p>{detail}</p>}
  </article>
}

export function Select({ children, ...props }) {
  return <span className="select-wrap"><select {...props}>{children}</select><ChevronDown size={15} aria-hidden="true" /></span>
}

export function Segments({ options, value, onChange, label }) {
  return <div className="segments" role="group" aria-label={label}>
    {options.map(([id, text]) => <button key={id} type="button" aria-pressed={id === value} onClick={() => onChange(id)}>{text}</button>)}
  </div>
}

export function DataTable({ rows, columns = Object.keys(rows[0] ?? {}), format = fixed, label = 'Data table' }) {
  if (!rows.length) return <Empty title="No matching records" detail="Adjust the filters or choose a different view." />
  return <div className="table-wrap" tabIndex={0} role="region" aria-label={label}>
    <table><thead><tr>{columns.map(column => <th key={column} scope="col">{column}</th>)}</tr></thead>
      <tbody>{rows.map((row, index) => <tr key={index}>{columns.map(column => <td key={column}>{format(row[column], column, row)}</td>)}</tr>)}</tbody>
    </table>
  </div>
}

export function Empty({ title, detail, children }) {
  return <div className="empty"><CircleHelp size={25} /><strong>{title}</strong><p>{detail}</p>{children}</div>
}

export function DownloadLink({ href, children }) {
  return <a className="button" href={href}><Download size={16} />{children}</a>
}

export function CsvButton({ name, content, children }) {
  function download() {
    const url = URL.createObjectURL(new Blob([content], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = name
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }
  return <button type="button" className="button" onClick={download}><Download size={16} />{children}</button>
}

export function formatDate(date) {
  return date ? new Intl.DateTimeFormat('en-GB', { dateStyle: 'medium', timeStyle: 'short', timeZone: 'UTC' }).format(new Date(date)) + ' UTC' : '—'
}
