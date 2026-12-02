import { useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight, BookOpen, CheckCircle2, ChevronLeft, ChevronRight, Clock3, FileSpreadsheet, GraduationCap,
  LoaderCircle, RotateCcw, ShieldAlert, Sparkles, UploadCloud, Users, X,
} from 'lucide-react'
import {
  count, CsvButton, DataTable, DownloadLink, Empty, ErrorMessage, fixed, Heading, Metric,
  Panel, percent, Remote, request, Select, useRemote,
} from './ui.jsx'

const pages = {
  prediction: { title: 'Grade prediction', subtitle: 'Estimate a final mathematics grade using early learning and support indicators.', action: 'Estimate grade', Icon: GraduationCap },
  risk: { title: 'Risk intelligence', subtitle: 'Estimate the likelihood of a final grade below 10 and review potential support.', action: 'Assess risk', Icon: ShieldAlert },
  recommendations: { title: 'Smart recommendations', subtitle: 'Build an academic support plan with visible reasons, actions, and review periods.', action: 'Generate support plan', Icon: Sparkles },
}

const groups = [
  ['Learning patterns', ['studytime', 'failures', 'absences', 'traveltime']],
  ['Support and access', ['schoolsup', 'famsup', 'paid', 'activities', 'higher', 'internet']],
]

function StudentForm({ schema, profile, setProfile, action }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const fields = Object.fromEntries(schema.fields.map(field => [field.name, field]))
  const change = inputs => { setError(null); setProfile({ inputs, result: null }) }
  async function submit(event) {
    event.preventDefault()
    setError(null)
    setBusy(true)
    const submitted = profile.inputs
    try {
      const result = await request('/api/assessment', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(submitted),
      })
      setProfile(previous => previous.inputs === submitted ? { inputs: submitted, result } : previous)
    } catch (problem) {
      setError(problem.message)
    } finally {
      setBusy(false)
    }
  }
  return <Panel title="Student profile" description="Provide available information. Blank fields are imputed by the model." className="student-form" action={
    <button className="button compact" type="button" disabled={busy} onClick={() => change({ ...schema.sample })}><BookOpen size={15} /> Use example</button>
  }>
    <form onSubmit={submit}>
      {groups.map(([name, keys]) => <fieldset disabled={busy} key={name}>
        <legend>{name}</legend>
        <div className="form-grid">{keys.map(key => {
          const field = fields[key]
          const common = {
            name: key, value: profile.inputs[key] ?? '',
            onChange: event => change({ ...profile.inputs, [key]: event.target.value === '' ? null : event.target.value }),
          }
          return <label key={key}>{field.label}{field.options ? <Select {...common}>
            <option value="">Not provided</option>{field.options.map(option => <option key={option.value} value={option.value}>{option.label}</option>)}
          </Select> : <input {...common} type="number" min={field.range[0]} max={field.range[1]} step="1" placeholder="Not provided" />}</label>
        })}</div>
      </fieldset>)}
      {error && <ErrorMessage message={error} />}
      <div className="form-actions">
        <button type="submit" className="button primary" disabled={busy}>{busy ? <LoaderCircle className="spinner" size={16} /> : <Sparkles size={16} />}{busy ? 'Computing assessment…' : action}</button>
        <button type="button" className="button" disabled={busy} onClick={() => change({})}><RotateCcw size={15} /> Reset</button>
      </div>
    </form>
  </Panel>
}

export function LocalExplanation({ explanation, labels, risk = false }) {
  const [all, setAll] = useState(false)
  const unit = risk ? 'percentage points' : 'grade points'
  const value = risk ? percent : number => `${fixed(number)} / 20`
  const scale = risk ? 100 : 1
  const peak = Math.max(...explanation.contributions.map(row => Math.abs(row.Contribution)), 0.000001)
  const visible = all ? explanation.contributions : explanation.contributions.slice(0, 5)
  return <Panel title={risk ? 'What shaped the risk estimate?' : 'What shaped the grade estimate?'} description={`Interventional SHAP · ${unit}`}>
    <div className="explanation-anchor"><div><span>Training reference</span><strong>{value(explanation.baseline)}</strong></div><ArrowRight size={17} /><div><span>Student estimate</span><strong>{value(explanation.estimate)}</strong></div></div>
    <div className="contribution-list">
      {visible.map(row => <div className="contribution" key={row.Feature}>
        <span>{labels[row.Feature] || row.Feature}</span>
        <div className="contribution-track" aria-hidden="true"><i className={row.Contribution >= 0 ? 'positive' : 'negative'} style={{ '--size': `${Math.abs(row.Contribution) / peak * 50}%` }} /></div>
        <strong className={row.Contribution < 0 ? 'negative-text' : 'positive-text'}>{row.Contribution >= 0 ? '+' : '−'}{fixed(Math.abs(row.Contribution) * scale)}</strong>
      </div>)}
    </div>
    <p className="muted small">Effects sum to the change from {explanation.background_rows} reference training profiles. Positive values increase the estimate.</p>
    <button className="text-button" aria-expanded={all} onClick={() => setAll(!all)}>{all ? 'Show top 5 features' : `Show all ${explanation.contributions.length} features`}</button>
  </Panel>
}

function StudentResult({ result, mode, labels }) {
  const risk = mode === 'risk'
  return <Panel className="student-result" title={risk ? 'Academic risk estimate' : 'Estimated final grade'} action={<span className={`pill ${result.risk ? 'pill-amber' : 'pill-green'}`}>{result.risk ? 'Flagged for review' : 'Below review threshold'}</span>}>
    <div className="assessment-stat"><strong>{risk ? percent(result.probability) : fixed(result.grade)}</strong>{!risk && <span>/ 20</span>}</div>
    {risk ? <>
      <div className="risk-meter" role="meter" aria-label="Estimated academic risk" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(result.probability * 100)}>
        <div style={{ width: percent(result.probability, 4) }} /><i style={{ left: percent(result.threshold, 4) }} />
      </div>
      <div className="risk-meter-labels"><span>0%</span><span>Review threshold {percent(result.threshold, 0)}</span><span>100%</span></div>
      <p className="muted small">The classifier estimates risk of G3 below 10. Interpret this uncalibrated model score with classroom evidence.</p>
    </> : <p className="muted small">On held-out records, the mean absolute error was {fixed(result.grade_mae)} points. Individual errors can be larger.</p>}
    <div className="result-meta"><span>Behaviour cluster {result.cluster + 1}</span><span>{result.imputed} imputed inputs</span><span>Model {result.version}</span></div>
    <LocalExplanation explanation={result.explanations[risk ? 'classification' : 'regression']} labels={labels} risk={risk} />
  </Panel>
}

function Recommendations({ result, compact }) {
  const suggestions = compact ? result.recommendations.slice(0, 3) : result.recommendations
  return <Panel title="Suggested academic support" description="Review the triggering pattern before choosing an action." action={compact ? <Link className="button compact" to="/recommendations">Full support plan <ArrowRight size={15} /></Link> : <CsvButton name="studywise_support_plan.csv" content={result.csv}>Export support plan</CsvButton>}>
    <div className="recommendation-list">{suggestions.map(item => <article key={item.title} className="recommendation">
      <div className="recommendation-head"><h3>{item.title}</h3><span className={`pill ${item.priority === 'High' ? 'pill-amber' : ''}`}>{item.priority}</span></div>
      <p>{item.suggested_action}</p><small>{item.pattern} {item.reason}</small>
      <div className="monitor"><Clock3 size={14} /> {item.monitoring_period}</div>
    </article>)}</div>
  </Panel>
}

export function Assessment({ mode, profile, setProfile }) {
  const state = useRemote('/api/schema')
  const page = pages[mode]
  const { result } = profile
  const ResultIcon = page.Icon
  const rules = mode === 'recommendations'
  return <div className="page-stack">
    <Heading title={page.title} description={page.subtitle} action={result && !rules ? <CsvButton name="studywise_student_assessment.csv" content={result.csv}>Export assessment</CsvButton> : null} />
    <Remote state={state}>{schema => <>
      <div className="assessment-grid">
        <StudentForm schema={schema} profile={profile} setProfile={setProfile} action={page.action} />
        {result && !rules ? <StudentResult result={result} mode={mode} labels={schema.labels} /> : <Panel className="result-placeholder">
          <div className="placeholder-art"><ResultIcon size={35} strokeWidth={1.55} /></div>
          <h2>{result ? 'Student assessment' : 'Ready for a student profile'}</h2>
          {result ? <div className="score-list"><div><span>Estimated grade</span><strong>{fixed(result.grade)} / 20</strong></div><div><span>Estimated risk</span><strong>{percent(result.probability)}</strong></div><div><span>Behaviour cluster</span><strong>{result.cluster + 1}</strong></div></div> : <p>Complete the available fields or load an example to see this student’s assessment.</p>}
          <p className="muted small">The model uses ten learning and support indicators and excludes all period and final grades.</p>
          <Link to="/batch" className="text-button">Assess a cohort with CSV <ArrowRight size={15} /></Link>
        </Panel>}
      </div>
      {result && <Recommendations result={result} compact={!rules} />}
      {rules && <Panel title="How suggestions are selected" description="Rules use recorded inputs and model outputs for educator review.">
        <DataTable label="Recommendation rules" rows={[
          { Trigger: 'Risk score reaches the review threshold', Support: 'Academic advisor check-in' },
          { Trigger: 'Estimated grade below 10', Support: 'Review recent mathematics work' },
          { Trigger: 'Study time up to five hours weekly', Support: 'Personalised study schedule' },
          { Trigger: 'One or more previous class failures', Support: 'Subject-level tutoring' },
          { Trigger: 'Ten or more absences', Support: 'Attendance support' },
          { Trigger: 'Risk flag and unavailable school support', Support: 'Explore academic mentoring' },
          { Trigger: 'Unavailable family support or internet', Support: 'Peer learning or offline resources, respectively' },
          { Trigger: 'No targeted trigger', Support: 'Regular academic progress review' },
        ]} />
      </Panel>}
    </>}</Remote>
  </div>
}

const batchPageSize = 15

export function Batch() {
  const [file, setFile] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [page, setPage] = useState(1)
  const [error, setError] = useState(null)
  const state = useRemote('/api/schema')
  function pick(candidate, limit) {
    if (busy || !candidate) return
    setResult(null)
    setPage(1)
    if (!candidate.name.toLowerCase().endsWith('.csv') || candidate.size > limit) {
      setError('Choose a CSV file of 5 MB or smaller.')
      setFile(null)
      return
    }
    setError(null)
    setFile(candidate)
  }
  async function score() {
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      setResult(await request('/api/batch', { method: 'POST', headers: { 'Content-Type': 'text/csv' }, body: file }))
    } catch (problem) {
      setError(problem.message)
    } finally {
      setBusy(false)
    }
  }
  const visible = (page - 1) * batchPageSize
  const pages = Math.ceil((result?.scored || 0) / batchPageSize)
  return <div className="page-stack">
    <Heading title="Batch prediction" description="Upload a cohort to estimate grades, screen for academic risk, and export suggested support." action={<DownloadLink href="/api/reports/batch_template">CSV template</DownloadLink>} />
    <Remote state={state}>{schema => <Panel title="Upload student records" description={`UTF-8 CSV · Comma or semicolon separated · Up to ${count(schema.max_upload_rows)} records and 5 MB`}>
      <label className={`upload-zone ${dragging ? 'dragging' : ''}`} onDragOver={event => { event.preventDefault(); setDragging(true) }} onDragLeave={() => setDragging(false)} onDrop={event => {
        event.preventDefault(); setDragging(false); pick(event.dataTransfer.files[0], schema.max_upload_bytes)
      }}>
        <input className="file-input" type="file" accept=".csv,text/csv" aria-label="Student CSV" disabled={busy} onChange={event => { pick(event.target.files[0], schema.max_upload_bytes); event.target.value = '' }} />
        <span className="upload-icon"><UploadCloud size={24} /></span><strong>Choose a CSV or drop it here</strong><small>Use the template headers. Leave unavailable values blank.</small>
      </label>
      {file && <div className="selected-file"><FileSpreadsheet size={20} /><div><strong>{file.name}</strong><span>{Math.max(1, Math.ceil(file.size / 1024))} KB</span></div><button className="icon-button" aria-label="Remove file" disabled={busy} onClick={() => { setFile(null); setResult(null); setError(null) }}><X size={17} /></button></div>}
      {error && <ErrorMessage message={error} />}
      <div className="form-actions"><button className="button primary" disabled={!file || busy} onClick={score}>{busy ? <LoaderCircle className="spinner" size={17} /> : <Sparkles size={17} />}{busy ? 'Scoring records…' : 'Run batch prediction'}</button></div>
    </Panel>}</Remote>
    {result && <>
      <div className="metric-grid">
        <Metric icon={Users} value={count(result.rows_read)} label="Rows read" />
        <Metric icon={CheckCircle2} value={count(result.scored)} label="Records scored" color="green" />
        <Metric icon={ShieldAlert} value={count(result.flagged)} label="Flagged for review" color="amber" />
        <Metric icon={FileSpreadsheet} value={count(result.invalid)} label="Invalid rows" color="blue" />
      </div>
      {result.invalid > 0 && <Panel title="Validation results" description="Each issue includes the physical line number in the uploaded CSV." action={<CsvButton name="studywise_validation.csv" content={result.errors_csv}>Export validation report</CsvButton>}>
        <DataTable rows={result.errors} label="CSV validation errors" format={value => fixed(value, 0)} />
      </Panel>}
      <Panel title="Batch assessments" description={`Model ${result.version} · Reports include support suggestions for each scored record.`} action={result.scored > 0 && <CsvButton name="studywise_batch_predictions.csv" content={result.csv}>Export predictions</CsvButton>}>
        {result.scored ? <>
          <DataTable rows={result.results.slice(visible, visible + batchPageSize)} label="Batch prediction results" format={(value, column) => column === 'Estimated risk probability' ? percent(value) : fixed(value, column === 'CSV line' ? 0 : 2)} />
          <div className="pagination"><span>Page {page} of {pages}</span><button className="icon-button" aria-label="Previous results page" onClick={() => setPage(page - 1)} disabled={page <= 1}><ChevronLeft size={18} /></button><button className="icon-button" aria-label="Next results page" onClick={() => setPage(page + 1)} disabled={page >= pages}><ChevronRight size={18} /></button></div>
        </> : <Empty title="No valid student records" detail="Correct the listed CSV issues and upload the file again." />}
      </Panel>
    </>}
  </div>
}
