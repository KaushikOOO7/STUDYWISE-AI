import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, BarChart3, BookOpen, ChevronLeft, ChevronRight, Database, GraduationCap, Network, ShieldAlert, Sparkles, Users } from 'lucide-react'
import { Bars, HeroArtwork, RiskRing } from './charts.jsx'
import { count, DataTable, DownloadLink, Empty, fixed, Heading, Metric, Panel, percent, Remote, Segments, Select, useRemote } from './ui.jsx'

const periods = [['G1', 'First period'], ['G2', 'Second period'], ['G3', 'Final grade']]
const studyOptions = ['Under 2 hours', '2–5 hours', '5–10 hours', 'Over 10 hours']

function GradeChart({ cohort }) {
  const [period, setPeriod] = useState('G3')
  return <Panel title="Grade distribution" description="Student counts by recorded grade" className="grade-panel" action={
    <Select aria-label="Grade period" value={period} onChange={event => setPeriod(event.target.value)}>{periods.map(([name, label]) => <option key={name} value={name}>{label}</option>)}</Select>
  }>
    <Bars data={cohort.distribution[period]} height={222} colors={row => row.label < 10 ? '#594cb0' : '#8d80fa'} labelInterval={1} />
    <div className="chart-legend"><span><i className="dot" style={{ '--dot': '#594cb0' }} />Below 10</span><span><i className="dot" style={{ '--dot': '#8d80fa' }} />10 or above</span><span className="chart-axis-label">Grade / 20</span></div>
  </Panel>
}

function CohortMetrics({ cohort, models }) {
  return <div className="metric-grid">
    <Metric label="Student records" icon={Users} value={count(cohort.total)} detail={`${count(cohort.schools)} ${cohort.schools === 1 ? 'school' : 'schools'} in this cohort`} />
    <Metric label="Average final grade" icon={GraduationCap} value={fixed(cohort.mean_grade, 1)} unit="/ 20" detail="Recorded mathematics results" color="blue" />
    <Metric label="Observed at risk" icon={ShieldAlert} value={percent(cohort.total ? cohort.at_risk / cohort.total : null)} detail={`${count(cohort.at_risk)} final grades below 10`} color="amber" />
    {models ? <Metric label="Behaviour clusters" icon={Network} value={count(models.clustering.cluster_count)} detail={`K-Means · silhouette ${fixed(models.clustering.silhouette, 3)}`} color="green" /> :
      <Metric label="Median absences" icon={BarChart3} value={fixed(cohort.median_absences, 0)} detail="Recorded absences per student" color="green" />}
  </div>
}

function CohortInsights({ cohort, topFeature }) {
  const failure = cohort.insights.previous_failures
  const gap = failure.with != null && failure.without != null ? failure.with - failure.without : null
  return <Panel title="Cohort insights" description="Patterns in observed outcomes" className="insights-panel">
    <div className="insight-item"><span className="insight-icon"><Sparkles size={17} /></span><div><strong>Previous class failures</strong>
      <p>{gap == null ? 'Both comparison groups are needed to estimate a grade difference.' : <>Students with previous failures averaged <b>{fixed(failure.with, 1)}/20</b> across {count(failure.with_count)} records. The {count(failure.without_count)} students with zero previous failures averaged <b>{fixed(failure.without, 1)}/20</b>.</>}</p></div></div>
    <div className="insight-item"><span className="insight-icon blue"><BarChart3 size={17} /></span><div><strong>Attendance and follow-up</strong>
      <p><b>{count(cohort.insights.frequent_absences)} of {count(cohort.total)}</b> students recorded at least 10 absences.</p></div></div>
    {topFeature && topFeature.Importance > 0 && <div className="insight-item"><span className="insight-icon"><Sparkles size={17} /></span><div><strong>What the grade model relies on</strong>
      <p>Shuffling <b>{(topFeature.Label ?? topFeature.Feature).toLowerCase()}</b> increased held-out grade error by {fixed(topFeature.Importance)} points on average. <Link className="inline-link" to="/explainability">Explore feature rankings</Link></p></div></div>}
  </Panel>
}

export function Overview() {
  const state = useRemote('/api/dashboard')
  const explanation = useRemote('/api/explainability')
  const topFeature = explanation.data?.regression.importance[0]
  return <div className="page-stack overview">
    <section className="hero">
      <HeroArtwork />
      <div className="hero-content">
        <div className="hero-context"><BookOpen size={15} /> UCI STUDENT PERFORMANCE <span /> MATHEMATICS</div>
        <h1>Student success <span>overview</span></h1>
        <p>Explore academic outcomes, estimate emerging risk, and spot where students may benefit from earlier support.</p>
        <div className="hero-actions"><Link className="button primary" to="/prediction"><Sparkles size={17} /> Run a prediction <ArrowRight size={16} /></Link><Link className="button hero-secondary" to="/dataset"><Database size={16} /> Explore dataset</Link></div>
      </div>
    </section>
    <Remote state={state}>{({ cohort, models, source }) => <>
      <CohortMetrics cohort={cohort} models={models} />
      <div className="chart-grid overview-charts">
        <GradeChart cohort={cohort} />
        <Panel title="Observed academic risk" description="Final grade threshold · G3 below 10"><RiskRing cohort={cohort} /></Panel>
      </div>
      <div className="chart-grid">
        <CohortInsights cohort={cohort} topFeature={topFeature} />
        <Panel title="Validation snapshot" description="Results on held-out student records" action={<Link className="icon-button" aria-label="Open model laboratory" to="/models"><ArrowRight size={17} /></Link>}>
          {models ? <div className="score-list">
            <div><span>Grade MAE</span><strong>{fixed(models.regression.test_metrics.MAE)} <small>points</small></strong></div>
            <div><span>Risk ROC-AUC</span><strong>{fixed(models.classification.test_metrics.ROC_AUC, 3)}</strong></div>
            <div><span>Risk recall</span><strong>{percent(models.classification.test_metrics.Recall)}</strong></div>
          </div> : <Empty title="Models unavailable" detail="Train the local model bundle to populate validation results." />}
        </Panel>
      </div>
      <footer className="page-footer">Historical records from two schools in Portugal. Estimates and support suggestions require educator review. <a href={source.url} target="_blank" rel="noreferrer">View UCI source <ArrowRight size={13} /></a></footer>
    </>}</Remote>
  </div>
}

function CohortFilters({ onApply }) {
  const [draft, setDraft] = useState({})
  const set = event => setDraft(previous => ({ ...previous, [event.target.name]: event.target.value }))
  function submit(event) {
    event.preventDefault()
    onApply(Object.fromEntries(Object.entries(draft).filter(([, value]) => value !== '')))
  }
  return <form className="panel filters" onSubmit={submit}>
    <label>School<Select name="school" value={draft.school ?? ''} onChange={set}><option value="">All schools</option><option value="GP">Gabriel Pereira (GP)</option><option value="MS">Mousinho da Silveira (MS)</option></Select></label>
    <label>Weekly study time<Select name="studytime" value={draft.studytime ?? ''} onChange={set}><option value="">All study bands</option>{studyOptions.map((label, index) => <option key={label} value={index + 1}>{label}</option>)}</Select></label>
    <label>Minimum G3<input type="number" name="min_grade" min="0" max={draft.max_grade || 20} placeholder="0" value={draft.min_grade ?? ''} onChange={set} /></label>
    <label>Maximum G3<input type="number" name="max_grade" min={draft.min_grade || 0} max="20" placeholder="20" value={draft.max_grade ?? ''} onChange={set} /></label>
    <div className="filter-actions"><button className="button primary" type="submit">Apply filters</button><button className="button" type="button" onClick={() => { setDraft({}); onApply({}) }}>Reset</button></div>
  </form>
}

export function Analytics() {
  const [filters, setFilters] = useState({})
  const query = new URLSearchParams(filters)
  const analytics = useRemote(`/api/analytics?${query}`)
  return <div className="page-stack">
    <Heading title="Student analytics" description="Compare recorded grades, attendance and support across the mathematics cohort." action={<DownloadLink href={`/api/dataset/export?${query}`}>Export cohort</DownloadLink>} />
    <CohortFilters onApply={setFilters} />
    <Remote state={analytics}>{({ cohort }) => cohort.total ? <>
      <CohortMetrics cohort={cohort} />
      <div className="chart-grid overview-charts"><GradeChart cohort={cohort} /><Panel title="Observed academic risk" description="Final grade threshold · G3 below 10"><RiskRing cohort={cohort} /></Panel></div>
      <div className="equal-grid">
        <Panel title="Final grades by study time" description="Mean G3 by reported weekly study band"><Bars data={cohort.study} value="grade" name="Mean final grade" integer={false} domain={[0, 20]} /></Panel>
        <Panel title="Recorded absences" description="Student counts by absence band"><Bars data={cohort.absences} color="#4ebcf2" /></Panel>
        <Panel title="Mean grade by period" description="Observed grades out of 20"><Bars data={cohort.periods} value="grade" name="Mean grade" integer={false} domain={[0, 20]} /></Panel>
        <CohortInsights cohort={cohort} />
        <Panel title="School support" description="Mean G3 by reported academic support"><Bars data={cohort.school_support} value="grade" name="Mean final grade" integer={false} domain={[0, 20]} /></Panel>
        <Panel title="Family education support" description="Mean G3 by reported family support"><Bars data={cohort.family_support} value="grade" name="Mean final grade" integer={false} domain={[0, 20]} /></Panel>
      </div>
    </> : <Panel><Empty title="No matching students" detail="Broaden the filters to view cohort statistics." /></Panel>}</Remote>
  </div>
}

const previewColumns = ['school', 'studytime', 'failures', 'absences', 'schoolsup', 'famsup', 'G1', 'G2', 'G3']
const datasetTabs = [['preview', 'Data preview'], ['distribution', 'Feature distribution'], ['quality', 'Data quality']]

export function Dataset() {
  const [filters, setFilters] = useState({})
  const [page, setPage] = useState(1)
  const [field, setField] = useState('G3')
  const [tab, setTab] = useState('preview')
  const [allFields, setAllFields] = useState(false)
  const query = new URLSearchParams(filters)
  const state = useRemote(`/api/dataset?${new URLSearchParams({ ...filters, page, field })}`)
  return <div className="page-stack">
    <Heading title="Dataset explorer" description="Inspect the UCI mathematics records, field distributions, and data quality." action={<DownloadLink href={`/api/dataset/export?${query}`}>Export dataset</DownloadLink>} />
    <CohortFilters onApply={value => { setFilters(value); setPage(1) }} />
    <Remote state={state}>{data => <>
      <div className="metric-grid">
        <Metric label="Matching records" value={count(data.total)} icon={Users} />
        <Metric label="Schema columns" value={count(data.columns.length)} icon={Database} color="blue" />
        <Metric label="Missing values" value={count(data.missing)} icon={BarChart3} color="amber" />
        <Metric label="Duplicate records" value={count(data.duplicates)} icon={BookOpen} color="green" />
      </div>
      <Panel title="Mathematics records" action={<Segments options={datasetTabs} value={tab} onChange={setTab} label="Dataset views" />}>
        {tab === 'preview' && <>
          <div className="table-controls"><span>{count(data.total)} matching records</span><label className="check-label"><input type="checkbox" checked={allFields} onChange={event => setAllFields(event.target.checked)} /> Show all fields</label></div>
          <DataTable rows={data.rows} columns={allFields ? data.columns : previewColumns} format={value => fixed(value, 0)} label="Student dataset preview" />
          <div className="pagination"><span>Page {data.page} of {data.pages}</span><button className="icon-button" aria-label="Previous page" disabled={data.page <= 1} onClick={() => setPage(data.page - 1)}><ChevronLeft size={18} /></button><button className="icon-button" aria-label="Next page" disabled={data.page >= data.pages} onClick={() => setPage(data.page + 1)}><ChevronRight size={18} /></button></div>
        </>}
        {tab === 'distribution' && <>
          <label className="field-choice">Dataset field<Select value={field} onChange={event => setField(event.target.value)}>{data.columns.map(name => <option key={name}>{name}</option>)}</Select></label>
          <div className="chart-grid"><Bars data={data.distribution} height={290} /><DataTable rows={data.statistics} label={`Summary statistics for ${field}`} /></div>
        </>}
        {tab === 'quality' && <DataTable rows={data.quality} format={value => fixed(value, 0)} label="Missing values and field types" />}
      </Panel>
    </>}</Remote>
  </div>
}
