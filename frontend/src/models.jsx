import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowRight, BarChart3, BrainCircuit, GraduationCap, Layers3, Network, ShieldAlert, Target } from 'lucide-react'
import { Curve, ScatterPoints } from './charts.jsx'
import { LocalExplanation } from './assessment.jsx'
import { count, DataTable, DownloadLink, Empty, fixed, formatDate, Heading, Metric, PALETTE, Panel, percent, Remote, Segments, Select, useRemote } from './ui.jsx'

export function Behaviour() {
  const state = useRemote('/api/clusters')
  const [selected, setSelected] = useState('all')
  return <div className="page-stack">
    <Heading title="Behaviour intelligence" description="Explore K-Means groups formed from study habits, attendance, and learning support." action={<DownloadLink href="/api/reports/cluster_profiles">Export cluster profiles</DownloadLink>} />
    <Remote state={state}>{data => <>
      <div className="metric-grid three">
        <Metric label="Behaviour clusters" value={data.count} icon={Network} detail={`${count(data.pca.length)} student records profiled`} />
        <Metric label="Silhouette score" value={fixed(data.silhouette, 3)} icon={Target} detail="Selected K-Means fit" color="blue" />
        <Metric label="PCA variance captured" value={percent(data.variance)} icon={Layers3} detail="First two principal components" color="green" />
      </div>
      <div className="chart-grid">
        <Panel title="Student behaviour map" description="PCA projection of the K-Means input space · PC1 × PC2" action={<Select value={selected} onChange={event => setSelected(event.target.value)} aria-label="Visible clusters">
          <option value="all">All clusters</option>{data.distribution.map(group => <option key={group.Cluster} value={group.Cluster}>Cluster {group.Cluster + 1}</option>)}
        </Select>}>
          <ScatterPoints x="PC1" y="PC2" series={data.distribution.filter(group => selected === 'all' || Number(selected) === group.Cluster).map(group => ({
            name: `Cluster ${group.Cluster + 1}`, color: PALETTE[group.Cluster], data: data.pca.filter(point => point.Cluster === group.Cluster),
          }))} />
        </Panel>
        <Panel title="Behaviour profiles" description="Most distinct traits relative to the full cohort">
          <div className="cluster-list">{data.distribution.map(group => <button type="button" className="cluster-card" aria-pressed={selected === String(group.Cluster)} key={group.Cluster} onClick={() => setSelected(selected === String(group.Cluster) ? 'all' : String(group.Cluster))}>
            <div><i className="dot" style={{ '--dot': PALETTE[group.Cluster] }} /><strong>Cluster {group.Cluster + 1}</strong><span>{count(group.Count)} students</span></div><p>{group.Profile}</p>
          </button>)}</div>
          <p className="muted small">K-Means uses nine behavioural inputs. The three grade fields are excluded from both clustering and PCA.</p>
        </Panel>
      </div>
      <Panel title="Cluster feature profiles" description="Numeric averages and the share that answered yes within each group.">
        <DataTable rows={data.profiles} label="Cluster profiles" format={(value, field) => field === 'Cluster' ? value + 1 : field.includes('(yes share)') ? percent(value) : fixed(value)} />
      </Panel>
      <Panel title="Cluster diagnostics" description="The highest silhouette score determines the selected cluster count.">
        <DataTable rows={data.diagnostics} label="K-Means silhouette and inertia comparison" format={(value, field) => fixed(value, field === 'Clusters' ? 0 : 3)} />
      </Panel>
    </>}</Remote>
  </div>
}

const modules = [['regression', 'Grade model'], ['classification', 'Risk model']]

export function Explainability({ profile }) {
  const state = useRemote('/api/explainability')
  const schema = useRemote('/api/schema')
  const [module, setModule] = useState('regression')
  const risk = module === 'classification'
  const labels = schema.data?.labels ?? {}
  return <div className="page-stack">
    <Heading title="Explainable AI" description="Review which inputs influence model performance and individual estimates." action={<DownloadLink href="/api/reports/feature_importance">Export feature importance</DownloadLink>} />
    <Remote state={state}>{data => {
      const { model, importance, native } = data[module]
      const peak = Math.max(...importance.map(row => Math.abs(row.Importance)), 0.000001)
      return <>
        <Panel title="Permutation feature importance" description={`${model} · Change in held-out ${risk ? 'average precision' : 'MAE in grade points'} when an input is shuffled`} action={<Segments options={modules} value={module} onChange={setModule} label="Model to explain" />}>
          <div className="ranking-list">{importance.map(row => <div className="ranking" key={row.Feature}>
            <span>{row.Label ?? labels[row.Feature] ?? row.Feature}</span><div className="ranking-track" aria-hidden="true"><i className={row.Importance < 0 ? 'negative' : 'positive'} style={{ width: `${Math.abs(row.Importance) / peak * 100}%` }} /></div><strong>{fixed(row.Importance, 3)}</strong><small>± {fixed(row.Std, 3)}</small>
          </div>)}</div>
          <p className="muted small">Ten shuffles per input. Positive values indicate worse performance after shuffling. The spread reflects variation across shuffles.</p>
        </Panel>
        {profile.result ? <LocalExplanation explanation={profile.result.explanations[module]} labels={labels} risk={risk} /> : <Panel title="Individual prediction explanation">
          <Empty title="Run a student assessment" detail="See how each input moved a grade or risk estimate from a fixed training reference."><Link className="button primary" to="/prediction"><BrainCircuit size={16} /> Open grade prediction <ArrowRight size={15} /></Link></Empty>
        </Panel>}
        {native.length > 0 && <details className="panel details-panel"><summary>Estimator-specific feature scores</summary><p className="muted small">These scores describe encoded inputs inside the selected estimator.</p><DataTable rows={native} label="Scores for encoded model features" format={(value, field) => fixed(value, field === 'Value' ? 4 : 2)} /></details>}
      </>
    }}</Remote>
  </div>
}

const riskCurves = [
  { id: 'roc', label: 'ROC', x: 'False positive rate', y: 'True positive rate', diagonal: true },
  { id: 'precision_recall', label: 'Precision–recall', x: 'Recall', y: 'Precision' },
  { id: 'calibration', label: 'Reliability', x: 'Mean estimated risk', y: 'Observed risk fraction', diagonal: true },
]

function Confusion({ matrix, threshold }) {
  return <Panel title="Confusion matrix" description={`Observed G3 below 10 · Flag threshold ${percent(threshold, 0)}`}>
    <div className="table-wrap"><table className="confusion" aria-label="Confusion matrix on the holdout set">
      <thead><tr><th scope="col">Observed</th><th scope="col">Below threshold</th><th scope="col">Flagged</th></tr></thead>
      <tbody><tr><th scope="row">G3 ≥ 10</th><td className="matrix-good">{matrix[0][0]}</td><td className="matrix-warn">{matrix[0][1]}</td></tr>
        <tr><th scope="row">G3 &lt; 10</th><td className="matrix-warn">{matrix[1][0]}</td><td className="matrix-good">{matrix[1][1]}</td></tr></tbody>
    </table></div>
    <p className="muted small">{matrix[1][0]} at-risk students scored below the threshold. {matrix[0][1]} students with G3 ≥ 10 were flagged.</p>
  </Panel>
}

function HoldoutMetrics({ selected, baseline, kind }) {
  const normalized = ['Accuracy', 'Precision', 'Recall', 'F1']
  const rows = Object.entries(selected).map(([name, value]) => ({ Metric: name === 'R2' ? 'R²' : name === 'ROC_AUC' ? 'ROC-AUC' : name, 'Selected model': value, Baseline: baseline[name] }))
  return <Panel title="Holdout metrics" description={kind === 'grade' ? 'Compared with the median grade in training.' : 'Baseline uses training prevalence and a 50% threshold.'}>
    <DataTable rows={rows} label={`${kind} holdout metrics`} format={(value, field, row) => field !== 'Metric' && normalized.includes(row.Metric) ? percent(value) : fixed(value, 3)} />
  </Panel>
}

function ModelComparison({ data, module, onChange }) {
  const risk = module === 'classification'
  const normalized = risk ? ['CV AP', 'CV ROC AUC', 'CV F1', 'CV Recall'] : ['CV MAE', 'CV MAE SD', 'CV MSE', 'CV R²']
  const fields = risk ? ['CV AP', 'CV ROC_AUC', 'CV F1', 'CV Recall'] : ['CV MAE', 'CV MAE std', 'CV MSE', 'CV R2']
  const winner = data[module].model
  const rows = data.comparison.filter(row => row.Module.toLowerCase() === module).map(row => ({
    Model: row.Model, ...Object.fromEntries(fields.map((field, index) => [normalized[index], row[field]])),
    Configurations: row['Configurations evaluated'], Hyperparameters: row.Hyperparameters,
  }))
  return <Panel title="Cross-validation comparison" description={risk ? 'Ranked by mean average precision. F1 and recall use the estimator’s default decision rule.' : 'Ranked by mean absolute error across the training folds.'} action={<Segments options={modules} value={module} onChange={onChange} label="Model comparison module" />}>
    <DataTable rows={rows} label={`${module} cross-validation comparison`} format={(value, field) => {
      if (field === 'Model') return <span className="model-name">{value}{value === winner && <span className="pill pill-green">Selected</span>}</span>
      if (field === 'Hyperparameters') return <code className="parameters">{value}</code>
      return fixed(value, field === 'Configurations' ? 0 : 3)
    }} />
  </Panel>
}

export function Laboratory() {
  const state = useRemote('/api/models')
  const [module, setModule] = useState('regression')
  const [curveId, setCurve] = useState('roc')
  const curve = riskCurves.find(item => item.id === curveId)
  return <div className="page-stack">
    <Heading title="Model laboratory" description="Inspect reproducible validation results, fitted pipelines, and training metadata." action={<DownloadLink href="/api/reports/model_comparison">Export comparison</DownloadLink>} />
    <Remote state={state}>{data => {
      const grade = data.regression
      const risk = data.classification
      const meta = data.metadata
      return <>
        <div className="metric-grid">
          <Metric label="Grade MAE" value={fixed(grade.test_metrics.MAE)} unit="pts" detail={`RMSE ${fixed(grade.test_metrics.RMSE)} points`} icon={GraduationCap} />
          <Metric label="Grade R²" value={fixed(grade.test_metrics.R2, 3)} icon={BarChart3} detail="Held-out grade fit" color="blue" />
          <Metric label="Risk ROC-AUC" value={fixed(risk.test_metrics.ROC_AUC, 3)} icon={Activity} detail={`Accuracy ${percent(risk.test_metrics.Accuracy)}`} color="green" />
          <Metric label="Risk F1" value={fixed(risk.test_metrics.F1, 3)} icon={ShieldAlert} detail={`Recall ${percent(risk.test_metrics.Recall)} · Precision ${percent(risk.test_metrics.Precision)}`} color="amber" />
        </div>
        <ModelComparison data={data} module={module} onChange={setModule} />
        {module === 'regression' ? <div className="chart-grid">
          <Panel title="Predicted and observed grades" description={`${count(data.grade_holdout.length)} held-out records · Dashed line marks exact agreement`}>
            <ScatterPoints x="Observed grade" y="Predicted grade" domain={[0, 20]} diagonal series={[{ name: grade.model, data: data.grade_holdout, color: PALETTE[0] }]} />
          </Panel>
          <HoldoutMetrics selected={grade.test_metrics} baseline={grade.baseline_metrics} kind="grade" />
        </div> : <>
          <div className="equal-grid">
            <Panel title={curve.label === 'ROC' ? 'ROC curve' : curve.label === 'Reliability' ? 'Reliability curve' : 'Precision–recall curve'} description="Evaluation on held-out student records" action={<Segments options={riskCurves.map(item => [item.id, item.label])} value={curveId} onChange={setCurve} label="Risk evaluation curve" />}>
              <Curve data={data[curve.id]} x={curve.x} y={curve.y} diagonal={curve.diagonal} />
            </Panel>
            <Confusion matrix={risk.confusion_matrix} threshold={data.thresholds.predicted_probability_at_least} />
            <HoldoutMetrics selected={risk.test_metrics} baseline={risk.baseline_metrics} kind="risk" />
            <Panel title="Risk class balance" description="Observed final grade below 10 defines the positive class.">
              <DataTable rows={risk.class_balance} label="Risk class balance across partitions" format={value => fixed(value, 0)} />
              <p className="muted small">The threshold maximised F1 on out-of-fold training predictions. The held-out set was used for evaluation.</p>
            </Panel>
          </div>
          <details className="panel details-panel"><summary>Held-out subgroup metrics</summary><p className="muted small">Rates are shown for groups with at least 10 records and five observed positives.</p><DataTable rows={data.subgroup_audit} label="Risk subgroup checks" format={(value, field) => ['Recall', 'Flag rate'].includes(field) ? percent(value) : fixed(value, 0)} /></details>
        </>}
        <Panel title="Training and model status" description="The server loads a saved model bundle at startup." action={<DownloadLink href="/api/reports/model_metrics">Export metrics JSON</DownloadLink>}>
          <div className="metadata-grid">
            <div><span>Active bundle</span><strong>{meta.version}</strong></div><div><span>Trained</span><strong>{formatDate(meta.trained_at)}</strong></div>
            <div><span>Validation split</span><strong>{meta.cv_folds} folds · {percent(meta.holdout_fraction, 0)} holdout</strong></div><div><span>Training seed</span><strong>{meta.seed}</strong></div>
            <div><span>Latest training state</span><strong>{data.status.status || 'Bundle loaded'}</strong></div><div><span>Dataset fingerprint</span><code>{meta.dataset_sha256.slice(0, 16)}</code></div>
            <div><span>Python</span><strong>{meta.environment.python}</strong></div><div><span>scikit-learn</span><strong>{meta.environment.scikit_learn}</strong></div>
          </div>
          <p className="muted small">{data.status.phase || 'The saved bundle is ready for prediction.'}</p>
        </Panel>
      </>
    }}</Remote>
  </div>
}
