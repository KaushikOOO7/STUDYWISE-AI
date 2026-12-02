import { useEffect, useRef } from 'react'
import {
  Bar, BarChart, CartesianGrid, Cell, Line, LineChart, Pie, PieChart, ReferenceLine,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from 'recharts'
import { count, fixed, PALETTE, percent } from './ui.jsx'

const axis = { fill: '#9ba7c3', fontSize: 11 }
const grid = '#273149'
const tooltipStyle = { background: '#19223a', border: '1px solid #35425d', borderRadius: 10, color: '#f5f6ff', fontSize: 12, boxShadow: '0 10px 25px #04071470' }
const tooltipProps = { contentStyle: tooltipStyle, itemStyle: { color: '#eef0fc' }, labelStyle: { color: '#abb7d3' } }

export function Bars({ data, value = 'count', name = 'Students', color = PALETTE[0], colors, domain, unit = '', integer = true, height = 250, labelInterval = 'preserveStartEnd' }) {
  return <ResponsiveContainer width="100%" height={height} minWidth={0}>
    <BarChart data={data} margin={{ top: 12, left: -18, right: 6, bottom: 2 }}>
      <CartesianGrid vertical={false} stroke={grid} strokeDasharray="3 5" />
      <XAxis dataKey="label" interval={labelInterval} tick={axis} tickLine={false} axisLine={false} tickMargin={10} />
      <YAxis domain={domain} allowDecimals={!integer} tick={axis} tickLine={false} axisLine={false} tickMargin={6} />
      <Tooltip {...tooltipProps} cursor={{ fill: '#d6dcff12' }} formatter={number => [integer ? count(number) : fixed(number, 2) + unit, name]} />
      <Bar dataKey={value} name={name} fill={color} radius={[4, 4, 0, 0]} maxBarSize={32} isAnimationActive={false}>
        {colors && data.map(row => <Cell key={row.label} fill={colors(row)} />)}
      </Bar>
    </BarChart>
  </ResponsiveContainer>
}

export function RiskRing({ cohort }) {
  const { total, at_risk: risk, at_or_above: above } = cohort
  const segments = [{ name: 'Below 10', value: risk, color: '#9a86ff' }, { name: '10 or above', value: above, color: '#4277d8' }]
  return <>
    <div className="donut" aria-label={`${count(risk)} students below 10, ${count(above)} students at 10 or above`}>
      <ResponsiveContainer width="100%" height={180} minWidth={0}>
        <PieChart>
          <Pie data={segments} dataKey="value" nameKey="name" innerRadius={56} outerRadius={74} stroke="none" paddingAngle={risk && above ? 3 : 0} cornerRadius={5} startAngle={90} endAngle={-270} isAnimationActive={false}>
            {segments.map(part => <Cell key={part.name} fill={part.color} />)}
          </Pie>
          <Tooltip {...tooltipProps} formatter={(value, name) => [`${count(value)} students`, name]} />
        </PieChart>
      </ResponsiveContainer>
      <div className="donut-center"><strong>{percent(total ? risk / total : null)}</strong><span>Below 10</span></div>
    </div>
    <div className="risk-legend">
      {segments.map(part => <div key={part.name}><i className="dot" style={{ '--dot': part.color }} /><span>{part.name}</span><strong>{count(part.value)}</strong></div>)}
    </div>
  </>
}

export function Curve({ data, x, y, diagonal = false, height = 255 }) {
  return <ResponsiveContainer width="100%" height={height} minWidth={0}>
    <LineChart data={data} margin={{ top: 12, right: 10, bottom: 21, left: 7 }}>
      <CartesianGrid strokeDasharray="3 5" stroke={grid} />
      <XAxis type="number" dataKey={x} domain={[0, 1]} tick={axis} tickFormatter={value => fixed(value, 1)} tickLine={false} axisLine={false} label={{ value: x, position: 'bottom', fill: '#aab5cf', fontSize: 11 }} />
      <YAxis type="number" dataKey={y} domain={[0, 1]} tick={axis} tickFormatter={value => fixed(value, 1)} tickLine={false} axisLine={false} width={35} />
      {diagonal && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#677493" strokeDasharray="5 5" />}
      <Tooltip {...tooltipProps} labelFormatter={value => `${x} · ${fixed(value, 3)}`} formatter={value => [fixed(value, 3), y]} />
      <Line type="linear" dataKey={y} stroke="#a191ff" strokeWidth={2.5} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
    </LineChart>
  </ResponsiveContainer>
}

export function ScatterPoints({ series, x, y, domain = ['auto', 'auto'], diagonal = false, height = 305 }) {
  return <ResponsiveContainer width="100%" height={height} minWidth={0}>
    <ScatterChart margin={{ top: 12, right: 12, bottom: 22, left: 5 }}>
      <CartesianGrid stroke={grid} strokeDasharray="3 5" />
      <XAxis type="number" dataKey={x} name={x} domain={domain} tickFormatter={value => fixed(value, 1).replace(/\.0$/, '')} tick={axis} tickLine={false} axisLine={false} label={{ value: x, position: 'bottom', fill: '#aab5cf', fontSize: 11 }} />
      <YAxis type="number" dataKey={y} name={y} domain={domain} tickFormatter={value => fixed(value, 1).replace(/\.0$/, '')} tick={axis} tickLine={false} axisLine={false} width={41} />
      {diagonal && <ReferenceLine segment={[{ x: domain[0], y: domain[0] }, { x: domain[1], y: domain[1] }]} stroke="#677493" strokeDasharray="5 5" />}
      <Tooltip {...tooltipProps} cursor={{ stroke: '#6e7898', strokeDasharray: '3 4' }} formatter={(value, name) => [fixed(value), name]} />
      {series.map(group => <Scatter key={group.name} name={group.name} data={group.data} fill={group.color} fillOpacity={0.72} isAnimationActive={false} />)}
    </ScatterChart>
  </ResponsiveContainer>
}

export function HeroArtwork() {
  const canvas = useRef(null)
  useEffect(() => {
    const element = canvas.current
    function paint() {
      const { width, height } = element.getBoundingClientRect()
      if (!width || !height) return
      const scale = Math.min(devicePixelRatio || 1, 2)
      element.width = width * scale
      element.height = height * scale
      const context = element.getContext('2d')
      if (!context) return
      context.scale(scale, scale)
      const x = width * 0.59, y = height * 0.51, radius = Math.min(width * 0.27, height * 0.40)
      const glow = context.createRadialGradient(x, y, 0, x, y, radius * 1.95)
      glow.addColorStop(0, '#605fff65')
      glow.addColorStop(.57, '#4d51ed36')
      glow.addColorStop(1, '#4d51ed00')
      context.fillStyle = glow
      context.fillRect(0, 0, width, height)
      context.strokeStyle = '#9ea6ff12'
      context.lineWidth = 1
      context.beginPath()
      for (let line = 0; line < width; line += 22) { context.moveTo(line + .5, 0); context.lineTo(line + .5, height) }
      for (let line = 0; line < height; line += 22) { context.moveTo(0, line + .5); context.lineTo(width, line + .5) }
      context.stroke()
      const star = (px, py, size, light) => {
        context.fillStyle = light
        context.beginPath()
        context.arc(px, py, size, 0, Math.PI * 2)
        context.fill()
      }
      for (let index = 0; index < 60; index++) {
        star((index * 53.37) % width, (index * 37.19) % height, index % 7 === 0 ? 1.3 : .55, index % 7 === 0 ? '#b7c7ffba' : '#899afe5e')
      }
      const orbit = (r, flatten, angle, start, end, color, line = 1) => {
        context.beginPath()
        context.strokeStyle = color
        context.lineWidth = line
        context.ellipse(x, y, radius * r, radius * flatten, angle, start, end)
        context.stroke()
      }
      orbit(1.76, .50, -.41, 0, Math.PI * 2, '#889bff54')
      orbit(1.42, .62, .49, 0, Math.PI * 2, '#a49aff40')
      orbit(1.49, .24, -.66, 0, Math.PI * 2, '#8d98f82e')
      for (let index = 0; index < 960; index++) {
        const z = 1 - 2 * (index + .5) / 960
        const azimuth = index * 2.3999632297
        const ring = Math.sqrt(1 - z * z)
        const ax = ring * Math.cos(azimuth), ay = ring * Math.sin(azimuth)
        const rotation = .71
        const py = ay * Math.cos(rotation) - z * Math.sin(rotation)
        const depth = ay * Math.sin(rotation) + z * Math.cos(rotation)
        const ripple = 1 + .07 * Math.sin(ax * 7 - py * 5 + depth * 3)
        const shade = Math.round(155 + 84 * Math.max(0, depth))
        star(x + ax * radius * ripple, y + py * radius * ripple, .55 + .95 * Math.max(0, depth), `rgba(${shade - 28}, ${shade - 21}, 255, ${.17 + .59 * Math.max(0, depth)})`)
      }
      orbit(1.76, .50, -.41, -.04, 2.12, '#a6b9ff98', 1.2)
      orbit(1.42, .62, .49, .92, 2.75, '#a49aff8c')
      for (const [dx, dy, size] of [[-1.34, .68, 2.5], [.91, .42, 2.1], [1.42, -.60, 3.0], [-.67, -1.02, 1.9]]) {
        const px = x + dx * radius, py = y + dy * radius
        context.shadowBlur = 12
        context.shadowColor = '#789bff'
        star(px, py, size + 3, '#7e97ff53')
        star(px, py, size, '#e1e8ff')
        context.shadowBlur = 0
      }
    }
    const observer = new ResizeObserver(paint)
    observer.observe(element)
    paint()
    return () => observer.disconnect()
  }, [])
  return <canvas className="hero-art" ref={canvas} aria-hidden="true" />
}
