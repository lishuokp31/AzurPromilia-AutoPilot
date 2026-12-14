import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Egg, HelpCircle, Sparkles, X } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { useDiscoveryReviews, useEggs, useMapReadiness, useSetDiscoveryReview, useSightings } from '@/lib/queries'
import { useRefreshCycle } from '@/lib/useRefreshCycle'
import { useEngineStream } from '@/lib/useEngineStream'
import { useAppearanceSync } from '@/lib/useAppearance'
import { useUi } from '@/stores/ui'
import { EvidenceImage } from './EvidenceImage'
import { discoveryEntries } from './discovery-entries'
import { evidenceStamp, positionText } from './evidence'
import { gameMapMarkers, gameMapPoints, layerNames, placeGameMapCard, type GameMapLayer, type GameMapMarker, type Projection } from './game-map-markers'

type View = { generation: number; mapId?: string; projection?: Projection; roundedRegions?: boolean }
type Bridge = {
  addEventListener(type: 'message', cb: (event: MessageEvent<View>) => void): void
  removeEventListener(type: 'message', cb: (event: MessageEvent<View>) => void): void
  postMessage(data: unknown): void
}
const bridge = (window as Window & { chrome?: { webview?: Bridge } }).chrome?.webview
const filterKey = 'apap.game-map.filters'
const categories = Object.keys(layerNames) as GameMapLayer[]
type ReviewStatus = 'false_positive' | 'captured'

function loadFilters(): Record<GameMapLayer, boolean> {
  const defaults = { special: true, egg: true, suspected: true }
  try {
    const saved = JSON.parse(localStorage.getItem(filterKey) ?? '{}')
    for (const key of categories) if (typeof saved?.[key] === 'boolean') defaults[key] = saved[key]
  } catch { /* Use defaults if the profile is unavailable. */ }
  return defaults
}

function DiscoveryCard({ mid, marker, neighbors, select, close, save, pending, error }: {
  mid: string
  marker: GameMapMarker
  neighbors: GameMapMarker[]
  select: (key: string) => void
  close: () => void
  save: (status: ReviewStatus) => void
  pending: boolean
  error?: string
}) {
  const anchor = useRef<HTMLDivElement>(null)
  const { x, y, item, kind, layer, position, bearing } = marker
  const runId = item.evidence_run_id ?? item.run_id
  const range = item.ocr_distance_m ?? item.world_3d_range?.d_3d_m
  const suspectReason = item.suspected_reason
  const reasonLabel = item.classification === 'world_buoy_fallback'
    ? '3D浮标兜底（见虚线搜索圈）'
    : suspectReason === 'low_flicker'
      ? '低闪烁疑似'
      : suspectReason === 'single_frame_high_conf' || suspectReason === 'single_frame_egg_candidate'
        ? '单帧高置信'
        : suspectReason === 'cnn_borderline'
          ? '边缘疑似'
          : null
  const title = (layer === 'suspected' ? '疑似' : '') + (kind === 'eggs' ? layerNames.egg : layerNames.special)
  const seen = item.last_seen ?? item.first_seen

  useLayoutEffect(() => {
    const el = anchor.current
    if (!el) return
    function align() {
      const card = anchor.current
      if (!card) return
      const sx = x * innerWidth
      const sy = y * innerHeight
      const { offsetWidth: width, offsetHeight: height } = card
      const { left, top } = placeGameMapCard(sx, sy, innerWidth, innerHeight, width, height)
      card.style.left = left + 'px'
      card.style.top = top + 'px'
      card.style.setProperty('--game-map-arrow', Math.max(14, Math.min(sx - left, width - 14)) + 'px')
      card.dataset.side = top > sy ? 'below' : top + height <= sy ? 'above' : 'overlap'
    }
    const observer = new ResizeObserver(align)
    observer.observe(el)
    window.addEventListener('resize', align)
    align()
    return () => {
      observer.disconnect()
      window.removeEventListener('resize', align)
    }
  }, [x, y])

  return <div ref={anchor} className={'game-map-card ' + layer}>
    <span data-game-hit data-game-shape="diamond" className="game-map-card-arrow" aria-hidden="true" />
    <section data-game-hit className="game-map-card-body map-discovery-tip-card" aria-label={title}>
      <header className="map-discovery-tip-head">
        <strong className="map-discovery-tip-title"><span className="map-discovery-tip-dot" />{title}</strong>
        <button type="button" className="game-map-card-close" aria-label="关闭详情" onClick={close}><X size={15} /></button>
      </header>
      {neighbors.length > 1 && <select aria-label="重叠的发现" value={marker.key}
        onChange={event => select(event.target.value)}>
        {neighbors.map(point => <option key={point.key} value={point.key}>{point.label}</option>)}
      </select>}
      <dl className="map-discovery-tip-meta">
        {position && <>
          <dt className="map-discovery-tip-key">{layer === 'suspected' ? '估计坐标' : '坐标'}</dt>
          <dd className="map-discovery-tip-val map-discovery-tip-mono">({positionText(position)})</dd>
        </>}
        {bearing != null && <>
          <dt className="map-discovery-tip-key">方位</dt>
          <dd className="map-discovery-tip-val">{Math.round(bearing)}°</dd>
        </>}
        {typeof range === 'number' && Number.isFinite(range) && range > 0 && <>
          <dt className="map-discovery-tip-key">3D浮标</dt>
          <dd className="map-discovery-tip-val">约 {Math.round(range)}m</dd>
        </>}
        {reasonLabel && <>
          <dt className="map-discovery-tip-key">来源</dt>
          <dd className="map-discovery-tip-val">{reasonLabel}</dd>
        </>}
        <dt className="map-discovery-tip-key">观测</dt>
        <dd className="map-discovery-tip-val">{item.observations} 次{runId && ' · #' + runId.slice(0, 8)}</dd>
        {seen != null && <>
          <dt className="map-discovery-tip-key">时间</dt>
          <dd className="map-discovery-tip-val map-discovery-tip-mono">{evidenceStamp(seen)}</dd>
        </>}
      </dl>
      {runId && item.evidence_image?.status === 'available' && <div className="map-discovery-tip-media">
        <EvidenceImage mid={mid} runId={runId} kind={item.evidence_image_kind ?? (kind === 'eggs' ? 'egg' : 'special')}
          image={item.evidence_image} compact />
      </div>}
      <div className="game-map-card-actions">
        <Button type="button" variant="outline" size="sm" disabled={pending} onClick={() => save('false_positive')}>误报</Button>
        <Button type="button" size="sm" disabled={pending} onClick={() => save('captured')}>已捕获</Button>
      </div>
      {error && <p role="alert" className="text-xs text-destructive">{error}</p>}
    </section>
  </div>
}

function MapContents({ mid, projection }: { mid: string; projection: Projection }) {
  const context = useMapReadiness(mid)
  const sightings = useSightings(mid)
  const eggs = useEggs(mid)
  const reviews = useDiscoveryReviews(mid)
  const review = useSetDiscoveryReview(mid)
  const cycle = useRefreshCycle()
  const [filters, setFilters] = useState(loadFilters)
  const [selected, select] = useState<string | null>(null)
  useEffect(() => {
    useUi.getState().syncPatrolMapId(mid)
  }, [mid])
  const points = useMemo(() => reviews.data?.map_id === mid
    ? gameMapPoints(discoveryEntries(mid, sightings.data, eggs.data), mid,
      reviews.data.reviews, cycle).filter(marker => filters[marker.layer])
    : [], [mid, sightings.data, eggs.data, reviews.data, cycle, filters])
  const marks = gameMapMarkers(points, projection)
  const failed = context.error || sightings.error || eggs.error || reviews.error
  const loading = !sightings.data || !eggs.data || !reviews.data
  const active = marks.find(marker => marker.key === selected)
  const neighbors = active ? marks.filter(marker => Math.hypot((marker.x - active.x) * innerWidth,
    (marker.y - active.y) * innerHeight) <= 32) : []
  function close() { select(null) }
  function save(status: ReviewStatus) {
    if (!active || review.isPending) return
    const { key } = active
    review.mutate({ key, status }, {
      onSuccess: () => select(current => current === key ? null : current),
    })
  }
  function toggle(key: GameMapLayer) {
    const value = { ...filters, [key]: !filters[key] }
    setFilters(value)
    if (active?.layer === key && !value[key]) close()
    try { localStorage.setItem(filterKey, JSON.stringify(value)) } catch { /* Session-only preference. */ }
  }
  return <>
    {marks.map(marker => marker.searchRing ? <span key={marker.key + ':ring'} aria-hidden="true"
      className={'game-map-search-ring ' + (marker.kind === 'eggs' ? 'egg' : 'special')}
      style={{
        left: marker.x * 100 + '%',
        top: marker.y * 100 + '%',
        width: marker.searchRing.rx * 200 + '%',
        height: marker.searchRing.ry * 200 + '%',
      }} /> : null)}
    {marks.map(marker => <button key={marker.key} type="button" data-game-hit aria-label={marker.label}
      title={marker.label} aria-expanded={marker.key === active?.key} className={'game-map-marker ' + marker.layer}
      style={{ left: marker.x * 100 + '%', top: marker.y * 100 + '%' }}
      onClick={() => select(marker.key)}>
      {typeof marker.bearing === 'number' ? <span style={{ transform: 'rotate(' + marker.bearing + 'deg)' }}>↑</span>
        : marker.layer === 'egg' ? <Egg size={20} /> : marker.layer === 'special' ? <Sparkles size={20} /> : <HelpCircle size={20} />}
    </button>)}
    <fieldset aria-label="游戏地图发现图层" className="game-map-filters">
      <span data-game-hit className="game-map-count">
        {context.map?.name ?? mid} · {failed ? '读取失败' : loading ? '读取中' : `视野内 ${marks.length}/${points.length}`}
      </span>
      {categories.map(key => <label key={key} data-game-hit><input type="checkbox" checked={filters[key]}
        onChange={() => toggle(key)} />{layerNames[key]}</label>)}
    </fieldset>
    {active && <DiscoveryCard key={active.key} mid={mid} marker={active} neighbors={neighbors}
      select={select} close={close} save={save} pending={review.isPending}
      error={review.variables?.key === active.key ? review.error?.message : undefined} />}
  </>
}

export function GameMapOverlay() {
  const [view, setView] = useState<View>({ generation: 0 })
  useEngineStream()
  useAppearanceSync()
  useEffect(() => {
    let acked = false
    function receive(event: MessageEvent<View>) {
      const message = event.data
      if (message && Number.isSafeInteger(message.generation)) {
        acked = true
        setView(message)
      }
    }
    bridge?.addEventListener('message', receive)
    bridge?.postMessage('ready')
    const retry = window.setInterval(() => {
      if (acked) { window.clearInterval(retry); return }
      bridge?.postMessage('ready')
    }, 500)
    return () => {
      window.clearInterval(retry)
      bridge?.removeEventListener('message', receive)
    }
  }, [])
  useLayoutEffect(() => {
    if (!view.mapId) return
    let scheduled = 0
    let sent = ''
    function update() {
      scheduled = 0
      const regions = Array.from(document.querySelectorAll<HTMLElement>('[data-game-hit]')).flatMap(el => {
        const rect = el.getBoundingClientRect()
        if (!rect.width || !rect.height) return []
        const edges = [rect.left / innerWidth, rect.top / innerHeight, rect.right / innerWidth, rect.bottom / innerHeight]
        if (!view.roundedRegions) return [edges]
        const radius = parseFloat(getComputedStyle(el).borderTopLeftRadius) / innerWidth
        return [[...edges, el.dataset.gameShape ?? radius]]
      })
      const key = JSON.stringify(regions)
      if (sent !== key) { sent = key; bridge?.postMessage({ generation: view.generation, regions }) }
    }
    function queue() { if (!scheduled) scheduled = requestAnimationFrame(update) }
    const observer = new MutationObserver(queue)
    observer.observe(document.body, { childList: true, attributes: true, subtree: true, characterData: true })
    window.addEventListener('resize', queue)
    document.addEventListener('load', queue, true)
    update()
    return () => {
      cancelAnimationFrame(scheduled)
      observer.disconnect()
      window.removeEventListener('resize', queue)
      document.removeEventListener('load', queue, true)
    }
  }, [view])
  return <main className="game-map-overlay">{view.mapId && view.projection &&
    <MapContents key={view.mapId} mid={view.mapId} projection={view.projection} />}</main>
}
