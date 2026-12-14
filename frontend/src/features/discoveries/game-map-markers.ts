import { isFresh } from '@/features/map/data'
import { getBearingTrackPose, isValidXY } from '@/lib/discovery-utils'
import { isSuspectedDiscovery } from './discovery-entries'
import { discoveryKey, type EvidenceTarget } from './evidence'

export const layerNames = { special: '特殊奇波', egg: '奇波蛋', suspected: '疑似' }
export type GameMapLayer = keyof typeof layerNames
export type Projection = [number, number, number, number, number, number]

export function gameMapPoints(entries: EvidenceTarget[], mapId: string,
  reviews: Record<string, { status: string }>, cycle: number) {
  return entries.flatMap(({ item, kind, excluded }) => {
    const key = discoveryKey(kind, item)
    if (excluded || item.map_id !== mapId || item.dismissed || item.vanished || !isFresh(item, cycle)
        || reviews[key]?.status === 'false_positive' || reviews[key]?.status === 'captured') return []
    const layer: GameMapLayer = isSuspectedDiscovery(item) ? 'suspected' : kind === 'eggs' ? 'egg' : 'special'
    const track = item.bearing_track?.at(-1)
    const bearing = item.bearing_deg ?? track?.bearing_deg
    const target = isValidXY(item.position) ? item.position : isValidXY(item.estimated_position) ? item.estimated_position : null
    const origin = track && getBearingTrackPose(track) || (isValidXY(item.player_pose) ? item.player_pose : null)
      || (isValidXY(item.estimated_player_pose) ? item.estimated_player_pose : null)
    const directionOnly = !target && layer === 'suspected' && typeof bearing === 'number' && Number.isFinite(bearing)
    const pos = target ?? (directionOnly ? origin : null)
    if (!pos) return []
    const ocrDist = (item as { ocr_distance_m?: number | null }).ocr_distance_m
    const isWorldFallback = (item as { classification?: string }).classification === 'world_buoy_fallback'
    const rawUpm = (item as { units_per_meter?: number }).units_per_meter
    const upm = typeof rawUpm === 'number' && Number.isFinite(rawUpm) && rawUpm > 0
      ? rawUpm
      : 3.2768
    const searchRingSpec = isWorldFallback && typeof ocrDist === 'number' && Number.isFinite(ocrDist) && ocrDist > 0
      ? { radiusUnits: ocrDist * upm, distanceM: Math.round(ocrDist) }
      : null
    return [{ key, pos, layer, item, kind, position: target, searchRingSpec,
      label: layerNames[layer] + (directionOnly ? ' · 观测点，方向 ' + Math.round(bearing!) + '°' : '')
      + (searchRingSpec ? ' · 搜索圈约 ' + searchRingSpec.distanceM + 'm' : '')
      + ' · ' + (item.id ?? item.ref), bearing: directionOnly ? bearing : null }]
  })
}

export function gameMapMarkers(points: ReturnType<typeof gameMapPoints>, projection: Projection) {
  const [a, b, c, d, e, f] = projection
  const scaleX = Math.hypot(a, b)
  const scaleY = Math.hypot(d, e)
  const validScale = Number.isFinite(scaleX) && Number.isFinite(scaleY) && scaleX > 0 && scaleY > 0
  return points.flatMap(point => {
    const [wx, wy] = point.pos
    const x = a * wx + b * wy + c
    const y = d * wx + e * wy + f
    if (!Number.isFinite(x) || !Number.isFinite(y) || x <= 0 || y <= 0 || x >= 1 || y >= 1) return []
    const searchRing = point.searchRingSpec && validScale
      ? {
        rx: point.searchRingSpec.radiusUnits * scaleX,
        ry: point.searchRingSpec.radiusUnits * scaleY,
        distanceM: point.searchRingSpec.distanceM,
      }
      : null
    return [{ ...point, x, y, searchRing }]
  })
}

export type GameMapMarker = ReturnType<typeof gameMapMarkers>[number]

export function placeGameMapCard(x: number, y: number, width: number, height: number,
  cardWidth: number, cardHeight: number) {
  const margin = 8
  const gap = 22
  const above = y - gap - cardHeight
  const below = y + gap
  const top = above >= margin || below + cardHeight > height - margin ? above : below
  return {
    left: Math.max(margin, Math.min(x - cardWidth / 2, width - cardWidth - margin)),
    top: Math.max(margin, Math.min(top, height - cardHeight - margin)),
  }
}
