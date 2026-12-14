import type { EggThiefStatus } from './egg-thief'

/* 后端契约类型（来源：skibo/server/app.py + skibo/webui/api.py）。
   后端字段变动时同步更新这里；FastAPI 的 /openapi.json 可作对照。 */

export interface PatrolRecovery {
  token: string
  map_id: string
  route_id: string
  waypoint: number
  pending: number
  policy: 'rejoin' | 'teleport' | 'defer'
  label: string
  execution: 'teleport'
  skipped_altitudes: number
}

export interface PatrolIdentity {
  run_id: string
  map_id: string
  /** 自动短程规划沿用显式空 ID；缺失字段不匹配。 */
  route_id: string
}

export interface ActivePatrolPlan extends PatrolIdentity {
  name: string
  waypoints: PlannedWaypoint[]
  /** 运行时计划带半径，不表示实际覆盖或访问。 */
  coverage_radius_units: number | null
  /** v77 快速扫描 1/2/3 切人瞬间脉冲圆（用于地图 55m 窄带 + 切人大圆实测并集）。 */
  scan_pulses?: { x: number; y: number; radius_units: number }[]
}

export interface Snapshot {
  task_kind?: string | null
  egg_thief?: EggThiefStatus | null
  phase: string
  running: boolean
  paused: boolean
  enabled: boolean
  /** 已接受启动、尚在校验/排队；同样锁定配置，仍可停止。 */
  shutdown_remaining?: number
  patrol_loop?: { round: number; total: number; waiting: boolean }
  preparing?: boolean
  /** 手飞录制独占游戏观察，不是巡航任务，不显示暂停/恢复。 */
  recording_active?: boolean
  /** 当前执行范围；空值表示还没有已冻结的路线或已退出。不可从历史或航线库补齐。 */
  patrol?: { active_plan: ActivePatrolPlan; current_target: WorldPoint | null } | null
  /** 缺字段表示普通路线；null 表示输入轨当前没有可展示的实测，不得回退旧 info。 */
  input_track_pose?: null | {
    source: 'input_track_sift'; run_id: string; map_id: string; route_id: string
    /** 同一次显示接手的身份及原生采样序号；不能跨 run/暂停接手复用。 */
    pose_token: string; frame_seq: number
    x: number; y: number; captured_at: number; uncertainty_world: number
    heading: number | null; expires_at_ms: number
  }
  /** 引擎 task.info，键是中文（如 当前航点 / 发现计数 / 当前坐标 / 当前朝向 / 配准状态） */
  info: Record<string, string | number | boolean | null>
  elapsed: number
  boot_error: string
  recovery?: PatrolRecovery
  recovery_reason?: string
}

export type EngineAction = 'start' | 'pause' | 'resume' | 'stop'
export interface RecordedFollowPreflight {
  ok: true
  mode: 'recorded_follow'
  map_id: string
  route_id: string
  route_fingerprint: string
  launch_token: string
  expires_in_seconds: number
}
export type EngineCommand = EngineAction
  | { action: 'start'; mode?: never; forced_rounds?: number; expected_perception?: string; recovery_token?: string }
  | ({ action: 'start'; expected_perception?: string } & Pick<RecordedFollowPreflight, 'mode' | 'map_id' | 'route_id' | 'launch_token'>)
export type PerceptionMode = 'existing' | 'shadow' | 'eggtrial'

export interface PerceptionModel {
  id: string
  label: string
  model_id: string | null
  version: string | null
  manifest_sha256: string | null
  usable: boolean
  reason: string
  development: boolean
  backend: string
  device: string
  policy_version: string
}

export interface PerceptionModelsResponse {
  ok: boolean
  models: PerceptionModel[]
  selected: {
    mode: PerceptionMode | 'invalid'
    model_ref: string
    fingerprint: string | null
    /** 文件与策略校验状态，不代表推理初始化或识别效果已验证。 */
    ready: boolean
    reason: string
  }
  policy: { version: string; backend: string; device: string; calibrated: boolean }
}

export interface PatrolResult {
  run_id: string
  map_id: string
  map_name: string
  route_ids: string[]
  status: string
  outcome: 'success' | 'failure' | 'stopped' | 'bounded' | 'unknown'
  reason: string
  elapsed_seconds: number | null
  finished_at: string | null
  finalized: boolean
  legacy: boolean
}
export interface LastResultResponse {
  ok: boolean
  map_id: string
  result: PatrolResult | null
}

export type ServerEvent =
  | { type: 'discovery_review_changed'; map_id: string }
  | { type: 'state'; data: Snapshot } | { type: 'boot'; stage: string; error: string } | { type: 'ping' | 'config_changed' }

export interface MapSummary {
  revision?: string
  id: string
  name: string
  units_per_meter: number
  world_size: [number, number]
  spawns: number
  teleports: number
}

export interface WorldPoint {
  x: number
  y: number
  z?: number | null
}

export interface NamedPoint extends WorldPoint {
  name: string
}

export interface ElevationField {
  schema: number
  map_id: string
  units_per_meter: number
  climb_speed_mps: number
  descent_speed_mps: number
  fast_drop_speed_mps?: number
  ceiling_z?: number | null
  sample_count: number
  bounds: [number, number, number, number]
  cols: number
  rows: number
  alt_min: number
  alt_max: number
  grid: number[][]
  fused?: boolean
  terrain?: TerrainHeightmap | null
}

export interface HabitatSpecies {
  species_id: string
  name: string
  portrait_key: string
  probability_percent?: number | null
  time_type?: string | null
  time_label?: string | null
  iconography_num?: number | null
  source_id?: number
}
export interface Habitat {
  habitat_id: string
  position: [number, number]
  z?: number | null
  site_ids: string[]
  spawn_group?: number | null
  max_population: number
  species: HabitatSpecies[]
}
export interface HabitatCatalog {
  status: 'ready' | 'missing' | 'invalid'
  species: HabitatSpecies[]
  habitats: Habitat[]
  probability_note?: string
}
export interface Spawn {
  point_id: string
  markType: number
  name: string
  category: string
  x: number
  y: number
  z?: number | null
  habitat?: Habitat
  habitat_status?: string
}

export interface TerrainHeightmap {
  x0: number
  z0: number
  cell: number
  w: number
  h: number
  min: number
  step: number
  u16?: boolean
  d: string
  scale: number
  ox: number
  oz: number
}

export interface ExploreArea {
  id: number
  name: string
  exp?: number
  center: [number, number]
  poly: [number, number][]
}

export interface TpLanding {
  tp_x: number
  tp_y: number
  landing_x: number
  landing_y: number
  heading_deg?: number | null
  samples?: number
}

export interface ColliderBoxes {
  scale: number
  ox: number
  oz: number
  verts_b64: string
  tris_b64: string
  mesh_vert_starts: number[]
  mesh_tri_starts: number[]
  instances_b64: string
  struct_count: number
  small_obs_count?: number
  road_count?: number
  small_obs_mesh_id?: number
  road_mesh_id?: number
  ground_nav_preview?: boolean
  tri_count: number
  trees_b64: string
  tree_count: number
  raw_total: number
}

export interface NavGraphRoadLine {
  k: number
  b?: number
  pts: [number, number, number][]
}

export interface NavGraphGateLine {
  k: number
  pts: [number, number][]
}

export interface NavGraphData {
  scale: number
  ox: number
  oz: number
  road_lines: NavGraphRoadLine[]
  road_count: number
  walk_path_count: number
  skel_path_count: number
  road_2d_count?: number
  micro_obs_b64: string
  micro_obs_counts: {
    stone: number
    ore: number
    bush: number
    tree: number
    fibre: number
    total: number
  }
  gate_lines: NavGraphGateLine[]
  gate_count: number
}

export interface MapGeometry {
  image_available?: boolean
  revision?: string
  id: string
  name: string
  world_size: [number, number]
  boundary: [number, number][]
  holes: [number, number][][]
  teleports: NamedPoint[]
  bosses: NamedPoint[]
  /** 不可 TP 的小 boss（扫描黑名单），地图上画成较大的黄点；旧后端没有该字段。 */
  minor_bosses?: NamedPoint[]
  spawns: Spawn[]
  habitat_catalog?: HabitatCatalog
  elevation?: ElevationField | null
  terrain?: TerrainHeightmap | null
  collider_boxes?: ColliderBoxes | null
  nav_graph?: NavGraphData | null
  explore_areas?: ExploreArea[]
  tp_landings?: TpLanding[]
  units_per_meter: number
}

export interface TilesMeta {
  revision?: string
  display_revision?: string
  fingerprint?: string
  state?: 'preparing' | 'ready' | 'failed' | 'cancelled' | 'changed' | 'unavailable'
  error?: string
  ok: boolean
  available: boolean
  mid: string
  tile?: number
  min_z?: number
  max_z?: number
  ext?: string
  world_size?: [number, number]
}

export type AltitudeMode = 'stop' | 'smooth'

export interface WaypointAction {
  id: string
  kind: 'takeoff' | 'land' | 'ascend' | 'descend' | 'dismount' | 'mount'
  seconds?: number
  mode?: AltitudeMode
}

export interface RecordedEditSpan {
  id: string
  start_t: number
  end_t: number
  start_id: string
  end_id: string
  net_vertical_seconds: number
}

export interface RecordedEdit {
  version: 1
  source_digest: string
  spans: RecordedEditSpan[]
}

export interface RecordedVerticalOverride {
  source_id: string
  start: number
  seconds: number
}

export interface RecordedVertical {
  version: 1
  source_digest: string
  overrides: RecordedVerticalOverride[]
}

export type RecordedVerticalChange = RecordedVerticalOverride | { source_id: string; start: null; seconds: null }

export type SprintKey = 'W' | 'A' | 'S' | 'D' | 'Space' | 'Ctrl'
export interface SprintInterval {
  offset_seconds: number
  duration_seconds: number
  keys: SprintKey[]
}

export interface DepartureRef extends WorldPoint {
  map_id: string
  kind: 'teleport' | 'boss'
}

export type TrackPhase = 'air' | 'ground' | 'unknown'
export interface TrackSample extends WorldPoint { t: number; phase: TrackPhase; segment: number; heading?: number | null }
export interface TrackInterval {
  id: string; key: SprintKey | 'Shift'; start: number; end: number
  phase: TrackPhase | 'takeoff' | 'landing'; segment: number
}
export interface PlaybackCheck {
  ok: true
  valid: boolean
  mode: 'input_track' | 'recorded_path' | 'waypoint' | 'derived_feedback'
  source_duration?: number | null
  issues: string[]
  follow_valid?: boolean | null
  follow_issues?: string[]
  air_speed: number | null
  ground_speed: number | null
  first_input: { key: string; at: number; duration: number; w_overlap: number } | null
  departure: string | null
  duration: number | null
  map_revision: string
}

export interface InputTrack {
  origin_policy?: 'stable_v1'
  version: 1; reference_speed: number | null; ground_reference_speed?: number | null; duration: number
  samples: TrackSample[]; intervals: TrackInterval[]; turns: { t: number; dx: number; dy: number; segment: number }[]
  turn_source: 'raw_relative' | 'unavailable'; issues: string[]
}

export interface Waypoint extends WorldPoint {
  actions?: WaypointAction[]
  track_t?: number
  departure_ref?: DepartureRef
  recording_gap_before?: boolean
  /** 可选的手飞 Shift 记录；不是巡航命令。 */
  sprint_intervals?: SprintInterval[]
  id: string
  name: string
  must_reach: boolean
  altitude_seconds: number
  altitude_mode?: AltitudeMode
  ground_arrival: boolean
  /** 到达本点的移动方式切换后等待落地的秒数（0～10，默认0）；旧航线可能缺省。 */
  landing_seconds?: number
  /** 到达该航点后按 F 采集的时长（秒，0～30）；0 或缺省表示不采集。 */
  gather_seconds?: number
  gather_item?: string
  farm_seconds?: number
  farm_mode?: 'orbit' | 'spot'
  farm_actions?: string[]
  farm_target?: string
  farm_fence_radius_m?: number
  farm_idle_leave_s?: number
  /** 可编辑多边形软围栏顶点 [[x, y], ...] */
  soft_fence?: [number, number][]
  /** 软围栏内缩 40% 自动生成的巡逻锁定怪环线顶点（支持拖拽微调） */
  patrol_loop?: [number, number][]
  /** 软围栏内清怪后沿巡逻环线重复巡查次数（默认 1） */
  patrol_loop_repeats?: number
  /** 到达该航点的路段运行时是否启用无 Mesh 实时 A* 寻路 */
  realtime_astar?: boolean
  point_id?: string
  reached?: boolean
  status?: 'reached' | 'skipped' | 'target' | 'unreached'
  skip_reason?: string
  kind?: string
}

export interface HardFencePolygon {
  id: string
  name?: string
  source?: 'manual' | 'mesh' | string
  points: [number, number][]
}

export interface FarmProfile {
  purpose: 'shiny' | 'farm'
  loop_mode: 'once' | 'rounds' | 'minutes' | 'infinite'
  loop_value: number
  roam_shape: 'zone' | 'loop'
  fence_radius_m: number
  actions: string[]
  target_name: string
  scan_switch_enabled?: boolean
  refresh_interval_s: number
  refresh_keys: string[]
  suspected_action: 'pause' | 'notify_continue'
  use_q?: boolean
  use_e?: boolean
  use_r?: boolean
  auto_ult_switch?: boolean
  low_hp_switch?: boolean
  auto_f_break?: boolean
  ranged_pull_char?: number
  ranged_pull_next_char?: number
  smart_mash?: boolean
  smart_mash_chars?: number[]
  smart_mash_main_char?: number
  smart_mash_main_s?: number
  smart_mash_sub_s?: number
  smart_mash_combo_char?: number
  smart_mash_combo?: string[]
  smart_mash_r_after_s?: number
  smart_mash_e_after_s?: number
  step_interval_ms?: number
  lmb_hold_s?: number
  rotation_name?: string
  char_roles?: Record<string, string>
  skill_cooldowns?: Record<string, Record<string, number>>
  /** 路线级硬围栏多边形障碍列表（无 Mesh 时用于碰撞阻挡与 A* 绕行） */
  hard_fences?: HardFencePolygon[]
  /** 软围栏内缩生成巡逻环线的比例（默认 0.40） */
  patrol_loop_inset?: number
  /** 路线默认重复巡逻次数（默认 1） */
  patrol_loop_repeats?: number
  /** 运行时是否默认启用无 Mesh 实时 A* 寻路 */
  realtime_astar?: boolean
  /** 选中的目标刷闪奇波列表 */
  target_species?: string[]
}

export interface Route {
  actions_version?: 1
  recorded_edit?: RecordedEdit
  recorded_vertical?: RecordedVertical
  departure_input?: 'ground_space_confirmed'
  departure_input_digest?: string
  input_track?: InputTrack
  follow_mode?: 'recorded_path'
  macro_track?: Record<string, unknown>
  farm_profile?: FarmProfile | null
  id: string
  name: string
  folder?: string
  fingerprint?: string
  is_default?: boolean
  waypoints: Waypoint[]
}

/** 索引为零基；显示时+1，稳定ID优先用于定位。 */
export interface RouteIssue {
  code: string
  message: string
  waypoint_index?: number
  waypoint_id?: string
  segment_index?: number
  field?: string
  start_waypoint_id?: string
  end_waypoint_id?: string
}
export interface RecordedDepartureGeometry {
  source_bearing: number
  target_bearing: number
  source_heading: number
  change_deg: number
  turn_deg: number
  distance_m: number
  blocked: boolean
  reason: string | null
}
export interface SavedShapePreview {
  points: Waypoint[]
  locks: string[]
  removed: number
  moved: number
  source_start: number | null
  departure?: RecordedDepartureGeometry | null
}
export interface RecordedEditPreview {
  ok: true
  route: Route
  source_digest: string
  execution: { mode: 'derived_feedback'; departure?: RecordedDepartureGeometry | null; [key: string]: unknown }
}

export interface UiPreferences {
  last_map_id: string
  last_routes: Record<string, { route_id: string; run_id: string }>
  persistent_coordinates: boolean
  persistent_scan?: boolean
  persistent_auto_refresh?: boolean
  persistent_coverage?: 'off' | '60m' | '90m'
  special_icon_model: 'existing' | 'experimental' | 'experimental_int8'
  patrol_yolo_special_buoy?: boolean
  farm_yolo_special_buoy?: boolean
  seen_int8_default_notice?: boolean
  seen_farm_yolo_notice?: boolean
  recall_priority?: boolean
  game_map_overlay_enabled?: boolean
  player_cursor?: string
  background_auto_mute?: boolean
}
export interface KiboCursorVariant {
  id: string
  label: string
  frames: number
  sprite_url: string
}
export interface KiboCursorItem {
  id: string
  no: number | string
  name: string
  frames: number
  width: number
  height: number
  builtin: boolean
  sprite_url: string
  variants?: KiboCursorVariant[]
}
export interface KiboCursorCatalog {
  ok: boolean
  items: KiboCursorItem[]
  cached?: boolean
  source?: string
  error?: string
}
export type SpecialIconModelId = UiPreferences['special_icon_model']
export interface SpecialIconModelOption {
  id: SpecialIconModelId
  label: string
  experimental: boolean
  ready: boolean
  detail: string
  reason: string
}
export interface SpecialIconModelResponse {
  selected: SpecialIconModelId
  effective: SpecialIconModelId
  options: SpecialIconModelOption[]
  reason: string
}
export interface ManualPose {
  source: 'manual_sift' | 'manual_bigmap'
  map_id: string
  observation_id: string
  frame_seq: number
  captured_at: number
  expires: number
  expires_at_ms: number
  x: number
  y: number
  heading: number | null
}
export interface ManualObservationResponse {
  ok: true
  readonly: boolean
  enabled: boolean
  hud_enabled?: boolean
  scan_enabled?: boolean
  observation: {
    status: 'observing' | 'idle'
    map_id: string | null
    observation_id: string | null
    stage: string
    current: ManualPose | null
    scan_enabled?: boolean
    auto_refresh?: boolean
    scan_stats?: { visited: number; sightings: number; eggs: number; vanished_eggs: number }
    scan_trail?: [number, number, number?][]
  }
}

export interface SpecialKiboAlarmSettings {
  ok: true
  readonly: boolean
  enabled: boolean
  filename: string | null
  default_name: string
}

export interface UiPreferencesResponse {
  ok: true
  readonly: boolean
  preferences: UiPreferences
}

export interface RouteCheckResponse {
  ok: boolean
  readonly: boolean
  valid: boolean
  map_revision: string
  issues: RouteIssue[]
}
export interface RouteValidation {
  mapId: string
  revision: string
  fingerprint: string
  issues: RouteIssue[]
}

export interface RouteStore {
  active_route_id: string | null
  folders?: string[]
  routes: Route[]
}

/** GET /routes 及可写模式的保存、激活、重置、删除响应。 */
export interface RouteStoreResponse {
  ok: boolean
  readonly: boolean
  route_id?: string
  /** 只读模式的写请求仅返回 ok / readonly，不改航线库。 */
  route_store?: RouteStore
}

export interface RouteSaveRequest {
  route: Route
  activate?: boolean
}

export interface RouteResetRequest {
  route_id?: string | null
}

/** 与旧 Qt 导出文件兼容；导入也接受裸 Route。 */
export interface RouteDocument {
  schema_version: 1 | 2 | 3
  map_id: string
  route: Route
}

export interface RouteImportResponse {
  ok: boolean
  readonly: boolean
  /** 仅为草稿，尚未保存。 */
  route: Route
}

export interface ListWriteResponse {
  ok: boolean
  readonly?: boolean
  changed: number
  map_id: string
  error?: string
}

export interface ReportIndex {
  map_id: string
  runs: RunSummary[]
  archived_runs: RunSummary[]
}

export interface RunSummary {
  archived_at?: number | null
  id: string
  modified: number
  status: string
  ok?: boolean
  route_summary?: string
}

export interface PlannedWaypoint extends WorldPoint {
  departure_ref?: DepartureRef
  recording_gap_before?: boolean
  track_t?: number
  id?: string
  point_id?: string
  name?: string
  must_reach?: boolean
  altitude_seconds?: number
  altitude_mode?: AltitudeMode
  ground_arrival?: boolean
  landing_seconds?: number
  gather_seconds?: number
  gather_item?: string
  farm_seconds?: number
  farm_mode?: 'orbit' | 'spot'
  farm_actions?: string[]
  farm_target?: string
  reached?: boolean
  status?: 'reached' | 'skipped' | 'target' | 'unreached' | 'unconfirmed'
  skip_reason?: string
  kind?: string
  arrival_evidence?: 'native_sift_ordered_cross_section'
}

export interface RecordedPlayback {
  prior_m_s: number | null
  planning_m_s: number | null
  observed_m_s: number | null
  source: 'prior' | 'prior_or_vo' | 'native_sift' | null
  speed_note: string | null
  counts: { stopped: number; smooth: number } | null
  w_overlap?: { ascend: number; descend: number; unproven: number } | null
  stop_reason: string | null
  interruption?: { waypoint: number | null; reason: string }
  arrow_wait: boolean
}

export interface RecordedFollowHistory {
  route_id: string
  status: string | null
  stop_reason: string | null
  progress_m: number | null
  confirmed_releases: { key: 'Space' | 'Ctrl' | 'S'; held_seconds: number | null }[]
  release_error: string | null
  cleanup_error: string | null
  raw: Record<string, unknown> | null
}

export interface PlannedRouteInfo {
  follow_mode?: 'recorded_path'
  input_track?: InputTrack
  macro_track?: Record<string, unknown>
  recorded_vertical?: RecordedVertical
  attempted?: boolean
  recorded_playback?: RecordedPlayback
  dispatch_summary?: {
    processed: number | null; reason: string | null
    failure?: { seq: number; same_time_seq: number; kind: 'down' | 'up' | 'turn'; state: 'sent' | 'not_sent' | 'unconfirmed'; late_ms: number | null }
  }
  route_id: string
  name: string
  waypoints: PlannedWaypoint[]
  geometry_source?: string
  total_waypoints?: number
  reached_count?: number
  unreached_count?: number
  unconfirmed_count?: number
  execution_status?: 'completed' | 'partially_completed' | 'unreached' | 'unconfirmed'
}

/** /api/maps/{mid}/viewer 的 state；字段很多，这里只列前端已用到的，其余按需补 */
export interface ViewerState {
  map_id: string
  runs: RunSummary[]
  archived_runs?: RunSummary[]
  run_archived?: boolean
  run_id: string | null
  current_target?: WorldPoint | null
  route_cursor?: number | null
  planned_route: PlannedWaypoint[]
  planned_routes: PlannedRouteInfo[]
  routes_completed?: {
    route_id: string
    name?: string
    status?: string
    passed?: unknown[]
    waypoints?: number
    pulses?: number
  }[]
  total_planned_waypoints?: number
  total_reached_waypoints?: number
  total_unreached_waypoints?: number
  total_unconfirmed_waypoints?: number
  recorded_follow?: RecordedFollowHistory
  trajectory: TrajectoryPoint[]
  projection_version?: 'trajectory-shape-v1'
  trajectory_sweep?: TrajectorySweep | null
  report_coverage?: { radius_units?: number; radius_m?: number; scan_pulses?: { x: number; y: number; radius_units: number; radius_m?: number }[] } | null
  run_passed?: unknown[] | boolean | null
  run_ok?: boolean
  pulse_count?: number
  trajectory_note?: string
  geometry_source_note?: string
  sightings: unknown[]
  status: string
  route_store: RouteStore
  visited: Record<string, unknown>
  persistent_scan_trail?: [number, number, number?][]
  coverage: { radius_m: number; radius_units: number }
  today: string
  history: Record<string, number>
  [key: string]: unknown
}

export interface LayerDef {
  key: string
  label: string
  color: string
  default: boolean
  swatch: 'solid' | 'rainbow'
}

export type ConfigType = 'drop_down' | 'multi_selection' | 'bool' | 'int' | 'float' | 'str' | 'json' | 'hotkey' | 'game_key'

export interface ResourceSetupStatus {
  readonly: boolean
  busy: boolean
  catalog_status: 'ready' | 'configuration_required' | 'invalid'
  hint: string
  status: 'idle' | 'running' | 'cancelling' | 'completed' | 'failed'
  error: string
  sources?: { id: string; label: string; url: string; note: string }[]
  default_source?: string
  active_source?: string
  /** 旧后端可能不返回 Windows 运行环境检测结果。 */
  runtime_dependencies?: {
    id: 'dotnet_desktop8' | 'webview2' | 'net_framework'
    name: string
    available: boolean
    version: string | null
    description: string
    download_url: string
    docs_url: string
    required: boolean
    windows_default: string
  }[]
  packages: {
    id: string
    label: string
    version: string
    kind: 'map' | 'ocr' | 'icons' | 'templates'
    required: boolean
    available: boolean
    installed: boolean
    present?: boolean
    size: number
    source_url: string
    license_note: string
    reason?: string
  }[]
  progress: {
    bytes: number; total: number; phase?: string; package_id?: string; file?: string
    tiles_total?: number; tiles_completed?: number; tiles_cached?: number; network_bytes?: number
    speed_bps?: number | null; eta_seconds?: number | null; source?: string
    tile?: { x: number; y: number; index: number; attempt: number }
    packages?: Record<string, {
      bytes: number; total: number; phase?: string; status: 'waiting' | 'running' | 'verified'
      tiles_total?: number; tiles_completed?: number; tiles_cached?: number; network_bytes?: number
      speed_bps?: number | null; eta_seconds?: number | null; source?: string; archive_error?: string
    }>
  }
  checks: { key: string; label: string; available: boolean; detail: string }[]
}

export interface ConfigItem {
  key: string
  label: string
  value: unknown
  default: unknown
  desc: string
  type: ConfigType
  options: string[]
  option_labels?: Record<string, string>
  applicability?: {
    status: 'applicable' | 'inapplicable' | 'compatibility' | 'unknown'
    effective: boolean | null
    consumer: string
    scope: string
    reason: string
    context_reason: string
    basis: 'configuration'
    runtime_verified: false
  }
  hidden?: boolean
  min: number | null
  max: number | null
  step: number
}

export type OptimizationScore = -2 | -1 | 0 | 1 | 2

export interface OptimizationVariant {
  value: string
  label: string
  version: string
  status: string
  available: boolean
  runtime_available?: boolean
  unavailable_reason?: string
  expected_score: OptimizationScore
  measured_score: OptimizationScore | null
  benefit: string
  cost: string
  evidence: string
  measurement_scope: string
}

export interface OptimizationModule {
  id: string
  key: string
  label: string
  default: string
  mode: 'live' | 'shadow'
  reason: string
  variants: OptimizationVariant[]
  history: { version: string; outcome: string }[]
  reference_ids?: string[]
}

export interface OptimizationReference {
  id: string
  title: string
  url: string
  scope: string
}

export interface OptimizationCatalog {
  version: string
  score_scale: { min: number; max: number; description: string }
  modules: OptimizationModule[]
  references?: OptimizationReference[]
  reference_scope?: string
}

export interface ConfigSchema {
  ready: boolean
  map_id?: string | null
  route_options_error?: string
  map_route_selections?: Record<string, string[]>
  hint?: string
  readonly?: boolean
  task_name?: string
  description?: string
  categories?: { key: string; title: string; items: ConfigItem[] }[]
  /** 只读模块说明；当前选择始终来自 categories 中对应 ConfigItem.value。 */
  experiments?: OptimizationCatalog
}

export interface GateRow {
  name: string
  ok: boolean
  text: string
}

export interface TrajectoryPoint extends WorldPoint {
  kind: 'verified' | 'estimated' | 'input_track_fix'
  break_before?: boolean
  break_reasons?: string[]
  segment_id: string | number
  seq?: number
  run_id?: string
  map_id?: string
  route_id?: string
  source?: string
  capture_timestamp?: number
  capture_clock?: string
  capture_role?: string
  frame_timestamp?: number
  frame_clock?: string
  frame_seq?: number
  phase?: string
  action_epoch?: number
  action_keys?: string[]
  pause_epoch?: number
  anchor_epoch?: number
  resume_epoch?: number
  holding?: boolean
  speed_world?: number
  /** 原始定位误差；只用于显示有界去齿，不改控制或覆盖资格。 */
  uncertainty_world?: number
}
export interface TrajectorySweep {
  radius_units: number
  radius_m?: number | null
  mode: 'estimated' | 'observation' | 'mixed'
  actual_coverage_eligible: false
  daily_visits_eligible: false
  note: string
}
export interface ObservationDelta {
  contract: 'patrol-observation-v1'
  projection_version: 'trajectory-shape-v1'
  map_id: string
  stream_id: string | null
  run_id: string | null
  state: 'unavailable' | 'running' | 'paused' | 'stale' | 'stopped' | 'finalized'
  points: TrajectoryPoint[]
  reset: boolean
  first_seq: number
  last_seq: number
  next_seq: number
  more: boolean
  truncated: boolean
  truncated_before_seq: number
  discontinuity: { reason: string; from_seq: number; to_seq: number } | null
  poll_after_ms: number
  sweep: TrajectorySweep | null
}
export interface ObservationView extends Omit<ObservationDelta, 'points'> {
  points: TrajectoryPoint[]
  received_at_ms: number
}
/** 仅展示服务端的门控结论；前端不根据距离重新判定。 */
export interface DiscoveryGate {
  eligible?: boolean
  reason?: string | null
  trusted_radius_m?: number | null
  apparent_distance_m?: number | null
  pixel_offset?: [number, number] | null
  scale_assumption?: Record<string, unknown> | null
  geometry_source?: unknown
}
/** 只解释原记录已提供的定位/目录绑定证据，不代表坐标门控通过。 */
export interface DiscoveryBindingEvidence {
  status?: string | null
  reason?: string | null
  diagnostics?: { status?: string | null; reason?: string | null } | null
  [key: string]: unknown
}
export interface DiscoveryMember {
  ref: string
  id?: string | number | null
  run_id?: string
  observations?: number
  coordinate_status?: string
  position_source?: string | null
}
export interface DiscoverySourceStorage {
  /** 实时快照的路径是计划写入位置；旧记录不提供这两个字段。 */
  storage?: 'live'
  persisted?: boolean
}
interface DiscoverySourceProvenance extends DiscoverySourceStorage {
  file?: string
  json_pointer?: string
  record_id?: unknown
}
export interface DiscoveryClassificationSource extends DiscoverySourceStorage {
  kind: 'sidecar' | 'record' | 'unknown'
  file: string
  json_pointer: string
  declared_classification?: unknown
  sidecar?: { file: string; json_pointer: string; classification: string; applied: boolean } | null
}
export interface DiscoveryCoordinateCorrection {
  sidecar?: string
  run_id?: string
  reason?: unknown
  action?: string
  record_fingerprint_matched?: boolean
  automatic_position_before_review?: [number, number] | null
  automatic_position_provenance?: unknown
  anchor?: Record<string, unknown> | null
}
export interface DiscoveryImage {
  status: 'available' | 'missing' | 'unavailable'
  id: string | null
}
export interface TrialObservation {
  event_index: number
  frame_id: string
  observed_at: number | null
  complete: boolean
  accepted: boolean
  temporal_status: 'pending' | 'confirmed' | 'conflict' | 'discarded_job' | 'unknown'
  confirmed: boolean
  score: number | null
  evidence_kind: 'confirmation' | 'difference' | null
  evidence_crop: [number, number, number, number] | null
  image: DiscoveryImage
}
export interface TrialTrack {
  run_id: string
  map_id: string
  route_id: string
  epoch: number
  track_id: number
  position: null
  human_verified: false
  score_calibrated: false
  confirmed_count: number
  observation_count: number
  observations: TrialObservation[]
}
export interface TrialDiscoveries {
  map_id: string
  limits: { runs: number; tracks: number; observations: number }
  runs: {
    run_id: string
    map_id: string
    mode: 'shadow' | 'eggtrial' | 'unknown'
    status: 'closed' | 'active' | 'unavailable' | 'degraded' | 'unknown'
    model: { model_id: string | null; version: string | null; manifest_sha256: string | null }
    policy_version: string | null
    tracks: TrialTrack[]
    truncated: boolean
  }[]
  truncated: boolean
  unavailable_runs: number
}
export interface Discovery {
  id: string | number | null
  ref: string
  group_id?: string
  representative_ref?: string
  map_id: string
  run_id: string
  position: [number, number] | null
  position_allowed: boolean
  /** 未通过正式定位门控时的粗略估计坐标（半透明疑似标点与查漏补缺用）。 */
  estimated_position?: [number, number] | null
  estimated_position_source?: string | null
  estimated_player_pose?: [number, number] | null
  /** 后端只读发现状态；分类排除和隐藏独立。 */
  discovery_state?: 'located' | 'unlocated' | 'pending'
  classification_excluded?: boolean
  first_seen: number | null
  last_seen: number | null
  cycle_start: number | null
  vanished?: boolean
  vanished_at?: number | null
  observations: number
  suspected: boolean | null
  /** 疑似原因，例如 cnn_borderline（CNN 处于疑似区间）。 */
  suspected_reason?: string | null
  /** 靠近已知 boss、旁边普通刷新点也说得通：标“疑似”。spawns 是这些刷新点坐标。 */
  boss_suspect?: { name?: string; kind?: string; site?: [number, number] | null; spawns: [number, number][] } | null
  /** 确定是已知 boss 点位的图标（已排除出特殊奇波档案）。 */
  boss_site?: { name?: string; kind?: string; site?: [number, number]; how?: string } | null
  coordinate_status: string
  classification?: string
  position_source?: string | null
  /** 仅服务端固定目录关联身份，不据此在前端补坐标。 */
  fixed_site_id?: string | null
  fixed_site_label?: string | null
  catalog_fingerprint?: string | null
  bearing_only?: boolean
  position_provenance?: { confidence?: number | null; measurement?: boolean; human_confirmed?: boolean; [key: string]: unknown } | null
  members?: DiscoveryMember[]
  group_kind?: 'anchor' | 'sensing_batch'
  member_count?: number
  anchor_member_count?: number
  region_merged?: boolean
  region_site_count?: number
  record_index?: number
  spans_refresh?: boolean
  position_timestamp?: number | null
  position_gate?: DiscoveryGate | null
  fixed_site_binding?: DiscoveryBindingEvidence | null
  /** 必须与当前原帧身份一致，才可用于解释等待/失败原因。 */
  fixed_site_binding_diagnostics?: DiscoveryBindingEvidence & { frame_id?: string; captured_at?: number } | null
  latest_observation_gate?: DiscoveryGate | null
  coordinate_decisions?: { source: string; timestamp?: number | null; gate?: DiscoveryGate | null }[]
  projection_reason?: string | null
  uncertainty_units?: number | null
  classification_evidence?: Record<string, unknown> | null
  classification_provenance?: DiscoveryClassificationSource | null
  coordinate_correction?: DiscoveryCoordinateCorrection | null
  source_provenance?: DiscoverySourceProvenance | null
  evidence_image?: DiscoveryImage
  evidence_run_id?: string | null
  evidence_image_kind?: 'egg' | 'special' | null
  world_3d_range?: { d_3d_m?: number; d_horiz_m?: number; bearing_deg?: number; player_z?: number | null; player_pose?: [number, number]; target_xy?: [number, number]; t?: number | null } | null
  world_3d_history?: { t?: number | null; d_3d_m?: number; d_horiz_m?: number; bearing_deg?: number; player_pose?: [number, number]; player_z?: number | null; target_xy?: [number, number]; run_id?: string | null }[]
  triangulated_position?: [number, number] | null
  bearing_track?: { t?: number | null; pose?: [number, number]; bearing_deg?: number; run_id?: string | null }[]
  raw_record?: Record<string, unknown>
  dismissed?: boolean
  [key: string]: unknown
}
export interface FixedEggSite {
  site_id: string
  name: string
  position: [number, number]
  source_id: string | number
}
export interface FixedEggCatalog {
  status: 'ready' | 'missing' | 'invalid'
  reason?: string
  source_url?: string
  fingerprint?: string
  coverage: 'source_snapshot_not_exhaustive'
  egg_sites: FixedEggSite[]
}
export interface DiscoveryData {
  fixed_catalog?: FixedEggCatalog
  map_id: string
  count: number
  active_count: number
  group_count: number
  located_count: number
  unlocated_count: number
  groups: Discovery[]
  weak_signals?: {
    label: string
    confidence: number
    position: [number, number]
    observations: number
    run_id?: string | null
    last_seen?: number | null
  }[]
  pending?: Discovery[]
  pending_count?: number
  /** 类别确认且未隐藏/分类排除的来源记录数，不等于个体数。 */
  confirmed_record_count?: number
  sightings?: Discovery[]
  records?: Discovery[]
  dismissed_count: number
  dismissed?: Discovery[]
  excluded?: Discovery[]
}

/** 延用旧 Web 取值，auto=跟随系统，neutral=中性蓝。 */
export interface AppearanceSettings {
  theme: 'dark' | 'light' | 'auto'
  palette: 'sprout' | 'neutral'
  reduced_motion: boolean
  corner?: 'rounded' | 'square'
  accent?: string
}
export type AppearanceResponse =
  { ok: true; readonly: boolean; settings: AppearanceSettings } | { ok: false; error: string }

/** 地图变更及重置会原子返回更新后的依赖配置。 */
export interface ConfigWriteResponse {
  ok: boolean
  readonly?: boolean
  error?: string
  schema?: ConfigSchema
}

export type TakeoffMode = '连续跳跃' | '长按跳跃'
export interface RecordingPoint extends WorldPoint {
  t: number
  segment: number
  heading: number | null
}
export interface RecordingAction {
  id: string
  segment: number
  kind: string
  keys: string[]
  start: number
  end: number
  seconds: number
  confirmed: boolean
}
export interface ManualRecording {
  route_id?: string
  current?: null | { x: number; y: number; heading: number | null; captured_at: number; expires: number; expires_at_ms: number }
  guide?: {
    text?: string
    substep?: 'idle' | 'focus_window' | 'open_map' | 'expose_arrow' | 'close_map' | 'wait_still' | 'ready' | 'recording' | 'review' | 'relocalize' | 'finishing' | 'stopped'
    phase: 'idle' | 'anchor' | 'origin' | 'ready' | 'recording' | 'gap' | 'review' | 'finishing' | 'stopped'
    end_state: 'none' | 'held' | 'settling' | 'pending_fix' | 'covered'
    phase_name: 'air' | 'ground' | null
  }
  session_id: string | null
  map_id: string | null
  status: 'idle' | 'recording' | 'stopped'
  stage: string
  elapsed: number
  seq: number
  points: RecordingPoint[]
  heading: number | null
  actions: RecordingAction[]
  issues: string[]
  takeoff_mode: string
}
export interface RecordingPreview {
  ok: true
  route: Route
  issues: string[]
  stats: { samples: number; waypoints: number; gaps: number }
  /** 每个缺口对应目标航点的零基索引。 */
  gap_edges: number[]
  altitude_groups: { waypoint_id: string; net_seconds: number; mode: string | null;
    inputs: { id: string; seconds: number; start: number; end: number }[] }[]
}
export interface TakeoffConfirmResponse extends ConfigWriteResponse {
  mode: TakeoffMode
  confirmed: true
  schema: ConfigSchema
}

export interface MapPointDetails extends WorldPoint {
  id: string
  mapId: string
  name: string
  kind: 'spawn' | 'teleport' | 'boss' | 'tp-observation' | 'motion-error' | 'egg-site' | 'poi'
  category?: string
  source?: string
  details?: Record<string, string | number>
  habitat?: Habitat
}

export interface BuildIdentity {
  kind: 'source' | 'frozen'
  metadata_status: 'source' | 'available' | 'missing' | 'invalid'
  app_version: string | null
  build_id: string | null
  built_at: string | null
  inputs_digest: string | null
  frontend_digest: string | null
}
export interface EnvironmentStatus {
  checked_at: string
  ok: boolean
  no_game_io: boolean
  build: BuildIdentity
  runtime: { mode: 'demo' | 'real' | 'unknown'; readonly: boolean; native_window: boolean }
  system: { python: string; system: string; release: string; machine: string; bits: number }
  frontend_matches_build: boolean | null
  model_source: 'environment' | 'package_default'
  resources: {
    key: string
    label: string
    path: string | null
    status: 'present' | 'missing' | 'empty' | 'unreadable'
    size: number | null
    kind: 'file' | 'directory'
  }[]
  paths: { executable: string; resources: string; data_root: string; frontend: string | null; models: string | null }
  redacted_summary: string
}

export interface ChildSessionEnv {
  is_windows_64bit: boolean
  is_system_supported: boolean
  os_display_name: string
  is_child_sessions_enabled: boolean
  is_term_service_running: boolean
  is_schedule_service_running: boolean
  is_rdp_hardware_gpu_enabled: boolean
  active_child_session_id: number | null
  is_ready: boolean
  diagnostics: string[]
}

export interface ChildSessionConfig {
  mode: 'local' | 'child'
  auto_connect_on_start: boolean
  auto_launch_game: boolean
  game_exe_path: string
  width: number
  height: number
  suppress_startup_apps: boolean
  logoff_on_exit: boolean
}

export interface ChildSessionLogEntry {
  ts: string
  level: string
  message: string
}

export interface ChildSessionStatus {
  ok: boolean
  mode: ChildSessionConfig['mode']
  state: 'disconnected' | 'connecting' | 'launching_worker' | 'ready' | 'disconnecting' | 'error'
  session_id: number | null
  preview_visible: boolean
  preview_read_only?: boolean
  worker_port: number | null
  worker_ready: boolean
  host_available: boolean
  local_engine_loaded: boolean
  game_in_main_session: boolean
  game_in_child_session: boolean
  detected_game_path: string
  config: ChildSessionConfig
  env: Partial<ChildSessionEnv> | null
  last_error: string
  logs: ChildSessionLogEntry[]
}

export interface HealthStatus {
  build?: BuildIdentity
  ok: boolean
  readonly: boolean
  simulate: boolean
  clients: number
  native_window?: boolean
  cloud_game_available?: boolean
  recorded_follow_focus_wait_s?: number
  recorded_follow_auto_focus?: boolean
}

export interface MapUploadFile {
  name: string
  content: string
}
export interface MapIssue {
  file: string
  error: string
}
export interface MapImportResponse {
  ok: boolean
  readonly: boolean
  preview?: boolean
  plan_revision?: string
  map_revision?: string
  maps?: MapSummary[]
  files?: { name: string; size: number; action: string }[]
  conflicts?: string[]
  planned_maps?: { id: string; name: string; world_size: number[]; image_size: number[] | null }[]
  notes?: string[]
  copied?: string[]
  issues?: MapIssue[]
}
export interface MapManagement {
  ok: boolean
  readonly: boolean
  directory: string
  sources: { name: string; url: string }[]
  issues: MapIssue[]
}

export interface RoutePreviewResponse {
  ok: boolean
  readonly: boolean
  map_revision: string
  routes?: Route[]
  route?: Route
  requested_count?: number
  covered_count?: number
  units_per_meter?: number
  deferred_ids?: string[]
  note: string
  run_id?: string
  source_route_id?: string
}


export interface GatherConfig {
  interact_roi: [number, number, number, number]
  loot_roi: [number, number, number, number]
  interact_key: string
  prompt_text: string
  default_gather_seconds: number
  prompt_wait_timeout: number
  loot_read_delay: number
  calibrated: boolean
}

export interface GatherItemStat {
  item: string
  total_count: number
  actions: number
  last_at: string
  maps: string[]
}

export interface GatherRecord {
  id: string
  timestamp: string
  map_id: string
  route_id: string
  route_name: string
  waypoint_name: string
  items: { item: string; count: number }[]
  gather_seconds: number
  prompt_found: boolean
}

export interface GatherSummary {
  total_actions: number
  total_items: number
  unique_items: number
  by_item: GatherItemStat[]
  recent: GatherRecord[]
}

export interface GatheringResponse {
  ok: true
  readonly?: boolean
  config: GatherConfig
  summary: GatherSummary
}

export interface GithubUpdateAsset {
  name: string
  size: number
  download_url: string
}

export interface GithubUpdateCheckResponse {
  ok: true
  checked_at: string
  current_version: string
  latest_version: string
  has_update: boolean
  release_found: boolean
  release_name: string
  release_url: string
  published_at: string
  notes: string
  assets: GithubUpdateAsset[]
  map_release_url: string
  repo_url: string
}

export interface GithubUpdateDownloadStatus {
  ok: true
  status: 'idle' | 'downloading' | 'done' | 'cancelled' | 'error'
  file_name: string
  saved_path: string
  downloaded_bytes: number
  total_bytes: number
  error: string
}
