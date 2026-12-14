"""界面偏好独立存储；读取不建文件，显式操作与实际执行事件才原子写入。"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re
import tempfile
import threading

_DEFAULT_MAP = 'sprout_valley'
_MAX_BYTES = 128 * 1024
_ID = re.compile(r'[A-Za-z0-9_-]{1,80}\Z')
_RUN_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\Z')
_LOCK = threading.RLock()


class PreferencesError(ValueError):
    """可向界面显示的错误，不包含本机路径或原文件内容。"""


def _defaults():
    return dict(last_map_id=_DEFAULT_MAP, last_routes={}, persistent_coordinates=False,
                persistent_scan=False, persistent_auto_refresh=False, persistent_coverage='60m',
                special_icon_model='experimental_int8',
                patrol_yolo_special_buoy=False,
                farm_yolo_special_buoy=True,
                seen_int8_default_notice=False,
                seen_farm_yolo_notice=False,
                recall_priority=True,
                game_map_overlay_enabled=False,
                player_cursor='default',
                background_auto_mute=False)


def _identifier(value, *, run=False):
    pattern = _RUN_ID if run else _ID
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _validated(value):
    if not isinstance(value, dict):
        raise PreferencesError('界面偏好必须是对象，原文件保持不变。')
    result = {**_defaults(), **value}
    if not _identifier(result['last_map_id']):
        raise PreferencesError('最近地图标识无效，原文件保持不变。')
    if type(result['persistent_coordinates']) is not bool:
        raise PreferencesError('常驻HUD（显示坐标）偏好必须是布尔值，原文件保持不变。')
    if type(result['persistent_scan']) is not bool:
        raise PreferencesError('常驻扫描偏好必须是布尔值，原文件保持不变。')
    if type(result['persistent_auto_refresh']) is not bool:
        raise PreferencesError('自动刷新偏好必须是布尔值，原文件保持不变。')
    if result['persistent_coverage'] not in ('off', '60m', '90m'):
        raise PreferencesError('常驻覆盖范围偏好无效，原文件保持不变。')
    if type(result['game_map_overlay_enabled']) is not bool:
        raise PreferencesError('游戏大地图叠加偏好必须是布尔值，原文件保持不变。')
    if type(result['recall_priority']) is not bool:
        raise PreferencesError('不漏报优先偏好必须是布尔值，原文件保持不变。')
    if type(result['background_auto_mute']) is not bool:
        raise PreferencesError('后台自动静音偏好必须是布尔值，原文件保持不变。')
    if result['special_icon_model'] not in ('existing', 'experimental', 'experimental_int8'):
        raise PreferencesError('识别模型偏好无效，原文件保持不变。')
    for _bool_key, _bool_label in (
        ('patrol_yolo_special_buoy', '巡航特殊奇波增强'),
        ('farm_yolo_special_buoy', '刷闪特殊奇波增强'),
        ('seen_int8_default_notice', '默认模型提示已读状态'),
        ('seen_farm_yolo_notice', '刷闪增强提示已读状态'),
    ):
        if type(result[_bool_key]) is not bool:
            raise PreferencesError(f'{_bool_label}偏好必须是布尔值，原文件保持不变。')
    from skibo.kibo_cursors import is_valid_cursor_id
    if not is_valid_cursor_id(result.get('player_cursor')):
        raise PreferencesError('地图箭头样式偏好无效，原文件保持不变。')
    routes = result['last_routes']
    if not isinstance(routes, dict) or len(routes) > 256:
        raise PreferencesError('最近执行航线格式无效，原文件保持不变。')
    for mid, route in routes.items():
        if (not _identifier(mid) or not isinstance(route, dict)
                or set(route) != {'route_id', 'run_id'} or not _identifier(route['route_id'])
                or not _identifier(route['run_id'], run=True)):
            raise PreferencesError('最近执行航线身份无效，原文件保持不变。')
    return result


def _read(path):
    try:
        with path.open('rb') as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise PreferencesError('界面偏好文件过大，原文件保持不变。')
        value = json.loads(raw)
    except FileNotFoundError:
        return _defaults()
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        raise PreferencesError('界面偏好无法读取或已损坏，原文件保持不变。') from exc
    return _validated(value)


def _write(path, value):
    """同目录临时文件完成 flush/fsync 后替换；失败不破坏原文件。"""
    pending = None
    try:
        raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
        if len(raw) > _MAX_BYTES:
            raise PreferencesError('界面偏好文件过大，原文件保持不变。')
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix='.ui-preferences-', suffix='.tmp', dir=path.parent)
        pending = Path(name)
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
        pending = None
    except (OSError, ValueError, RecursionError) as exc:
        if isinstance(exc, PreferencesError):
            raise
        raise PreferencesError('界面偏好保存失败，原文件保持不变。') from exc
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class UiPreferences:
    """每个 API 会话自己的只读覆盖；执行事件与界面写入共用合并锁。"""

    def __init__(self, root, *, readonly=False):
        self.path = Path(root).resolve() / 'config' / 'ui_preferences.json'
        self.readonly = readonly
        self._override = {}

    def read(self):
        with _LOCK:
            return deepcopy({**_read(self.path), **self._override})

    def patch(self, patch):
        if not isinstance(patch, dict) or set(patch) - {
            'last_map_id', 'persistent_coordinates', 'persistent_scan',
            'persistent_auto_refresh', 'persistent_coverage', 'special_icon_model',
            'patrol_yolo_special_buoy', 'farm_yolo_special_buoy',
            'seen_int8_default_notice', 'seen_farm_yolo_notice', 'recall_priority',
            'game_map_overlay_enabled', 'player_cursor', 'background_auto_mute',
        }:
            raise PreferencesError('仅可修改最近地图、常驻HUD、常驻扫描、自动刷新、常驻覆盖范围、识别模型、特殊奇波增强、不漏报优先、提示状态、游戏内地图叠加、光标与后台自动静音；最近航线由实际执行事件记录。')
        with _LOCK:
            stored = _read(self.path)
            updated = _validated({**stored, **self._override, **patch})
            if patch:
                if self.readonly:
                    self._override.update(deepcopy(patch))
                elif updated != stored or not self.path.exists():
                    _write(self.path, updated)
            return deepcopy(updated)


    def mark_route_started(self, map_id, route_id, run_id):
        """可写宿主共用纯写函数；只读 Mock 的实际事件只覆盖本会话。"""
        if not _identifier(map_id) or not _identifier(route_id) or not _identifier(run_id, run=True):
            raise PreferencesError('实际执行的地图、航线或运行身份无效。')
        with _LOCK:
            if not self.readonly:
                return mark_route_started(self.path.parent.parent, map_id, route_id, run_id)
            current = self.read()
            self._override.update(
                last_routes={**current['last_routes'], map_id: dict(route_id=route_id, run_id=run_id)})
            return self.read()


def mark_route_started(root, map_id, route_id, run_id):
    """实际航线开始事件的纯写入口；选中、预览与启动请求不能调用此函数。

    不导入任务、服务器或引擎；同身份重复事件不写盘。读取损坏时抛出
    PreferencesError，调用者可记录该错误，不能覆盖文件或影响已开始的巡航。
    """
    if not _identifier(map_id) or not _identifier(route_id) or not _identifier(run_id, run=True):
        raise PreferencesError('实际执行的地图、航线或运行身份无效。')
    path = Path(root).resolve() / 'config' / 'ui_preferences.json'
    with _LOCK:
        current = _read(path)
        entry = dict(route_id=route_id, run_id=run_id)
        if current['last_routes'].get(map_id) == entry:
            return deepcopy(current)
        updated = {**current, 'last_routes': {**current['last_routes'], map_id: entry}}
        _validated(updated)
        _write(path, updated)
        return deepcopy(updated)
