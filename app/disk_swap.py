"""换盘（磁盘目录切换）：按相对路径逐字节核对两工位尚未取样的照片。

业务场景：封口照片已经从旧盘（当前目录）复制到新盘（新目录），训练中的会话
需要把后续取样位置切换到新盘，且不能影响正在执行的训练步与已经提交的历史。

协议要点（与需求逐条对应）：

1. 请求提交两个目录：``current_dir``（旧盘/当前训练目录）与 ``new_dir``（新盘目录）。
   两份清单中的照片都位于当前目录之下，按**相对当前目录的相对路径**核对。
2. 核对范围只包含两个工位**还没取样**的条目（游标之后）。已提交步保留当时的绝对
   路径，不参与改写，因此旧盘卸下后历史记录仍指向旧路径（文件可不在）。
3. 核对期间不持有会话锁：同一会话仍可正常提交训练步。核对完成后的**切换判定与
   提交**在会话锁内完成（切换只发生在步与步之间，两个工位一起换目录）。
4. 判定时仍待取的照片若在新盘缺失 / 读取失败 / 与旧盘逐字节不同，逐条报出路径，
   并保留旧目录（本次换盘失败，不改任何条目路径）。
5. 若所有问题照片都落在“当前正在执行的训练步”窗口内（核对期间被取样消耗），
   支持两种处理：``reject`` 直接退回（调用方可等该步结束后用剩余照片重新发起）；
   ``wait`` 等当前步结束后按剩余照片再判断，问题被消耗完则成功切换。
6. 换盘成功后，仅改写尚未取样条目的绝对路径到新目录；旧盘卸下也能从当前进度续训。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class DiskSwapRequestError(ValueError):
    """换盘请求本身不合法（目录不存在、清单路径不在当前目录下等），对应 HTTP 400。"""


class DiskSwapRejected(RuntimeError):
    """换盘核对未通过：仍待取的照片存在缺失/读取失败/内容不同，保留旧目录，HTTP 409。"""

    def __init__(self, report: "SwapReport"):
        self.report = report
        super().__init__("换盘核对未通过，保留旧目录")


class DiskSwapBusy(RuntimeError):
    """同一会话已有一次换盘正在核对中，拒绝并发的第二次换盘请求，HTTP 409。"""


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class PendingItem:
    """一张待核对的、尚未取样的照片（核对开始时的快照）。"""

    station: int
    index: int  # 在该工位清单中的下标
    relative_path: str  # 相对当前目录的 POSIX 风格相对路径
    old_abs_path: str
    new_abs_path: str
    label: int
    cursor_at_snapshot: int  # 拍快照时该工位的游标


@dataclass
class FileMismatch:
    """一张照片的核对问题。"""

    station: int
    entry_index: int
    relative_path: str
    old_abs_path: str
    new_abs_path: str
    issue: str  # missing | not_a_file | unreadable | content_differs | old_missing | old_unreadable
    detail: str
    old_size: Optional[int]
    new_size: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "station": self.station,
            "entry_index": self.entry_index,
            "relative_path": self.relative_path,
            "issue": self.issue,
            "detail": self.detail,
            "old_abs_path": self.old_abs_path,
            "new_abs_path": self.new_abs_path,
            "old_size_bytes": self.old_size,
            "new_size_bytes": self.new_size,
        }


@dataclass
class SwapPlan:
    """核对阶段产出的不可变计划：待核对条目 + 逐文件核对结果。"""

    current_dir: str
    new_dir: str
    on_inflight: str
    cursors_at_snapshot: List[int]
    step_at_snapshot: int
    items: List[PendingItem] = field(default_factory=list)
    mismatches: List[FileMismatch] = field(default_factory=list)
    checked_count: int = 0
    verified_count: int = 0
    started_at: float = 0.0
    finished_at: float = 0.0

    def mismatch_by_key(self) -> Dict[Tuple[int, int], FileMismatch]:
        return {(m.station, m.entry_index): m for m in self.mismatches}


@dataclass
class SwapReport:
    """一次换盘请求的完整报告（成功或失败都返回同一结构）。"""

    switched: bool
    current_dir: str
    new_dir: str
    on_inflight: str
    mode: str  # reject | wait
    reason: str
    cursors_at_snapshot: List[int]
    cursors_at_commit: Optional[List[int]]
    step_at_snapshot: int
    step_at_commit: Optional[int]
    items_snapshotted: int
    items_checked: int
    items_verified: int
    items_consumed_during_verify: int
    items_rewritten: int
    mismatches: List[Dict[str, Any]]
    mismatches_remaining: List[Dict[str, Any]]
    inflight_mismatches: List[Dict[str, Any]]
    swap_history: List[Dict[str, Any]]
    timed_out: bool = False
    waited_for_inflight_step: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "switched": self.switched,
            "reason": self.reason,
            "mode": self.mode,
            "on_inflight": self.on_inflight,
            "current_dir": self.current_dir,
            "new_dir": self.new_dir,
            "step_at_snapshot": self.step_at_snapshot,
            "step_at_commit": self.step_at_commit,
            "cursors_at_snapshot": self.cursors_at_snapshot,
            "cursors_at_commit": self.cursors_at_commit,
            "items": {
                "snapshotted_pending": self.items_snapshotted,
                "byte_checked": self.items_checked,
                "byte_verified_equal": self.items_verified,
                "consumed_by_steps_during_verify": self.items_consumed_during_verify,
                "paths_rewritten": self.items_rewritten,
            },
            "mismatches": self.mismatches,
            "mismatches_remaining": self.mismatches_remaining,
            "mismatches_in_current_step_window": self.inflight_mismatches,
            "waited_for_inflight_step": self.waited_for_inflight_step,
            "timed_out": self.timed_out,
            "swap_history": self.swap_history,
        }


# ---------------------------------------------------------------------------
# 目录与相对路径
# ---------------------------------------------------------------------------


def resolve_dir(path_str: str, field_name: str) -> Path:
    """把请求中的目录解析为绝对真实路径，并校验它是存在的目录。"""
    if not isinstance(path_str, str) or not path_str.strip():
        raise DiskSwapRequestError(f"{field_name} 不能为空")
    p = Path(path_str).expanduser()
    try:
        resolved = p.resolve(strict=True)
    except FileNotFoundError as exc:
        raise DiskSwapRequestError(f"{field_name} 不存在: {path_str}") from exc
    except OSError as exc:
        raise DiskSwapRequestError(f"{field_name} 无法解析: {path_str}（{exc}）") from exc
    if not resolved.is_dir():
        raise DiskSwapRequestError(f"{field_name} 不是目录: {resolved}")
    return resolved


def relative_under(base: Path, target: Path) -> str:
    """返回 target 相对 base 的 POSIX 风格相对路径；不在 base 之下则报错。"""
    try:
        rel = target.relative_to(base)
    except ValueError as exc:
        raise DiskSwapRequestError(
            f"清单条目路径 {target} 不在当前目录 {base} 之下，无法按相对路径核对"
        ) from exc
    return rel.as_posix()


# ---------------------------------------------------------------------------
# 逐字节核对
# ---------------------------------------------------------------------------

_CHUNK = 1024 * 1024


def _sha256_of(path: Path) -> Tuple[str, int]:
    """计算文件 SHA-256 与字节数；任何读取失败抛出 OSError。"""
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def compare_pair(old_path: Path, new_path: Path) -> Optional[FileMismatch]:
    """逐字节核对一对文件；一致返回 None，否则返回 FileMismatch（不含工位信息时占位）。"""
    old_exists = old_path.exists()
    old_is_file = old_path.is_file() if old_exists else False
    new_exists = new_path.exists()
    new_is_file = new_path.is_file() if new_exists else False

    old_size: Optional[int] = None
    new_size: Optional[int] = None
    try:
        if old_is_file:
            old_size = old_path.stat().st_size
    except OSError:
        old_size = None
    try:
        if new_is_file:
            new_size = new_path.stat().st_size
    except OSError:
        new_size = None

    if not new_exists:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="missing", detail=f"新盘缺少文件: {new_path}",
            old_size=old_size, new_size=None,
        )
    if not new_is_file:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="not_a_file", detail=f"新盘路径不是普通文件: {new_path}",
            old_size=old_size, new_size=new_size,
        )

    # 新盘文件存在：尝试读取两边内容并比对
    try:
        new_hash, new_size = _sha256_of(new_path)
    except OSError as exc:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="unreadable", detail=f"新盘文件读取失败: {type(exc).__name__}: {exc}",
            old_size=old_size, new_size=new_size,
        )

    if not old_exists:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="old_missing", detail=f"旧盘文件已不存在，无法逐字节核对: {old_path}",
            old_size=None, new_size=new_size,
        )
    if not old_is_file:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="old_unreadable", detail=f"旧盘路径不是普通文件: {old_path}",
            old_size=old_size, new_size=new_size,
        )
    try:
        old_hash, old_size = _sha256_of(old_path)
    except OSError as exc:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="old_unreadable", detail=f"旧盘文件读取失败: {type(exc).__name__}: {exc}",
            old_size=old_size, new_size=new_size,
        )

    if old_size != new_size or old_hash != new_hash:
        return FileMismatch(
            station=-1, entry_index=-1, relative_path="",
            old_abs_path=str(old_path), new_abs_path=str(new_path),
            issue="content_differs",
            detail=f"逐字节内容不同（旧 {old_size}B sha256={old_hash[:12]}… "
                   f"vs 新 {new_size}B sha256={new_hash[:12]}…）",
            old_size=old_size, new_size=new_size,
        )
    return None


# ---------------------------------------------------------------------------
# 换盘协调（依赖注入 Session，避免与 engine 形成导入环）
# ---------------------------------------------------------------------------


def _snapshot_pending(session: Any, current_dir: Path, new_dir: Path) -> List[PendingItem]:
    """在会话锁内拍摄两个工位“尚未取样”条目的核对快照。"""
    items: List[PendingItem] = []
    for station in range(2):
        cursor = session.cursor[station]
        entries = session.entries[station]
        for index in range(cursor, len(entries)):
            path_str, label_code = entries[index]
            entry_abs = Path(path_str)
            if not entry_abs.is_absolute():
                # 清单允许相对路径：相对服务进程工作目录解析后再求相对路径
                entry_abs = entry_abs.resolve()
            rel = relative_under(current_dir, entry_abs)
            items.append(
                PendingItem(
                    station=station,
                    index=index,
                    relative_path=rel,
                    old_abs_path=str(entry_abs),
                    new_abs_path=str(new_dir / Path(rel)),
                    label=label_code,
                    cursor_at_snapshot=cursor,
                )
            )
    return items


def _verify_plan(
    plan: SwapPlan,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> None:
    """逐文件核对（不持有会话锁，期间训练步可正常提交）。"""
    total = len(plan.items)
    for done, item in enumerate(plan.items, start=1):
        mismatch = compare_pair(Path(item.old_abs_path), Path(item.new_abs_path))
        if mismatch is not None:
            mismatch.station = item.station
            mismatch.entry_index = item.index
            mismatch.relative_path = item.relative_path
            plan.mismatches.append(mismatch)
        else:
            plan.verified_count += 1
        plan.checked_count += 1
        if progress_cb is not None:
            progress_cb(done, total)
    plan.finished_at = time.time()


def _classify_remaining(
    session: Any, plan: SwapPlan
) -> Tuple[List[FileMismatch], List[FileMismatch], int]:
    """在会话锁内把核对问题按“当前是否仍待取”分类。

    返回 (仍待取的问题, 已被核对期间训练步消耗的问题, 被消耗条目数)。
    另外，快照中原本核对一致、但当前已被消耗的条目计入 consumed。
    """
    mismatch_map = plan.mismatch_by_key()
    remaining: List[FileMismatch] = []
    inflight_consumed: List[FileMismatch] = []
    consumed = 0
    for item in plan.items:
        still_pending = item.index >= session.cursor[item.station]
        if not still_pending:
            consumed += 1
            mm = mismatch_map.get((item.station, item.index))
            if mm is not None:
                inflight_consumed.append(mm)
        else:
            mm = mismatch_map.get((item.station, item.index))
            if mm is not None:
                remaining.append(mm)
    return remaining, inflight_consumed, consumed


def _apply_swap(session: Any, plan: SwapPlan) -> int:
    """在会话锁内执行切换：改写两个工位仍待取条目的绝对路径到新目录。"""
    rewritten = 0
    for station in range(2):
        entries = session.entries[station]
        cursor = session.cursor[station]
        for index in range(cursor, len(entries)):
            path_str, label_code = entries[index]
            entry_abs = Path(path_str)
            if not entry_abs.is_absolute():
                entry_abs = entry_abs.resolve()
            try:
                rel = entry_abs.relative_to(Path(plan.current_dir)).as_posix()
            except ValueError:
                # 二次换盘：条目可能已经指向上一次的新目录
                rel = relative_under(Path(plan.current_dir), entry_abs)
            new_abs = str(Path(plan.new_dir) / Path(rel))
            entries[index] = (new_abs, label_code)
            rewritten += 1
    # 同步刷新对外展示用的 manifests 快照（历史步内的路径保持原样不动）
    for station, manifest in enumerate(session.manifests):
        for index, entry in enumerate(manifest.get("entries", [])):
            if index >= session.cursor[station]:
                path_str = entry["path"]
                entry_abs = Path(path_str)
                if not entry_abs.is_absolute():
                    entry_abs = entry_abs.resolve()
                try:
                    rel = entry_abs.relative_to(Path(plan.current_dir)).as_posix()
                except ValueError:
                    rel = relative_under(Path(plan.current_dir), entry_abs)
                entry["path"] = str(Path(plan.new_dir) / Path(rel))
    return rewritten


def request_disk_swap(
    session: Any,
    current_dir: str,
    new_dir: str,
    on_inflight: str = "reject",
    wait_timeout: float = 600.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    gate_held_cb: Optional[Callable[[], None]] = None,
) -> SwapReport:
    """换盘主入口：核对（锁外）→ 判定/等待 → 切换（锁内，步间提交）。

    - 成功返回 switched=True 的 SwapReport；
    - 核对不通过且不满足切换条件时抛 DiskSwapRejected（携带完整报告，保留旧目录）；
    - 同一会话并发第二次换盘抛 DiskSwapBusy。

    ``gate_held_cb`` 在拿到换盘闸门、开始拍快照之前被调用一次（测试/演示钩子，
    便于确定性地制造“已有换盘在途”的并发场景）。
    """
    if on_inflight not in ("reject", "wait"):
        raise DiskSwapRequestError("on_inflight 只支持 'reject' 或 'wait'")

    cur_dir = resolve_dir(current_dir, "current_dir")
    nw_dir = resolve_dir(new_dir, "new_dir")
    if cur_dir == nw_dir:
        raise DiskSwapRequestError("current_dir 与 new_dir 不能是同一个目录")

    # 同一会话同一时间只允许一次换盘核对（独立的换盘闸门，不与训练步互斥）
    if not session.swap_gate.acquire(blocking=False):
        raise DiskSwapBusy(
            f"会话 {session.id} 已有一次换盘正在核对中，请等待其结束后再发起"
        )
    try:
        if gate_held_cb is not None:
            gate_held_cb()
        # 拍快照前先校验：两个工位**仍待取**条目必须位于当前目录之下。
        # 已取样条目属于历史，其绝对路径可能指向上一次换盘前的旧目录，不参与本次校验。
        with session.lock:
            if session.status == "completed":
                # 已完成的会话没有待取照片，无需换盘
                pass
            for station in range(2):
                for index in range(session.cursor[station], len(session.entries[station])):
                    path_str, _label = session.entries[station][index]
                    entry_abs = Path(path_str)
                    if not entry_abs.is_absolute():
                        entry_abs = entry_abs.resolve()
                    relative_under(cur_dir, entry_abs)

            plan = SwapPlan(
                current_dir=str(cur_dir),
                new_dir=str(nw_dir),
                on_inflight=on_inflight,
                cursors_at_snapshot=list(session.cursor),
                step_at_snapshot=session.step,
                started_at=time.time(),
            )
            plan.items = _snapshot_pending(session, cur_dir, nw_dir)

        # 没有待取照片：直接幂等成功（不改动任何东西）
        if not plan.items:
            report = SwapReport(
                switched=True,
                current_dir=str(cur_dir),
                new_dir=str(nw_dir),
                on_inflight=on_inflight,
                mode=on_inflight,
                reason="两份清单均已取样完毕，没有待核对照片，无需切换目录",
                cursors_at_snapshot=plan.cursors_at_snapshot,
                cursors_at_commit=list(session.cursor),
                step_at_snapshot=plan.step_at_snapshot,
                step_at_commit=session.step,
                items_snapshotted=0,
                items_checked=0,
                items_verified=0,
                items_consumed_during_verify=0,
                items_rewritten=0,
                mismatches=[],
                mismatches_remaining=[],
                inflight_mismatches=[],
                swap_history=list(session.swap_history),
            )
            return report

        # 锁外逐字节核对：期间同一会话可以继续提交训练步
        _verify_plan(plan, progress_cb=progress_cb)

        waited = False
        deadline = time.monotonic() + float(wait_timeout)

        while True:
            with session.lock:
                remaining, inflight_consumed, consumed = _classify_remaining(session, plan)
                if not remaining:
                    # 判定时所有仍待取照片均一致：执行切换（两个工位一起换）
                    rewritten = _apply_swap(session, plan)
                    record = {
                        "switched_at": time.time(),
                        "step": session.step,
                        "current_dir": str(cur_dir),
                        "new_dir": str(nw_dir),
                        "cursors_before_swap": plan.cursors_at_snapshot,
                        "cursors_after_swap": list(session.cursor),
                        "pending_rewritten": rewritten,
                        "byte_checked": plan.checked_count,
                        "byte_verified_equal": plan.verified_count,
                        "consumed_during_verify": consumed,
                    }
                    session.swap_history.append(record)
                    reason = (
                        "换盘成功：判定时仍待取照片逐字节一致，两个工位的后续取样已切到新目录"
                    )
                    if consumed:
                        reason += f"；核对期间 {consumed} 张照片已被训练步取样（保留旧路径）"
                    return SwapReport(
                        switched=True,
                        current_dir=str(cur_dir),
                        new_dir=str(nw_dir),
                        on_inflight=on_inflight,
                        mode=on_inflight,
                        reason=reason,
                        cursors_at_snapshot=plan.cursors_at_snapshot,
                        cursors_at_commit=list(session.cursor),
                        step_at_snapshot=plan.step_at_snapshot,
                        step_at_commit=session.step,
                        items_snapshotted=len(plan.items),
                        items_checked=plan.checked_count,
                        items_verified=plan.verified_count,
                        items_consumed_during_verify=consumed,
                        items_rewritten=rewritten,
                        mismatches=[m.to_dict() for m in plan.mismatches],
                        mismatches_remaining=[],
                        inflight_mismatches=[m.to_dict() for m in inflight_consumed],
                        swap_history=list(session.swap_history),
                        waited_for_inflight_step=waited,
                    )

                # 仍有待取照片存在问题
                if on_inflight == "reject":
                    report = SwapReport(
                        switched=False,
                        current_dir=str(cur_dir),
                        new_dir=str(nw_dir),
                        on_inflight=on_inflight,
                        mode="reject",
                        reason=(
                            "换盘核对未通过：仍待取照片存在缺失/读取失败/内容不同，"
                            "已保留旧目录，未修改任何条目路径"
                        ),
                        cursors_at_snapshot=plan.cursors_at_snapshot,
                        cursors_at_commit=list(session.cursor),
                        step_at_snapshot=plan.step_at_snapshot,
                        step_at_commit=session.step,
                        items_snapshotted=len(plan.items),
                        items_checked=plan.checked_count,
                        items_verified=plan.verified_count,
                        items_consumed_during_verify=consumed,
                        items_rewritten=0,
                        mismatches=[m.to_dict() for m in plan.mismatches],
                        mismatches_remaining=[m.to_dict() for m in remaining],
                        inflight_mismatches=[m.to_dict() for m in inflight_consumed],
                        swap_history=list(session.swap_history),
                    )
                    raise DiskSwapRejected(report)

                # wait 模式：等待在途训练步把问题照片消耗掉后，按剩余照片再判断。
                # 若当前没有在途训练步，问题不会再被消耗，继续等待没有意义，直接退回。
                if session.active_steps == 0:
                    report = SwapReport(
                        switched=False,
                        current_dir=str(cur_dir),
                        new_dir=str(nw_dir),
                        on_inflight=on_inflight,
                        mode="wait",
                        reason=(
                            "换盘核对未通过：仍待取照片存在缺失/读取失败/内容不同，"
                            "且当前没有在途训练步会消耗这些照片，保留旧目录"
                        ),
                        cursors_at_snapshot=plan.cursors_at_snapshot,
                        cursors_at_commit=list(session.cursor),
                        step_at_snapshot=plan.step_at_snapshot,
                        step_at_commit=session.step,
                        items_snapshotted=len(plan.items),
                        items_checked=plan.checked_count,
                        items_verified=plan.verified_count,
                        items_consumed_during_verify=consumed,
                        items_rewritten=0,
                        mismatches=[m.to_dict() for m in plan.mismatches],
                        mismatches_remaining=[m.to_dict() for m in remaining],
                        inflight_mismatches=[m.to_dict() for m in inflight_consumed],
                        swap_history=list(session.swap_history),
                        waited_for_inflight_step=waited,
                    )
                    raise DiskSwapRejected(report)

                if time.monotonic() >= deadline:
                    report = SwapReport(
                        switched=False,
                        current_dir=str(cur_dir),
                        new_dir=str(nw_dir),
                        on_inflight=on_inflight,
                        mode="wait",
                        reason="等待当前训练步结束超时，保留旧目录",
                        cursors_at_snapshot=plan.cursors_at_snapshot,
                        cursors_at_commit=list(session.cursor),
                        step_at_snapshot=plan.step_at_snapshot,
                        step_at_commit=session.step,
                        items_snapshotted=len(plan.items),
                        items_checked=plan.checked_count,
                        items_verified=plan.verified_count,
                        items_consumed_during_verify=consumed,
                        items_rewritten=0,
                        mismatches=[m.to_dict() for m in plan.mismatches],
                        mismatches_remaining=[m.to_dict() for m in remaining],
                        inflight_mismatches=[m.to_dict() for m in inflight_consumed],
                        swap_history=list(session.swap_history),
                        timed_out=True,
                        waited_for_inflight_step=True,
                    )
                    raise DiskSwapRejected(report)
                waited = True
                # 锁外等待一个短间隔，让在途训练步提交后再重新判定
                time.sleep(0.05)
    finally:
        session.swap_gate.release()
