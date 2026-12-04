"""内置场景编排：供 /docs 一键试跑与 scripts/self_test.py 复用。

函数都直接驱动引擎（与 HTTP 路由走同一套 execute_step 代码路径），
返回纯 JSON 可序列化的报告，包含：
- 坏图场景：所有读不出的文件名/原因、各步有效样本数、权重变化、最终回代准确率；
- 中断重试场景：失败尝试的错误、回滚前后核心状态比对、重试原步的窗口一致性；
- 换盘场景：成功切换后续训、核对期间并发训练步（含中断）、失败保留旧盘。
"""

from __future__ import annotations

import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from .disk_swap import DiskSwapRejected, request_disk_swap
from .engine import (
    Session,
    StationInterrupted,
    create_session,
    evaluate_session,
    execute_step,
)
from .samples import copy_scenario_tree, ensure_scenario, list_scenario_meta


def _step_brief(record_dict: Dict[str, Any]) -> Dict[str, Any]:
    """从 StepRecord.to_dict() 中抽取试跑者最关心的字段。"""
    return {
        "step": record_dict["step"],
        "batch_cap": record_dict["batch_cap"],
        "weights_before": record_dict["weights_before"],
        "weights_after": record_dict["weights_after"],
        "gradient_averaged_by_total_valid": record_dict[
            "gradient_averaged_by_total_valid"
        ],
        "loss_before": record_dict["loss_before"],
        "total_valid": record_dict["total_valid"],
        "total_unreadable": record_dict["total_unreadable"],
        "skipped_update": record_dict["skipped_update"],
        "station_valid_counts": [
            {
                "station": s["station"],
                "name": s["name"],
                "cursor_before": s["cursor_before"],
                "cursor_after": s["cursor_after"],
                "scanned_entries": s["scanned_entries"],
                "valid_samples": s["valid_samples"],
                "unreadable_count": s["unreadable_count"],
            }
            for s in record_dict["stations"]
        ],
        "unreadable_files": [
            {
                "station": u["station"],
                "path": u["path"],
                "filename": u["filename"],
                "reason": u["reason"],
            }
            for s in record_dict["stations"]
            for u in s["unreadable"]
        ],
    }


def _core(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """只保留可回滚核对的核心状态。"""
    return {
        "step": snapshot["step"],
        "weights": snapshot["weights"],
        "cursors": [c["position"] for c in snapshot["cursors"]],
    }


def run_bad_images_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """内置坏图样例：跑完整 4 步并汇总坏文件名、各步有效数与权重。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "bad_images")

    from .schemas import SessionCreate

    req = SessionCreate(
        manifests=spec["manifests"],
        batch_cap=config.DEMO_BATCH_CAP,
        learning_rate=config.DEMO_LEARNING_RATE,
        name="内置样例-坏图处理",
    )
    session: Session = create_session(req)

    steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        record = execute_step(session)
        steps.append(_step_brief(record.to_dict()))

    state = session.to_dict()
    return {
        "scenario": "bad_images",
        "title": "内置样例：读不出的图返回文件名，其余照片继续训练",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {"batch_cap": session.batch_cap, "learning_rate": session.learning_rate},
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "steps": steps,
        "per_step_valid_counts": [
            {"step": s["step"], "total_valid": s["total_valid"],
             "station_valid": [c["valid_samples"] for c in s["station_valid_counts"]],
             "total_unreadable": s["total_unreadable"],
             "skipped_update": s["skipped_update"]}
            for s in steps
        ],
        "unreadable": state["unreadable"],
        "unreadable_filenames": [u["filename"] for u in state["unreadable"]],
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "status": state["status"],
        "evaluation": evaluate_session(session),
        "summary": {
            "committed_steps": session.step,
            "total_valid_samples": len(session.sample_log),
            "total_unreadable_images": len(session.unreadable_log),
            "zero_valid_steps": [s["step"] for s in steps if s["skipped_update"]],
        },
        "next_actions": [
            "打开 GET /sessions/{id} 查看完整步历史与每张有效图的均值/方差",
            "调用 POST /demo/interrupt-retry 查看中断回滚与重试",
        ],
    }


def run_interrupt_retry_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """内置中断样例：第 2 步首次尝试被工位 B 中断 → 核对回滚 → 重试成功 → 跑完。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "interrupt_retry")

    from .schemas import FaultIn, SessionCreate

    fault = FaultIn(
        station=1,
        at_attempt=2,
        reason="内置样例：工位 B 在第 2 步批次处理中模拟中断（一次性）",
        fire_once=True,
    )
    req = SessionCreate(
        manifests=spec["manifests"],
        batch_cap=config.DEMO_BATCH_CAP,
        learning_rate=config.DEMO_LEARNING_RATE,
        fault=fault,
        name="内置样例-工位中断重试",
    )
    session = create_session(req)

    timeline: List[Dict[str, Any]] = []

    # 第 1 步：正常提交
    step1 = execute_step(session)
    step1_dict = step1.to_dict()
    timeline.append({"phase": "step_1_committed", "step": _step_brief(step1_dict)})
    core_after_step1 = _core(session.core_state())

    # 第 2 步第一次尝试：预期被工位 B 中断
    core_before_fail_attempt = _core(session.core_state())
    failure: Dict[str, Any]
    try:
        execute_step(session)
        # 理论上不会到达
        failure = {"unexpected": "第 2 步首次尝试未触发中断"}
        fail_raised = False
    except StationInterrupted as exc:
        fail_raised = True
        failure = {
            "error": "station_interrupted",
            "message": str(exc),
            "station": exc.station,
            "attempt_step": exc.attempt,
            "reason": exc.reason,
            "processed_before_interrupt": exc.processed,
            "http_hint": "HTTP 接口下此尝试返回 409 Conflict，响应体含 state_before_step",
        }
    core_after_failure = _core(session.core_state())

    rollback_weights = core_before_fail_attempt["weights"] == core_after_failure["weights"]
    rollback_cursors = core_before_fail_attempt["cursors"] == core_after_failure["cursors"]
    rollback_step = core_before_fail_attempt["step"] == core_after_failure["step"] == 1

    # 重试原步（同一个 attempt=2，同样的窗口起点 [4:8]）
    retry_record = execute_step(session)
    retry_dict = retry_record.to_dict()
    retry_core_before = {
        "step": retry_dict["step"] - 1,
        "weights": retry_dict["weights_before"],
        "cursors": [s["cursor_before"] for s in retry_dict["stations"]],
    }
    retry_same_window = (
        retry_core_before["weights"] == core_after_failure["weights"]
        and retry_core_before["cursors"] == core_after_failure["cursors"]
        and retry_dict["step"] == 2
    )
    timeline.append({"phase": "step_2_first_attempt_interrupted", "failure": failure,
                      "core_state_after_failure": core_after_failure})
    timeline.append({"phase": "step_2_retry_committed", "step": _step_brief(retry_dict),
                     "retry_core_before": retry_core_before})

    # 跑完剩余步（第 3 步）
    remaining_steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        rec = execute_step(session)
        remaining_steps.append(_step_brief(rec.to_dict()))
        timeline.append({"phase": f"step_{rec.step}_committed", "step": remaining_steps[-1]})

    state = session.to_dict()
    verification = {
        "interrupt_was_raised": fail_raised,
        "interrupted_station": 1,
        "interrupted_attempt_step": 2,
        "weights_unchanged_after_interrupt": rollback_weights,
        "cursors_unchanged_after_interrupt": rollback_cursors,
        "step_count_unchanged_after_interrupt": rollback_step,
        "retry_used_same_pre_step_weights_and_windows": retry_same_window,
        "retry_committed_step": retry_record.step,
        "final_status_completed": state["status"] == "completed",
        "final_committed_steps": state["step"],
    }

    return {
        "scenario": "interrupt_retry",
        "title": "内置样例：工位中断后权重与取样位置停在步前，重试原步成功",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {"batch_cap": session.batch_cap, "learning_rate": session.learning_rate},
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "timeline": timeline,
        "remaining_steps": remaining_steps,
        "verification": verification,
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "per_step_valid_counts": [
            {
                "step": s["step"],
                "total_valid": s["total_valid"],
                "station_valid": [c["valid_samples"] for c in s["station_valid_counts"]],
            }
            for s in (
                [_step_brief(step1_dict)]
                + [_step_brief(retry_dict)]
                + remaining_steps
            )
        ],
        "evaluation": evaluate_session(session),
        "summary": {
            "committed_steps": session.step,
            "total_valid_samples": len(session.sample_log),
            "total_unreadable_images": len(session.unreadable_log),
        },
        "next_actions": [
            "在 /docs 对任意会话调用 POST /sessions/{id}/faults 手工注入中断",
            "调用 POST /sessions/{id}/steps 观察 409 回滚响应，再调用一次完成重试",
        ],
    }


def scenarios_catalog() -> List[Dict[str, str]]:
    catalog = list_scenario_meta()
    catalog.append({
        "key": "disk_swap",
        "title": "内置样例：训练中换盘（逐字节核对 + 步间切换 + 失败保留旧盘）",
        "description": (
            "准备旧盘/新盘两套等价照片目录，演示换盘成功后卸盘续训、核对期间并发训练步"
            "（含工位中断重试）、新盘缺失/内容不同时报相对路径并保留旧目录。"
        ),
        "endpoint": "POST /demo/disk-swap",
    })
    return catalog


# ---------------------------------------------------------------------------
# 换盘（磁盘目录切换）一键场景
# ---------------------------------------------------------------------------


def _build_swap_session(data_root: Path, batch_cap: int = 4, name: str = "换盘演练") -> Dict[str, Any]:
    """在临时目录生成旧盘照片树 + 等价新盘副本，返回创建会话所需的全部材料。"""
    spec = ensure_scenario(data_root, "interrupt_retry")
    old_root = Path(spec["root"])  # data_root/samples/interrupt_retry
    # 新盘：data_root/new_disk/interrupt_retry，按相同相对布局逐字节复制
    copy = copy_scenario_tree(data_root, "interrupt_retry", data_root / "new_disk")
    new_root = Path(copy["root"])
    # 会话清单仍指向旧盘（换盘前的当前目录）
    manifests = spec["manifests"]
    from .schemas import SessionCreate

    req = SessionCreate(
        manifests=manifests,
        batch_cap=batch_cap,
        learning_rate=config.DEMO_LEARNING_RATE,
        name=name,
    )
    session = create_session(req)
    return {
        "session": session,
        "old_root": str(old_root),
        "new_root": str(new_root),
        "files_copied": copy["files_copied"],
        "entry_counts": [len(m["entries"]) for m in manifests],
    }


def run_disk_swap_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """一键演练换盘：成功切换 + 核对期间训练步/中断并发 + 失败保留旧盘 + 卸盘续训。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    work_dir = Path(tempfile.mkdtemp(prefix="sealqc-diskswap-", dir=str(data_dir)))
    timeline: List[Dict[str, Any]] = []
    checks: Dict[str, bool] = {}

    # -- 阶段 1：成功换盘，且核对期间并发提交训练步 --------------------------
    mat = _build_swap_session(work_dir, batch_cap=4, name="换盘-成功与并发")
    session: Session = mat["session"]
    old_root, new_root = mat["old_root"], mat["new_root"]

    # 先提交 1 步（游标 [4,4]），制造“已提交步保留旧路径”的前提
    execute_step(session)
    step_after_one = session.step
    weights_after_one = dict(session.to_dict()["weights"])
    history_path_before = session.history[0].stations[0].samples[0].path

    progress: List[Dict[str, int]] = []
    progress_lock = threading.Lock()

    def on_progress(done: int, total: int) -> None:
        # 核对进行到一半时，并发再提交一个训练步（锁外核对，步应能正常插入）
        with progress_lock:
            progress.append({"done": done, "total": total})
            if done == max(1, total // 2) and session.active_steps == 0 and session.status != "completed":
                execute_step(session)

    report = request_disk_swap(
        session, current_dir=old_root, new_dir=new_root,
        on_inflight="reject", progress_cb=on_progress,
    )
    report_dict = report.to_dict()
    checks["success_swap_switched"] = report_dict["switched"] is True
    checks["success_all_pending_verified"] = (
        report_dict["items"]["byte_checked"] == report_dict["items"]["snapshotted_pending"]
        and report_dict["items"]["byte_verified_equal"] == report_dict["items"]["snapshotted_pending"]
        and not report_dict["mismatches"]
    )
    checks["concurrent_step_committed_during_verify"] = (
        report_dict["items"]["consumed_by_steps_during_verify"] > 0
        and session.step >= step_after_one + 1
    )
    # 已提交步的历史路径保持旧盘绝对路径，未被改写
    checks["committed_history_keeps_old_paths"] = (
        session.history[0].stations[0].samples[0].path == history_path_before
        and history_path_before.startswith(old_root)
    )
    # 仍待取条目的路径已切到新盘
    pending_paths = [session.entries[s][session.cursor[s]][0] for s in range(2)]
    checks["pending_entries_rewritten_to_new_dir"] = all(p.startswith(new_root) for p in pending_paths)
    timeline.append({"phase": "1_swap_success_with_concurrent_step", "swap_report": report_dict})

    # -- 阶段 2：卸下旧盘后从当前进度续训 ------------------------------------
    weights_before_resume = dict(session.to_dict()["weights"])
    cursor_before_resume = list(session.cursor)
    shutil.rmtree(old_root)  # 模拟旧盘卸下/取走
    resume_record = execute_step(session)
    checks["resume_after_old_disk_removed"] = (
        resume_record.step == session.step
        and session.cursor != cursor_before_resume
        and all(
            d.path.startswith(new_root)
            for st in resume_record.stations for d in st.samples
        )
    )
    checks["weights_continue_updating"] = (
        session.to_dict()["weights"] != weights_before_resume
    )
    timeline.append({
        "phase": "2_resume_after_old_disk_unmounted",
        "old_dir_removed": old_root,
        "resume_step": resume_record.step,
        "cursors_before": cursor_before_resume,
        "cursors_after": list(session.cursor),
        "read_from": "new_dir",
    })

    # -- 阶段 3：核对期间工位中断（409 回滚）后重试，换盘 wait 仍成功 --------
    mat2 = _build_swap_session(work_dir, batch_cap=4, name="换盘-核对时中断")
    s2: Session = mat2["session"]
    execute_step(s2)  # 游标 [4,4]
    # 武装下一步对工位 B 的一次性中断
    from .engine import arm_fault

    arm_fault(s2, station=1, at_attempt=s2.step + 1, reason="换盘核对期间工位B中断演练")

    interrupt_seen: Dict[str, Any] = {"saw_409": False, "step_at_failure": None}

    def on_progress_interrupt(done: int, total: int) -> None:
        if done == max(1, total // 2) and s2.active_steps == 0 and s2.status != "completed":
            try:
                execute_step(s2)
            except StationInterrupted as exc:
                interrupt_seen["saw_409"] = True
                interrupt_seen["step_at_failure"] = exc.attempt
                # 原步重试：一次性故障已消耗，应成功提交
                execute_step(s2)

    report2 = request_disk_swap(
        s2, current_dir=mat2["old_root"], new_dir=mat2["new_root"],
        on_inflight="wait", progress_cb=on_progress_interrupt,
    )
    r2 = report2.to_dict()
    checks["interrupt_during_verify_was_raised_and_retried"] = (
        interrupt_seen["saw_409"] is True and interrupt_seen["step_at_failure"] == 2
    )
    checks["wait_mode_swap_succeeded_after_interrupt"] = r2["switched"] is True
    timeline.append({
        "phase": "3_station_interrupt_during_verify_then_retry",
        "interrupt": interrupt_seen,
        "swap_report": r2,
    })

    # -- 阶段 4：新盘缺失文件 → 报相对路径并保留旧盘（reject） ---------------
    mat3 = _build_swap_session(work_dir, batch_cap=4, name="换盘-缺失拒绝")
    s3: Session = mat3["session"]
    execute_step(s3)  # 游标 [4,4]，后面还有待取照片
    # 删掉新盘里两张“仍待取”的照片（下标 8，属于第 3 步窗口，当前未取样）
    miss_rel_a = Path(s3.entries[0][8][0]).relative_to(Path(mat3["old_root"]))
    miss_rel_b = Path(s3.entries[1][9][0]).relative_to(Path(mat3["old_root"]))
    (Path(mat3["new_root"]) / miss_rel_a).unlink()
    (Path(mat3["new_root"]) / miss_rel_b).unlink()
    rejected: Dict[str, Any] = {}
    try:
        request_disk_swap(s3, current_dir=mat3["old_root"], new_dir=mat3["new_root"],
                          on_inflight="reject")
    except DiskSwapRejected as exc:
        rejected = exc.report.to_dict()
    checks["missing_files_reject_keeps_old_dir"] = rejected.get("switched") is False
    remaining_rels = {m["relative_path"] for m in rejected.get("mismatches_remaining", [])}
    checks["missing_relative_paths_reported"] = {
        miss_rel_a.as_posix(), miss_rel_b.as_posix()
    }.issubset(remaining_rels)
    checks["entries_unchanged_after_reject"] = all(
        s3.entries[st][idx][0].startswith(mat3["old_root"])
        for st in range(2) for idx in range(s3.cursor[st], len(s3.entries[st]))
    )
    timeline.append({"phase": "4_missing_on_new_disk_rejected", "swap_report": rejected})

    # -- 阶段 5：内容不同 → 报 content_differs 并保留旧盘 ---------------------
    mat4 = _build_swap_session(work_dir, batch_cap=4, name="换盘-内容不同拒绝")
    s4: Session = mat4["session"]
    diff_rel = Path(s4.entries[0][10][0]).relative_to(Path(mat4["old_root"]))
    diff_file = Path(mat4["new_root"]) / diff_rel
    diff_file.write_bytes(diff_file.read_bytes() + b"CORRUPTED-BYTES")
    rejected2: Dict[str, Any] = {}
    try:
        request_disk_swap(s4, current_dir=mat4["old_root"], new_dir=mat4["new_root"],
                          on_inflight="reject")
    except DiskSwapRejected as exc:
        rejected2 = exc.report.to_dict()
    issue_kinds = {m["issue"] for m in rejected2.get("mismatches_remaining", [])}
    checks["content_differs_reported"] = (
        rejected2.get("switched") is False and "content_differs" in issue_kinds
        and diff_rel.as_posix() in {m["relative_path"] for m in rejected2.get("mismatches_remaining", [])}
    )
    timeline.append({"phase": "5_content_differs_rejected", "swap_report": rejected2})

    # -- 阶段 6：问题照片全部落在当前训练步窗口 → reject 退回 / wait 成功 -----
    mat5 = _build_swap_session(work_dir, batch_cap=4, name="换盘-在途步窗口")
    s5: Session = mat5["session"]
    # 不先提交步：游标 [0,0]，当前训练步窗口为下标 [0:4)。只破坏新盘窗口内的照片。
    inflight_rel = Path(s5.entries[1][2][0]).relative_to(Path(mat5["old_root"]))
    inflight_file = Path(mat5["new_root"]) / inflight_rel
    inflight_file.write_bytes(inflight_file.read_bytes() + b"X")

    reject_seen: Dict[str, Any] = {}
    try:
        request_disk_swap(s5, current_dir=mat5["old_root"], new_dir=mat5["new_root"],
                          on_inflight="reject")
    except DiskSwapRejected as exc:
        reject_seen = exc.report.to_dict()
    checks["reject_mode_returns_when_all_issues_in_step_window"] = reject_seen.get("switched") is False

    # 现在真正提交当前步，把问题照片（下标 2）消耗掉；wait 模式按剩余照片再判断应成功
    execute_step(s5)
    report5 = request_disk_swap(
        s5, current_dir=mat5["old_root"], new_dir=mat5["new_root"], on_inflight="wait",
    ).to_dict()
    checks["wait_after_step_consumes_bad_photo_succeeds"] = (
        report5["switched"] is True
        and report5["items"]["consumed_by_steps_during_verify"] == 0
    )
    timeline.append({
        "phase": "6_issues_only_in_current_step_window",
        "reject_report": reject_seen,
        "wait_report_after_step": report5,
    })

    return {
        "scenario": "disk_swap",
        "title": "内置样例：训练中换盘（逐字节核对、步间切换、失败保留旧盘、卸盘续训）",
        "work_dir": str(work_dir),
        "old_root_example": old_root,
        "new_root_example": new_root,
        "timeline": timeline,
        "verification": checks,
        "all_checks_passed": all(checks.values()),
        "next_actions": [
            "对自己的会话调用 POST /sessions/{id}/disk-swap，body 给 current_dir 与 new_dir",
            "在 /docs 展开该接口的 409 响应，查看 mismatches_remaining 中的相对路径与原因",
        ],
    }

