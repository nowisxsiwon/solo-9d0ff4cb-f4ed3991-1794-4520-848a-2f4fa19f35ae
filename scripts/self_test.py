#!/usr/bin/env python3
"""端到端自测：坏图处理 + 中断回滚重试 + FastAPI 路由（含 /docs 与 OpenAPI）。

直接运行（仓库根目录）：
    python scripts/self_test.py
依赖：fastapi uvicorn numpy pillow httpx（见 requirements.txt）。
可通过环境变量 SEAL_QC_DATA_DIR 指定样例目录；默认使用临时目录。

退出码 0 = 全部通过；非 0 = 有用例失败。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# 让脚本无论从哪里启动都能 import 到仓库内的 app 包
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# 自测一律使用独立临时数据目录，避免污染仓库 ./data（除非外部已指定）
_DATA_DIR = os.environ.get("SEAL_QC_DATA_DIR") or tempfile.mkdtemp(prefix="sealqc-selftest-")
os.environ["SEAL_QC_DATA_DIR"] = _DATA_DIR


def main() -> int:
    failures: list[tuple[str, str]] = []
    passed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if cond:
            passed += 1
            print(f"  PASS  {name}")
        else:
            failures.append((name, detail))
            print(f"  FAIL  {name}  :: {detail}")

    print(f"== 数据目录: {_DATA_DIR}")

    # 延迟导入，确保上面的环境变量先生效
    from app.demo import run_bad_images_demo, run_interrupt_retry_demo
    from app.engine import StationInterrupted, arm_fault, create_session, execute_step
    from app.model import weights_to_dict
    from app.imaging import UnreadableImageError, read_gray_features
    from app.samples import ensure_scenario
    from app.schemas import SessionCreate

    # ------------------------------------------------------------------
    # 1) 坏图内置场景（引擎编排，与 HTTP demo 同一代码路径）
    # ------------------------------------------------------------------
    print("\n[1] 坏图场景 run_bad_images_demo")
    bad = run_bad_images_demo(_DATA_DIR)

    pvc = [(item["step"], item["total_valid"]) for item in bad["per_step_valid_counts"]]
    check("各步有效样本数 = [(1,8),(2,4),(3,0),(4,8)]",
          pvc == [(1, 8), (2, 4), (3, 0), (4, 8)], f"实际 {pvc}")

    check("共 4 个提交步且最终 completed",
          bad["status"] == "completed" and bad["summary"]["committed_steps"] == 4,
          f"status={bad['status']} steps={bad['summary']['committed_steps']}")

    check("读不出的图共 12 张（每工位 6 张）并全部回传",
          len(bad["unreadable"]) == 12 and len(bad["unreadable_filenames"]) == 12,
          f"实际 {len(bad['unreadable'])}")

    expected_names = {
        "a_unread_notpng_01.png", "a_unread_trunc_01.png", "a_unread_empty_01.png",
        "a_unread_notpng_02.png", "a_unread_trunc_02.png", "a_unread_notpng_03.png",
        "b_unread_notpng_01.png", "b_unread_trunc_01.png", "b_unread_empty_01.png",
        "b_unread_trunc_02.png", "b_unread_notpng_02.png", "b_unread_trunc_03.png",
    }
    actual_names = set(bad["unreadable_filenames"])
    check("坏图文件名覆盖全部植入样例", expected_names.issubset(actual_names),
          f"缺少 {sorted(expected_names - actual_names)}")

    check("每条坏图记录都有非空原因且路径以 .png 结尾",
          all(u["reason"] and u["path"].endswith(".png") for u in bad["unreadable"]),
          str([(u["filename"], u["reason"]) for u in bad["unreadable"]][:3]))

    step3 = bad["steps"][2]
    check("第 3 步两批均无有效样本 -> skipped_update=True",
          step3["step"] == 3 and step3["total_valid"] == 0 and step3["skipped_update"] is True,
          str(step3.get("skipped_update")))

    w2_after = bad["steps"][1]["weights_after"]
    check("零有效步不改变权重（第2步后 == 第3步前 == 第3步后）",
          step3["weights_before"] == w2_after and step3["weights_after"] == w2_after,
          f"w2={w2_after} w3before={step3['weights_before']} w3after={step3['weights_after']}")

    final_w = bad["final_weights"]
    check("权重已从全 0 初始化发生更新",
          any(abs(final_w[k]) > 1e-9 for k in ("w_mean", "w_var", "bias")),
          str(final_w))

    acc = bad["evaluation"]["accuracy"]
    check(f"最终模型在 20 张可读样本上准确率 >= 0.9（实际 {acc}）", acc >= 0.9,
          f"confusion={bad['evaluation']['confusion']} errors={bad['evaluation']['misclassified']}")

    # 直接验证坏文件确实被图像层判为不可读，且缺失路径也走同一通道
    sample_bad_path = bad["unreadable"][0]["path"]
    try:
        read_gray_features(sample_bad_path)
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError",
              exc.path == sample_bad_path and bool(exc.reason), str(exc))

    try:
        read_gray_features(Path(_DATA_DIR) / "does_not_exist.png")
        check("缺失 PNG 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("缺失 PNG 抛 UnreadableImageError 且回传路径",
              "does_not_exist.png" in exc.path, str(exc))

    # 其余照片确实继续训练：第 4 步（在全坏窗口之后）仍有 8 个有效样本
    step4 = bad["steps"][3]
    check("全坏窗口之后的第 4 步继续训练且有效样本=8",
          step4["total_valid"] == 8 and step4["skipped_update"] is False,
          f"total_valid={step4['total_valid']}")

    # ------------------------------------------------------------------
    # 2) 中断重试内置场景（编排级核对）
    # ------------------------------------------------------------------
    print("\n[2] 中断重试场景 run_interrupt_retry_demo")
    ir = run_interrupt_retry_demo(_DATA_DIR)
    v = ir["verification"]
    for key in (
        "interrupt_was_raised",
        "weights_unchanged_after_interrupt",
        "cursors_unchanged_after_interrupt",
        "step_count_unchanged_after_interrupt",
        "retry_used_same_pre_step_weights_and_windows",
        "final_status_completed",
    ):
        check(f"verification.{key} == True", v.get(key) is True, f"value={v.get(key)!r}")
    check("中断工位=1 且发生在第 2 次尝试",
          v["interrupted_station"] == 1 and v["interrupted_attempt_step"] == 2, str(v))
    ir_pvc = [(item["step"], item["total_valid"]) for item in ir["per_step_valid_counts"]]
    check("中断场景各提交步有效数 = [(1,8),(2,8),(3,8)]",
          ir_pvc == [(1, 8), (2, 8), (3, 8)], f"实际 {ir_pvc}")
    phases = [t["phase"] for t in ir["timeline"]]
    check("时间线包含 中断失败 与 重试提交 两个阶段",
          "step_2_first_attempt_interrupted" in phases and "step_2_retry_committed" in phases,
          str(phases))

    # ------------------------------------------------------------------
    # 3) 引擎级精确复现：手动武装故障 -> 中断 -> 核心状态不变 -> 重试同窗口
    # ------------------------------------------------------------------
    print("\n[3] 引擎级中断回滚/重试")
    spec_ir = ensure_scenario(_DATA_DIR, "interrupt_retry")
    session = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0, name="selftest-manual"
    ))
    r1 = execute_step(session)
    core_after_step1 = {
        "step": session.step,
        "weights": weights_to_dict(session.weights),
        "cursors": list(session.cursor),
    }
    check("手动流程第 1 步提交：step=1, 游标 [4,4]",
          session.step == 1 and session.cursor == [4, 4], str(session.cursor))

    fault_view = arm_fault(session, station=1, at_attempt=2, reason="selftest 注入")
    check("故障已武装到 station=1 attempt=2",
          fault_view["station"] == 1 and fault_view["at_attempt"] == 2 and fault_view["fired"] is False,
          str(fault_view))

    raised = None
    try:
        execute_step(session)
    except StationInterrupted as exc:
        raised = exc
    check("第 2 步首次尝试抛出 StationInterrupted(station=1, attempt=2)",
          raised is not None and raised.station == 1 and raised.attempt == 2,
          str(raised))

    check("中断后步数仍为 1", session.step == 1, f"step={session.step}")
    check("中断后两边游标仍为 [4,4]", session.cursor == [4, 4], str(session.cursor))
    check("中断后权重等于第 1 步后权重",
          weights_to_dict(session.weights) == core_after_step1["weights"], "")
    check("一次性故障已消耗（fired=True），重试不再中断",
          session.fault is not None and session.fault["fired"] is True, str(session.fault))
    check("会话状态标记为 interrupted", session.status == "interrupted", session.status)

    r2 = execute_step(session)  # 重试原步
    check("重试成功提交为第 2 步", r2.step == 2 and session.status in ("ready", "completed"),
          f"step={r2.step} status={session.status}")
    check("重试使用步前同一权重（weights_before 等于第1步后权重）",
          r2.weights_before == core_after_step1["weights"],
          f"{r2.weights_before} vs {core_after_step1['weights']}")
    check("重试两边窗口起点都是 4（与失败尝试同一批）",
          [s.cursor_before for s in r2.stations] == [4, 4],
          str([s.cursor_before for s in r2.stations]))
    check("重试第 2 步两批共 8 个有效样本", r2.total_valid == 8, f"total={r2.total_valid}")

    tail = execute_step(session)
    check("第 3 步后两份清单耗尽 -> completed",
          tail.step == 3 and session.status == "completed" and session.cursor == [12, 12],
          f"step={session.step} status={session.status} cursor={session.cursor}")

    # 持久故障（fire_once=False）应能重复触发
    session2 = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0
    ))
    arm_fault(session2, station=0, at_attempt=1, fire_once=False, reason="persistent")
    for _ in range(2):
        try:
            execute_step(session2)
            check("持久故障每次尝试都中断", False, "未中断")
        except StationInterrupted:
            pass
    check("持久故障连续两次尝试均中断且状态始终步前（step=0, 游标[0,0]）",
          session2.step == 0 and session2.cursor == [0, 0] and session2.status == "interrupted",
          f"step={session2.step} cursor={session2.cursor}")

    # ------------------------------------------------------------------
    # 3.5) 换盘（磁盘目录切换）
    # ------------------------------------------------------------------
    print("\n[3.5] 换盘 disk_swap")
    import shutil as _shutil
    import threading as _threading
    import time as _time
    from app.disk_swap import (
        DiskSwapBusy,
        DiskSwapRejected,
        DiskSwapRequestError,
        request_disk_swap,
    )
    from app.samples import copy_scenario_tree
    from pathlib import Path as _Path

    swap_base = _Path(_DATA_DIR) / "swap_selftest"
    swap_base.mkdir(parents=True, exist_ok=True)

    def _make_swap_material(name: str, batch_cap: int = 4):
        spec_swap = ensure_scenario(swap_base, "interrupt_retry")
        old_root = _Path(spec_swap["root"])
        # 每个用例使用独立的新盘子目录，避免用例间互相污染（如目录占位/改字节）
        new_disk_base = swap_base / f"new_disk_{name}"
        copy_scenario_tree(swap_base, "interrupt_retry", new_disk_base)
        new_root = (new_disk_base / "interrupt_retry").resolve()
        s = create_session(SessionCreate(
            manifests=spec_swap["manifests"], batch_cap=batch_cap,
            learning_rate=1.0, name=name,
        ))
        return s, old_root.resolve(), new_root

    # (a) 正常换盘：未取样照片逐字节一致，路径切到新盘，历史保留旧路径
    s_swap, old_r, new_r = _make_swap_material("swap-ok")
    execute_step(s_swap)  # 游标 [4,4]
    hist_old_path = s_swap.history[0].stations[0].samples[0].path
    rep = request_disk_swap(s_swap, str(old_r), str(new_r)).to_dict()
    check("换盘成功 switched=True 且无 mismatch",
          rep["switched"] is True and not rep["mismatches"], str(rep.get("reason")))
    check("换盘后仍待取条目路径全部指向新盘",
          all(s_swap.entries[st][i][0].startswith(str(new_r))
              for st in range(2) for i in range(s_swap.cursor[st], len(s_swap.entries[st]))),
          str([s_swap.entries[0][s_swap.cursor[0]][0]]))
    check("已提交步历史路径保留旧盘绝对路径",
          s_swap.history[0].stations[0].samples[0].path == hist_old_path
          and hist_old_path.startswith(str(old_r)), hist_old_path)
    check("swap_history 记录一次成功换盘且两工位一起切换",
          len(s_swap.swap_history) == 1 and s_swap.swap_history[0]["new_dir"] == str(new_r),
          str(s_swap.swap_history))
    check("manifests 展示快照中的待取路径也已切到新盘",
          all(e["path"].startswith(str(new_r))
              for st in range(2)
              for e in s_swap.manifests[st]["entries"][s_swap.cursor[st]:]), "")

    # (b) 旧盘卸下后续训：新盘上的照片可读，步正常提交，游标继续推进
    cursor_b = list(s_swap.cursor)
    w_b = dict(s_swap.to_dict()["weights"])
    backup = swap_base / "old_backup"
    _shutil.move(str(old_r), str(backup))
    try:
        rec_b = execute_step(s_swap)
        check("旧盘卸下后仍可从当前进度续训（读取新盘、步提交）",
              rec_b.step == s_swap.step and s_swap.cursor != cursor_b
              and all(d.path.startswith(str(new_r))
                      for stt in rec_b.stations for d in stt.samples),
              f"cursor {cursor_b} -> {s_swap.cursor}")
        check("续训后权重继续更新",
              s_swap.to_dict()["weights"] != w_b, "")
    finally:
        _shutil.move(str(backup), str(old_r))

    # (c) 核对期间并发训练步：锁外核对不阻塞步提交，被消耗条目计入 consumed
    s_c, old_c, new_c = _make_swap_material("swap-concurrent")
    execute_step(s_c)
    step_c0 = s_c.step
    fired = {"done": False}
    lock_c = _threading.Lock()

    def cb_c(done: int, total: int) -> None:
        with lock_c:
            if not fired["done"] and done >= max(1, total // 2) and s_c.active_steps == 0:
                fired["done"] = True
                execute_step(s_c)  # 核对期间插入一个完整训练步

    rep_c = request_disk_swap(s_c, str(old_c), str(new_c), progress_cb=cb_c).to_dict()
    check("核对期间并发训练步成功提交且换盘仍成功",
          rep_c["switched"] is True and fired["done"] is True and s_c.step >= step_c0 + 1,
          str(rep_c.get("items")))
    check("被核对期间训练步消耗的条目数 > 0 且剩余条目已切新盘",
          rep_c["items"]["consumed_by_steps_during_verify"] > 0
          and all(s_c.entries[st][s_c.cursor[st]][0].startswith(str(new_c)) for st in range(2)),
          str(rep_c["items"]))

    # (d) 核对期间工位中断：409 回滚后重试，wait 模式换盘最终成功
    s_d, old_d, new_d = _make_swap_material("swap-interrupt")
    execute_step(s_d)
    arm_fault(s_d, station=1, at_attempt=s_d.step + 1, reason="selftest 换盘核对中中断")
    saw = {"interrupt": False, "retried": False}
    lock_d = _threading.Lock()

    def cb_d(done: int, total: int) -> None:
        with lock_d:
            if done >= max(1, total // 2) and s_d.active_steps == 0 and not saw["interrupt"]:
                try:
                    execute_step(s_d)
                except StationInterrupted:
                    saw["interrupt"] = True
                    execute_step(s_d)  # 重试原步
                    saw["retried"] = True

    rep_d = request_disk_swap(s_d, str(old_d), str(new_d), on_inflight="wait",
                              progress_cb=cb_d).to_dict()
    check("核对期间工位中断被触发并成功重试",
          saw["interrupt"] is True and saw["retried"] is True, str(saw))
    check("wait 模式在中断重试后换盘成功",
          rep_d["switched"] is True, str(rep_d.get("reason")))

    # (e) 新盘缺失文件：报相对路径 + 保留旧盘
    s_e, old_e, new_e = _make_swap_material("swap-missing")
    execute_step(s_e)
    rel_e = _Path(s_e.entries[0][8][0]).relative_to(old_e)
    (new_e / rel_e).unlink()
    rej_e = None
    try:
        request_disk_swap(s_e, str(old_e), str(new_e))
    except DiskSwapRejected as exc:
        rej_e = exc.report.to_dict()
    check("新盘缺失 -> 换盘拒绝 switched=False",
          rej_e is not None and rej_e["switched"] is False, "")
    check("缺失问题报出相对路径且 issue=missing",
          rej_e is not None and rel_e.as_posix() in
          {m["relative_path"] for m in rej_e["mismatches_remaining"]}
          and any(m["issue"] == "missing" for m in rej_e["mismatches_remaining"]),
          str([m["relative_path"] for m in (rej_e or {}).get("mismatches_remaining", [])]))
    check("拒绝后旧目录条目路径完全不变",
          all(s_e.entries[st][i][0].startswith(str(old_e))
              for st in range(2) for i in range(s_e.cursor[st], len(s_e.entries[st]))), "")

    # (f) 内容不同：报 content_differs + 保留旧盘
    s_f, old_f, new_f = _make_swap_material("swap-diff")
    rel_f = _Path(s_f.entries[1][5][0]).relative_to(old_f)
    target_f = new_f / rel_f
    target_f.write_bytes(target_f.read_bytes() + b"DIFF")
    rej_f = None
    try:
        request_disk_swap(s_f, str(old_f), str(new_f))
    except DiskSwapRejected as exc:
        rej_f = exc.report.to_dict()
    check("内容逐字节不同 -> content_differs 并保留旧盘",
          rej_f is not None and rej_f["switched"] is False
          and any(m["issue"] == "content_differs" and m["relative_path"] == rel_f.as_posix()
                  for m in rej_f["mismatches_remaining"]),
          str([(m["issue"], m["relative_path"]) for m in (rej_f or {}).get("mismatches_remaining", [])]))

    # (g) 问题照片全在当前训练步窗口：reject 直接退回；提交该步后 wait 成功
    s_g, old_g, new_g = _make_swap_material("swap-inflight")
    rel_g = _Path(s_g.entries[0][1][0]).relative_to(old_g)  # 下标 1 落在第 1 步窗口 [0:4)
    tg = new_g / rel_g
    tg.write_bytes(tg.read_bytes() + b"G")
    rej_g = None
    try:
        request_disk_swap(s_g, str(old_g), str(new_g), on_inflight="reject")
    except DiskSwapRejected as exc:
        rej_g = exc.report.to_dict()
    check("reject：问题全在当前步窗口时直接退回",
          rej_g is not None and rej_g["switched"] is False, "")
    execute_step(s_g)  # 当前步结束，问题照片已被取样消耗
    rep_g = request_disk_swap(s_g, str(old_g), str(new_g), on_inflight="wait").to_dict()
    check("wait：当前步结束后按剩余照片判断 -> 换盘成功",
          rep_g["switched"] is True and not rep_g["mismatches_remaining"], str(rep_g.get("reason")))

    # (h) 请求校验：目录不存在、两目录相同、清单路径不在当前目录下、并发换盘
    s_h, old_h, new_h = _make_swap_material("swap-validate")
    for args, label in (
        ((str(old_h), str(old_h)), "两目录相同"),
        ((str(old_h), str(swap_base / "no-such-dir")), "新目录不存在"),
    ):
        try:
            request_disk_swap(s_h, *args)
            check(f"请求校验：{label} -> 报错", False, "未报错")
        except DiskSwapRequestError:
            check(f"请求校验：{label} -> DiskSwapRequestError", True)
    # current_dir 给错（真实存在但不是清单所在目录）-> 待取条目不在其下
    foreign = swap_base / "foreign"
    foreign.mkdir(exist_ok=True)
    (foreign / "marker.txt").write_text("x")
    try:
        request_disk_swap(s_h, str(foreign), str(new_h))
        check("清单待取路径不在 current_dir 下 -> DiskSwapRequestError", False, "未报错")
    except DiskSwapRequestError:
        check("清单待取路径不在 current_dir 下 -> DiskSwapRequestError", True)

    # 并发换盘闸门：第一次换盘持有闸门期间，第二次立即 DiskSwapBusy
    gate_event = _threading.Event()
    busy_seen = {}

    def gate_hold() -> None:
        gate_event.set()
        _time.sleep(0.4)  # 持有闸门期间，主线程发起第二次换盘

    def first_swap() -> None:
        request_disk_swap(s_h, str(old_h), str(new_h), gate_held_cb=gate_hold)

    th = _threading.Thread(target=first_swap)
    th.start()
    gate_event.wait(timeout=5)
    try:
        request_disk_swap(s_h, str(old_h), str(new_h))
        check("同一会话并发第二次换盘 -> DiskSwapBusy", False, "未抛异常")
    except DiskSwapBusy:
        check("同一会话并发第二次换盘 -> DiskSwapBusy", True)
    th.join(timeout=10)
    check("在途换盘正常结束并成功切换",
          not th.is_alive() and s_h.entries[0][s_h.cursor[0]][0].startswith(str(new_h)),
          f"alive={th.is_alive()}")

    # (i) 全部取样完后的换盘：幂等成功、不改路径
    s_i, old_i, new_i = _make_swap_material("swap-done")
    while s_i.status != "completed":
        execute_step(s_i)
    rep_i = request_disk_swap(s_i, str(old_i), str(new_i)).to_dict()
    check("已完成会话换盘 -> 幂等成功且无路径改写",
          rep_i["switched"] is True and rep_i["items"]["paths_rewritten"] == 0,
          str(rep_i.get("reason")))

    # (j) 新盘路径是目录而非文件 -> not_a_file 并保留旧盘
    s_j, old_j, new_j = _make_swap_material("swap-notfile")
    rel_j = _Path(s_j.entries[0][3][0]).relative_to(old_j)  # 下标 3 在第 1 步窗口内、尚未取样
    nf = new_j / rel_j
    nf.unlink()
    nf.mkdir()
    rej_j = None
    try:
        request_disk_swap(s_j, str(old_j), str(new_j))
    except DiskSwapRejected as exc:
        rej_j = exc.report.to_dict()
    check("新盘路径被目录占据 -> not_a_file 并保留旧盘",
          rej_j is not None and rej_j["switched"] is False
          and any(m["issue"] == "not_a_file" and m["relative_path"] == rel_j.as_posix()
                  for m in rej_j["mismatches_remaining"]),
          str([(m["issue"], m["relative_path"]) for m in (rej_j or {}).get("mismatches_remaining", [])]))

    # (k) wait 模式超时：模拟在途训练步长期不结束，按 wait_timeout 返回 timed_out
    s_k, old_k, new_k = _make_swap_material("swap-timeout")
    rel_k = _Path(s_k.entries[1][6][0]).relative_to(old_k)
    tk = new_k / rel_k
    tk.write_bytes(tk.read_bytes() + b"K")
    s_k.active_steps += 1  # 模拟一个不会结束的在途训练步
    t0 = _time.monotonic()
    rej_k = None
    try:
        request_disk_swap(s_k, str(old_k), str(new_k), on_inflight="wait", wait_timeout=0.2)
    except DiskSwapRejected as exc:
        rej_k = exc.report.to_dict()
    finally:
        s_k.active_steps -= 1
    elapsed_k = _time.monotonic() - t0
    check("wait 超时 -> timed_out=True 且耗时接近 wait_timeout",
          rej_k is not None and rej_k["timed_out"] is True and rej_k["switched"] is False
          and 0.15 <= elapsed_k < 0.9, f"elapsed={elapsed_k:.2f} {rej_k}")

    # (l) 二次换盘：新盘 -> 第三目录，已取样历史不参与当前目录校验
    s_l, old_l, new_l = _make_swap_material("swap-twice")
    execute_step(s_l)
    request_disk_swap(s_l, str(old_l), str(new_l))  # 第一次：旧 -> 新
    third_l = swap_base / "third_disk_l" / "interrupt_retry"
    copy_scenario_tree(swap_base, "interrupt_retry", swap_base / "third_disk_l")
    rep_l = request_disk_swap(s_l, str(new_l), str(third_l)).to_dict()
    check("二次换盘（新盘->第三目录）成功，历史旧路径不参与校验",
          rep_l["switched"] is True
          and s_l.entries[0][s_l.cursor[0]][0].startswith(str(third_l)),
          str(rep_l.get("reason")))

    # ------------------------------------------------------------------
    # 4) FastAPI 路由 / /docs / OpenAPI（TestClient 走完整 ASGI）
    # ------------------------------------------------------------------
    print("\n[4] FastAPI HTTP 接口（TestClient）")
    try:
        from fastapi.testclient import TestClient
        from app.main import app
    except ImportError as exc:
        check("TestClient 可用（安装 httpx）", False, f"ImportError: {exc}")
        _summary(passed, failures)
        return 1

    with TestClient(app) as client:
        r = client.get("/health")
        check("GET /health -> 200 status=ok", r.status_code == 200 and r.json().get("status") == "ok",
              f"{r.status_code} {r.text[:200]}")

        r = client.get("/docs")
        check("GET /docs -> 200 HTML Swagger 页面",
              r.status_code == 200 and "text/html" in r.headers.get("content-type", "")
              and b"swagger" in r.content.lower(), f"{r.status_code}")

        r = client.get("/openapi.json")
        paths = r.json().get("paths", {}) if r.status_code == 200 else {}
        check("OpenAPI 包含全部关键路径",
              all(p in paths for p in (
                  "/sessions", "/sessions/{session_id}/steps", "/sessions/{session_id}/run",
                  "/sessions/{session_id}/faults", "/sessions/{session_id}/interrupt",
                  "/demo/bad-images", "/demo/interrupt-retry", "/demo/scenarios", "/meta")),
              str(sorted(paths)))

        r = client.get("/demo/scenarios")
        check("GET /demo/scenarios 返回三个内置场景（含换盘）",
              r.status_code == 200 and len(r.json().get("scenarios", [])) == 3, r.text[:200])

        r = client.post("/demo/bad-images")
        check("POST /demo/bad-images -> 200 且回传 12 个坏文件名",
              r.status_code == 200 and len(r.json().get("unreadable_filenames", [])) == 12,
              f"{r.status_code} {r.text[:300]}")

        r = client.post("/demo/interrupt-retry")
        body = r.json() if r.status_code == 200 else {}
        check("POST /demo/interrupt-retry -> 200 且回滚/重试校验全 True",
              r.status_code == 200 and all(body.get("verification", {}).get(k) is True for k in (
                  "weights_unchanged_after_interrupt",
                  "cursors_unchanged_after_interrupt",
                  "retry_used_same_pre_step_weights_and_windows",
                  "final_status_completed")),
              f"{r.status_code} {r.text[:400]}")

        # 手工 API 流程：创建 -> 武装下一步中断 -> 步返回 409 -> 状态未变 -> 重试 200 -> run 完成
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4, "learning_rate": 1.0,
        })
        check("POST /sessions -> 200", r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        sid = r.json()["session_id"]

        r = client.post(f"/sessions/{sid}/faults", json={"station": 1})
        check("POST /faults 武装下一步(attempt=1)工位B中断 -> 200",
              r.status_code == 200 and r.json()["fault"]["at_attempt"] == 1, r.text[:300])

        r = client.post(f"/sessions/{sid}/steps")
        check("首次 POST /steps -> 409 station_interrupted",
              r.status_code == 409 and r.json()["detail"]["error"] == "station_interrupted"
              and r.json()["detail"]["attempt_step"] == 1, f"{r.status_code} {r.text[:400]}")

        st = client.get(f"/sessions/{sid}").json()
        check("409 后 GET 会话：step=0、权重全 0、游标 [0,0]、status=interrupted",
              st["step"] == 0 and all(abs(st["weights"][k]) < 1e-12 for k in ("w_mean", "w_var", "bias"))
              and [c["position"] for c in st["cursors"]] == [0, 0]
              and st["status"] == "interrupted", str({k: st.get(k) for k in ("step", "weights", "cursors", "status")}))

        r = client.post(f"/sessions/{sid}/steps")
        check("重试 POST /steps -> 200 且提交第 1 步、有效样本 8",
              r.status_code == 200 and r.json()["step"] == 1 and r.json()["total_valid"] == 8,
              f"{r.status_code} {r.text[:400]}")

        r = client.post(f"/sessions/{sid}/run", json={"max_steps": 10})
        check("POST /run -> 200 且跑完 3 步 completed",
              r.status_code == 200 and r.json()["completed"] is True and r.json()["session"]["step"] == 3,
              f"{r.status_code} {r.text[:300]}")

        # 便捷 /interrupt 接口（新会话）
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"], "batch_cap": 4})
        sid2 = r.json()["session_id"]
        r = client.post(f"/sessions/{sid2}/interrupt", json={"station": 0})
        check("POST /interrupt 武装工位0 -> 200", r.status_code == 200, r.text[:200])
        r = client.post(f"/sessions/{sid2}/steps")
        check("被中断的步 -> 409 且 station=0",
              r.status_code == 409 and r.json()["detail"]["station"] == 0, f"{r.status_code}")
        r = client.post(f"/sessions/{sid2}/steps")
        check("中断后重试 -> 200", r.status_code == 200 and r.json()["step"] == 1, f"{r.status_code} {r.text[:200]}")

        # 参数校验
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"][:1]})
        check("只给一份清单 -> 422", r.status_code == 422, f"{r.status_code}")

        bad_label_body = {
            "manifests": [
                {"name": "x", "entries": [{"path": "/data/x.png", "label": "未知标签"}]},
                spec_ir["manifests"][1],
            ]
        }
        r = client.post("/sessions", json=bad_label_body)
        check("非法标签 -> 422", r.status_code == 422, f"{r.status_code}")

        r = client.get("/sessions/does-not-exist")
        check("未知会话 GET -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/steps")
        check("未知会话 STEP -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/faults", json={"station": 0})
        check("未知会话 FAULTS -> 404", r.status_code == 404, f"{r.status_code}")

        # station_a/station_b 别名写法也应可用
        r = client.post("/sessions", json={
            "station_a": spec_ir["manifests"][0],
            "station_b": spec_ir["manifests"][1],
            "batch_cap": 2,
        })
        check("station_a/station_b 成对别名创建 -> 200", r.status_code == 200, f"{r.status_code} {r.text[:200]}")

        # -- 换盘 HTTP 端点（TestClient 走完整 ASGI） --
        from app.samples import copy_scenario_tree as _copy_tree
        http_base = _Path(_DATA_DIR) / "swap_http"
        http_base.mkdir(parents=True, exist_ok=True)
        spec_http = ensure_scenario(http_base, "interrupt_retry")
        old_http = _Path(spec_http["root"]).resolve()
        _copy_tree(http_base, "interrupt_retry", http_base / "new_disk")
        new_http = (http_base / "new_disk" / "interrupt_retry").resolve()

        r = client.post("/sessions", json={
            "manifests": spec_http["manifests"], "batch_cap": 4, "learning_rate": 1.0,
        })
        check("换盘前置：POST /sessions -> 200", r.status_code == 200, r.text[:200])
        sid_swap = r.json()["session_id"]
        r = client.post(f"/sessions/{sid_swap}/steps")
        check("换盘前置：先提交一步 -> 200", r.status_code == 200 and r.json()["step"] == 1, r.text[:200])

        r = client.post(f"/sessions/{sid_swap}/disk-swap", json={
            "current_dir": str(old_http), "new_dir": str(new_http), "on_inflight": "reject",
        })
        check("POST /disk-swap 核对通过 -> 200 switched=true",
              r.status_code == 200 and r.json()["switched"] is True
              and r.json()["items"]["byte_checked"] > 0, f"{r.status_code} {r.text[:300]}")

        # 未知会话 -> 404
        r = client.post("/sessions/does-not-exist/disk-swap",
                        json={"current_dir": str(old_http), "new_dir": str(new_http)})
        check("未知会话 DISK-SWAP -> 404", r.status_code == 404, f"{r.status_code}")

        # 目录不存在 -> 400
        r = client.post(f"/sessions/{sid_swap}/disk-swap", json={
            "current_dir": str(old_http), "new_dir": str(http_base / "missing"),
        })
        check("换盘新目录不存在 -> 400 invalid_swap_request",
              r.status_code == 400 and r.json()["detail"]["error"] == "invalid_swap_request",
              f"{r.status_code} {r.text[:200]}")

        # 破坏新盘一个仍待取文件 -> 409 disk_swap_rejected 且带相对路径
        st_json = client.get(f"/sessions/{sid_swap}").json()
        cur0 = st_json["cursors"][0]["position"]
        rel_bad = _Path(st_json["manifests"][0]["entries"][cur0 + 1]["path"]).relative_to(new_http)
        bad_file = new_http / rel_bad
        bad_file.write_bytes(bad_file.read_bytes() + b"HTTP-DIFF")
        r = client.post(f"/sessions/{sid_swap}/disk-swap", json={
            "current_dir": str(new_http),  # 会话当前已在新盘，current_dir 用新盘
            "new_dir": str(new_http),       # 先触发同目录校验之外的缺失场景用单独目录
        })
        # 上面构造同目录会 400；改为准备一个 third 目录制造缺失
        check("换盘两目录相同 -> 400",
              r.status_code == 400 and r.json()["detail"]["error"] == "invalid_swap_request",
              f"{r.status_code} {r.text[:200]}")
        third = http_base / "third_disk" / "interrupt_retry"
        _copy_tree(http_base, "interrupt_retry", http_base / "third_disk")
        (third / rel_bad).unlink()
        r = client.post(f"/sessions/{sid_swap}/disk-swap", json={
            "current_dir": str(new_http), "new_dir": str(third), "on_inflight": "reject",
        })
        check("新盘缺失 -> 409 disk_swap_rejected 且报相对路径",
              r.status_code == 409
              and r.json()["detail"]["error"] == "disk_swap_rejected"
              and rel_bad.as_posix() in {
                  m["relative_path"]
                  for m in r.json()["detail"]["swap_report"]["mismatches_remaining"]},
              f"{r.status_code} {r.text[:400]}")

        # OpenAPI 中包含换盘路径
        r = client.get("/openapi.json")
        paths = r.json().get("paths", {}) if r.status_code == 200 else {}
        check("OpenAPI 包含 /sessions/{id}/disk-swap 与 /demo/disk-swap",
              "/sessions/{session_id}/disk-swap" in paths and "/demo/disk-swap" in paths,
              str(sorted(p for p in paths if "swap" in p)))

        # 一键换盘 demo
        r = client.post("/demo/disk-swap")
        body = r.json() if r.status_code == 200 else {}
        check("POST /demo/disk-swap -> 200 且全部核对项为 True",
              r.status_code == 200 and body.get("all_checks_passed") is True
              and all(body.get("verification", {}).values()),
              f"{r.status_code} {r.text[:500]}")

    return _summary(passed, failures)


def _summary(passed: int, failures: list[tuple[str, str]]) -> int:
    print("\n" + "=" * 72)
    if failures:
        print(f"自测未通过：{passed} passed, {len(failures)} failed")
        for name, detail in failures:
            print(f"  - {name} :: {detail}")
        return 1
    print(f"自测全部通过：{passed} 项检查 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
