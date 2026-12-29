"""Cross-session Kaggle artifact aggregation, path relocation, and pre-TEST completeness checks.

Milestone 2 Owner: Tarek Elsayed Mohamed Elsawy (2200651)

Solves Kaggle's ephemeral working directory model:
- Each training session (01a/01b/01c classifiers, 02 HPO batches, 03 semantic, 04 instance)
  is attached read-only under ``/kaggle/input/<session-name>/``.
- ``aggregate_kaggle_sessions()`` imports all production ledgers, excludes smoke/subset runs,
  validates split fingerprints, rejects conflicting duplicate trial IDs, relocates historical
  checkpoint/history paths to the currently mounted read-only inputs, copies lightweight
  histories into writable ``/kaggle/working/``, selects the exact VAL winners via the single
  shared deterministic selector, verifies completeness, and writes ``frozen_eval_manifest.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Sequence

from src.m2.checkpoints import (
    TrialLedger,
    is_smoke_record,
    load_checkpoint,
    make_hpo_ledger,
    make_initial_classifier_ledger,
    select_best_classifier_record,
    select_best_instance_record,
    select_best_semantic_record,
)
from src.m2.config import (
    CLASSIFIER_MODELS,
    DEFAULT_MERGE_BORDER,
    MAX_HPO_TRIALS,
    SEMANTIC_IMAGE_SIZE,
    resolve_m2_paths,
)
from src.m2.evaluate_test import build_frozen_eval_manifest

_CONFLICT_CHECK_FIELDS: tuple[str, ...] = (
    "model_key",
    "lr",
    "weight_decay",
    "batch_size",
    "dropout",
    "label_smoothing",
    "aug_strength",
    "freeze_stage",
    "merge_border",
    "epochs_completed",
    "best_epoch",
    "best_val_accuracy",
    "best_val_macro_f1",
    "best_val_mean_iou",
    "best_val_mask_ap50_95",
)

_ANCHOR_DIRS: tuple[str, ...] = (
    "checkpoints",
    "logs",
    "final_test_cache",
    "tables",
    "figures",
    "aggregated_histories",
)


def _is_in_smoke_path(path: Path) -> bool:
    parts_lower = [p.lower() for p in path.parts]
    return "smoke" in parts_lower or path.name.lower().startswith("smoke_")


def resolve_relocated_path(
    recorded_path: str | Path | None,
    search_roots: Sequence[str | Path],
) -> Path | None:
    """Resolve an old session path (e.g. ``/kaggle/working/...``) to a current mounted input path."""
    if not recorded_path:
        return None
    raw_str = str(recorded_path).replace("\\", "/")
    direct = Path(raw_str)
    if direct.is_file():
        return direct

    parts = [p for p in raw_str.split("/") if p]
    rel_candidates: list[Path] = []
    for anchor in _ANCHOR_DIRS:
        if anchor in parts:
            idx = parts.index(anchor)
            rel_candidates.append(Path(*parts[idx:]))
    # Also try trailing 2..4 path components (e.g., <model>/<trial_id>/best.pt)
    for k in (4, 3, 2):
        if len(parts) >= k:
            rel_candidates.append(Path(*parts[-k:]))

    roots = [Path(r) for r in search_roots if r is not None and Path(r).exists()]
    for root in roots:
        # Build candidate base dirs up to 3 levels deep (handles /kaggle/input/<slug>/<session>
        # AND /kaggle/input/datasets/<user>/<slug>/<session>), excluding smoke folders!
        base_dirs: list[Path] = [root]
        try:
            for child in sorted(root.iterdir()):
                if not child.is_dir() or child.name.lower() == "smoke":
                    continue
                base_dirs.append(child)
                for grand in sorted(child.iterdir()):
                    if not grand.is_dir() or grand.name.lower() == "smoke":
                        continue
                    base_dirs.append(grand)
                    for gg in sorted(grand.iterdir()):
                        if gg.is_dir() and gg.name.lower() != "smoke":
                            base_dirs.append(gg)
        except OSError:
            pass

        for base in base_dirs:
            for rel in rel_candidates:
                cand = base / rel
                if cand.is_file():
                    return cand
                ckpt_cand = base / "checkpoints" / rel
                if ckpt_cand.is_file():
                    return ckpt_cand

    return None


def _records_conflict(a: dict[str, Any], b: dict[str, Any]) -> str | None:
    """Return a mismatch description if two records share a trial_id with conflicting metrics/config."""
    for field in _CONFLICT_CHECK_FIELDS:
        if field in a and field in b and a[field] is not None and b[field] is not None:
            va, vb = a[field], b[field]
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and not isinstance(va, bool):
                if abs(float(va) - float(vb)) > 1e-6:
                    return f"{field}: {va!r} vs {vb!r}"
            elif va != vb:
                return f"{field}: {va!r} vs {vb!r}"
    return None


def _merge_production_records(
    ledger_files: Sequence[Path],
    search_roots: Sequence[Path],
    dest_histories_root: Path,
    category: str,
) -> list[dict[str, Any]]:
    """Merge non-smoke records across ledger files, rejecting conflicts & relocating file paths."""
    merged: dict[str, dict[str, Any]] = {}

    for lf in ledger_files:
        if _is_in_smoke_path(lf):
            continue
        # Prioritize the exact session root containing this ledger file so arbitrarily
        # nested Kaggle datasets (e.g. /kaggle/input/datasets/<user>/<slug>/<session>/)
        # resolve in O(1) without ambiguity.
        ledger_session_root = lf.parent.parent if lf.parent.name == "logs" else lf.parent
        local_roots: list[Path] = [ledger_session_root] + [
            r for r in search_roots if r != ledger_session_root
        ]

        with lf.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if is_smoke_record(rec):
                    continue
                tid = str(rec["trial_id"])

                # Relocate checkpoint, history, and summary paths against current mounts
                relocated = dict(rec)
                ckpt_resolved = resolve_relocated_path(rec.get("best_checkpoint"), local_roots)
                if ckpt_resolved is not None:
                    relocated["best_checkpoint"] = str(ckpt_resolved)

                hist_resolved = resolve_relocated_path(rec.get("history_csv"), local_roots)
                if hist_resolved is None and ckpt_resolved is not None:
                    sib_hist = ckpt_resolved.parent / "history.csv"
                    if sib_hist.is_file():
                        hist_resolved = sib_hist
                if hist_resolved is not None:
                    dest_hist = dest_histories_root / category / tid / "history.csv"
                    dest_hist.parent.mkdir(parents=True, exist_ok=True)
                    if hist_resolved.resolve() != dest_hist.resolve():
                        shutil.copy2(hist_resolved, dest_hist)
                    relocated["history_csv"] = str(dest_hist)

                sum_resolved = resolve_relocated_path(rec.get("summary_json"), local_roots)
                if sum_resolved is not None:
                    dest_sum = dest_histories_root / category / tid / "summary.json"
                    dest_sum.parent.mkdir(parents=True, exist_ok=True)
                    if sum_resolved.resolve() != dest_sum.resolve():
                        shutil.copy2(sum_resolved, dest_sum)
                    relocated["summary_json"] = str(dest_sum)

                if tid in merged:
                    conflict = _records_conflict(merged[tid], relocated)
                    if conflict is not None:
                        raise ValueError(
                            f"Conflicting duplicate production record for trial_id '{tid}' "
                            f"in '{lf}': {conflict}"
                        )
                    # Prefer whichever copy has a resolved on-disk checkpoint/history
                    existing = merged[tid]
                    if (
                        not Path(str(existing.get("best_checkpoint", ""))).is_file()
                        and Path(str(relocated.get("best_checkpoint", ""))).is_file()
                    ):
                        existing["best_checkpoint"] = relocated["best_checkpoint"]
                    if (
                        not Path(str(existing.get("history_csv", ""))).is_file()
                        and Path(str(relocated.get("history_csv", ""))).is_file()
                    ):
                        existing["history_csv"] = relocated["history_csv"]
                else:
                    merged[tid] = relocated

    return list(merged.values())


def _validate_session_fingerprints(
    input_dirs: Sequence[Path],
    expected_split_fingerprint: str,
) -> None:
    """Verify every discovered production manifest/summary matches ``expected_split_fingerprint``."""
    check_names = (
        "m2_split_manifest.json",
        "initial_classifiers_summary.json",
        "semantic_summary.json",
        "instance_summary.json",
    )
    for root in input_dirs:
        if not root.exists():
            continue
        for json_path in sorted(root.rglob("*.json")):
            if _is_in_smoke_path(json_path):
                continue
            if json_path.name not in check_names and not json_path.name.startswith("hpo_") and json_path.name != "summary.json":
                continue
            try:
                with json_path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception:
                continue
            if not isinstance(data, dict) or data.get("is_smoke"):
                continue
            fp = data.get("split_fingerprint") or data.get("split_fingerprint_sha256")
            if fp and str(fp) != expected_split_fingerprint:
                raise ValueError(
                    f"Split fingerprint mismatch in previous session file '{json_path}': "
                    f"expected={expected_split_fingerprint[:12]} vs found={str(fp)[:12]}."
                )


def _verify_selected_checkpoint(
    rec: dict[str, Any],
    expected_model_key: str,
    expected_split_fingerprint: str,
    label: str,
    errors: list[str],
) -> str | None:
    ckpt_str = rec.get("best_checkpoint")
    if not ckpt_str or not Path(str(ckpt_str)).is_file():
        errors.append(
            f"{label}: checkpoint missing on disk for selected trial '{rec.get('trial_id')}' ({ckpt_str})"
        )
        return None
    ckpt_path = Path(str(ckpt_str))
    try:
        payload = load_checkpoint(ckpt_path, map_location="cpu")
    except Exception as exc:
        errors.append(f"{label}: failed to load checkpoint '{ckpt_path}': {exc}")
        return None

    if bool(payload.get("is_smoke", False)):
        errors.append(f"{label}: checkpoint '{ckpt_path}' is marked is_smoke=True.")
        return None
    if payload.get("split_fingerprint") != expected_split_fingerprint:
        errors.append(
            f"{label}: checkpoint '{ckpt_path}' split_fingerprint mismatch "
            f"(expected {expected_split_fingerprint[:12]}, got {str(payload.get('split_fingerprint'))[:12]})."
        )
        return None
    if payload.get("model_key") != expected_model_key:
        errors.append(
            f"{label}: checkpoint '{ckpt_path}' model_key mismatch "
            f"(expected '{expected_model_key}', got '{payload.get('model_key')}')."
        )
        return None
    if payload.get("trial_id") != rec.get("trial_id"):
        errors.append(
            f"{label}: checkpoint '{ckpt_path}' trial_id '{payload.get('trial_id')}' "
            f"does not match selected VAL winner '{rec.get('trial_id')}'."
        )
        return None
    return str(ckpt_path)


def aggregate_kaggle_sessions(
    previous_output_dirs: Sequence[str | Path],
    writable_output_dir: str | Path,
    expected_split_fingerprint: str,
    merge_border: bool = DEFAULT_MERGE_BORDER,
    score_threshold: float = 0.5,
    mask_prob_threshold: float = 0.5,
    multi_detection_policy: str = "union",
    require_complete: bool = True,
) -> dict[str, Any]:
    """Aggregate read-only Kaggle session outputs into a writable directory & verify completeness.

    Writes ONLY inside ``writable_output_dir`` (e.g. ``/kaggle/working/m2_final_test``).
    Never mutates any path inside ``previous_output_dirs``.
    """
    input_roots = [Path(p) for p in previous_output_dirs if p is not None]
    missing_roots = [str(p) for p in input_roots if not p.exists()]
    if missing_roots:
        raise FileNotFoundError(
            f"Previous session output directories not found: {missing_roots}"
        )

    out_paths = resolve_m2_paths(output_dir=Path(writable_output_dir), is_smoke=False)
    out_paths.ensure_writable_dirs()
    histories_root = out_paths.output_dir / "aggregated_histories"

    # 1. Validate split fingerprints across all non-smoke session summaries/manifests
    _validate_session_fingerprints(input_roots, expected_split_fingerprint)

    # 2. Discover production ledgers across all mounted read-only session outputs
    init_files: list[Path] = []
    hpo_files_by_model: dict[str, list[Path]] = {}
    sem_files: list[Path] = []
    inst_files: list[Path] = []

    for root in input_roots:
        for p in sorted(root.rglob("*.jsonl")):
            if _is_in_smoke_path(p):
                continue
            if p.name == "initial_classifiers_ledger.jsonl":
                init_files.append(p)
            elif p.name == "semantic_ledger.jsonl":
                sem_files.append(p)
            elif p.name == "instance_ledger.jsonl":
                inst_files.append(p)
            elif p.name.startswith("hpo_") and p.name.endswith("_ledger.jsonl"):
                mkey = p.name[len("hpo_") : -len("_ledger.jsonl")]
                hpo_files_by_model.setdefault(mkey, []).append(p)

    # 3. Merge, deduplicate, reject conflicts, enforce trial budgets, & relocate paths
    init_records = _merge_production_records(init_files, input_roots, histories_root, "classifiers_initial")
    init_ledger = make_initial_classifier_ledger(
        out_paths.logs_dir / "initial_classifiers_ledger.jsonl", allow_smoke=False
    )
    for rec in init_records:
        init_ledger.record(rec, enforce_per_model=True)

    sem_records = _merge_production_records(sem_files, input_roots, histories_root, "semantic")
    sem_ledger = TrialLedger(
        out_paths.logs_dir / "semantic_ledger.jsonl", max_trials=16, allow_smoke=False
    )
    for rec in sem_records:
        sem_ledger.record(rec)

    inst_records = _merge_production_records(inst_files, input_roots, histories_root, "instance")
    inst_ledger = TrialLedger(
        out_paths.logs_dir / "instance_ledger.jsonl", max_trials=12, allow_smoke=False
    )
    for rec in inst_records:
        inst_ledger.record(rec)

    merged_hpo_by_model: dict[str, list[dict[str, Any]]] = {}
    for mkey, files in hpo_files_by_model.items():
        hpo_recs = _merge_production_records(files, input_roots, histories_root, f"hpo_{mkey}")
        hpo_ledger = make_hpo_ledger(
            out_paths.logs_dir / f"hpo_{mkey}_ledger.jsonl",
            max_trials=MAX_HPO_TRIALS,
            allow_smoke=False,
        )
        for rec in hpo_recs:
            hpo_ledger.record(rec)
        merged_hpo_by_model[mkey] = hpo_ledger.records

    # 4. Select exact VAL winners via the SINGLE shared deterministic selectors
    errors: list[str] = []
    selected_initial: dict[str, dict[str, Any]] = {}
    initial_ckpts: dict[str, str] = {}
    initial_trial_ids: dict[str, str] = {}

    for mkey in CLASSIFIER_MODELS:
        best_m = select_best_classifier_record(init_ledger.records, model_key=mkey, allow_smoke=False)
        if best_m is None:
            errors.append(f"Missing completed production initial trials for classifier '{mkey}'.")
            continue
        selected_initial[mkey] = best_m
        ckpt = _verify_selected_checkpoint(
            best_m, mkey, expected_split_fingerprint, f"Initial classifier '{mkey}'", errors
        )
        if ckpt:
            initial_ckpts[mkey] = ckpt
            initial_trial_ids[mkey] = str(best_m["trial_id"])
        if not best_m.get("history_csv") or not Path(str(best_m["history_csv"])).is_file():
            errors.append(f"Initial classifier '{mkey}' missing history.csv for selected trial '{best_m['trial_id']}'.")

    overall_init_winner = select_best_classifier_record(
        list(selected_initial.values()), allow_smoke=False
    )
    tuned_winner_info: dict[str, Any] | None = None
    best_hpo_rec: dict[str, Any] | None = None
    if overall_init_winner is not None:
        win_mkey = str(overall_init_winner["model_key"])
        hpo_recs_for_winner = merged_hpo_by_model.get(win_mkey, [])
        best_hpo_rec = select_best_classifier_record(
            hpo_recs_for_winner, model_key=win_mkey, allow_smoke=False
        )
        if best_hpo_rec is None:
            errors.append(
                f"Missing completed HPO production trials for VAL-winning classifier '{win_mkey}'."
            )
        else:
            hpo_ckpt = _verify_selected_checkpoint(
                best_hpo_rec, win_mkey, expected_split_fingerprint, f"HPO winner '{win_mkey}'", errors
            )
            if hpo_ckpt:
                tuned_winner_info = {
                    "model_key": win_mkey,
                    "trial_id": str(best_hpo_rec["trial_id"]),
                    "checkpoint": hpo_ckpt,
                    "best_val_accuracy": float(best_hpo_rec["best_val_accuracy"]),
                    "best_val_macro_f1": float(best_hpo_rec.get("best_val_macro_f1", 0.0)),
                }
            if not best_hpo_rec.get("history_csv") or not Path(str(best_hpo_rec["history_csv"])).is_file():
                errors.append(
                    f"HPO winner '{best_hpo_rec['trial_id']}' missing history.csv."
                )

    best_sem = select_best_semantic_record(sem_ledger.records, allow_smoke=False)
    sem_ckpt: str | None = None
    sem_trial_id: str | None = None
    if best_sem is None:
        errors.append("Missing completed production semantic segmentation (U-Net) trials.")
    else:
        sem_ckpt = _verify_selected_checkpoint(
            best_sem, "unet_resnet34", expected_split_fingerprint, "Semantic U-Net", errors
        )
        sem_trial_id = str(best_sem["trial_id"])
        if not best_sem.get("history_csv") or not Path(str(best_sem["history_csv"])).is_file():
            errors.append(f"Semantic U-Net trial '{best_sem['trial_id']}' missing history.csv.")

    best_inst = select_best_instance_record(inst_ledger.records, allow_smoke=False)
    inst_ckpt: str | None = None
    inst_trial_id: str | None = None
    if best_inst is None:
        errors.append("Missing completed production instance segmentation (Mask R-CNN) trials.")
    else:
        inst_ckpt = _verify_selected_checkpoint(
            best_inst, "maskrcnn_resnet50_fpn", expected_split_fingerprint, "Instance Mask R-CNN", errors
        )
        inst_trial_id = str(best_inst["trial_id"])
        if not best_inst.get("history_csv") or not Path(str(best_inst["history_csv"])).is_file():
            errors.append(f"Instance Mask R-CNN trial '{best_inst['trial_id']}' missing history.csv.")

    if require_complete and errors:
        raise ValueError(
            "Pre-TEST production completeness check FAILED. Refusing to build frozen manifest "
            "or run official TEST evaluation until all issues are resolved:\n  - "
            + "\n  - ".join(errors)
        )

    # 5. Write frozen_eval_manifest.json with exact selected trial IDs + checkpoints
    manifest_path = out_paths.logs_dir / "frozen_eval_manifest.json"
    frozen_manifest = build_frozen_eval_manifest(
        output_path=manifest_path,
        split_fingerprint=expected_split_fingerprint,
        initial_classifier_checkpoints=initial_ckpts,
        initial_classifier_trial_ids=initial_trial_ids,
        tuned_winner_info=tuned_winner_info,
        semantic_checkpoint=sem_ckpt,
        semantic_trial_id=sem_trial_id,
        instance_checkpoint=inst_ckpt,
        instance_trial_id=inst_trial_id,
        merge_border=merge_border,
        score_threshold=score_threshold,
        mask_prob_threshold=mask_prob_threshold,
        multi_detection_policy=multi_detection_policy,
    )

    agg_summary = {
        "split_fingerprint": expected_split_fingerprint,
        "source_output_dirs": [str(p) for p in input_roots],
        "writable_output_dir": str(out_paths.output_dir),
        "is_complete": len(errors) == 0,
        "completeness_errors": errors,
        "counts": {
            "initial_classifier_trials": len(init_ledger.records),
            "hpo_trials_by_model": {k: len(v) for k, v in merged_hpo_by_model.items()},
            "semantic_trials": len(sem_ledger.records),
            "instance_trials": len(inst_ledger.records),
        },
        "selected_winners": {
            "initial_classifiers": {k: v["trial_id"] for k, v in selected_initial.items()},
            "val_winning_classifier": overall_init_winner["model_key"] if overall_init_winner else None,
            "hpo_winner": best_hpo_rec["trial_id"] if best_hpo_rec else None,
            "semantic": sem_trial_id,
            "instance": inst_trial_id,
        },
        "frozen_manifest_path": str(manifest_path),
    }
    with (out_paths.logs_dir / "aggregation_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(agg_summary, fh, indent=2)

    return {
        "summary": agg_summary,
        "frozen_manifest": frozen_manifest,
        "frozen_manifest_path": manifest_path,
        "output_paths": out_paths,
    }
