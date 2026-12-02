"""Portable, default-off six-willow diagnostics. Original recognition wins."""
from copy import deepcopy
from pathlib import Path
import hashlib
import html
import json
import math
import time
import numpy as np
from .backend import CaptureMixin, image_sha, digest

TARGETS = [70, 126, 198, 391, 473, 619]
SCIENTIFIC_NAMES = ["Phylloscopus proregulus", "Phylloscopus inornatus", "Phylloscopus fuscatus",
                    "Phylloscopus coronatus", "Phylloscopus borealis", "Phylloscopus tenellipes"]
HEAD_SHA256 = "a9bd713295948ca2b86269f046a0195390395bf8eb98f4560c38ede1dd195ab5"
ASSET_FOLDER = "review_assets/willow6_20261115"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package_path(root, relative):
    require(not Path(relative).is_absolute(), "Deployment paths must be package-relative")
    path = (Path(root) / relative).resolve()
    require(path.is_relative_to(Path(root).resolve()), "Asset path escaped package")
    return path


def softmax(values, axis=1):
    values = np.asarray(values, np.float64)
    result = np.exp(values - values.max(axis=axis, keepdims=True))
    return result / result.sum(axis=axis, keepdims=True)


def checked_main(main):
    require(main.dtype == np.float64 and main.ndim == 2 and main.shape[1] == 1343 and
            np.isfinite(main).all() and (main >= 0).all() and np.allclose(main.sum(1), 1., atol=1e-8),
            "Original full1343 probabilities invalid")


# BEGIN VERIFIED MAIN REPLAY
def rebuild_main(result, recognizer, atol=1e-7):
    """Replay selected-row species probabilities and full-candidate gate contexts."""
    require(not result.get("_review_capture_error"), result.get("_review_capture_error", "Capture failed"))
    require(getattr(recognizer, "mode", None) == "selected", "Requires original dual classifier mode")
    indices = [int(box["species_info"]["feature_index"]) for box in result["boxes"]]
    require(len(set(indices)) == len(indices), "Two final birds share a feature index")
    require("_review_bio25" in result and hasattr(recognizer, "_review_blocks"), "Original forward was not captured")
    mapping = result["_review_bio25"]
    require(set(mapping) == set(indices), "Captured feature indices do not match final birds")
    b2 = np.asarray(result["_base_features"])
    require(b2.dtype == np.float32 and b2.ndim == 2 and b2.shape[1] == 768, "Original Bio2 features invalid")
    require(all(0 <= fi < len(b2) and fi < len(result["_crops"]) for fi in indices), "Final feature index out of range")
    features = {"bio2": b2[indices].copy(),
                "bio25": np.stack([mapping[fi] for fi in indices]).astype(np.float32) if indices else np.empty((0, 1024), np.float32)}
    require(features["bio25"].shape == (len(indices), 1024) and all(np.isfinite(v).all() for v in features.values()), "Frozen feature shapes/values differ")
    main, accepted, gates, cursor, offset, blocks = [], [], [], 0, 0, []
    for block in recognizer._review_blocks:
        require(not block.get("capture_error"), block.get("capture_error", "Captured block invalid"))
        global_indices = [offset + int(fi) for fi in block["indices"]]
        count = len(global_indices)
        require(indices[cursor:cursor + count] == global_indices, "Normal/tile block order differs from final birds")
        require(not count or (block["values"] is not None and len(block["hashes"]) == count), "Missing original forward values")
        for local, fi in enumerate(global_indices):
            require(image_sha(result["_crops"][fi]) == block["hashes"][local], "Captured crop SHA changed")
            require(np.array_equal(mapping[fi], block["values"][local]), "Captured H feature was assigned to a different crop")
        if count:
            # _apply_selected recalculates species probabilities on final rows.
            answer = recognizer.base.species.predict_features(features["bio2"][cursor:cursor + count])
            original = softmax(answer["logits"].astype(np.float64) / recognizer.base.species.calibration["temperature"], axis=1)
            probability = recognizer.heads.probabilities(features["bio25"][cursor:cursor + count], original,
                recognizer.config["p_temperatures"], variants=("blend50_N_ridge",))["blend50_N_ridge"]
            checked_main(probability)
            main.append(probability)
            # EngineN._classify originally computed acceptance/birdness on all
            # candidate crops. A selected-only GEMV/GEMM can round differently.
            candidate_count = int(block["crop_count"])
            local_indices = np.asarray(block["indices"], np.int64)
            require(np.all((local_indices >= 0) & (local_indices < candidate_count)) and
                    offset + candidate_count <= len(b2), "Original candidate gate context is incomplete")
            gate_answer = recognizer.base.species.predict_features(b2[offset:offset + candidate_count])
            candidate_accepted = np.asarray(gate_answer["accepted"], bool)
            candidate_gates = np.asarray(gate_answer["gate_score"], np.float64)
            require(candidate_accepted.shape == candidate_gates.shape == (candidate_count,) and
                    np.isfinite(candidate_gates).all(), "Original full-candidate gate output differs")
            accepted.extend(candidate_accepted[local_indices].tolist())
            gates.extend(candidate_gates[local_indices].tolist())
        blocks.append({"crop_count": block["crop_count"], "global_feature_indices": global_indices,
                       "selected_probability_rows": count, "acceptance_gate_candidate_rows": int(block["crop_count"])})
        cursor += count
        offset += int(block["crop_count"])
    require(cursor == len(indices) and offset == len(result["_crops"]) == len(b2), "Incomplete original block/crop mapping")
    probability = np.concatenate(main) if main else np.empty((0, 1343), np.float64)
    labels = recognizer.labels
    names = {row["scientific_name"]: i for i, row in enumerate(labels)}
    require(len(labels) == len(names) == 1343, "Original species vocabulary differs")
    maximum_error, maximum_gate_error = 0., 0.
    for i, box in enumerate(result["boxes"]):
        info = box["species_info"]
        top = np.argsort(-probability[i], kind="stable")[:5]
        require(names[info["name"]] == int(top[0]) and [names[r["name"]] for r in info["top5"]] == top.tolist(), "Reconstructed original Top5 names differ")
        error = float(np.max(np.abs(np.asarray([r["confidence"] for r in info["top5"]]) - probability[i, top])))
        maximum_error = max(maximum_error, error, abs(float(info["confidence"]) - float(probability[i, top[0]])))
        require(maximum_error <= atol, "Reconstructed original probabilities differ by more than1e-7")
        require(bool(info["accepted"]) == accepted[i], "Reconstructed original accepted mask differs")
        if "frozen_bio_accepted" in info:
            require(bool(info["frozen_bio_accepted"]) == accepted[i], "Frozen Bio acceptance differs")
        if "birdness_score" in info:
            gate_error = abs(float(info["birdness_score"]) - gates[i])
            maximum_gate_error = max(maximum_gate_error, gate_error)
            require(gate_error <= atol, "Original birdness score differs")
    return probability, features, {"full1343_Top5_and_accepted_verified": True,
        "maximum_absolute_probability_error": maximum_error, "absolute_tolerance": atol,
        "maximum_absolute_gate_error": maximum_gate_error,
        "acceptance_gate_replayed_on_full_candidates": True,
        "normal_tile_original_block_order_preserved": True, "blocks": blocks,
        "same_original_Bio25_forward": True, "additional_visual_forwards": 0}
# END VERIFIED MAIN REPLAY


class Willow6Head:
    """Only NumPy linear inference; original frozen NPZ is kept byte-identical."""
    def __init__(self, package_root):
        self.root = Path(package_root).resolve()
        self.manifest_path = package_path(self.root, ASSET_FOLDER + "/manifest.json")
        self.manifest = m = read(self.manifest_path)
        self.manifest_sha256 = sha(self.manifest_path)
        require(m["schema"] == "willow6-portable-diagnostic-v1" and m["target_global_ids"] == TARGETS and
                m["target_scientific_names"] == SCIENTIFIC_NAMES and m["parts"] == ["bio2", "bio25"] and
                m["threshold"] == .5 and m["policy"] == {"kind": "no_advice", "automatic_override": False, "default_enabled": False},
                "Unsupported six-species deployment policy")
        require(set(m["encoder_contracts"]) == {"bio2", "bio25"} and all(
            m["encoder_contracts"][part]["dimension"] == dimension and m["encoder_contracts"][part]["batch_size"] == batch
            and m["encoder_contracts"][part]["kind"] == kind
            for part, dimension, batch, kind in (("bio2", 768, 4, "bioclip2"), ("bio25", 1024, 2, "bioclip25"))),
            "Frozen branch contracts are incomplete")
        require(m["head"]["path"] == "head.npz" and m["head"]["sha256"] == HEAD_SHA256,
                "Deployment must use the frozen dual C0.1 head")
        self.head_path = package_path(self.root, ASSET_FOLDER + "/" + m["head"]["path"])
        self.verify_files()
        with np.load(self.head_path, allow_pickle=False) as z:
            metadata = json.loads(str(z["metadata_json"].item()))
            require(metadata["global_ids"] == TARGETS and metadata["parts"] == ["bio2", "bio25"] and
                    metadata["structure"] == "species_aware_OTHER" and metadata["C"] == .1 and
                    metadata["labels_sha256"] == m["original_package"]["labels_sha256"] and
                    metadata["model_source_sha256"] == m["provenance"]["training_model_source_sha256"] and
                    metadata["train_only_scaler"] is True and metadata["converged"] is True,
                    "Frozen head label/normalization/training identity differs")
            self.coef, self.intercept = z["coef"].copy(), z["intercept"].copy()
            self.mean, self.scale = z["scaler_mean"].copy(), z["scaler_scale"].copy()
            self.classes = z["raw_class_order"].tolist()
        require(self.classes == m["head"]["raw_class_order"] == sorted(set(self.classes)) and
                -1 not in self.classes and all(c in self.classes for c in TARGETS) and
                all(type(c) is int and 0 <= c < 1343 for c in self.classes), "Frozen raw species order differs")
        require(self.coef.dtype == self.intercept.dtype == self.mean.dtype == self.scale.dtype == np.float64 and
                self.coef.shape == (len(self.classes), 1792) and self.intercept.shape == (len(self.classes),) and
                self.mean.shape == self.scale.shape == (1792,) and (self.scale > 0).all() and
                all(np.isfinite(a).all() for a in (self.coef, self.intercept, self.mean, self.scale)), "Invalid frozen coefficients/scaler")
        self.columns = [self.classes.index(c) for c in TARGETS]
        self.binding = {"version": m["schema"], "manifest_sha256": sha(self.manifest_path),
                        "head_sha256": HEAD_SHA256, "threshold": .5, "advisory_policy": "no_advice"}

    def verify_files(self):
        m = self.manifest
        require(sha(self.manifest_path) == self.manifest_sha256, "Deployment manifest changed")
        require(sha(self.head_path) == HEAD_SHA256, "Six-species head missing or changed")
        require(sha(__file__) == m["runtime_module_sha256"], "Portable diagnostic implementation changed")
        original = m["original_package"]
        require(sha(self.root / "configs/recognizer.json") == original["configuration_sha256"] and
                sha(self.root / "configs/china_labels.json") == original["labels_sha256"] and
                read(self.root / "configs/recognizer.json")["asset_hashes"] == original["asset_hashes"],
                "Original classifier/configuration space changed")
        labels = read(self.root / "configs/china_labels.json")
        require(len(labels) == 1343 and [labels[i]["scientific_name"] for i in TARGETS] == SCIENTIFIC_NAMES,
                "Original six-species vocabulary changed")
        for relative, expected in m["core_sources_sha256"].items():
            require(sha(package_path(self.root, relative)) == expected, "Original core changed: " + relative)

    def verify_runtime(self, recognizer):
        self.verify_files()
        require(recognizer.device == "cuda" and recognizer.numeric_mode == "bf16", "专项仅验证过原CUDA BF16特征；CPU/FP32保留原识别")
        require(recognizer.root.resolve() == self.root, "Recognizer package differs from diagnostic assets")
        for part, contract in self.manifest["encoder_contracts"].items():
            encoder = recognizer.base.encoder if part == "bio2" else recognizer.p_encoder
            require(encoder is not None and encoder.batch_size == contract["batch_size"] and
                    contract["encoder_source_sha256"] == sha(self.root / "app/inference/encoders.py"), "Original encoder/batch changed")
            require(all(contract["assets"].get(name) == expected for name, expected in recognizer.config["asset_hashes"].items()), "Frozen encoder assets differ")
            require(contract["numeric_mode"] == "cuda BF16 autocast, normalize BF16 before FP32 storage" and
                    read(self.root / "models" / contract["kind"] / "open_clip_config.json")["preprocess_cfg"] == contract["preprocessing"],
                    "Encoder numeric/preprocessing contract changed")

    def predict(self, features):
        branches = []
        count = None
        for part, dimension in (("bio2", 768), ("bio25", 1024)):
            value = np.asarray(features[part])
            require(value.ndim == 2 and value.shape[1] == dimension and value.dtype.kind == "f" and np.isfinite(value).all(), "Invalid diagnostic feature branch")
            count = len(value) if count is None else count
            require(len(value) == count, "Bird feature rows differ")
            value = value.astype(np.float64)
            norms = np.linalg.norm(value, axis=1, keepdims=True)
            require((norms > 1e-12).all(), "Zero diagnostic embedding")
            branches.append(value / norms)
        x = np.concatenate(branches, axis=1) / math.sqrt(2.)
        logits = ((x - self.mean) / self.scale) @ self.coef.T + self.intercept
        raw = softmax(logits)
        target = raw[:, self.columns]
        full = np.column_stack((np.maximum(0., 1 - target.sum(1)), target))
        full /= full.sum(1, keepdims=True)
        conditional = softmax(logits[:, self.columns])
        mass = full[:, 1:].sum(1)
        labels = np.where(mass >= .5, np.asarray(TARGETS)[conditional.argmax(1)], -1)
        return {"global_id": labels, "rejected_as_OTHER": labels == -1, "full7_probabilities": full,
                "conditional6_probabilities": conditional, "conditional_confidence": conditional.max(1),
                "target_probability_mass": mass, "class_order": [-1, *TARGETS], "threshold": .5}


def _protected(result):
    return {"boxes": digest(result["boxes"]),
            "crops": [(im.mode, im.size, hashlib.sha256(im.tobytes()).hexdigest()) for im in result.get("_crops", [])],
            "base": hashlib.sha256(np.asarray(result.get("_base_features", [])).tobytes()).hexdigest()}


class Willow6Backend:
    def __init__(self, package_root, research_root=None, output_root=None):
        self.package_root = Path(package_root).resolve()
        self.output_root = Path(output_root or self.package_root / "outputs").resolve()
        self.labels = read(self.package_root / "configs/china_labels.json")
        require(len(self.labels) == 1343, "Original vocabulary is incomplete")
        self.enabled, self.engine, self.head = False, None, None

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)

    def factory(self, root, device="auto", mode="selected", progress=None):
        from engine import BirdRecognizer
        backend = self
        class Recognizer(CaptureMixin, BirdRecognizer):
            def _apply_selected(self, original, result):
                if getattr(self, "_willow6_capture_enabled", False):
                    return CaptureMixin._apply_selected(self, original, result)
                return BirdRecognizer._apply_selected(self, original, result)
            def predict(self, image, detection_mode="normal", **kwargs):
                requested = bool(backend.enabled)
                self._willow6_capture_enabled = requested and self.mode == "selected" and self.device == "cuda" and self.numeric_mode == "bf16"
                if self._willow6_capture_enabled:
                    result = CaptureMixin.predict(self, image, detection_mode=detection_mode, **kwargs)
                else:
                    self._review_blocks = []
                    result = BirdRecognizer.predict(self, image, detection_mode=detection_mode, **kwargs)
                result["_willow6_review_enabled"] = requested
                return result
        self.engine = Recognizer(root, device=device, mode=mode, progress=progress)
        return self.engine

    def save(self, image, result, source, output_root):
        from engine import save_result
        from inference.engine_n import square_context
        before = _protected(result)
        public = save_result(image, result, source, output_root)
        protected_files = {path: sha(path) for path in [public["result_json"], public["snapshot"], public["annotated_path"]] +
                           [box[key] for box in public["boxes"] for key in ("crop_path", "tight_crop_path")]}
        enabled, started = bool(result.get("_willow6_review_enabled", self.enabled)), time.perf_counter()
        rows = [{"bird_id": box["bird_id"], "feature_index": box["species_info"]["feature_index"], "xyxy": deepcopy(box["xyxy"]),
                 "source_sha256": public.get("source_sha256"), "crop_sha256": box["crop_sha256"], "detection_confidence": box.get("confidence"),
                 "original_display_name": box["species_info"]["display_name"], "original_top5": deepcopy(box["species_info"]["top5"]),
                 "original_accepted": bool(box["species_info"]["accepted"]), "status": "disabled", "reason": "本批六种诊断关闭；保留原识别。",
                 "diagnostic": None, "proposal_global_id": -1, "proposal_common_name": None, "applied_to_original": False,
                 "group_id": "willow6", "group_label": "六种柳莺独立诊断（非种名建议）"} for box in public["boxes"]]
        review = {"schema": "willow6-diagnostic-sidecar-v1", "enabled": enabled, "status": "disabled", "rows": rows,
                  "message": "六种柳莺诊断默认关闭；原结果保留。", "advisory_policy": "no_advice", "automatic_override": False,
                  "additional_visual_forwards": 0, "original_result_sha256": protected_files[public["result_json"]],
                  "diagnostic_is_not_advice_or_final_species": True, "original_boxes_top5_accepted_preserved": True}
        try:
            if enabled:
                require(self.engine is not None, "No current original recognizer")
                if self.engine.mode != "selected":
                    review.update(status="not_supported", message="上一版N保持原流程；六种诊断需要原双路特征。")
                elif self.engine.device != "cuda" or self.engine.numeric_mode != "bf16":
                    review.update(status="not_supported", message="CPU/FP32继续原识别；六种诊断仅验证过CUDA BF16，未运行。")
                elif not rows:
                    review.update(status="no_birds", message="原流程没有最终鸟框，没有诊断。")
                else:
                    if self.head is None:
                        self.head = Willow6Head(self.package_root)
                    self.head.verify_runtime(self.engine)
                    for i, row in enumerate(rows):
                        original = result["boxes"][i]
                        require(original["species_info"]["feature_index"] == row["feature_index"] and original["xyxy"] == row["xyxy"], "Bird/frame mapping changed")
                        crop = result["_crops"][row["feature_index"]]
                        require(image_sha(crop) == row["crop_sha256"] == sha(public["boxes"][i]["crop_path"]) == image_sha(square_context(image, row["xyxy"])), "Per-bird crop SHA changed")
                    main, features, proof = rebuild_main(result, self.engine)
                    prediction = self.head.predict(features)
                    for i, row in enumerate(rows):
                        label = int(prediction["global_id"][i])
                        species = self.labels[label] if label >= 0 else None
                        row.update(status="diagnostic" if label >= 0 else "outgroup",
                            reason="独立六种诊断，不是最终种名或获准建议；原判保持。" if label >= 0 else "OTHER：未达到六种目标质量门槛；不表示没有鸟，原判保持。",
                            diagnostic={"global_id": label, "common_name": species.get("common_name") if species else None,
                                "scientific_name": species["scientific_name"] if species else None, "rejected_as_OTHER": label == -1,
                                "conditional_confidence": float(prediction["conditional_confidence"][i]),
                                "target_probability_mass": float(prediction["target_probability_mass"][i]),
                                "full7_probabilities": prediction["full7_probabilities"][i].tolist(),
                                "conditional6_probabilities": prediction["conditional6_probabilities"][i].tolist(),
                                "class_order": [-1, *TARGETS], "threshold": .5, "diagnostic_only": True,
                                "confidence_scope": "conditional six-species score, not original full1343 probability", **self.head.binding})
                    review.update(status="reviewed", message="逐鸟六种独立诊断已完成；旁路仍为no_advice，不改原种名。", main_parity=proof, binding=self.head.binding)
                if review["status"] != "reviewed":
                    for row in rows:
                        row.update(status=review["status"], reason=review["message"])
        except Exception as error:
            review.update(status="unavailable", message="六种诊断不可用；原识别、鸟框与裁图已保留。", error=str(error))
            for row in rows:
                row.update(status="unavailable", reason=review["message"] + " " + str(error), diagnostic=None)
        require(_protected(result) == before and all(sha(path) == expected for path, expected in protected_files.items()), "Diagnostic unexpectedly modified original output")
        review["extra_review_ms"] = (time.perf_counter() - started) * 1000
        folder = Path(public["event_dir"])
        jp, hp = folder / "willow6_review.json", folder / "willow6_review.html"
        try:
            jp.write_text(json.dumps(review, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            cards = []
            for row in rows:
                d = row.get("diagnostic") or {}
                label = d.get("common_name") or d.get("scientific_name") or "OTHER / 未运行"
                cells = (row["bird_id"], row["original_display_name"], label, row["reason"])
                cards.append("<tr>" + "".join("<td>" + html.escape(str(c)) + "</td>" for c in cells) + "</tr>")
            hp.write_text('<!doctype html><meta charset="utf-8"><h1>逐鸟原判与六种柳莺独立诊断</h1><p>诊断不是最终种名或建议；OTHER不删框；条件分数不是1343种置信度。</p><table border="1">' + "".join(cards) + "</table>", encoding="utf-8")
        except Exception as error:
            review["export_error"] = str(error)
        require(all(sha(path) == expected for path, expected in protected_files.items()), "Sidecar export changed original files")
        public["similar_species_review"], public["review_json"], public["review_html"] = review, str(jp) if jp.is_file() else None, str(hp) if hp.is_file() else None
        return public


ReviewBackend = Willow6Backend
