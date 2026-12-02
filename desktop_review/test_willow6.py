"""CPU portable-package, exact linear math, toggle and immutable-export tests."""
import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
PACKAGE = Path(os.environ.get("BIRD_NVIDIA_PACKAGE", Path(sys.executable).resolve().parent.parent)).resolve()
OUTPUT = Path(os.environ.get("BIRD_REVIEW_OUTPUT", ROOT.parent / "outputs/desktop-review")).resolve() / "willow6-smoke"
ASSETS = PACKAGE / "review_assets/willow6_20261115"
PACKAGE_READY = (PACKAGE / "app/engine.py").is_file() and (ASSETS / "manifest.json").is_file()
w = None
if PACKAGE_READY:
    for path in (PACKAGE / "app", PACKAGE / "runtime/packages/primary", PACKAGE / "runtime/packages/base"):
        if str(path) not in sys.path:
            sys.path.append(str(path))
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "4"
    import numpy as np
    from PIL import Image, ImageDraw
    import desktop_review
    module_path = ROOT / "willow6.py"
    if not module_path.is_file():
        module_path = PACKAGE / "app/desktop_review/willow6.py"
    spec = importlib.util.spec_from_file_location("desktop_review.willow6", module_path)
    w = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = w
    spec.loader.exec_module(w)
    import engine


def temporary_case(prefix):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=OUTPUT)


def fixture_package(root):
    manifest = w.read(ASSETS / "manifest.json")
    files = set(manifest["core_sources_sha256"]) | {"configs/recognizer.json", "configs/china_labels.json",
        "models/bioclip2/open_clip_config.json", "models/bioclip25/open_clip_config.json",
        "app/desktop_review/__init__.py", "app/desktop_review/routing.py"}
    for relative in files:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PACKAGE / relative, target)
    target = root / "app/desktop_review/willow6.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(w.__file__), target)
    shutil.copytree(ASSETS, root / "review_assets/willow6_20261115")


class H:
    batch_size = 2
    def __init__(self):
        self.calls = 0
    def encode_images(self, images):
        self.calls += 1
        out = np.zeros((len(images), 1024), np.float32)
        for i, im in enumerate(images):
            out[i, im.getpixel((im.width // 2, im.height // 2))[0]] = 1.
        return out, 0.


class E:
    calibration = {"temperature": 1.}
    def predict_features(self, x):
        label = x.argmax(1)
        logits = np.full((len(x), 1343), -10., np.float32)
        logits[np.arange(len(x)), label] = 10.
        return {"logits": logits, "accepted": label == 70,
                "gate_score": .6 + len(x) * .001 + label * .000001}


class P:
    def probabilities(self, x, old, temps, variants):
        logits = np.full((len(x), 1343), -10., np.float64)
        logits[np.arange(len(x)), np.where(x.argmax(1) == 10, 70, 126)] = 10.
        return {"blend50_N_ridge": .5 * old + .5 * w.softmax(logits)}


class OriginalSynthetic:
    def __init__(self, root, device="cuda", mode="selected", progress=None):
        self.root, self.device, self.mode = Path(root).resolve(), device, mode
        self.numeric_mode = "bf16" if device == "cuda" else "fp32"
        self.config, self.labels = w.read(self.root / "configs/recognizer.json"), w.read(self.root / "configs/china_labels.json")
        self.base = types.SimpleNamespace(species=E(), encoder=types.SimpleNamespace(batch_size=4))
        self.p_encoder, self.heads = H(), P()
    def _apply_selected(self, original, result):
        if not result["boxes"]:
            return False, 0., 0.
        indices = [b["species_info"]["feature_index"] for b in result["boxes"]]
        complete = self.base.species.predict_features(original["_base_features"])
        selected = self.base.species.predict_features(original["_base_features"][indices])
        old = w.softmax(selected["logits"].astype(np.float64))
        if self.mode == "selected":
            h = self.p_encoder.encode_images([original["_crops"][i] for i in indices])[0]
            old = self.heads.probabilities(h, old, {}, ("blend50_N_ridge",))["blend50_N_ridge"]
        for i, box in enumerate(result["boxes"]):
            order = np.argsort(-old[i], kind="stable")[:5]
            label = self.labels[int(order[0])]
            accepted = bool(complete["accepted"][indices[i]])
            box["species_info"].update(name=label["scientific_name"], common_name=label["common_name"],
                display_name=label["common_name"] if accepted else "鸟（种类不确定）", confidence=float(old[i, order[0]]),
                accepted=accepted, frozen_bio_accepted=accepted, birdness_score=float(complete["gate_score"][indices[i]]),
                top5=[{"name": self.labels[int(j)]["scientific_name"], "confidence": float(old[i, j])} for j in order])
        return self.mode == "selected", 0., 0.
    def predict(self, image, detection_mode="normal", **kwargs):
        specs = [(4, 3, [10, 10, 40, 35], 70)]
        if detection_mode == "tiled":
            specs += [(3, 1, [65, 15, 95, 40], 126), (2, None, None, None)]
        result, matrices = {"boxes": [], "_crops": [], "detection_mode": detection_mode, "synthetic_only": True}, []
        for count, index, xyxy, label in specs:
            crops = [Image.new("RGB", (8, 8), (5, 6, 7)) for _ in range(count)]
            x = np.zeros((count, 768), np.float32)
            x[:, 0] = 1.
            boxes = []
            if index is not None:
                crops[index] = engine.square_context(image, xyxy)
                x[index] = 0.
                x[index, label] = 1.
                boxes = [{"xyxy": xyxy, "confidence": .8, "species_info": {"feature_index": index}}]
            original = {"boxes": boxes, "_crops": crops, "_base_features": x}
            selected = deepcopy(original)
            self._apply_selected(original, selected)
            for box in selected["boxes"]:
                box["species_info"]["feature_index"] += len(result["_crops"])
                result["boxes"].append(box)
            result["_crops"].extend(crops)
            matrices.append(x)
        result["_base_features"] = np.concatenate(matrices)
        return result
    def close(self):
        pass


@unittest.skipUnless(PACKAGE_READY, "Set BIRD_NVIDIA_PACKAGE to the offline NVIDIA package with willow6 assets")
class PortableSmoke(unittest.TestCase):
    def test_relocated_package_numpy_math_and_no_training_dependency(self):
        with temporary_case("portable_willow6_") as temporary:
            root = Path(temporary)
            self.assertTrue(root.resolve().is_relative_to(OUTPUT))
            a, b = root / "initial", root / "different_location"
            fixture_package(a)
            shutil.copytree(a, b)
            head = w.Willow6Head(b)
            rng = np.random.default_rng(61511)
            features = {"bio2": rng.normal(size=(3, 768)).astype(np.float32) * 7,
                        "bio25": rng.normal(size=(3, 1024)).astype(np.float32) / 3}
            actual = head.predict(features)
            for i in range(3):
                row = np.concatenate([features[p][i].astype(np.float64) / np.linalg.norm(features[p][i].astype(np.float64)) for p in ("bio2", "bio25")]) / np.sqrt(2.)
                logits = head.coef @ ((row - head.mean) / head.scale) + head.intercept
                raw = np.exp(logits - logits.max()); raw /= raw.sum()
                target = raw[head.columns]
                full = np.r_[max(0., 1-target.sum()), target]; full /= full.sum()
                np.testing.assert_allclose(actual["full7_probabilities"][i], full, rtol=1e-10, atol=1e-12)
            # Separate interpreter imports the relocated application only.
            code = r'''import sys,os,json
from pathlib import Path
root=Path(sys.argv[1]);runtime=Path(sys.executable).parent;old_app=Path(sys.argv[2]);source_dir=Path(sys.argv[3])
sys.path[:0]=[str(root/'app'),str(runtime/'packages/primary'),str(runtime/'packages/base')]
def audit(event,args):
 if event=='open' and args and isinstance(args[0],str):
  p=Path(args[0]).resolve()
  if p.is_relative_to(old_app) or p.is_relative_to(source_dir):raise RuntimeError('External application/source dependency: '+str(p))
sys.addaudithook(audit)
from desktop_review.willow6 import Willow6Head
import numpy as np
h=Willow6Head(root);p=h.predict({'bio2':np.eye(1,768,dtype=np.float32),'bio25':np.eye(1,1024,dtype=np.float32)})
assert 'torch' not in sys.modules and p['full7_probabilities'].shape==(1,7)
print(json.dumps({'portable':True,'head':h.binding['head_sha256'],'torch':False}))'''
            child = subprocess.run([sys.executable, "-X", "utf8", "-B", "-I", "-S", "-c", code, str(b), str(PACKAGE / "app"), str(ROOT)],
                                   text=True, encoding="utf-8", capture_output=True, check=False)
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            self.assertTrue(json.loads(child.stdout)["portable"])

    def test_on_off_multibird_mapping_gate_context_and_baseline(self):
        with temporary_case("portable_willow6_frame_") as temporary:
            root = Path(temporary); self.assertTrue(root.resolve().is_relative_to(OUTPUT))
            fixture_package(root / "package")
            package = root / "package"
            image = Image.new("RGB", (110, 65), "white")
            draw = ImageDraw.Draw(image); draw.rectangle((10,10,40,35),fill=(10,40,60)); draw.rectangle((65,15,95,40),fill=(200,40,60))
            source = root / "synthetic.png"; image.save(source)
            backend = w.ReviewBackend(package, root / "nonexistent_research", root / "out")
            with patch.object(engine, "BirdRecognizer", OriginalSynthetic):
                rec = backend.factory(package, "cuda", "selected")
            baseline = None
            for enabled in (False, True, False):
                backend.set_enabled(enabled)
                result = rec.predict(image, detection_mode="tiled")
                if enabled:
                    self.assertEqual(sorted(result["_review_bio25"]), [3,5])
                else:
                    self.assertNotIn("_review_bio25", result)
                calls = rec.p_encoder.calls
                backend.set_enabled(not enabled)  # Saving must use this frame's predict-time snapshot.
                if enabled:
                    public = backend.save(image, result, source, root / "out")
                else:
                    with patch.object(w.Willow6Head, "__init__", side_effect=AssertionError("Off loaded head")):
                        public = backend.save(image, result, source, root / "out")
                self.assertEqual(rec.p_encoder.calls, calls)
                stable = [{k:b.get(k)for k in ("xyxy","confidence","species_info","crop_sha256")}for b in public["boxes"]]
                baseline = stable if baseline is None else baseline
                self.assertEqual(stable, baseline)
                review = public["similar_species_review"]
                self.assertEqual(review["status"], "reviewed" if enabled else "disabled", review)
                self.assertEqual([r["feature_index"]for r in review["rows"]], [3,5])
                self.assertEqual(w.sha(public["result_json"]), review["original_result_sha256"])
                self.assertTrue(all(r["proposal_global_id"]==-1 and not r["applied_to_original"]for r in review["rows"]))
                if enabled:
                    self.assertEqual(review["main_parity"]["maximum_absolute_gate_error"], 0.)
                    self.assertTrue(review["main_parity"]["acceptance_gate_replayed_on_full_candidates"])
                self.assertTrue(public["review_json"] and public["review_html"])
            for device, mode in (("cpu","selected"),("cuda","baseline")):
                backend = w.ReviewBackend(package, None, root / "out"); backend.set_enabled(True)
                with patch.object(engine, "BirdRecognizer", OriginalSynthetic):rec=backend.factory(package,device,mode)
                result=rec.predict(image)
                with patch.object(w.Willow6Head,"__init__",side_effect=AssertionError("Unsupported mode loaded head")):
                    public=backend.save(image,result,source,root/"out")
                self.assertEqual(public["similar_species_review"]["status"],"not_supported")

    def test_missing_and_tampered_head_keep_original_result(self):
        with temporary_case("portable_willow6_bad_") as temporary:
            root=Path(temporary);self.assertTrue(root.resolve().is_relative_to(OUTPUT))
            source=root/"synthetic.png";image=Image.new("RGB",(110,65),(10,40,60));image.save(source)
            for case in ("missing","tampered"):
                package=root/case;fixture_package(package)
                path=package/"review_assets/willow6_20261115/head.npz"
                self.assertTrue(path.resolve().is_relative_to(root))
                if case=="missing":path.unlink()
                else:
                    with path.open("ab")as stream:stream.write(b"invalid_checksum")
                backend=w.ReviewBackend(package,None,root/"out");backend.set_enabled(True)
                with patch.object(engine,"BirdRecognizer",OriginalSynthetic):rec=backend.factory(package,"cuda","selected")
                result=rec.predict(image);before=w.digest(result["boxes"])
                public=backend.save(image,result,source,root/"out")
                review=public["similar_species_review"]
                self.assertEqual(review["status"],"unavailable")
                self.assertEqual(len(public["boxes"]),1)
                self.assertEqual(w.digest(result["boxes"]),before)
                self.assertEqual(w.sha(public["result_json"]),review["original_result_sha256"])
                self.assertIsNone(review["rows"][0]["diagnostic"])


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PortableSmoke))
    report={"passed":result.wasSuccessful(),"tests":result.testsRun,"synthetic_main_engine":True,
        "actual_frozen_linear_head_CPU":True,"production_features_or_scores_read":False,"torch_imported":"torch"in sys.modules,"CUDA_run":False,
        "frame_toggle_snapshot_checked":True,"module_sha256":w.sha(w.__file__) if w else None,
        "manifest_sha256":w.sha(ASSETS/"manifest.json") if w else None,"test_source_sha256":w.sha(__file__)}
    (OUTPUT/"willow6_cpu_smoke.json").write_bytes(json.dumps(report,ensure_ascii=False,indent=2).encode("utf-8"))
    print(json.dumps(report))
    assert "torch" not in sys.modules
    raise SystemExit(0 if result.wasSuccessful() else 1)
