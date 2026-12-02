"""CPU classification heads on unchanged BioCLIP features; no visual encoders.

Class IDs are global IDs, never local output-column numbers. All normalization
statistics are fitted only from the explicitly supplied training rows/weights.
"""
from pathlib import Path
import json
import numpy as np
from scipy.special import softmax


KINDS = ("dual", "bio2", "bio25")


def _features(features, kind):
    if kind not in KINDS:
        raise ValueError(f"Unsupported head kind: {kind}")
    names = ("bio2", "bio25") if kind == "dual" else (kind,)
    parts = []
    for name in names:
        x = np.asarray(features[name], dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError(f"{name} features must be a finite 2D array")
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norm <= 1e-9):
            raise ValueError(f"{name} has a zero feature vector")
        parts.append(x / norm)
    if len({len(x) for x in parts}) != 1:
        raise ValueError("BioCLIP feature row counts differ")
    return np.concatenate(parts, axis=1) / np.sqrt(len(parts))


class FrozenFeatureHead:
    def __init__(self, coef, intercept, mean, scale, classes, kind, metadata=None):
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = np.asarray(intercept, dtype=np.float64)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        self.classes = np.asarray(classes, dtype=np.int64)
        self.kind = str(kind)
        self.metadata = dict(metadata or {})
        if self.kind not in KINDS or self.mean.ndim != 1:
            raise ValueError("Invalid head kind or normalization dimensions")
        if self.classes.ndim != 1 or len(self.classes) < 2 or len(set(self.classes)) != len(self.classes):
            raise ValueError("Classes must be at least two distinct global IDs")
        if self.coef.shape != (len(self.classes), len(self.mean)):
            raise ValueError("Classification coefficient dimensions do not match")
        if self.intercept.shape != (len(self.classes),) or self.scale.shape != self.mean.shape:
            raise ValueError("Intercept/scale dimensions do not match")
        if any(not np.isfinite(a).all() for a in (self.coef, self.intercept, self.mean, self.scale)) or np.any(self.scale <= 0):
            raise ValueError("Head parameters must be finite; scales must be positive")

    @classmethod
    def fit(cls, features, truth, weights, C=0.1, kind="dual"):
        from sklearn.linear_model import LogisticRegression
        x = _features(features, kind)
        y = np.asarray(truth)
        w = np.asarray(weights, dtype=np.float64)
        if y.shape != (len(x),) or w.shape != y.shape or len(x) == 0:
            raise ValueError("Training labels/weights do not match feature rows")
        if not np.issubdtype(y.dtype, np.integer) or len(np.unique(y)) < 2:
            raise ValueError("Training labels must be integer global IDs with at least two classes")
        if not np.isfinite(w).all() or np.any(w <= 0) or not np.isfinite(C) or C <= 0:
            raise ValueError("Training weights and C must be finite and positive")
        mean = np.average(x, axis=0, weights=w)
        scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w))
        scale = np.maximum(scale, 1e-6)
        fitted = LogisticRegression(C=C, solver="lbfgs", max_iter=700, tol=1e-5).fit(
            (x - mean) / scale, y, sample_weight=w
        )
        if fitted.n_iter_.max() >= 700:
            raise RuntimeError("Classification head did not converge")
        coef, intercept = fitted.coef_, fitted.intercept_
        # sklearn's binary output is one log-odds row, unlike multinomial output.
        if len(fitted.classes_) == 2 and len(coef) == 1:
            coef = np.concatenate([np.zeros_like(coef), coef], axis=0)
            intercept = np.concatenate([np.zeros_like(intercept), intercept])
        metadata = {"C": float(C), "kind": kind, "n_iter": fitted.n_iter_.tolist(),
                    "converged": True, "training_rows": len(x),
                    "normalization_fit_split": "train", "visual_backbones_trained": False}
        return cls(coef, intercept, mean, scale, fitted.classes_, kind, metadata)

    def probabilities(self, features):
        return self._probabilities(_features(features, self.kind))

    def _probabilities(self, x):
        """Score validated, normalized features without normalizing them again."""
        if x.shape[1] != len(self.mean):
            raise ValueError("Inference feature dimensions do not match trained head")
        scaled = x - self.mean
        scaled /= self.scale
        return softmax(scaled @ self.coef.T + self.intercept, axis=1)

    def _arrays(self, prefix=""):
        arrays = {prefix + k: getattr(self, k) for k in ("coef", "intercept", "mean", "scale", "classes")}
        arrays[prefix + "kind"] = np.array(self.kind)
        arrays[prefix + "metadata"] = np.array(json.dumps(self.metadata, ensure_ascii=False, allow_nan=False))
        return arrays

    @classmethod
    def _from_arrays(cls, z, prefix=""):
        return cls(*(z[prefix + k].copy() for k in ("coef", "intercept", "mean", "scale", "classes")),
                   str(z[prefix + "kind"].item()), json.loads(z[prefix + "metadata"].item()))

    def save(self, path):
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, **self._arrays())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls._from_arrays(z)


class ConsensusHead:
    def __init__(self, heads):
        if set(heads) != set(KINDS):
            raise ValueError("Consensus requires dual, bio2, and bio25 heads")
        self.heads = dict(heads)
        self.classes = self.heads["dual"].classes.copy()
        for name, head in self.heads.items():
            if head.kind != name or not np.array_equal(head.classes, self.classes):
                raise ValueError("All heads must share the same ordered global class IDs")

    @classmethod
    def fit(cls, features, truth, weights, C=0.1):
        return cls({kind: FrozenFeatureHead.fit(features, truth, weights, C=C, kind=kind) for kind in KINDS})

    def probabilities(self, features):
        # Each single branch is also used by the dual head. Reuse its exact
        # float64 normalization within this call; mutable inputs are never cached.
        parts = {kind: _features(features, kind) for kind in ("bio2", "bio25")}
        if len(parts["bio2"]) != len(parts["bio25"]):
            raise ValueError("BioCLIP feature row counts differ")
        parts["dual"] = np.concatenate((parts["bio2"], parts["bio25"]), axis=1) / np.sqrt(2)
        return {kind: self.heads[kind]._probabilities(parts[kind]) for kind in KINDS}

    def save(self, path):
        arrays = {"format_version": np.array(1, dtype=np.int64)}
        for kind in KINDS:
            arrays.update(self.heads[kind]._arrays(kind + "_"))
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            if int(z["format_version"].item()) != 1:
                raise ValueError("Unsupported consensus head format")
            return cls({kind: FrozenFeatureHead._from_arrays(z, kind + "_") for kind in KINDS})


def apply_consensus(main, heads, classes, target_ids, rule):
    """Apply one frozen rule; return full-vocabulary probabilities and gate mask.

    Required rule fields: confidence, protect_confidence, protect_margin.
    Other fixed conditions: all heads agree; candidate in original top-5; both
    single heads >= .9; dual margin >= .5; proposal weight = .65. Original
    confidence OR original margin protects every class, including target classes.
    """
    p = np.asarray(main, dtype=np.float64)
    ids = np.asarray(classes, dtype=np.int64)
    if p.ndim != 2 or p.shape[1] < 2 or ids.ndim != 1 or len(ids) < 2:
        raise ValueError("Expected 2D vocabulary probabilities and class IDs")
    if len(set(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= p.shape[1]):
        raise ValueError("Head classes must be unique valid global IDs")
    if set(heads) != set(KINDS):
        raise ValueError("Missing classification head probabilities")
    probabilities = {name: np.asarray(heads[name], dtype=np.float64) for name in KINDS}
    if any(q.shape != (len(p), len(ids)) for q in probabilities.values()):
        raise ValueError("Classification probability rows/columns do not match")
    for q in (p, *probabilities.values()):
        if not np.isfinite(q).all() or np.any(q < 0) or not np.allclose(q.sum(axis=1), 1, rtol=1e-6, atol=1e-8):
            raise ValueError("Inputs must be finite normalized probabilities")
    threshold, protect_p, protect_margin = (float(rule[k]) for k in
                                          ("confidence", "protect_confidence", "protect_margin"))
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in (threshold, protect_p, protect_margin)):
        raise ValueError("Rule thresholds must be between zero and one")
    dual = probabilities["dual"]
    proposed_col = dual.argmax(axis=1)
    candidate = ids[proposed_col]
    top = np.argsort(-p, axis=1, kind="stable")[:, :5]
    original_top = np.take_along_axis(p, top[:, :2], axis=1)
    dual_top = np.partition(dual, -2, axis=1)[:, -2:]
    protected = (original_top[:, 0] >= protect_p) | (
        original_top[:, 0] - original_top[:, 1] >= protect_margin)
    gate = np.isin(candidate, target_ids) & np.any(top == candidate[:, None], axis=1)
    gate &= dual.max(axis=1) >= threshold
    gate &= dual_top[:, -1] - dual_top[:, -2] >= .5
    for name in ("bio2", "bio25"):
        single = probabilities[name]
        gate &= (single.argmax(axis=1) == proposed_col) & (single.max(axis=1) >= .9)
    gate &= ~protected
    out = p.copy()
    if gate.any():
        # Only approved rows need a full-vocabulary proposal. Keep the frozen
        # arithmetic order and the original rows for every other bird.
        full = np.zeros((int(gate.sum()), p.shape[1]), dtype=p.dtype)
        full[:, ids] = dual[gate]
        out[gate] = .35 * p[gate] + .65 * full
    return out, gate
