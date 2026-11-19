"""Gated expanded species layer; preserve original detection and audit output."""
from copy import deepcopy
from pathlib import Path
import json
import time
import numpy as np
from .backend import CaptureMixin
from .willow6 import Willow6Backend, rebuild_main, read, sha, require, package_path
from .consensus_model import ConsensusHead, apply_consensus

ASSET_FOLDER = 'review_assets/china_species_20261117'

def default_enabled(package_root):
    try:
        m = read(Path(package_root) / ASSET_FOLDER / 'manifest.json')
        return (m['schema'] == 'china-species-expansion-v1' and m['kind'] == 'consensus'
                and m['default_enabled'] is True and m['deployment_passed'] is True
                and m['validation_approved'] is True and m['selection_frozen_before_test'] is True)
    except (OSError, ValueError, KeyError, TypeError):
        return False

class ExpansionHead:
    def __init__(self, package_root, asset_root=None):
        self.root = Path(package_root).resolve()
        self.assets = Path(asset_root or self.root / ASSET_FOLDER).resolve()
        self.manifest_path = self.assets / 'manifest.json'
        self.manifest = m = read(self.manifest_path)
        self.manifest_sha = sha(self.manifest_path)
        require(m['schema'] == 'china-species-expansion-v1' and m['selection_frozen_before_test'], 'Expansion manifest is not frozen')
        require(m['kind'] == 'consensus' and m['head']['path'] == 'head.npz', 'Unsupported expansion head')
        require(not m.get('fulvetta_fallback'), 'An unprotected fallback cannot bypass the consensus gate')
        self.head_path = self.assets / 'head.npz'
        self.verify_files()
        self.head = ConsensusHead.load(self.head_path)
        for kind, dimension in {'dual': 1792, 'bio2': 768, 'bio25': 1024}.items():
            head = self.head.heads[kind]
            require(head.coef.shape == (len(self.head.classes), dimension), 'Expanded ' + kind + ' dimensions differ')
        require(np.all((self.head.classes >= 0) & (self.head.classes < 1343)), 'Expanded class IDs are outside original vocabulary')
        self.binding = {'manifest_sha256': self.manifest_sha, 'head_sha256': m['head']['sha256'], 'kind': m['kind'], 'rule': m['rule']}
        self.binding['consensus_module_sha256'] = m['consensus_module_sha256']

    def verify_files(self):
        m = self.manifest
        require(sha(self.manifest_path) == self.manifest_sha and sha(self.head_path) == m['head']['sha256'], 'Expanded model changed')
        require(sha(Path(__file__)) == m['runtime_module_sha256'], 'Expanded runtime changed')
        require(sha(Path(__file__).with_name('consensus_model.py')) == m['consensus_module_sha256'], 'Expanded consensus math changed')
        for relative, expected in m['original_files_sha256'].items():
            require(sha(package_path(self.root, relative)) == expected, 'Original configuration/code changed: ' + relative)
        require(read(self.root / 'configs/recognizer.json')['asset_hashes'] == m['original_asset_hashes'], 'Original model asset binding changed')
        labels = read(self.root / 'configs/china_labels.json')
        require(len(labels) == 1343 and all(labels[int(k)]['scientific_name'] == name for k, name in m['target_species'].items()), 'Expanded class indices differ')

    def verify_runtime(self, engine):
        self.verify_files()
        require(engine.root.resolve() == self.root and engine.mode == 'selected' and engine.device == 'cuda' and engine.numeric_mode == 'bf16', '扩充层目前只验证了原双路 NVIDIA BF16 模式')
        require(engine.base.encoder.batch_size == 4 and engine.p_encoder is not None and engine.p_encoder.batch_size == 2, 'Original encoder batch contract changed')

    def predict(self, features, main, engine):
        m = self.manifest
        require(m['validation_approved'], 'Validation did not approve automatic species changes')
        return apply_consensus(main, self.head.probabilities(features), self.head.classes, m['targets'], m['rule'])

def expanded_boxes(boxes, probabilities, gate, labels):
    """Only species fields may change; one probability row per unique bird crop."""
    require(len(boxes) == len(probabilities) == len(gate), 'Species rows do not match bird boxes')
    require(probabilities.shape == (len(boxes), len(labels)) and np.isfinite(probabilities).all() and np.allclose(probabilities.sum(1), 1.), 'Invalid expanded probabilities')
    indices = [b['species_info']['feature_index'] for b in boxes]
    require(len(indices) == len(set(indices)), 'Duplicate bird feature index')
    result, audit = deepcopy(boxes), []
    for i, (old, box) in enumerate(zip(boxes, result)):
        original = deepcopy(old['species_info'])
        box['original_species_info'] = original
        applied = bool(gate[i])
        if applied:
            order = np.argsort(-probabilities[i], kind='stable')[:5]
            label = labels[int(order[0])]
            info = box['species_info']
            name = label.get('common_name') or label['scientific_name']
            info.update(name=label['scientific_name'], scientific_name=label['scientific_name'], common_name=name,
                display_name=name if original['accepted'] else '鸟（种类不确定）', confidence=float(probabilities[i, order[0]]),
                classifier='china_species_consensus_20261117', confidence_is_validation_temperature_scaled=False,
                confidence_scope='gated species score; not calibrated certainty',
                top5=[{'name': labels[int(j)]['scientific_name'], 'common_name': labels[int(j)].get('common_name'), 'confidence': float(probabilities[i, j])} for j in order])
        require({k: v for k, v in old.items() if k != 'species_info'} == {k: v for k, v in box.items() if k not in ('species_info','original_species_info')}, 'Expanded layer changed a detection/crop field')
        require(all(box['species_info'].get(k) == original.get(k) for k in ('accepted','frozen_bio_accepted','birdness_score','feature_index')), 'Expanded layer changed bird acceptance')
        audit.append({'bird_id': box['bird_id'], 'feature_index': original['feature_index'], 'xyxy': box['xyxy'],
            'crop_sha256': box['crop_sha256'], 'applied': applied, 'changed_species': box['species_info']['name'] != original['name'],
            'before': original['name'], 'after': box['species_info']['name'], 'after_common_name': box['species_info'].get('common_name')})
    return result, audit

class ExpansionBackend(Willow6Backend):
    def __init__(self, package_root, research_root=None, output_root=None, *, asset_root=None):
        super().__init__(package_root, research_root, output_root)
        self.expansion_enabled = default_enabled(package_root)
        self.expansion_head = None
        self.asset_root = asset_root

    def set_expansion_enabled(self, enabled):
        self.expansion_enabled = bool(enabled)

    def factory(self, root, device='auto', mode='selected', progress=None):
        from engine import BirdRecognizer
        backend = self
        class Recognizer(CaptureMixin, BirdRecognizer):
            def _apply_selected(self, original, result):
                if getattr(self, '_expansion_capture', False):
                    return CaptureMixin._apply_selected(self, original, result)
                return BirdRecognizer._apply_selected(self, original, result)
            def predict(self, image, detection_mode='normal', **kwargs):
                expansion, willow = bool(backend.expansion_enabled), bool(backend.enabled)
                self._expansion_capture = (expansion or willow) and self.mode == 'selected' and self.device == 'cuda' and self.numeric_mode == 'bf16'
                if self._expansion_capture:
                    result = CaptureMixin.predict(self, image, detection_mode=detection_mode, **kwargs)
                else:
                    self._review_blocks = []
                    result = BirdRecognizer.predict(self, image, detection_mode=detection_mode, **kwargs)
                result['_willow6_review_enabled'] = willow
                result['_species_expansion_enabled'] = expansion
                return result
        self.engine = Recognizer(root, device=device, mode=mode, progress=progress)
        return self.engine

    def save(self, image, result, source, output_root):
        # Existing result.json, annotated.png and six-willow diagnostic stay intact.
        public = super().save(image, result, source, output_root)
        enabled = bool(result.get('_species_expansion_enabled', self.expansion_enabled))
        status = {'enabled': enabled, 'status': 'disabled', 'rows': [], 'message': '中国相似鸟种扩充已关闭，使用原双路识别。', 'additional_visual_forwards': 0}
        original_json, original_annotation = public['result_json'], public['annotated_path']
        originals = {p: sha(p) for p in (original_json, original_annotation)}
        begin = time.perf_counter()
        try:
            if enabled:
                require(self.engine is not None, 'No original recognizer')
                if self.engine.mode != 'selected' or self.engine.device != 'cuda' or self.engine.numeric_mode != 'bf16':
                    status.update(status='not_supported', message='扩充层仅验证了 NVIDIA 高精度融合模式；本次保留原识别。')
                elif not public['boxes']:
                    status.update(status='no_birds', message='没有最终鸟框可供分类；扩充层不增加或删除鸟框。')
                else:
                    if self.expansion_head is None:
                        self.expansion_head = ExpansionHead(self.package_root, self.asset_root)
                    self.expansion_head.verify_runtime(self.engine)
                    main, features, proof = rebuild_main(result, self.engine)
                    probability, gate = self.expansion_head.predict(features, main, self.engine)
                    boxes, rows = expanded_boxes(public['boxes'], probability, gate, self.labels)
                    folder = Path(public['event_dir'])
                    from engine import annotate
                    annotated = folder / 'expanded_annotated.png'
                    annotate(image, boxes).save(annotated)
                    public.update(boxes=boxes, annotated_path=str(annotated))
                    status.update(status='completed', rows=rows, main_parity=proof, binding=self.expansion_head.binding,
                        changed_species=sum(r['changed_species'] for r in rows), message='中国相似鸟种扩充已完成；每只鸟独立处理，原判另存。')
                    status['experimental'] = not self.expansion_head.manifest['deployment_passed']
                    if status['experimental']:
                        status['message'] = '实验扩充结果：新图防退化检查未全部通过，可能改错；原判另存，关闭开关可对照原版。'
        except Exception as error:
            status.update(status='unavailable', message='扩充层不可用，本次保留原识别。', error=str(error))
        require(all(sha(p) == expected for p, expected in originals.items()), 'Expanded export changed original audit files')
        status['extra_ms'] = (time.perf_counter() - begin) * 1000
        public.update(species_expansion=status, original_result_json=original_json, original_annotated_path=original_annotation)
        final = Path(public['event_dir']) / 'expanded_result.json'
        public['result_json'] = str(final)
        final.write_text(json.dumps(public, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        return public
