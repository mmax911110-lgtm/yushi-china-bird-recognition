"""Display names only: never reorder classes or alter a prediction dictionary."""
from pathlib import Path
from functools import lru_cache
import hashlib
import json
import os
import re


SCIENTIFIC = re.compile(r"^[A-Z][a-z]+(?:[ -][a-z][a-z-]+){1,3}$")


class SpeciesNames:
    def __init__(self, package_root):
        path = Path(package_root) / 'configs/china_labels.json'
        raw = path.read_bytes()
        labels = json.loads(raw.decode('utf-8-sig'))
        self.labels_sha256 = hashlib.sha256(raw).hexdigest()
        self.labels = {row['scientific_name']: row for row in labels}
        if len(self.labels) != len(labels):
            raise ValueError('Duplicate scientific names in the model label registry')
        self.overrides = {}
        override_path = Path(__file__).with_name('species_name_overrides.json')
        if override_path.is_file():
            doc = json.loads(override_path.read_text(encoding='utf-8-sig'))
            if doc['schema'] != 'species-display-names-v1' or doc['labels_sha256'] != self.labels_sha256:
                raise ValueError('Display name audit belongs to a different model label registry')
            for scientific, row in doc['overrides'].items():
                original = self.labels.get(scientific)
                if original is None or original['taxon_id'] != row['taxon_id'] or not row['common_name'].strip():
                    raise ValueError('Display name is not bound to the original species: ' + scientific)
                self.overrides[scientific] = row

    def format(self, info):
        scientific = str(info.get('scientific_name') or info.get('name') or '').strip()
        original = self.labels.get(scientific)
        if original is not None:
            common = self.overrides.get(scientific, {}).get('common_name') or original.get('common_name') or ''
        else:
            common = info.get('common_name') or ''
        common = str(common).strip()
        if scientific and (original is not None or SCIENTIFIC.fullmatch(scientific)):
            text = f'{common}（{scientific}）' if common and common != scientific else scientific
            if self.overrides.get(scientific, {}).get('warning'):
                text += '〔分类待复核〕'
            return text
        return common or scientific or '鸟（学名未提供）'

    def note(self, info):
        scientific = str(info.get('scientific_name') or info.get('name') or '').strip()
        return self.overrides.get(scientific, {}).get('warning', '')


def format_species(info, catalog=None):
    if catalog is not None:
        return catalog.format(info)
    scientific = str(info.get('scientific_name') or info.get('name') or '').strip()
    common = str(info.get('common_name') or '').strip()
    if scientific and SCIENTIFIC.fullmatch(scientific):
        return f'{common}（{scientific}）' if common and common != scientific else scientific
    return common or scientific or '鸟（学名未提供）'


@lru_cache(maxsize=4)
def _annotation_font(path, size, signature):
    """Reuse only four faces; the file signature invalidates an updated font."""
    from PIL import ImageFont
    return ImageFont.truetype(path, size) if path else ImageFont.load_default()


def annotation_font_signature():
    path = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts/msyh.ttc'
    if not path.is_file():
        return None, None
    stat = path.stat()
    return str(path), (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _annotation_text(label, draw, font, limit):
    # Most camera labels fit. Keep Pillow's complete-string kerning; do not
    # replace it with an inaccurate sum of separately measured characters.
    if draw.textlength(label, font=font) <= limit:
        return label
    lines, current = [], ''
    for char in label:
        if current and draw.textlength(current + char, font=font) > limit:
            lines.append(current); current = char
        else:
            current += char
    lines.append(current)
    return '\n'.join(lines)


def annotate_species(image, boxes, catalog):
    """A presentation image; input pixels, boxes and scores remain unchanged."""
    from PIL import ImageDraw
    output = image.copy() if image.mode == 'RGB' else image.convert('RGB')
    draw = ImageDraw.Draw(output)
    size = max(14, min(30, min(image.size) // 30))
    path, font_signature = annotation_font_signature()
    font = _annotation_font(path, size, font_signature)
    limit = max(1, output.width - 12)
    for box in boxes:
        info = box['species_info']
        accepted = bool(info.get('accepted'))
        color = '#1A9D72' if accepted else '#D99100'
        prefix = '' if accepted else '候选：'
        label = f"{box.get('bird_id', '')} {prefix}{catalog.format(info)} {float(info.get('confidence', 0)):.1%}"
        text = _annotation_text(label, draw, font, limit)
        bounds = draw.multiline_textbbox((0, 0), text, font=font, spacing=2)
        width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        x1, y1, x2, y2 = box['xyxy']
        draw.rectangle((x1, y1, x2, y2), outline=color, width=max(2, min(image.size) // 250))
        tx = max(0, min(x1, output.width - width - 8))
        ty = max(0, min(y1 - height - 8, output.height - height - 8))
        draw.rectangle((tx, ty, tx + width + 8, ty + height + 8), fill=color)
        draw.multiline_text((tx + 4 - bounds[0], ty + 4 - bounds[1]), text, font=font, fill='white', spacing=2)
    return output
