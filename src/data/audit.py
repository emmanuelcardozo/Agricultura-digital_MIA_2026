"""Audit the verified local SNTP layout; never derive mass labels from masks."""
import collections
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.common import data_path, save_json, sha256


def weight_percentage(value, units):
    value = float(value)
    if units not in {"fraction", "percent"}:
        raise ValueError("Las unidades deben verificarse: fraction o percent")
    limit = 1 if units == "fraction" else 100
    if not np.isfinite(value) or not 0 <= value <= limit:
        raise ValueError("Etiqueta gravimétrica fuera del rango declarado")
    return value * (100 if units == "fraction" else 1)


def decode_mask(rgb, classes):
    out = np.full(rgb.shape[:2], 255, dtype=np.int64)
    for c in classes:
        out[np.all(rgb == c["color"], axis=-1)] = c["id"]
    if (out == 255).any():
        raise ValueError("Color desconocido en máscara; revisar class_mapping.json")
    return out


def audit(config, output):
    root, output = Path(config["data_root"]).resolve(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / n).exists() for n in ["dataset_manifest.csv", "dataset_audit.json"]):
        raise FileExistsError("La auditoría ya existe; utilizar otro output-dir")
    classes = config["classes"]
    if [c["id"] for c in classes] != list(range(len(classes))):
        raise ValueError("IDs de clases deben ser contiguos desde cero")
    rows, votes, errors = [], collections.defaultdict(collections.Counter), []
    hashes, pixel_hashes = collections.defaultdict(list), collections.defaultdict(list)
    pixels, formats, sizes = collections.Counter(), collections.Counter(), collections.Counter()
    import hashlib
    for p in sorted(data_path(root, config["images"]).glob("*.jpg")):
        sid = p.stem
        mask = data_path(root, config["masks"]) / f"{sid}.png"
        rate = data_path(root, config["rates"]) / f"{sid}.txt"
        ann = p.with_suffix(".json")
        reasons = []
        row = dict(sample_id=sid, group_id="", image_path=p.relative_to(root).as_posix(),
                   mask_path=mask.relative_to(root).as_posix(), impurity_weight_pct=None,
                   split="", valid=False, exclusion_reason="")
        try:
            with Image.open(p) as im:
                formats[im.format] += 1
                rgb = np.array(im.convert("RGB"))
                sizes[str(im.size)] += 1
            with Image.open(mask) as im:
                formats[im.format] += 1
                m = np.array(im.convert("RGB"))
            if rgb.shape != m.shape:
                raise ValueError("Dimensiones imagen-máscara distintas")
            decoded = decode_mask(m, classes)
            pixels.update(dict(zip(*[x.tolist() for x in np.unique(decoded, return_counts=True)])))
            d = json.loads(ann.read_text(encoding="utf-8"))
            if Path(d["imagePath"].replace("\\", "/")).name != p.name:
                raise ValueError("imagePath de anotación no coincide")
            if (d["imageHeight"], d["imageWidth"]) != rgb.shape[:2]:
                raise ValueError("Dimensiones JSON no coinciden")
            for s in d["shapes"]:
                if s["shape_type"] != "polygon":
                    raise ValueError("Anotación no poligonal")
                region = np.zeros(decoded.shape, np.uint8)
                cv2.fillPoly(region, [np.array(s["points"], np.int32)], 1)
                region = cv2.erode(region, np.ones((3, 3), np.uint8))
                colors, counts = np.unique(m[region.astype(bool)], axis=0, return_counts=True)
                for color, count in zip(colors, counts):
                    votes[s["label"]][tuple(map(int, color))] += int(count)
            row["impurity_weight_pct"] = weight_percentage(rate.read_text().strip(), config["rate_units"])
            digest = sha256(p)
            ph = hashlib.sha256(rgb.tobytes()).hexdigest()
            hashes[digest].append(sid)
            pixel_hashes[ph].append(sid)
            row["group_id"] = ph
            row["image_sha256"] = digest
        except (OSError, ValueError, KeyError, TypeError) as e:
            reasons.append(str(e))
            errors.append(dict(sample_id=sid, error=str(e)))
        row["valid"] = not reasons
        row["exclusion_reason"] = "; ".join(reasons)
        rows.append(row)
    expected = {r["sample_id"] for r in rows}
    orphans = {}
    for name, folder, suffix in [("masks", config["masks"], "*.png"),
                                  ("rates", config["rates"], "*.txt"),
                                  ("annotations", config["images"], "*.json")]:
        orphans[name] = sorted(p.stem for p in data_path(root, folder).glob(suffix) if p.stem not in expected)
    mapping_errors = []
    for c in classes:
        if c["role"] == "background":
            continue
        dominant = votes[c["name"]].most_common(1)
        if not dominant or list(dominant[0][0]) != c["color"]:
            mapping_errors.append(c["name"])
    if set(votes) - {c["name"] for c in classes}:
        mapping_errors.append("unknown_annotation_label")
    if mapping_errors:
        for row in rows:
            row.update(valid=False, exclusion_reason="Mapeo de clases no verificado")
    df = pd.DataFrame(rows, columns=list(rows[0]) if rows else ["sample_id", "group_id", "image_path", "mask_path", "impurity_weight_pct", "split", "valid", "exclusion_reason"])
    if config.get("groups_csv"):
        groups = pd.read_csv(config["groups_csv"], dtype=str)
        if groups.sample_id.duplicated().any() or set(groups.sample_id) != expected or groups.group_id.isna().any():
            raise ValueError("Tabla de grupos incompleta o ambigua")
        df["group_id"] = df.sample_id.map(groups.set_index("sample_id").group_id)
        for members in pixel_hashes.values():
            if df[df.sample_id.isin(members)].group_id.nunique() > 1:
                raise ValueError("Duplicados asignados a grupos distintos")
    # Conflicting targets for identical visual inputs cannot be used silently.
    for members in pixel_hashes.values():
        idx = df.sample_id.isin(members)
        if df.loc[idx, "impurity_weight_pct"].nunique() > 1:
            df.loc[idx, ["valid", "exclusion_reason"]] = [False, "Duplicados con etiquetas contradictorias"]
    vals = df.loc[df.valid, "impurity_weight_pct"].astype(float)
    report = dict(status="ready_for_preparation" if len(vals) else "blocked",
                  image_count=len(rows), valid_count=len(vals), formats=dict(formats), dimensions=dict(sizes),
                  original_partition="train only; original validation absent", rate_units=config["rate_units"],
                  rate_evidence=config.get("rate_evidence"), target_range_pct=[float(vals.min()), float(vals.max())] if len(vals) else None,
                  target_quantiles_pct={str(q): float(vals.quantile(q)) for q in [0, .25, .5, .75, 1]} if len(vals) else {},
                  histogram_pct=np.histogram(vals, bins=[0, .2, .8, 1.5, 5, 20, 50, 100])[0].tolist(),
                  histogram_edges_pct=[0, .2, .8, 1.5, 5, 20, 50, 100],
                  boundary_counts={f"{t}+/-{w}": int(((vals-t).abs() <= w).sum()) for t in [.2, .8, 1.5] for w in [.1, .2]},
                  duplicate_files=[v for v in hashes.values() if len(v)>1],
                  duplicate_pixels=[v for v in pixel_hashes.values() if len(v)>1],
                  errors=errors, orphans=orphans, mapping_errors=mapping_errors,
                  class_pixel_counts={str(k):v for k,v in pixels.items()},
                  class_color_votes={k: [{"rgb": list(c), "pixels": n} for c,n in v.most_common()] for k,v in votes.items()},
                  physical_independence="user_supplied_groups" if config.get("groups_csv") else "unverified: one decoded-image hash per group; related views may remain",
                  license="not found locally; Kaggle terms and dataset license require verification",
                  visible_label_leakage="contact sheet available for manual review; exhaustive OCR not performed",
                  missing_metadata=["raw masses", "physical sample IDs", "sessions", "lots", "dataset version/license"])
    df.to_csv(output / "dataset_manifest.csv", index=False)
    save_json(output / "dataset_audit.json", report)
    save_json(output / "class_mapping.json", {"classes": classes, "evidence": "Dominant eroded polygon interior color across all local annotations", "verified": not mapping_errors})
    lines = ["# Auditoría del dataset", "", f"Imágenes: {len(rows)}. Válidas: {len(vals)}.",
             f"Rango gravimétrico (%): {report['target_range_pct']}.",
             "", "Las tasas se convierten a porcentaje según rate_units explícito; no se infieren unidades por magnitud.",
             "Fuente gravimétrica: " + str(report['rate_evidence']),
             "", "Sólo está disponible train del dataset original (800 de 1000 imágenes publicadas).",
             "", "Limitaciones:", "", *[f"- {report[k]}" for k in ["physical_independence", "license", "visible_label_leakage"]],
             "- Sin masas individuales publicadas: la referencia es la tasa suministrada por los autores.",
             "- La validez comercial no puede establecerse sin suficientes muestras cercanas a los límites y datos locales.",
             "", "Detalle completo, duplicados, errores, distribución y ventanas: dataset_audit.json."]
    (output / "dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")
    # A small visual aid, explicitly not an automatic leakage certification.
    from PIL import ImageOps, ImageDraw
    sheet = Image.new("RGB", (800, 600), "white")
    for i, row in enumerate(rows[::max(1,len(rows)//12)][:12]):
        try:
            with Image.open(data_path(root, row["image_path"])) as im:
                sheet.paste(ImageOps.contain(im.convert("RGB"), (200,175)), ((i%4)*200,(i//4)*200))
            ImageDraw.Draw(sheet).text(((i%4)*200,(i//4)*200+180),row["sample_id"],fill="black")
        except OSError:
            pass
    sheet.save(output / "contact_sheet.jpg")
    return report
