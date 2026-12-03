"""Preflight and restart checks for notebook 02. Imports only the standard library."""
import hashlib
import json
from pathlib import Path
import zipfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_inputs(repo, experiment):
    repo, experiment = Path(repo), Path(experiment)
    required = [repo / "scripts/extract_features.py", repo / "scripts/train_xgboost.py",
                repo / "scripts/export_artifacts.py", repo / "configs/xgboost.yaml",
                repo / "configs/evaluation.yaml"]
    required += [repo / "data/manifests" / name for name in [
        "dataset_manifest.csv", "fold_manifest.csv", "split_lock.json", "dataset_audit.json", "class_mapping.json"]]
    required += [experiment / "unet" / name for name in [
        "best_model.pt", "model_config.yaml", "preprocessing_config.json", "class_mapping.json",
        "training_metadata.json", "training_history.csv"]]
    required += [experiment / "oof" / name for name in ["oof_features.parquet", "oof_provenance.json"]]
    required += [experiment / "oof" / f"fold_{fold}_features.provenance.json" for fold in range(3)]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Faltan archivos del proyecto o del notebook 01:\n" + "\n".join(missing))
    manifest = repo / "data/manifests/dataset_manifest.csv"
    folds = repo / "data/manifests/fold_manifest.csv"
    lock = read_json(manifest.parent / "split_lock.json")
    mh = digest(manifest)
    if mh != lock["manifest_sha256"] or digest(folds) != lock["fold_manifest_sha256"]:
        raise ValueError("Las particiones congeladas fueron modificadas")
    unet = read_json(experiment / "unet/training_metadata.json")
    oof = read_json(experiment / "oof/oof_provenance.json")
    if unet.get("fixed_epochs") is not None or unet.get("manifest_sha256") != mh:
        raise ValueError("U-Net final incompatible: debe entrenarse con training y seleccionar con validation")
    if oof.get("source") != "three_grouped_out_of_fold_models" or oof.get("manifest_sha256") != mh:
        raise ValueError("OOF incompleto o perteneciente a otro manifiesto")
    if oof.get("features_sha256") != digest(experiment / "oof/oof_features.parquet"):
        raise ValueError("Las características OOF fueron modificadas o están dañadas")
    print("Verificados: U-Net final, OOF de tres folds y particiones congeladas.", flush=True)
    return mh


def validation_cache(path, manifest, unet):
    """False for no cache; fail explicitly for partial or stale results."""
    path, manifest, unet = map(Path, (path, manifest, unet))
    provenance = path.with_suffix(".provenance.json")
    if not path.exists() and not provenance.exists():
        return False
    if not path.is_file() or not provenance.is_file():
        raise RuntimeError("Extracción validation incompleta. Conservar archivos y usar otro VALIDATION_DIR.")
    meta = read_json(provenance)
    expected = dict(source="predicted_masks_only", split="validation", manifest_sha256=digest(manifest),
                    model_sha256=digest(unet / "best_model.pt"), features_sha256=digest(path))
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("La caché validation no corresponde al modelo/manifiesto actual. Usar otro VALIDATION_DIR.")
    print("Se reutilizan características validation verificadas.", flush=True)
    return True


XGB_FILES = ["xgboost_model.json", "xgboost_config.yaml", "feature_schema.json",
             "feature_importance.csv", "feature_importance.png", "training_history.csv",
             "training_metadata.json", "search_history.csv"]


def regression_cache(folder, manifest, unet, oof, validation, config):
    folder = Path(folder)
    if not folder.exists() or not any(folder.iterdir()):
        return False
    marker = folder / "completion.json"
    if not marker.is_file():
        raise RuntimeError("XGBoost tiene resultados parciales o anteriores sin verificación. Conservarlos y usar otro XGBOOST_DIR.")
    complete = read_json(marker)
    sources = {"manifest": manifest, "unet": Path(unet) / "best_model.pt", "oof": oof,
               "validation": validation, "config": config}
    if complete.get("inputs") != {name: digest(path) for name, path in sources.items()}:
        raise ValueError("XGBoost existente pertenece a otros datos/configuración. Usar otro XGBOOST_DIR.")
    for name in XGB_FILES:
        if not (folder / name).is_file() or complete.get("outputs", {}).get(name) != digest(folder / name):
            raise ValueError(f"Resultado XGBoost incompleto o modificado: {name}")
    print("Se reutiliza XGBoost terminado y verificado.", flush=True)
    return True


def mark_regression_complete(folder, manifest, unet, oof, validation, config):
    folder = Path(folder)
    sources = {"manifest": manifest, "unet": Path(unet) / "best_model.pt", "oof": oof,
               "validation": validation, "config": config}
    result = {"inputs": {name: digest(path) for name, path in sources.items()},
              "outputs": {name: digest(folder / name) for name in XGB_FILES}}
    temporary = folder / "completion.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(folder / "completion.json")


def export_cache(folder, manifest, unet, xgboost, evaluation):
    folder = Path(folder)
    archive = folder.with_suffix(".zip")
    if not folder.exists() and not archive.exists():
        return False
    if not archive.is_file():
        raise RuntimeError("Exportación incompleta. Conservar archivos y usar otro EXPORT_DIR.")
    with zipfile.ZipFile(archive) as bundle:
        prefix = "trained_models/"
        metadata = json.loads(bundle.read(prefix + "training_metadata.json"))
        expected = {"manifests/dataset_manifest.csv": manifest, "unet/best_model.pt": Path(unet) / "best_model.pt",
                    "xgboost/xgboost_model.json": Path(xgboost) / "xgboost_model.json",
                    "evaluation_config.yaml": evaluation}
        if metadata.get("manifest_sha256") != digest(manifest):
            raise ValueError("ZIP de otro manifiesto; usar otro EXPORT_DIR")
        for name, path in expected.items():
            if metadata["hashes"].get(name) != digest(path):
                raise ValueError(f"ZIP desactualizado: {name}. Usar otro EXPORT_DIR")
        for name, expected_hash in metadata["hashes"].items():
            h = hashlib.sha256()
            with bundle.open(prefix + name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != expected_hash:
                raise ValueError(f"ZIP dañado: {name}")
    print("Se reutiliza el paquete ZIP verificado.", flush=True)
    return True
