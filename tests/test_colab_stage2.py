import json
from pathlib import Path

import pytest

from src.colab_stage2 import check_inputs, digest, validation_cache, regression_cache, export_cache


@pytest.mark.parametrize("filename", ["requirements.txt", "requirements-colab-stage2.txt"])
def test_numpy_and_opencv_requirements_for_python313(filename):
    from packaging.requirements import Requirement
    from packaging.version import Version
    requirements=[Requirement(line) for line in Path(filename).read_text().splitlines() if line.strip() and not line.startswith("#")]
    for python, numpy_version, opencv_version in [("3.11","1.26.4","4.11.0.86"),("3.13","2.4.6","5.1.0.95")]:
        selected=[r for r in requirements if r.marker is None or r.marker.evaluate({"python_version":python})]
        numpy=[r for r in selected if r.name=="numpy"]
        opencv=[r for r in selected if r.name=="opencv-python-headless"]
        assert len(numpy)==len(opencv)==1
        assert Version(numpy_version) in numpy[0].specifier
        assert Version(opencv_version) in opencv[0].specifier
        if python=="3.13":
            assert Version("1.26.4") not in numpy[0].specifier
            assert Version("2.5.5") not in numpy[0].specifier
    if "stage2" in filename:
        assert not any(r.name in {"torch","torchvision"} for r in requirements)


def test_clean_notebook_has_one_dependency_cell_and_no_kernel_science_imports():
    import ast
    notebook=json.loads(Path("notebooks/02_train_xgboost.ipynb").read_text(encoding="utf-8"))
    cells=["".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code"]
    assert sum("STAGE2_REQUIREMENTS = " in cell for cell in cells)==1
    assert not any("texto.replace" in cell or "cambiaron bibliotecas cargadas" in cell for cell in cells)
    for cell in cells:
        tree=ast.parse(cell)
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert not any(alias.name.split(".")[0] in {"numpy","pandas","torch","cv2"} for alias in node.names)
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in notebook["cells"] if c["cell_type"]=="code")
    assert notebook["metadata"].get("accelerator")!="GPU"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_preflight_requires_complete_notebook01(tmp_path, monkeypatch):
    repo=tmp_path/"repo";experiment=tmp_path/"experiment"
    with pytest.raises(FileNotFoundError,match="Faltan archivos"):
        check_inputs(repo,experiment)
    names=["scripts/extract_features.py","scripts/train_xgboost.py","scripts/export_artifacts.py",
           "configs/xgboost.yaml","configs/evaluation.yaml",
           "data/manifests/dataset_manifest.csv","data/manifests/fold_manifest.csv",
           "data/manifests/class_mapping.json","data/manifests/dataset_audit.json"]
    for name in names:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("SYNTHETIC software fixture")
    for name in ["best_model.pt","model_config.yaml","preprocessing_config.json","class_mapping.json","training_history.csv"]:
        path=experiment/"unet"/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text("SYNTHETIC")
    features=experiment/"oof/oof_features.parquet";features.parent.mkdir();features.write_bytes(b"synthetic fixture, no real features")
    mh=digest(repo/"data/manifests/dataset_manifest.csv")
    write_json(repo/"data/manifests/split_lock.json",{"manifest_sha256":mh,"fold_manifest_sha256":digest(repo/"data/manifests/fold_manifest.csv")})
    write_json(experiment/"unet/training_metadata.json",{"manifest_sha256":mh,"fixed_epochs":None})
    write_json(experiment/"oof/oof_provenance.json",{"manifest_sha256":mh,"source":"three_grouped_out_of_fold_models","features_sha256":digest(features)})
    for fold in range(3):write_json(experiment/"oof"/f"fold_{fold}_features.provenance.json",{})
    assert check_inputs(repo,experiment)==mh
    # Execute the actual notebook setup in a fresh namespace: no variables from notebook 01.
    (repo/"src").mkdir()
    (repo/"src/colab_stage2.py").write_text("# synthetic presence check")
    notebook=json.loads(Path("notebooks/02_train_xgboost.ipynb").read_text(encoding="utf-8"))
    setup=next("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code" and "MANIFEST_HASH = check_inputs" in "".join(c["source"]))
    setup=setup.replace('"/content/drive/MyDrive/Agricultura_digital_MIA_2026"',repr(str(repo)))
    setup=setup.replace('"/content/drive/MyDrive/wheat_experiments/exp_001"',repr(str(experiment)))
    import sys
    with monkeypatch.context() as context:
        context.chdir(Path.cwd())
        context.setattr(sys,"path",list(sys.path))
        namespace={}
        exec(compile(setup,"notebook_02_setup","exec"),namespace)
        for name in ["REPO","EXP","MANIFEST","FOLDS","DATA","UNET_DIR","OOF_FEATURES","run"]:
            assert name in namespace
        assert namespace["MANIFEST_HASH"]==mh
        dependency=next("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code" and "STAGE2_REQUIREMENTS = " in "".join(c["source"]))
        namespace["INSTALL_DEPENDENCIES"]=False
        # Stale kernel modules must not affect the fresh subprocess diagnostic.
        import types
        stale_numpy=types.SimpleNamespace(__version__="STALE_KERNEL_NUMPY")
        stale_torch=types.SimpleNamespace(__version__="STALE_KERNEL_TORCH")
        context.setitem(sys.modules,"numpy",stale_numpy)
        context.setitem(sys.modules,"torch",stale_torch)
        exec(compile(dependency,"notebook_02_dependencies","exec"),namespace)
        assert namespace["ENVIRONMENT"]["numpy"]!="STALE_KERNEL_NUMPY"
        assert namespace["ENVIRONMENT"]["torch"]!="STALE_KERNEL_TORCH"
        assert isinstance(namespace["GPU_AVAILABLE"],bool)
        assert sys.modules["numpy"] is stale_numpy
    features.write_bytes(b"corrupted")
    with pytest.raises(ValueError,match="modificadas"):
        check_inputs(repo,experiment)


def test_partial_results_fail_without_deletion(tmp_path):
    path=tmp_path/"validation_features.parquet";path.write_bytes(b"partial")
    with pytest.raises(RuntimeError,match="incompleta"):
        validation_cache(path,tmp_path/"manifest",tmp_path/"unet")
    assert path.read_bytes()==b"partial"
    folder=tmp_path/"xgboost";folder.mkdir();(folder/"model.tmp").write_text("partial")
    with pytest.raises(RuntimeError,match="parciales"):
        regression_cache(folder,"missing","missing","missing","missing","missing")
    assert (folder/"model.tmp").read_text()=="partial"
    package=tmp_path/"trained_models";package.mkdir()
    with pytest.raises(RuntimeError,match="incompleta"):
        export_cache(package,"missing","missing","missing","missing")
