"""Check output reaches the notebook before the subprocess finishes."""
import builtins
import subprocess

import pytest

from src.colab_utils import run_script


def test_cpu_checkpoint_initializes_new_amp_scaler():
    import torch
    from src.training.segmentation import restore_scaler
    # CPU AMP exercises the real enabled GradScaler API without requiring a GPU.
    scaler=torch.amp.GradScaler("cpu",enabled=True)
    assert scaler.is_enabled()
    restore_scaler(scaler,{})
    assert scaler.state_dict()["scale"]>0
    saved=scaler.state_dict()
    other=torch.amp.GradScaler("cpu",enabled=True)
    restore_scaler(other,saved)
    assert other.state_dict()==saved


@pytest.mark.parametrize("exit_code", [0, 3])
def test_live_output_and_errors(tmp_path, monkeypatch, exit_code):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    ack = tmp_path / "parent_saw_progress"
    (scripts / "child.py").write_text(
        "import sys,time\nfrom pathlib import Path\n"
        "ack=Path(sys.argv[1])\nprint('READY',flush=True)\n"
        "deadline=time.monotonic()+5\n"
        "while not ack.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
        "if not ack.exists(): raise RuntimeError('Parent did not forward output live')\n"
        "print('DONE',file=sys.stderr,flush=True)\nsys.exit(int(sys.argv[2]))\n",
        encoding="utf-8",
    )
    original_print = builtins.print
    def watch_output(*args, **kwargs):
        if args and str(args[0]).strip() == "READY":
            ack.write_text("received", encoding="utf-8")
        original_print(*args, **kwargs)
    monkeypatch.setattr(builtins, "print", watch_output)
    if exit_code:
        with pytest.raises(subprocess.CalledProcessError) as error:
            run_script(tmp_path, "child.py", ack, exit_code, log_dir=tmp_path/"logs")
        assert error.value.returncode == exit_code
    else:
        run_script(tmp_path, "child.py", ack, exit_code, log_dir=tmp_path/"logs")
    assert ack.exists()
    logs=list((tmp_path/"logs").glob("*.log"))
    assert len(logs)==1
    assert "READY" in logs[0].read_text() and "DONE" in logs[0].read_text()
