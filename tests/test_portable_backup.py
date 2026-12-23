from pathlib import Path

import pytest

from photoranker.cli import main
from photoranker.domain.decisions import Choice, Decision
from photoranker.domain.photo import PhotoId, ShootId
from photoranker.server import jobs
from photoranker.server.backup import restore_backup
from photoranker.storage.catalog import Catalog
from photoranker.storage.objects import object_relative
from tests.server_env import H, server
from tests.test_server_upload import SHARPNESS_ONLY, declare, file, h, jpeg, put, wait_jobs


def test_portable_backup_restores_upload_and_rejects_corruption(tmp_path: Path) -> None:
    data = jpeg(tmp_path, "frame.jpg", "coffee")
    pid = PhotoId(h(data))
    with server(tmp_path, lambda: SHARPNESS_ONLY, network=True) as (services, client):
        batch = declare(client, [file("DCIM/frame.jpg", data)], name="Phone")
        put(client, data).raise_for_status()
        client.post(f"/api/v1/batches/{batch['id']}/commit", headers=H).raise_for_status()
        wait_jobs(services)
        sid = ShootId(batch["shoot_id"])
        src = services.config.data
        services.db.catalog().set_decisions(sid, [(pid, Decision(Choice.BEST, 5))])
        services.runner.stop()
        queued = jobs.submit(
            services.db.catalog(), jobs.JobKind.EXPORT, sid, {"dest": str(tmp_path / "old-export")}
        )
        backup = tmp_path / "backup"
        assert (
            main(
                [
                    "--library",
                    str(src.catalog),
                    "backup",
                    "--data",
                    str(src.root),
                    "--with-originals",
                    "--to",
                    str(backup),
                ]
            )
            == 0
        )
    new = tmp_path / "restored"
    assert main(["restore-backup", str(backup), "--to", str(new)]) == 0
    for pem in ("cert.pem", "key.pem"):
        assert (new / "tls" / pem).read_bytes() == (src.tls / pem).read_bytes()
    with Catalog(new / "library.db") as catalog:
        assert catalog.decisions(sid)[pid] == Decision(Choice.BEST, 5)
        assert catalog.paths_of(pid) == [new / "objects" / object_relative(pid)]
        assert catalog.paths_of(pid)[0].read_bytes() == data
        restored_job = jobs.get(catalog, queued.id)
        assert restored_job and restored_job.state is jobs.JobState.CANCELLED
    with Catalog(src.catalog) as catalog:
        original_job = jobs.get(catalog, queued.id)
        assert original_job and original_job.state is jobs.JobState.QUEUED
    with pytest.raises(FileExistsError):
        restore_backup(backup, new)
    (backup / "objects" / object_relative(pid)).write_bytes(b"bad")
    with pytest.raises(ValueError):
        restore_backup(backup, tmp_path / "broken")
    assert not (tmp_path / "broken").exists()
