"""Export the local web pilot catalog using the same adapters as inference."""

import json
import os

from worker.model_adapters.smolvlm2 import MODEL_ID, MODEL_REVISION
from worker.model_adapters.mmhal_models import MMHAL_MODELS

from .config import DatasetResolver
from .models import display_model_label


def build_catalog(resolver: DatasetResolver, *, enable_fake: bool = False) -> dict:
    real_id = "smolvlm2-2.2b-instruct"
    models = [{
        "id": real_id,
        "label": display_model_label(real_id),
        "repo": MODEL_ID,
        "revision": MODEL_REVISION,
        "params": "2,2 tỷ tham số",
        "kind": "local",
        "availability": "ready",
        "requires_gpu": True,
    }]
    models.extend({
        "id": model_id,
        "label": profile.label,
        "repo": profile.repo,
        "revision": profile.revision,
        "params": profile.params,
        "kind": "local",
        "availability": "ready" if profile.is_ready() else "not_installed",
        "requires_gpu": True,
    } for model_id, profile in MMHAL_MODELS.items())
    if enable_fake:
        for model_id in ("fake-ok", "fake-flaky"):
            models.append({
                "id": model_id,
                "label": display_model_label(model_id),
                "params": "Dữ liệu kiểm thử",
                "kind": "fake",
                "availability": "ready",
                "requires_gpu": False,
            })

    datasets = []
    for dataset_id in resolver.dataset_ids:
        if dataset_id != "mmhal":
            continue
        loaded = resolver.load(dataset_id)
        sample_ids = [sample.sample_id for sample in loaded.samples]
        datasets.append({
            "id": dataset_id,
            "label": loaded.info.label,
            "revision": loaded.info.revision,
            "description": "Câu hỏi mở về ảnh. Pilot này lưu đầu ra suy luận.",
            "total": len(sample_ids),
            "total_confirmed": True,
            "sample_ids": sample_ids,
        })
    if not datasets:
        raise ValueError("Configure MMHal in VLM_WORKER_CONFIG to start the web pilot")
    return {"models": models, "datasets": datasets}


if __name__ == "__main__":
    print(json.dumps(build_catalog(
        DatasetResolver.from_environment(),
        enable_fake=os.environ.get("VLM_ENABLE_FAKE_MODELS") == "1",
    )))
