"""
Batched FastAPI reward server for GenEval evaluation during RL training.
Runs inside the isolated geneval mamba/conda environment.
"""

import argparse
import io
import os
import pickle
import sys
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import uvicorn
from clip_benchmark.metrics import zeroshot_classification as zsc
from fastapi import FastAPI, Request, Response
from PIL import Image
from starlette.concurrency import run_in_threadpool

# Ensure local evaluation package resolves regardless of working directory
GENE_DIR = os.path.dirname(os.path.abspath(__file__))
if GENE_DIR not in sys.path:
    sys.path.insert(0, GENE_DIR)

from evaluation import evaluate_images as ev  # noqa: E402


def fast_color_classification(
    image: Image.Image,
    bboxes: List[Tuple[np.ndarray, Any]],
    classname: str,
) -> List[str]:
    """Single-process CLIP color classification (avoids DataLoader forks)."""
    if classname not in ev.COLOR_CLASSIFIERS:
        ev.COLOR_CLASSIFIERS[classname] = zsc.zero_shot_classifier(
            ev.clip_model,
            ev.tokenizer,
            ev.COLORS,
            [
                f"a photo of a {{c}} {classname}",
                f"a photo of a {{c}}-colored {classname}",
                "a photo of a {c} object",
            ],
            ev.DEVICE,
        )
    clf = ev.COLOR_CLASSIFIERS[classname]
    # num_workers=0 prevents spawning subprocesses per object inside FastAPI
    loader = torch.utils.data.DataLoader(
        ev.ImageCrops(image, bboxes),
        batch_size=16,
        num_workers=0,
    )
    with torch.no_grad():
        pred, _ = zsc.run_classification(ev.clip_model, clf, loader, ev.DEVICE)
        return [ev.COLORS[idx.item()] for idx in pred.argmax(1)]


def extract_detected_objects(
    det_result: Any,
    tag: str,
) -> Dict[str, List[Tuple[np.ndarray, Any]]]:
    """Applies GenEval confidence thresholding and NMS per COCO class."""
    bbox = det_result[0] if isinstance(det_result, tuple) else det_result
    segm = (
        det_result[1] if isinstance(det_result, tuple) and len(det_result) > 1 else None
    )
    detected: Dict[str, List[Tuple[np.ndarray, Any]]] = {}
    conf_thresh = ev.COUNTING_THRESHOLD if tag == "counting" else ev.THRESHOLD

    for idx, classname in enumerate(ev.classnames):
        ordering = np.argsort(bbox[idx][:, 4])[::-1]
        ordering = ordering[bbox[idx][ordering, 4] > conf_thresh]
        ordering = ordering[: ev.MAX_OBJECTS].tolist()
        objs: List[Tuple[np.ndarray, Any]] = []
        while ordering:
            max_obj = ordering.pop(0)
            mask = None if segm is None else segm[idx][max_obj]
            objs.append((bbox[idx][max_obj], mask))
            ordering = [
                obj
                for obj in ordering
                if ev.NMS_THRESHOLD == 1
                or ev.compute_iou(bbox[idx][max_obj], bbox[idx][obj]) < ev.NMS_THRESHOLD
            ]
        if objs:
            detected[classname] = objs

    return detected


def score_sample(
    image: Image.Image,
    detected: Dict[str, List[Tuple[np.ndarray, Any]]],
    metadata: Dict[str, Any],
    only_strict: bool,
) -> Tuple[float, float]:
    """Computes Flow-GRPO partial score and strict binary GenEval reward."""
    includes = metadata.get("include", [])
    excludes = metadata.get("exclude", [])
    strict_correct = True
    matched_groups: List[Any] = []
    clause_scores: List[float] = []

    for req in includes:
        classname = req["class"]
        target_count = req["count"]
        found = detected.get(classname, [])[:target_count]
        matched = len(found) >= target_count
        count_score = min(len(found), target_count) / float(target_count)
        sub_scores = [count_score]

        if not matched:
            strict_correct = False

        if "color" in req:
            if found:
                colors = fast_color_classification(image, found, classname)
                n_color = colors.count(req["color"])
                c_score = min(n_color, target_count) / float(target_count)
                if n_color < target_count:
                    strict_correct = False
                    matched = False
            else:
                c_score = 0.0
            sub_scores.append(c_score)

        if "position" in req:
            pos_score = 0.0
            if matched:
                expected_rel, target_group = req["position"]
                targets = matched_groups[target_group]
                if targets is None:
                    strict_correct = False
                    matched = False
                else:
                    pos_ok = True
                    for obj in found:
                        for tgt in targets:
                            rels = ev.relative_position(obj, tgt)
                            if expected_rel not in rels:
                                pos_ok = False
                                break
                        if not pos_ok:
                            break
                    if pos_ok:
                        pos_score = 1.0
                    else:
                        strict_correct = False
                        matched = False
            sub_scores.append(pos_score)

        matched_groups.append(found if matched else None)
        clause_scores.append(sum(sub_scores) / float(len(sub_scores)))

    exclude_penalty = 1.0
    for req in excludes:
        if len(detected.get(req["class"], [])) >= req["count"]:
            strict_correct = False
            exclude_penalty *= 0.5

    strict_val = 1.0 if strict_correct else 0.0
    if only_strict or not clause_scores:
        return strict_val, strict_val

    partial = sum(clause_scores) / float(len(clause_scores))
    return partial * exclude_penalty, strict_val


def init_models(args: argparse.Namespace) -> None:
    """Initializes GenEval detector/CLIP and binds globals on evaluate_images."""
    options = dict(opt.split("=", 1) for opt in args.options)
    model_config = args.model_config
    if model_config is None:
        model_config = os.path.join(
            os.path.dirname(ev.mmdet.__file__),
            "../configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py",
        )

    ev.args = SimpleNamespace(
        model_config=model_config,
        model_path=args.model_path,
        options=options,
    )
    detector, clip_bundle, classnames = ev.load_models(ev.args)
    clip_model, transform, tokenizer = clip_bundle

    ev.object_detector = detector
    ev.clip_model = clip_model
    ev.transform = transform
    ev.tokenizer = tokenizer
    ev.classnames = classnames
    ev.THRESHOLD = float(options.get("threshold", 0.3))
    ev.COUNTING_THRESHOLD = float(options.get("counting_threshold", 0.9))
    ev.MAX_OBJECTS = int(options.get("max_objects", 16))
    ev.NMS_THRESHOLD = float(options.get("max_overlap", 1.0))
    ev.POSITION_THRESHOLD = float(options.get("position_threshold", 0.1))
    ev.color_classification = fast_color_classification


def create_app(det_batch_size: int) -> FastAPI:
    app = FastAPI(title="GenEval Reward API")
    gpu_lock = threading.Lock()

    def _evaluate_payload(raw_body: bytes) -> bytes:
        payload = pickle.loads(raw_body)
        jpeg_list: List[bytes] = payload["images"]
        metadatas: List[Dict[str, Any]] = payload["meta_datas"]
        only_strict = bool(payload.get("only_strict", False))

        pil_imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in jpeg_list]
        # mmdet expects BGR uint8 arrays to match mmcv.imread behavior
        bgr_imgs = [np.asarray(img)[:, :, ::-1] for img in pil_imgs]

        det_results: List[Any] = []
        with gpu_lock, torch.no_grad():
            for start in range(0, len(bgr_imgs), det_batch_size):
                chunk = bgr_imgs[start : start + det_batch_size]
                det_results.extend(ev.inference_detector(ev.object_detector, chunk))

            scores: List[float] = []
            strict_rewards: List[float] = []
            for pil_img, det_res, meta in zip(pil_imgs, det_results, metadatas):
                detected = extract_detected_objects(det_res, meta["tag"])
                score, strict = score_sample(pil_img, detected, meta, only_strict)
                scores.append(score)
                strict_rewards.append(strict)

        return pickle.dumps(
            {
                "scores": scores,
                "strict_rewards": strict_rewards,
            }
        )

    @app.post("/")
    async def evaluate_batch(request: Request) -> Response:
        raw_body = await request.body()
        resp_bytes = await run_in_threadpool(_evaluate_payload, raw_body)
        return Response(content=resp_bytes, media_type="application/octet-stream")

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GenEval FastAPI Server")
    parser.add_argument("--model-path", type=str, default="./")
    parser.add_argument("--model-config", type=str, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18085)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--options", nargs="*", type=str, default=[])
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    print("[GenEval API] Loading models...", flush=True)
    init_models(cli_args)
    print(
        f"[GenEval API] Starting server on {cli_args.host}:{cli_args.port}",
        flush=True,
    )
    fastapi_app = create_app(det_batch_size=cli_args.batch_size)
    uvicorn.run(fastapi_app, host=cli_args.host, port=cli_args.port)
