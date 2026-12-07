"""Explore one RGB image with a locally cached Florence-2 checkpoint."""
import argparse
from dataclasses import asdict, replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin

from evidencescene.spatial_state import ImageCandidate, RegisteredDepth, SceneStore, SemanticObservation


MODEL = "microsoft/Florence-2-base-ft"
REVISION = "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e"


SAM_MODEL = "facebook/sam2.1-hiera-tiny"
SAM_REVISION = "de431c4043854a71d8101e17995dfe596bf101a5"


def load_sam_predictor():
    from huggingface_hub import hf_hub_download
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    checkpoint = hf_hub_download(SAM_MODEL, "sam2.1_hiera_tiny.pt", revision=SAM_REVISION,
                                 local_files_only=True)
    sam = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", checkpoint, device="cpu",
                     apply_postprocessing=False, hydra_overrides_extra=[
                         "++model.image_encoder.neck.position_encoding.warmup_cache=false",
                         "++model.memory_encoder.position_encoding.warmup_cache=false",
                     ])
    return SAM2ImagePredictor(sam)


def ground_matches(store, snapshot, observation, image, *, camera_path, depth_npz, camera_frame,
                   predictor, indices):
    """Predict a fresh mask per selected box on this image and its registered depth."""
    import torch

    calibration = camera_path.read_bytes()
    camera = json.loads(calibration)
    if (camera["width"], camera["height"]) != image.size or any(camera.get("distortion", [])):
        raise ValueError("Expected rectified calibration matching the RGB image")
    intrinsics = np.array([[camera["focalX"], 0, camera["centerX"]],
                           [0, camera["focalY"], camera["centerY"]], [0, 0, 1]])
    with np.load(depth_npz, allow_pickle=False) as data:
        depth_mm = data["depth_mm"]
    if depth_mm.shape != (image.height, image.width) or depth_mm.dtype != np.uint16:
        raise ValueError("Expected registered uint16 depth_mm in the RGB grid")
    depth_id = hashlib.sha256(depth_mm.tobytes()).hexdigest()
    calibration_id = hashlib.sha256(calibration).hexdigest()
    binding = RegisteredDepth(camera_frame, calibration_id, depth_id,
                              (camera["focalX"], camera["focalY"], camera["centerX"], camera["centerY"]))
    snapshot = store.publish_semantics(snapshot.cursor, replace(observation, registered_depth=binding))
    if not indices:
        return snapshot


def ground_precomputed_masks(store, snapshot, observation, image, *, camera_path, depth_npz, camera_frame,
                             masks_by_index, model_tag):
    """Ground already-segmented per-candidate masks (e.g. from SAM 3) onto registered depth."""
    calibration = camera_path.read_bytes()
    camera = json.loads(calibration)
    if (camera["width"], camera["height"]) != image.size or any(camera.get("distortion", [])):
        raise ValueError("Expected rectified calibration matching the RGB image")
    intrinsics = np.array([[camera["focalX"], 0, camera["centerX"]],
                           [0, camera["focalY"], camera["centerY"]], [0, 0, 1]])
    with np.load(depth_npz, allow_pickle=False) as data:
        depth_mm = data["depth_mm"]
    if depth_mm.shape != (image.height, image.width) or depth_mm.dtype != np.uint16:
        raise ValueError("Expected registered uint16 depth_mm in the RGB grid")
    depth_id = hashlib.sha256(depth_mm.tobytes()).hexdigest()
    calibration_id = hashlib.sha256(calibration).hexdigest()
    binding = RegisteredDepth(camera_frame, calibration_id, depth_id,
                              (camera["focalX"], camera["focalY"], camera["centerX"], camera["centerY"]))
    snapshot = store.publish_semantics(snapshot.cursor, replace(observation, registered_depth=binding))
    for index in sorted(masks_by_index):
        mask = np.asarray(masks_by_index[index], dtype=bool)
        mask_hash = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
        mask_id = f"{model_tag}/{observation.observation_id}/{index}/{mask_hash}/depth/{depth_id}"
        snapshot = store.ground_candidate(
            snapshot.cursor, observation.source_id, observation.observation_id, index,
            mask_id=mask_id, mask=mask, depth_mm=depth_mm, camera_matrix=intrinsics,
            camera_frame=camera_frame, calibration_id=calibration_id,
        )
    return snapshot
    with torch.inference_mode():
        predictor.set_image(np.array(image))
        for index in indices:
            box = np.array(observation.candidates[index].bbox_xyxy)
            masks, _, _ = predictor.predict(box=box, multimask_output=False)
            mask = masks[0].astype(bool)
            mask_hash = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
            mask_id = f"{SAM_MODEL}@{SAM_REVISION}/{observation.observation_id}/{index}/{mask_hash}/depth/{depth_id}"
            snapshot = store.ground_candidate(
                snapshot.cursor, observation.source_id, observation.observation_id, index,
                mask_id=mask_id, mask=mask, depth_mm=depth_mm, camera_matrix=intrinsics,
                camera_frame=camera_frame, calibration_id=calibration_id,
            )
    return snapshot


def ground_precomputed_masks(store, snapshot, observation, image, *, camera_path, depth_npz, camera_frame,
                             masks_by_index, model_tag):
    """Ground already-segmented per-candidate masks (e.g. from SAM 3) onto registered depth."""
    calibration = camera_path.read_bytes()
    camera = json.loads(calibration)
    if (camera["width"], camera["height"]) != image.size or any(camera.get("distortion", [])):
        raise ValueError("Expected rectified calibration matching the RGB image")
    intrinsics = np.array([[camera["focalX"], 0, camera["centerX"]],
                           [0, camera["focalY"], camera["centerY"]], [0, 0, 1]])
    with np.load(depth_npz, allow_pickle=False) as data:
        depth_mm = data["depth_mm"]
    if depth_mm.shape != (image.height, image.width) or depth_mm.dtype != np.uint16:
        raise ValueError("Expected registered uint16 depth_mm in the RGB grid")
    depth_id = hashlib.sha256(depth_mm.tobytes()).hexdigest()
    calibration_id = hashlib.sha256(calibration).hexdigest()
    binding = RegisteredDepth(camera_frame, calibration_id, depth_id,
                              (camera["focalX"], camera["focalY"], camera["centerX"], camera["centerY"]))
    snapshot = store.publish_semantics(snapshot.cursor, replace(observation, registered_depth=binding))
    for index in sorted(masks_by_index):
        mask = np.asarray(masks_by_index[index], dtype=bool)
        mask_hash = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
        mask_id = f"{model_tag}/{observation.observation_id}/{index}/{mask_hash}/depth/{depth_id}"
        snapshot = store.ground_candidate(
            snapshot.cursor, observation.source_id, observation.observation_id, index,
            mask_id=mask_id, mask=mask, depth_mm=depth_mm, camera_matrix=intrinsics,
            camera_frame=camera_frame, calibration_id=calibration_id,
        )
    return snapshot


def generate_for_image(model, processor, image, prompts, *, cpu_precision="float32"):
    """Share the pinned Florence vision encoder output only within this exact image."""
    import torch

    results = {}
    features = None
    if cpu_precision not in ("float32", "bfloat16"):
        raise ValueError("Expected float32 or bfloat16 CPU inference")
    device = model.device
    if device.type != "cpu" and cpu_precision != "float32":
        raise ValueError("CPU autocast requires a CPU model")
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=cpu_precision == "bfloat16"):
        for task, text_input in prompts.items():
            inputs = processor(text=task + text_input, images=image, return_tensors="pt").to(device)
            if len(prompts) > 1:
                pixels = inputs.pop("pixel_values")
                if features is None:
                    features = model._encode_image(pixels)
                text_embeddings = model.get_input_embeddings()(inputs["input_ids"])
                embeddings, _ = model._merge_input_ids_with_image_features(features, text_embeddings)
                inputs["inputs_embeds"] = embeddings
            tokens = model.generate(**inputs, max_new_tokens=512, do_sample=False, num_beams=3)
            text = processor.batch_decode(tokens, skip_special_tokens=False)[0]
            results[task] = processor.post_process_generation(text, task=task, image_size=image.size)[task]
    return results


def write_evidence_view(path, image, cursor, observation, matches, region_comparison=None):
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    for match in matches:
        x, y, x1, y1 = match["bbox_xyxy"]
        draw.rectangle((x, y, x1, y1), outline="yellow", width=3)
        label = f'#{match["candidate_index"]} {match["label"]}'
        location = match["surface_location"]
        if location is not None:
            label += f'  Z={location["median_xyz_m"][2]:.2f} m'
        draw.text((x + 3, y + 3), label, fill="white", stroke_width=2, stroke_fill="black")
    if observation.scene_caption:
        draw.text((8, 8), observation.scene_caption, fill="white", stroke_width=2, stroke_fill="black")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("EvidenceScene", json.dumps({
        "cursor": asdict(cursor), "source_id": observation.source_id,
        "observation_id": observation.observation_id,
        "scene_caption": observation.scene_caption, "model_revision": observation.model_revision,
        "inference_precision": observation.inference_precision,
        **({"image_region_comparison": region_comparison} if region_comparison else {}),
        "candidate_indices": [match["candidate_index"] for match in matches],
    }))
    preview.save(path, format="PNG", pnginfo=metadata)


def load_florence():
    from transformers import AutoModelForCausalLM, AutoProcessor

    options = dict(revision=REVISION, local_files_only=True, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(MODEL, **options)
    model = AutoModelForCausalLM.from_pretrained(MODEL, **options).eval()
    return model, processor


def detect_view(model, processor, image, content, *, source_id, category=None, describe=False,
                sensor_clock=None, observation_ns=None, owner_mask_npz=None, scene_caption=False, locate=None,
                cpu_precision="float32"):
    prompts = {"<OD>": ""}
    if locate is not None:
        if not locate.strip():
            raise ValueError("Expected a nonempty phrase to locate")
        prompts["<CAPTION_TO_PHRASE_GROUNDING>"] = locate
    if scene_caption:
        prompts["<CAPTION>"] = ""
    results = generate_for_image(model, processor, image, prompts, cpu_precision=cpu_precision)
    result = results["<OD>"]
    candidates = tuple(ImageCandidate(label, tuple(box)) for label, box in
                       zip(result["labels"], result["bboxes"], strict=True))
    if locate is not None:
        regions = results["<CAPTION_TO_PHRASE_GROUNDING>"]
        candidates += tuple(ImageCandidate(label, tuple(box), query_phrase=locate) for label, box in
                            zip(regions["labels"], regions["bboxes"], strict=True))
    if owner_mask_npz is not None:
        with np.load(owner_mask_npz, allow_pickle=False) as archive:
            mask = archive["mask"]
        if mask.shape != (image.height, image.width) or mask.dtype.kind not in "bui" or not np.isin(mask, (0, 1)).all():
            raise ValueError("Expected a binary registered owner mask in the RGB grid")
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        if rows.size:
            left, right = int(cols[0]), int(cols[-1]) + 1
            top, bottom = int(rows[0]), int(rows[-1]) + 1
            crop = (left, top, right, bottom)
            mask_id = hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
            local = generate_for_image(model, processor, image.crop(crop), {"<OD>": ""}, cpu_precision=cpu_precision)["<OD>"]
            candidates += tuple(
                ImageCandidate(label, (left + x0, top + y0, left + x1, top + y1),
                               crop_xyxy=crop, crop_mask_id=mask_id)
                for label, (x0, y0, x1, y1) in zip(local["labels"], local["bboxes"], strict=True)
            )
    if describe:
        label = category.strip().casefold() if category is not None else None
        described = []
        for candidate in candidates:
            if (label is None or candidate.label.casefold() == label) and (locate is None or candidate.query_phrase == locate):
                x0, y0, x1, y1 = candidate.bbox_xyxy
                crop = image.crop((int(x0), int(y0), int(np.ceil(x1)), int(np.ceil(y1))))
                caption = generate_for_image(model, processor, crop, {"<DETAILED_CAPTION>": ""}, cpu_precision=cpu_precision)["<DETAILED_CAPTION>"]
                candidate = replace(candidate, description=caption.strip() or None)
            described.append(candidate)
        candidates = tuple(described)
    overview = results.get("<CAPTION>", "").strip()
    return SemanticObservation(source_id, hashlib.sha256(content).hexdigest(), MODEL, REVISION,
                               image.width, image.height, candidates, sensor_clock, observation_ns, scene_caption=overview or None,
                               inference_precision=("cpu_bfloat16_autocast" if cpu_precision == "bfloat16"
                                                    else f"{model.device.type}_{str(model.dtype).removeprefix('torch.')}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--backend", choices=("florence2", "sam3"), default="florence2",
                        help="Detection/segmentation backend (`florence2` + SAM2.1 default, or single-pass `sam3`)")
    parser.add_argument("--sam3-threshold", type=float, default=0.35,
                        help="Score threshold for `--backend sam3` concept segmentation")
    parser.add_argument("--cpu-precision", choices=("float32", "bfloat16"), default="float32",
                        help="CPU precision for Florence inference")
    parser.add_argument("--category", help="Filter detections by exact case-insensitive label")
    parser.add_argument("--locate", help="Locate a phrase in the full image and return its proposed regions")
    parser.add_argument("--scene-caption", action="store_true", help="Describe the full image once, independently of candidate labels")
    parser.add_argument("--describe", action="store_true", help="Generate descriptions for selected boxes")
    parser.add_argument("--mentions", help="Generate descriptions and return those mentioning this phrase")
    parser.add_argument("--depth-npz", type=Path, help="Same-frame registered Laval depth_mm archive")
    parser.add_argument("--owner-mask-npz", type=Path, help="Run a second detection pass inside a registered owner mask bounding box")
    parser.add_argument("--camera", type=Path, help="Rectified Laval camera.json")
    parser.add_argument("--compare-regions", type=int, nargs=2, metavar=("FIRST", "SECOND"),
                        help="Compare two detection boxes along the RGB image axes")
    parser.add_argument("--compare-depth", type=int, nargs=2, metavar=("FIRST", "SECOND"),
                        help="Compare median visible-surface Z for two observation-local indices")
    parser.add_argument("--evidence-png", type=Path, help="Draw the query matches on the source RGB view")
    parser.add_argument("--sensor-clock", help="Clock domain of the supplied RGB acquisition timestamp")
    parser.add_argument("--observation-ns", type=int, help="RGB acquisition time in sensor-clock nanoseconds")
    args = parser.parse_args()
    if (args.sensor_clock is None) != (args.observation_ns is None):
        parser.error("--sensor-clock and --observation-ns must be supplied together")
    if args.observation_ns is not None and (args.observation_ns < 0 or not args.sensor_clock.strip()):
        parser.error("Expected a non-negative acquisition time and a non-empty clock domain")
    if args.evidence_png and args.evidence_png.resolve() == args.image.resolve():
        parser.error("Choose a separate path for the evidence view")
    if bool(args.depth_npz) != bool(args.camera):
        parser.error("--depth-npz and --camera must be supplied together")
    content = args.image.read_bytes()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    sam3_masks_by_index: dict[int, np.ndarray] | None = None
    model = None
    if args.backend == "sam3":
        prompt = args.locate or args.category
        if not prompt:
            parser.error("--backend sam3 requires --locate or --category to specify a concept prompt")
        from evidencescene.perception.sam3_segmenter import SAM3ConceptSegmenter

        seg = SAM3ConceptSegmenter(local_files_only=True)
        seg_res = seg.segment_text(image, prompt, threshold=args.sam3_threshold)
        observation = seg_res.to_semantic_observation(
            source_id="rgb",
            image_bytes_sha256=hashlib.sha256(content).hexdigest(),
            sensor_clock=args.sensor_clock,
            observation_ns=args.observation_ns,
            inference_precision=f"{seg.device}_sam3",
        )
        sam3_masks_by_index = {i: det.mask_bool_hw for i, det in enumerate(seg_res.detections)}
    else:
        model, processor = load_florence()
        observation = detect_view(model, processor, image, content, source_id="rgb", category=args.category,
                                  describe=args.describe or bool(args.mentions), sensor_clock=args.sensor_clock,
                                  observation_ns=args.observation_ns, owner_mask_npz=args.owner_mask_npz, scene_caption=args.scene_caption,
                                  locate=args.locate, cpu_precision=args.cpu_precision)
    if args.compare_depth and any(not 0 <= i < len(observation.candidates) for i in args.compare_depth):
        parser.error("--compare-depth index outside the detected candidate list")
    store = SceneStore("scene")
    snapshot = store.publish_semantics(store.snapshot().cursor, observation)
    if args.depth_npz:
        if sam3_masks_by_index is not None:
            indices = {i for _, i, _ in snapshot.iter_candidates(args.category, query_phrase=args.locate)}
            indices.update(args.compare_depth or ())
            selected_masks = {i: sam3_masks_by_index[i] for i in sorted(indices) if i in sam3_masks_by_index}
            snapshot = ground_precomputed_masks(
                store, snapshot, observation, image, camera_path=args.camera,
                depth_npz=args.depth_npz, camera_frame="rgb_optical",
                masks_by_index=selected_masks, model_tag=observation.model_id,
            )
        else:
            del model
            indices = {i for _, i, _ in snapshot.iter_candidates(args.category, query_phrase=args.locate)}
            indices.update(args.compare_depth or ())
            snapshot = ground_matches(store, snapshot, observation, image, camera_path=args.camera,
                                      depth_npz=args.depth_npz, camera_frame="rgb_optical",
                                      predictor=load_sam_predictor() if indices else None, indices=sorted(indices))
        observation = snapshot.semantic_views[observation.source_id]
    matches = [{"candidate_index": index, **asdict(candidate)}
               for _, index, candidate in snapshot.iter_candidates(args.category, mentions=args.mentions, query_phrase=args.locate)]
    output = {"cursor": asdict(snapshot.cursor), "observation": asdict(observation), "matches": matches}
    region_comparison = None
    preview_matches = matches
    if args.compare_regions:
        try:
            region_comparison = snapshot.compare_image_regions(observation.source_id, observation.observation_id,
                                                               *args.compare_regions)
        except ValueError as error:
            parser.error(str(error))
        region_comparison["cursor"] = asdict(region_comparison["cursor"])
        output["image_region_comparison"] = region_comparison
        preview_matches = [{"candidate_index": i, **asdict(observation.candidates[i])}
                           for i in dict.fromkeys(args.compare_regions)]
    if args.evidence_png:
        write_evidence_view(args.evidence_png, image, snapshot.cursor, observation, preview_matches, region_comparison)
    if args.locate is not None:
        output["query_phrase"] = args.locate
    if args.compare_depth:
        comparison = snapshot.compare_candidate_depths(observation.source_id, observation.observation_id,
                                                       *args.compare_depth)
        output["depth_comparison"] = asdict(comparison)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
