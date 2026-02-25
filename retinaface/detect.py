"""
Batch Detection Script
- Run detection across all image directories under data/eval/ for each trained model
- Output: results_batch/{model_name}/{dir_name}/{image}.jpg
"""
from __future__ import print_function
import os
import glob
import argparse
import torch
import torch.backends.cudnn as cudnn
import numpy as np
import cv2
from data import cfg_mnet, cfg_re50
from layers.functions.prior_box import PriorBox
from utils.nms.py_cpu_nms import py_cpu_nms
from models.retinaface import RetinaFace
from utils.box_utils import decode, decode_landm


# ===================== CONFIG =====================
MODEL_CONFIGS = [
    {"name": "default", "weight": "./weights/mobilenet0.25_Final.pth"},
]

TEST_IMAGE_ROOT = "./data/eval"
OUTPUT_ROOT = "./results"
# ==================================================


def get_args():
    parser = argparse.ArgumentParser(description='Batch RetinaFace Detection')
    parser.add_argument('--network', default='mobile0.25', help='Backbone network mobile0.25 or resnet50')
    parser.add_argument('--cpu', action="store_true", default=False, help='Use cpu inference')
    parser.add_argument('--confidence_threshold', default=0.02, type=float, help='confidence_threshold')
    parser.add_argument('--top_k', default=5000, type=int, help='top_k')
    parser.add_argument('--nms_threshold', default=0.4, type=float, help='nms_threshold')
    parser.add_argument('--keep_top_k', default=750, type=int, help='keep_top_k')
    parser.add_argument('--vis_thres', default=0.6, type=float, help='visualization_threshold')
    parser.add_argument('--no_landmarks', action='store_true', default=False,
                        help='Skip drawing landmark points (bbox only)')
    return parser.parse_args()


def check_keys(model, pretrained_state_dict):
    ckpt_keys = set(pretrained_state_dict.keys())
    model_keys = set(model.state_dict().keys())
    used_pretrained_keys = model_keys & ckpt_keys
    unused_pretrained_keys = ckpt_keys - model_keys
    missing_keys = model_keys - ckpt_keys
    print('  Missing keys:{}'.format(len(missing_keys)))
    print('  Unused checkpoint keys:{}'.format(len(unused_pretrained_keys)))
    print('  Used keys:{}'.format(len(used_pretrained_keys)))
    assert len(used_pretrained_keys) > 0, 'load NONE from pretrained checkpoint'
    return True


def remove_prefix(state_dict, prefix):
    f = lambda x: x.split(prefix, 1)[-1] if x.startswith(prefix) else x
    return {f(key): value for key, value in state_dict.items()}


def load_model(model, pretrained_path, load_to_cpu):
    print('  Loading pretrained model from {}'.format(pretrained_path))
    if load_to_cpu:
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage)
    else:
        device = torch.cuda.current_device()
        pretrained_dict = torch.load(pretrained_path, map_location=lambda storage, loc: storage.cuda(device))
    if "state_dict" in pretrained_dict.keys():
        pretrained_dict = remove_prefix(pretrained_dict['state_dict'], 'module.')
    else:
        pretrained_dict = remove_prefix(pretrained_dict, 'module.')
    check_keys(model, pretrained_dict)
    model.load_state_dict(pretrained_dict, strict=False)
    return model


def detect_single_image(net, img_raw, cfg, device, args, draw_landmarks=True):
    """Run detection on a single image; returns the annotated image and face count."""
    resize = 1
    img = np.float32(img_raw)
    im_height, im_width, _ = img.shape
    scale = torch.Tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]])
    img -= (104, 117, 123)
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).unsqueeze(0)
    img = img.to(device)
    scale = scale.to(device)

    loc, conf, landms = net(img)

    priorbox = PriorBox(cfg, image_size=(im_height, im_width))
    priors = priorbox.forward()
    priors = priors.to(device)
    prior_data = priors.data
    boxes = decode(loc.data.squeeze(0), prior_data, cfg['variance'])
    boxes = boxes * scale / resize
    boxes = boxes.cpu().numpy()
    scores = conf.squeeze(0).data.cpu().numpy()[:, 1]
    landms_decoded = decode_landm(landms.data.squeeze(0), prior_data, cfg['variance'])
    scale1 = torch.Tensor([img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                           img.shape[3], img.shape[2], img.shape[3], img.shape[2],
                           img.shape[3], img.shape[2]])
    scale1 = scale1.to(device)
    landms_decoded = landms_decoded * scale1 / resize
    landms_decoded = landms_decoded.cpu().numpy()

    # ignore low scores
    inds = np.where(scores > args.confidence_threshold)[0]
    boxes = boxes[inds]
    landms_decoded = landms_decoded[inds]
    scores = scores[inds]

    # keep top-K before NMS
    order = scores.argsort()[::-1][:args.top_k]
    boxes = boxes[order]
    landms_decoded = landms_decoded[order]
    scores = scores[order]

    # do NMS
    dets = np.hstack((boxes, scores[:, np.newaxis])).astype(np.float32, copy=False)
    keep = py_cpu_nms(dets, args.nms_threshold)
    dets = dets[keep, :]
    landms_decoded = landms_decoded[keep]

    # keep top-K faster NMS
    dets = dets[:args.keep_top_k, :]
    landms_decoded = landms_decoded[:args.keep_top_k, :]

    dets = np.concatenate((dets, landms_decoded), axis=1)

    # Keep only the single highest-confidence detection
    if len(dets) > 0:
        best_idx = np.argmax(dets[:, 4])
        dets = dets[best_idx:best_idx+1, :]

    # draw
    result_img = img_raw.copy()
    num_faces = 0
    for b in dets:
        if b[4] < args.vis_thres:
            continue
        num_faces += 1
        text = "{:.4f}".format(b[4])
        b = list(map(int, b))
        cv2.rectangle(result_img, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 2)
        cx = b[0]
        cy = b[1] + 12
        cv2.putText(result_img, text, (cx, cy),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255))
        # landmarks
        if draw_landmarks:
            cv2.circle(result_img, (b[5], b[6]), 1, (0, 0, 255), 4)
            cv2.circle(result_img, (b[7], b[8]), 1, (0, 255, 255), 4)
            cv2.circle(result_img, (b[9], b[10]), 1, (255, 0, 255), 4)
            cv2.circle(result_img, (b[11], b[12]), 1, (0, 255, 0), 4)
            cv2.circle(result_img, (b[13], b[14]), 1, (255, 0, 0), 4)

    return result_img, num_faces


def run_detection(weight_path, test_dir, output_dir, network='mobile0.25',
                  gpu_id=0, vis_thres=0.6, confidence_threshold=0.02,
                  top_k=5000, nms_threshold=0.4, keep_top_k=750, draw_landmarks=True):
    """
    Programmatic entry point for batch detection.

    Args:
        weight_path: path to trained model weights (.pth)
        test_dir: directory containing test images (or subdirectories starting with 'images_')
        output_dir: directory to save detection results
        network: backbone network ('mobile0.25' or 'resnet50')
        gpu_id: GPU device ID
        vis_thres: visualization confidence threshold
        confidence_threshold: detection confidence threshold
        top_k: keep top-K before NMS
        nms_threshold: NMS threshold
        keep_top_k: keep top-K after NMS
    """
    torch.set_grad_enabled(False)

    cfg = cfg_mnet if network == "mobile0.25" else cfg_re50
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    cudnn.benchmark = True

    # Create a simple namespace for detect_single_image compatibility
    class DetArgs:
        pass
    det_args = DetArgs()
    det_args.confidence_threshold = confidence_threshold
    det_args.top_k = top_k
    det_args.nms_threshold = nms_threshold
    det_args.keep_top_k = keep_top_k
    det_args.vis_thres = vis_thres

    if not os.path.exists(weight_path):
        print(f"[ERROR] Weight file not found: {weight_path}")
        return

    print(f"\n{'='*60}")
    print(f"[DETECTION] weight={weight_path}")
    print(f"{'='*60}")

    # Load model
    use_cpu = not torch.cuda.is_available()
    net = RetinaFace(cfg=cfg, phase='test')
    net = load_model(net, weight_path, use_cpu)
    net.eval()
    net = net.to(device)

    # Check if test_dir contains subdirectories starting with 'images_'
    subdirs = sorted([
        d for d in os.listdir(test_dir)
        if os.path.isdir(os.path.join(test_dir, d)) and d.startswith("images_")
    ])

    results = []  # list of (dir_name, num_images, num_faces)

    if subdirs:
        # Process each subdirectory
        print(f"[*] {len(subdirs)} test subdirectories: {subdirs}")
        for dir_name in subdirs:
            dir_path = os.path.join(test_dir, dir_name)
            r = _detect_directory(net, cfg, device, det_args, dir_path,
                                  os.path.join(output_dir, dir_name),
                                  draw_landmarks=draw_landmarks)
            if r is not None:
                results.append(r)
    else:
        # Process test_dir itself as a flat image directory
        r = _detect_directory(net, cfg, device, det_args, test_dir, output_dir,
                              draw_landmarks=draw_landmarks)
        if r is not None:
            results.append(r)

    del net
    torch.cuda.empty_cache()
    print(f"\n[DONE] Detection results: {output_dir}/")

    return results


def _detect_directory(net, cfg, device, args, image_dir, out_dir, draw_landmarks=True):
    """Detect faces in all images within a single directory."""
    image_files = sorted(glob.glob(os.path.join(image_dir, '*.*')))
    image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

    if not image_files:
        print(f"  [{os.path.basename(image_dir)}] No images found, skipping")
        return None

    os.makedirs(out_dir, exist_ok=True)

    total_faces = 0
    for img_path in image_files:
        img_raw = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_raw is None:
            continue

        result_img, num_faces = detect_single_image(net, img_raw, cfg, device, args,
                                                      draw_landmarks=draw_landmarks)
        total_faces += num_faces

        save_path = os.path.join(out_dir, os.path.basename(img_path))
        cv2.imwrite(save_path, result_img)

    dir_name = os.path.basename(image_dir)
    print(f"  [{dir_name}] {len(image_files)} images -> {total_faces} faces detected -> {out_dir}")

    return (dir_name, len(image_files), total_faces)


if __name__ == '__main__':
    args = get_args()
    torch.set_grad_enabled(False)

    cfg = cfg_mnet if args.network == "mobile0.25" else cfg_re50
    device = torch.device("cpu" if args.cpu else "cuda")
    cudnn.benchmark = True

    # Collect test subdirectories matching images_* pattern
    test_dirs = sorted([
        d for d in os.listdir(TEST_IMAGE_ROOT)
        if os.path.isdir(os.path.join(TEST_IMAGE_ROOT, d)) and d.startswith("images_")
    ])
    print(f"[*] {len(test_dirs)} test directories: {test_dirs}")

    for model_cfg in MODEL_CONFIGS:
        model_name = model_cfg["name"]
        weight_path = model_cfg["weight"]

        if not os.path.exists(weight_path):
            print(f"\n[SKIP] {model_name}: weight file not found ({weight_path})")
            continue

        print(f"\n{'='*60}")
        print(f"[MODEL] {model_name}")
        print(f"{'='*60}")

        # Load model
        net = RetinaFace(cfg=cfg, phase='test')
        net = load_model(net, weight_path, args.cpu)
        net.eval()
        net = net.to(device)

        for dir_name in test_dirs:
            dir_path = os.path.join(TEST_IMAGE_ROOT, dir_name)
            image_files = sorted(glob.glob(os.path.join(dir_path, '*.*')))
            image_files = [f for f in image_files if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]

            if not image_files:
                print(f"  [{dir_name}] No images found, skipping")
                continue

            # Output directory
            out_dir = os.path.join(OUTPUT_ROOT, model_name, dir_name)
            os.makedirs(out_dir, exist_ok=True)

            total_faces = 0
            for idx, img_path in enumerate(image_files):
                img_raw = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if img_raw is None:
                    continue

                result_img, num_faces = detect_single_image(net, img_raw, cfg, device, args,
                                                              draw_landmarks=not args.no_landmarks)
                total_faces += num_faces

                save_path = os.path.join(out_dir, os.path.basename(img_path))
                cv2.imwrite(save_path, result_img)

            print(f"  [{dir_name}] {len(image_files)} images → {total_faces} faces detected → {out_dir}")

        # Free GPU memory
        del net
        torch.cuda.empty_cache()

    print(f"\n[DONE] Results saved to: {OUTPUT_ROOT}/")
