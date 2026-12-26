"""Load the COO authors' released models and run each stage the way their code does.

Their code is imported from data/baseline/coo, not copied. Three things it needs are replaced,
because they only exist for old CUDA setups:
  - maskrcnn_benchmark._C (compiled ops): torchvision's nms and roi_align
  - apex.amp: a no-op, since everything here runs in float32
  - mmf: the four names m4c_coo.py imports from it
"""

import importlib.machinery
import io
import pickle
import sys
import types
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parents[1] / "data"
CODE = ROOT / "baseline" / "coo"
WEIGHTS = ROOT / "baseline" / "weights"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


class Images:
    def __init__(self, path=ROOT / "manga109" / "Manga109_released_2026_05_21.zip"):
        self.zip = zipfile.ZipFile(path)
        self.prefix = path.stem

    def __call__(self, key: str) -> bytes:
        book, index = key.rsplit("_", 1)
        return self.zip.read(f"{self.prefix}/images/{book}/{int(index):03}.jpg")


def _module(name, **attrs):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)
    sys.modules[name].__dict__.update(attrs)
    return sys.modules[name]


# --- Stage 1: MTSv3 detector ---------------------------------------------------------------

def _maskrcnn():
    sys.path.insert(0, str(CODE / "MTSv3"))
    amp = types.SimpleNamespace(float_function=lambda f: f)
    _module("apex", amp=amp)
    import maskrcnn_benchmark

    def roi_align_forward(x, rois, scale, h, w, sampling):
        return torchvision.ops.roi_align(x, rois, (h, w), scale, sampling, aligned=False)

    maskrcnn_benchmark._C = _module(
        "maskrcnn_benchmark._C", nms=torchvision.ops.nms, roi_align_forward=roi_align_forward,
        roi_align_backward=None, roi_pool_forward=None, roi_pool_backward=None)


class Detector:
    MEAN = np.array([102.9801, 115.9465, 122.7717], dtype=np.float32)  # BGR

    def __init__(self):
        _maskrcnn()
        _module("editdistance")  # imported by their script, not used for detection
        sys.path.insert(0, str(CODE / "MTSv3/COO_eval/detect_only"))
        from maskrcnn_benchmark.config import cfg
        from maskrcnn_benchmark.data.transforms.transforms import Resize
        from maskrcnn_benchmark.layers import ROIAlign
        from maskrcnn_benchmark.modeling.detector import build_detection_model
        from maskrcnn_benchmark.structures.image_list import to_image_list
        from maskrcnn_benchmark.utils.model_serialization import load_state_dict
        from prepare_results import nms

        cfg.SOLVER.VALID_DETECT_THRESH, cfg.SEED = 0.4, 456  # both added by their test_net.py
        cfg.merge_from_file(str(CODE / "MTSv3/configs/best_test.yaml"))
        self.model = build_detection_model(cfg)
        load_state_dict(self.model, torch.load(WEIGHTS / "MTSv3.pth", map_location="cpu", weights_only=True)["model"])
        self.model.to(DEVICE).eval()
        self.resize = Resize(cfg.INPUT.MIN_SIZE_TEST, cfg.INPUT.MAX_SIZE_TEST, cfg.INPUT.STRICT_RESIZE)
        self.to_image_list, self.nms = to_image_list, nms
        self.pool = ROIAlign((32, 32), 0.25, 2)

    def _tensor(self, bgr: np.ndarray):
        x = torch.from_numpy((bgr.astype(np.float32) - self.MEAN).transpose(2, 0, 1).copy())
        return self.to_image_list([x], size_divisible=32).to(DEVICE)

    @torch.no_grad()
    def detect(self, jpeg: bytes) -> list[dict]:
        """test_net.py, then COO_eval/detect_only: score above 0.4, then their polygon NMS at 0.2."""
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        resized = image.resize(self.resize.get_size(image.size)[::-1], Image.BILINEAR)
        _, proposals, seg = self.model(self._tensor(np.asarray(resized)[:, :, ::-1]))
        sx, sy = image.width / resized.width, image.height / resized.height
        lines, boxes = [], []
        for polygon, score, box in zip(seg["polygons"][0], seg["scores"][0].tolist(), proposals[0].bbox.tolist()):
            if score > 0.4:
                p = polygon[0]
                lines.append([v for x, y in zip(p[0::2], p[1::2]) for v in (float(int(x * sx)), float(int(y * sy)))] + [score])
                boxes.append([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy])
        keep, seen = self.nms(lines, 0.2), []
        out = []
        for line, box, ok in zip(lines, boxes, keep):
            if ok and line not in seen:
                seen.append(line)
                out.append({"polygon": [list(p) for p in zip(line[0:-1:2], line[1:-1:2])], "score": line[-1], "proposal": box})
        return out

    @torch.no_grad()
    def region_features(self, jpeg: bytes, boxes: list[list[float]]) -> np.ndarray:
        """extract_features_vmb.py --use_gt: the segmentation map pooled to 32x32 inside each box."""
        bgr = cv2.cvtColor(np.array(Image.open(io.BytesIO(jpeg)).convert("RGB")), cv2.COLOR_RGB2BGR).astype(np.float32)
        h, w = bgr.shape[:2]
        scale = 1440 / min(h, w)
        if np.round(scale * max(h, w)) > 4000:
            scale = 4000 / max(h, w)
        resized = cv2.resize(bgr - self.MEAN, None, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(resized.transpose(2, 0, 1).copy())
        seg, _ = self.model.proposal.head(self.model.backbone(self.to_image_list([x], size_divisible=32).to(DEVICE).tensors))
        size = np.array([resized.shape[1] / w, resized.shape[0] / h] * 2, dtype=np.float32)
        rois = torch.from_numpy(np.array(boxes, dtype=np.float32) * size)
        rois = torch.cat([torch.zeros(len(boxes), 1), rois], dim=1).to(DEVICE)
        return self.pool(seg.float(), rois).flatten(1).cpu().numpy()


# --- Stage 2: TRBA recogniser --------------------------------------------------------------

class Reader:
    """TRBA + rotation trick + SAR decoding + hard ROI + 2D attention: the paper's best, 81.2."""

    def __init__(self):
        path = str(CODE / "TRBA")
        sys.path.insert(0, path)
        import modules.prediction
        import modules.transformation
        modules.prediction.device = modules.transformation.device = DEVICE
        if DEVICE.type == "mps":  # Apple GPUs lack grid_sample with border padding: do that one step on the CPU
            modules.transformation.F = types.SimpleNamespace(
                grid_sample=lambda x, grid, **kw: F.grid_sample(x.cpu(), grid.cpu(), **kw).to(DEVICE))
        from model import Model
        sys.path.remove(path)

        chars = (CODE / "COO-data/Onomatopoeia_train_char_set.txt").read_text(encoding="utf-8-sig").splitlines()[0].strip()
        self.vocab = ["[PAD]", "[UNK]", "[SOS]", "[EOS]", " "] + list(chars)
        opt = types.SimpleNamespace(
            Transformation="TPS", FeatureExtraction="ResNet", SequenceModeling="BiLSTM", Prediction="Attn",
            imgH=100, imgW=100, num_fiducial=20, input_channel=3, output_channel=512, hidden_size=256,
            twoD=True, batch_max_length=25, num_class=len(self.vocab), sos_token_index=2, eos_token_index=3)
        self.model = Model(opt)
        state = torch.load(WEIGHTS / "TRBA_2D.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
        self.model.to(DEVICE).eval()

    @staticmethod
    def crop(bgr: np.ndarray, polygon) -> Image.Image:
        """data_for_TRBA.ipynb: the bounding box, saved as JPEG and read back."""
        h, w = bgr.shape[:2]
        xs, ys = zip(*polygon)
        x0, x1 = (int(np.clip(v, 0, w)) for v in (min(xs), max(xs)))
        y0, y1 = (int(np.clip(v, 0, h)) for v in (min(ys), max(ys)))
        x0, y0 = min(x0, w - 1), min(y0, h - 1)
        patch = bgr[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
        return Image.open(io.BytesIO(cv2.imencode(".jpg", patch)[1].tobytes())).convert("RGB")

    @staticmethod
    def _tensor(image):
        x = torch.from_numpy(np.array(image.resize((100, 100), Image.BICUBIC))).permute(2, 0, 1).float() / 255
        return (x - 0.5) / 0.5

    @torch.no_grad()
    def read(self, crops: list[Image.Image]) -> list[str]:
        """test.py --SARdecode: tall crops are also tried turned by 90 and 270 degrees; most confident wins."""
        views = []
        for c in crops:
            tall = c.height > c.width
            views += [self._tensor(v) for v in (
                c, c.transpose(Image.ROTATE_90) if tall else c, c.transpose(Image.ROTATE_270) if tall else c)]
        start = torch.full((len(views),), 2, dtype=torch.long, device=DEVICE)
        probs, ids = self.model(torch.stack(views).to(DEVICE), start, is_train=False).softmax(2).max(2)
        texts = []
        for p3, i3 in zip(probs.cpu().split(3), ids.cpu().split(3)):
            best, text = -1.0, ""
            for p, i in zip(p3, i3):
                end = (i == 3).nonzero()
                n = int(end[0]) if len(end) else len(i)
                confidence = float(p[:n].prod()) if n else 0.0
                if confidence > best:
                    # Their decoder prunes at find("[EOS]"), which is -1 when there is none: that drops the last character.
                    word = "".join(self.vocab[k] for k in i.tolist())
                    best, text = confidence, word[:word.find("[EOS]")].replace("[UNK]", "")
            texts.append(text)
        return texts


# --- Stage 3: M4C-COO linker ---------------------------------------------------------------

class Linker:
    MAX, STEPS, SPECIAL, BOS, EOS, DIVIDER = 75, 12, 5, 1, 2, 4  # default.yaml

    def __init__(self):
        import fasttext
        import transformers.models.bert.modeling_bert as bert

        config = {
            "mmt": {"hidden_size": 768, "num_hidden_layers": 4},
            "lr_scale_frcn": 0.1, "lr_scale_mmt": 1.0,
            "obj": {"mmt_in_dim": 1024, "dropout_prob": 0.1, "remove_obj_frcn": True, "remove_obj_bbox": True},
            "ocr": {"mmt_in_dim": 3972, "dropout_prob": 0.1},
            "classifier": {"type": "linear", "ocr_max_num": self.MAX, "params": {},
                           "ocr_ptr_net": {"hidden_size": 768, "query_key_size": 768}},
        }

        class BaseModel(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config

        class ClassifierLayer(torch.nn.Module):
            def __init__(self, kind, in_dim, out_dim):
                super().__init__()
                self.module = torch.nn.Linear(in_dim, out_dim)

            def forward(self, x):
                return self.module(x)

        class Registry(dict):
            register_model = staticmethod(lambda name: lambda cls: cls)

        registry = Registry(config=types.SimpleNamespace(datasets="coo"), coo_num_final_outputs=self.SPECIAL + self.MAX,
                            coo_answer_processor=types.SimpleNamespace(BOS_IDX=self.BOS))
        for name in ("mmf", "mmf.common", "mmf.models", "mmf.modules", "mmf.utils"):
            _module(name)
        _module("mmf.common.registry", registry=registry)
        _module("mmf.models.base_model", BaseModel=BaseModel)
        _module("mmf.modules.layers", ClassifierLayer=ClassifierLayer)
        _module("mmf.utils.build", build_image_encoder=None)
        _module("omegaconf", OmegaConf=None)
        sys.modules["transformers.modeling_bert"] = bert

        def load(name, file):
            m = _module(name)
            m.__file__ = str(CODE / "M4C-COO/mmf" / file)
            exec(compile(Path(m.__file__).read_text(encoding="utf-8"), m.__file__, "exec"), m.__dict__)
            return m

        self.phoc = load("coo_phoc", "utils/phoc/build_phoc_coo.py").build_phoc_coo
        self.model = load("m4c_coo", "models/m4c_coo.py").M4C_COO(_Config(config))
        self.model.build()
        self.model.load_state_dict(_m4c_state(), strict=True)
        self.model.to(DEVICE).eval()
        self.vectors = fasttext.load_model(str(WEIGHTS / "model_300.bin"))

    def _words(self, text):
        text = text.lower().replace(",", "").replace("?", "").replace("'s", " 's").strip()  # mmf word_tokenize
        return np.mean([self.vectors.get_word_vector(w) for w in text.split(" ")], axis=0), self.phoc(text)

    @torch.no_grad()
    def link(self, pages: list[dict]) -> list[list[list[int]]]:
        """Each page: texts, boxes (x0 y0 x1 y1, relative to the page) and region features. Returns index lists."""
        n = len(pages)
        fast, phoc = torch.zeros(n, self.MAX, 300), torch.zeros(n, self.MAX, 2648)
        feat, box = torch.zeros(n, self.MAX, 1024), torch.zeros(n, self.MAX, 4)
        regions, tokens = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)
        for i, page in enumerate(pages):
            texts = page["texts"] or ["<pad>"]  # their stand-in for a page with no text
            for j, text in enumerate(texts):
                a, b = self._words(text)
                fast[i, j], phoc[i, j] = torch.from_numpy(a), torch.from_numpy(b)
            tokens[i], regions[i] = len(texts), len(page["texts"])
            if page["texts"]:
                feat[i, :len(texts)] = torch.from_numpy(page["features"])
                box[i, :len(texts)] = torch.tensor(page["boxes"])
        count = lambda v: types.SimpleNamespace(max_features=v.to(DEVICE))
        sample = types.SimpleNamespace(
            obj_bbox_coordinates=box.to(DEVICE), ocr_bbox_coordinates=box.to(DEVICE), image_feature_0=feat.to(DEVICE),
            context_feature_0=fast.to(DEVICE), context_feature_1=phoc.to(DEVICE), image_info_0=count(regions),
            context_info_0=count(tokens), train_prev_inds=torch.zeros(n, self.STEPS, dtype=torch.long, device=DEVICE))
        out = []
        for ids in self.model(sample)["scores"].argmax(-1).tolist():
            ids = ids[:ids.index(self.EOS)] if self.EOS in ids else ids
            groups = [[]]
            for k in ids:
                if k == self.DIVIDER:
                    groups.append([])
                else:
                    groups[-1].append(k - self.SPECIAL)
            out.append([g for g in groups if g])
        return out


class _Config(dict):
    """Attribute access over nested dicts, which is all m4c_coo.py needs from OmegaConf."""

    def __getattr__(self, name):
        value = self[name]
        return _Config(value) if isinstance(value, dict) else value


class _TensorsOnly(pickle.Unpickler):
    """The checkpoint also pickles optimizer and config objects. Only tensors are built; the rest become blanks."""

    SAFE = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch", "FloatStorage"),
            ("torch", "LongStorage"), ("torch._utils", "_rebuild_parameter")}

    def find_class(self, module, name):
        if (module, name) in self.SAFE:
            return super().find_class(module, name)
        return type(name, (), {"__init__": lambda self, *a, **k: None, "__setstate__": lambda self, state: None,
                               "__setitem__": lambda self, k, v: None, "append": lambda self, v: None})


def _m4c_state():
    loader = types.SimpleNamespace(Unpickler=_TensorsOnly, load=pickle.load, __name__="tensors_only")
    checkpoint = torch.load(WEIGHTS / "M4C-COO_default.ckpt", map_location="cpu", pickle_module=loader, weights_only=False)
    return {k.removeprefix("module."): v for k, v in checkpoint["model"].items()}
