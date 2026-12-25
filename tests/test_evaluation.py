"""Unit tests for the evaluation pipeline (no TensorFlow or images needed).

Run:  python -m pytest tests -q
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation import metrics as M
from evaluation.cli import main
from evaluation.consistency import background_consistency, js_divergence
from evaluation.domain import domain_gap, load_mapping
from evaluation.io import Predictions, manifest_from_folder, source_group_id

MAPPING = Path(__file__).resolve().parents[1] / "evaluation" / "configs" / "plantdoc_class_mapping.json"
CLASSES = json.loads((Path(__file__).resolve().parents[1] / "plant_doctor" / "treatments.json").read_text())["class_names"]


def onehot_probs(pred_idx, k, conf=0.9):
    p = np.full((len(pred_idx), k), (1 - conf) / (k - 1))
    p[np.arange(len(pred_idx)), pred_idx] = conf
    return p


def make_pred(y_true, y_pred, classes, name="m", extra=None):
    idx = {c: i for i, c in enumerate(classes)}
    return Predictions([f"img{i}.jpg" for i in range(len(y_true))], np.asarray(y_true, dtype=object),
                       onehot_probs([idx[c] for c in y_pred], len(classes)), list(classes),
                       {"run_name": name}, extra)


def test_metrics_hand_computed():
    labels = ["a", "b", "c"]
    yt = ["a", "a", "b", "b", "c", "c"]
    yp = ["a", "b", "b", "b", "c", "a"]
    s = M.summary_metrics(yt, yp, labels)
    # a: P=1/2 R=1/2 ; b: P=2/3 R=1 ; c: P=1 R=1/2
    assert s["accuracy"] == pytest.approx(4 / 6)
    assert s["macro_precision"] == pytest.approx((0.5 + 2 / 3 + 1) / 3)
    assert s["macro_recall"] == pytest.approx((0.5 + 1 + 0.5) / 3)
    f = [0.5, 2 * (2 / 3) / (2 / 3 + 1), 2 * 0.5 / 1.5]
    assert s["macro_f1"] == pytest.approx(sum(f) / 3)
    cm = M.confusion(yt, yp, labels)
    assert cm.loc["c", "a"] == 1 and cm.to_numpy().sum() == 6


def test_macro_ignores_absent_classes_and_flags_never_predicted():
    labels = ["a", "b", "z"]
    s = M.summary_metrics(["a", "b"], ["a", "a"], labels)
    assert s["n_classes_with_support"] == 2
    pc = M.per_class_report(["a", "b"], ["a", "a"], labels).set_index("class")
    assert pc.loc["z", "flag"] == "no_support" and pc.loc["b", "flag"] == "never_predicted"


def test_mcnemar_exact():
    yt = ["a"] * 10
    a = ["a"] * 10
    b = ["a"] * 2 + ["b"] * 8  # A right & B wrong on 8, reverse 0
    r = M.mcnemar_test(yt, a, b)
    assert r["a_right_b_wrong"] == 8 and r["a_wrong_b_right"] == 0
    assert r["p_value"] == pytest.approx(2 / 2 ** 8)
    assert M.mcnemar_test(yt, a, a)["p_value"] == 1.0


def test_bootstrap_ci_contains_point():
    rng = np.random.default_rng(1)
    yt = rng.choice(list("abc"), 300)
    yp = np.where(rng.random(300) < 0.8, yt, rng.choice(list("abc"), 300))
    lo, hi = M.bootstrap_ci(yt, yp, list("abc"), "accuracy", n_boot=300)
    acc = (yt == yp).mean()
    assert lo <= acc <= hi and hi - lo < 0.15


def test_ece_perfect_calibration_zero():
    probs = np.eye(3)[[0, 1, 2, 0]]
    assert M.expected_calibration_error(probs, np.array([0, 1, 2, 0])) == pytest.approx(0)


def test_domain_gap_protocols():
    assert len(load_mapping(MAPPING)) == 19
    mapping = load_mapping(MAPPING, include_low_support=False)
    shared = [c for c in CLASSES if c in mapping]
    assert len(shared) == 18 and "Tomato__Target_Spot" not in shared
    # internal: perfect on shared classes
    internal = make_pred(shared, shared, CLASSES, "mv2")
    # external: PlantDoc names; half right, rest predicted as non-shared Target_Spot
    ext_true = [mapping[c] for c in shared] + ["Blueberry leaf"]  # Blueberry is unshared -> dropped
    ext_pred = [c if i % 2 == 0 else "Tomato__Target_Spot" for i, c in enumerate(shared)] + ["Apple___healthy"]
    external = make_pred(ext_true, ext_pred, CLASSES, "mv2")
    res = domain_gap(internal, external, mapping)
    assert res["n_external"] == 18 and res["external_dropped_unshared"] == 1
    full = res["protocols"]["full"]["gap"]["accuracy"]
    assert full["internal"] == 1.0 and full["external"] == pytest.approx(9 / 18)
    assert full["gap_abs"] == pytest.approx(0.5)
    # restricted: Target_Spot is not allowed, so the runner-up shared class is chosen
    assert res["protocols"]["restricted"]["external"]["n_images"] == 18
    assert res["external_predicted_outside_shared"] == pytest.approx(0.5)
    no_healthy = load_mapping(MAPPING, include_assumed_healthy=False, include_low_support=False)
    assert len(no_healthy) == 15


def test_background_consistency():
    classes = ["a", "b"]
    orig = make_pred(["a", "a", "b", "b"], ["a", "a", "b", "b"], classes,
                     extra=pd.DataFrame({"image_id": ["1", "2", "3", "4"]}))
    var = make_pred(["a", "a", "b", "b"], ["a", "b", "b", "b"], classes,
                    extra=pd.DataFrame({"image_id": ["1", "2", "3", "4"]}))
    s, pc = background_consistency(orig, var)
    assert s["flip_rate"] == 0.25 and s["accuracy_drop"] == 0.25
    assert pc.iloc[0]["class"] == "a"  # most sensitive class first
    assert js_divergence(np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]))[0] == pytest.approx(math.log(2), rel=1e-6)


def test_predictions_roundtrip_and_cli(tmp_path):
    classes = ["a", "b", "c"]
    rng = np.random.default_rng(0)
    yt = rng.choice(classes, 120)
    p1 = make_pred(yt, np.where(rng.random(120) < 0.7, yt, "a"), classes, "base")
    p2 = make_pred(yt, np.where(rng.random(120) < 0.9, yt, "a"), classes, "abcl")
    f1, f2 = tmp_path / "base.csv", tmp_path / "abcl.csv"
    p1.save(f1); p2.save(f2)
    back = Predictions.load(f1)
    assert back.class_names == classes and (back.y_pred == p1.y_pred).all()
    main(["evaluate", "--pred", str(f1), "--out-dir", str(tmp_path / "ev"), "--bootstrap", "50"])
    assert (tmp_path / "ev" / "confusion_matrix.png").exists()
    main(["compare", "--pred", str(f1), str(f2), "--out-dir", str(tmp_path / "cmp"), "--bootstrap", "50"])
    sig = pd.read_csv(tmp_path / "cmp" / "significance.csv")
    assert sig.loc[0, "delta_macro_f1"] > 0


def test_manifest_ignores_nested_copy(tmp_path):
    (tmp_path / "cls_a").mkdir(); (tmp_path / "Dataset" / "cls_a").mkdir(parents=True)
    (tmp_path / "cls_a" / "x.jpg").write_bytes(b"0")
    (tmp_path / "Dataset" / "cls_a" / "y.jpg").write_bytes(b"0")
    df = manifest_from_folder(tmp_path)
    assert df["label"].tolist() == ["cls_a"]  # 'Dataset' holds no direct images -> not a class


def test_source_group_id_strips_augmentation():
    a = source_group_id("x/61373045___FREC_Scab 3430.JPG", "Apple___Apple_scab")
    for suf in ("_270deg", "_90deg", "_new30degFlipLR", "_flipTB"):
        assert source_group_id(f"x/61373045___FREC_Scab 3430{suf}.JPG", "Apple___Apple_scab") == a
    assert source_group_id("x/other.JPG", "Apple___Apple_scab") != a


def test_manifest_merge_duplicates(tmp_path):
    for c, f in (("a", "x.jpg"), ("a", "y.jpg"), ("a", "z.jpg")):
        (tmp_path / c).mkdir(exist_ok=True)
    (tmp_path / "a" / "x.jpg").write_bytes(b"same"); (tmp_path / "a" / "y.jpg").write_bytes(b"same")
    (tmp_path / "a" / "z.jpg").write_bytes(b"other")
    out = tmp_path / "m.csv"
    main(["manifest", "--root", str(tmp_path), "--merge-duplicates", "--out", str(out)])
    df = pd.read_csv(out).set_index("filepath")
    g = {Path(k).name: v for k, v in df["group_id"].items()}
    assert g["x.jpg"] == g["y.jpg"] != g["z.jpg"]


def test_mapping_matches_frozen_dataset_mapping():
    """The evaluator's 19 shared classes are exactly those of experiments/dataset/class_mapping.json."""
    ds = Path(__file__).resolve().parents[1] / "experiments" / "dataset" / "class_mapping.json"
    if not ds.exists():
        pytest.skip("experiments/dataset not on this branch")
    frozen = {k: v["class"] for k, v in json.loads(ds.read_text())["plantdoc_to_plantvillage"].items()}
    mine = {v: k for k, v in load_mapping(MAPPING).items()}
    assert mine == frozen


def test_torch_checkpoint_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from torchvision import models
    from evaluation.predict import predict_manifest_torch, torch_transform
    torch.manual_seed(0)
    model = models.mobilenet_v2(weights=None, num_classes=3).eval()
    ckpt = tmp_path / "best_model.pt"
    torch.save({"model_state_dict": model.state_dict(), "epoch": 1}, ckpt)
    paths = []
    for i in range(4):
        p = tmp_path / f"{i}.png"
        Image.fromarray(np.random.default_rng(i).integers(0, 255, (60, 80, 3), dtype=np.uint8)).save(p)
        paths.append(str(p))
    man = pd.DataFrame({"filepath": paths, "label": ["a", "b", "c", "a"]})
    pred = predict_manifest_torch(str(ckpt), man, ["a", "b", "c"], "mobilenet_v2", batch_size=3)
    tf = torch_transform("mobilenet_v2")
    with torch.no_grad():
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])
        ref = torch.softmax(model(x).double(), 1).numpy()
    assert np.allclose(pred.probs, ref) and pred.meta["checkpoint_info"]["epoch"] == 1
