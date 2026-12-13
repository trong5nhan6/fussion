"""Kiểm tra nhanh (không tải trọng số): python -m pytest tests -q"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from milk10k import NUM_CLASSES  # noqa: E402
from milk10k.config import load_config  # noqa: E402
from milk10k.data import MetadataEncoder, load_test_df, load_train_df  # noqa: E402
from milk10k.data.transforms import build_transforms  # noqa: E402
from milk10k.losses import FocalLoss, class_weights  # noqa: E402
from milk10k.metrics import compute_metrics  # noqa: E402
from milk10k.models import build_model  # noqa: E402

BASELINES = sorted((ROOT / "configs" / "baselines").glob("*.yaml"))


@pytest.mark.parametrize("cfg_path", BASELINES, ids=lambda p: p.stem)
def test_baseline_forward(cfg_path):
    cfg = load_config(cfg_path, ["model.pretrained=false"])
    model = build_model(cfg, meta_dim=33).eval()
    s = cfg["data"]["img_size"]
    batch = {"images": {v: torch.randn(2, 3, s, s) for v in cfg["model"]["views"]},
             "meta": torch.randn(2, 33)}
    with torch.no_grad():
        assert model(batch).shape == (2, NUM_CLASSES)


def test_transforms_keep_aspect_and_square():
    img = Image.new("RGB", (600, 450), (255, 255, 255))
    x = build_transforms(320, train=False)(img)
    assert x.shape == (3, 320, 320)
    # 450/600*320 = 240 hàng ảnh thật, 40 hàng pad mỗi phía (ảnh trắng -> giá trị dương sau normalize)
    assert x[:, 40:280].min() > 0 and x[:, :40].max() < 0


def test_metadata_encoder():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    df, test = load_train_df(cfg), load_test_df(cfg)
    enc = MetadataEncoder().fit(df)
    X, Xt = enc.transform(df), enc.transform(test)
    assert X.shape == (len(df), enc.dim) and Xt.shape[1] == enc.dim
    assert np.isfinite(X).all() and np.isfinite(Xt).all()


def test_folds_no_leak():
    df = load_train_df(load_config(ROOT / "configs" / "default.yaml"))
    assert df.lesion_id.is_unique and set(df.fold) == {0, 1, 2, 3, 4}
    assert (df.groupby("label").fold.nunique() == 5).all()  # mọi lớp có mặt ở mọi fold


def test_focal_and_metrics():
    w = class_weights(np.array([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), "sqrt_inv")
    loss = FocalLoss(w)(torch.randn(4, NUM_CLASSES, requires_grad=True), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    y = np.arange(NUM_CLASSES)
    m = compute_metrics(y, np.eye(NUM_CLASSES))
    assert m["dice"] == 1.0 and m["auc"] == 1.0 and m["ap"] == 1.0 and m["sensitivity"] == 1.0


@pytest.mark.parametrize("views", [[], ["clin", "clin"], ["dermoscopy"]])
def test_invalid_views_rejected(views):
    cfg = load_config(ROOT / "configs" / "default.yaml", ["model.pretrained=false", "model.backbone=resnet18"])
    cfg["model"]["views"] = views
    with pytest.raises(ValueError):
        build_model(cfg)


@pytest.mark.parametrize("views", [["clin"], ["derm"], ["clin", "derm"]])
def test_views_ablation_forward(views):
    cfg = load_config(ROOT / "configs" / "default.yaml",
                      ["model.pretrained=false", "model.backbone=resnet18", f"model.views=[{','.join(views)}]"])
    model = build_model(cfg).eval()
    batch = {"images": {v: torch.randn(2, 3, 64, 64) for v in ("clin", "derm")}}  # dư view vẫn chỉ dùng view đã chọn
    with torch.no_grad():
        assert model(batch).shape == (2, NUM_CLASSES)
    assert model.head[0].in_features == model.encoder.num_features * len(views)   # MLP 2 lớp: Linear đầu tiên
    assert model.head[-1].out_features == NUM_CLASSES


# ---------------------------------------------------------------- imbalance
from milk10k.engine import make_sampler  # noqa: E402
from milk10k.losses import LogitAdjustedLoss, build_loss  # noqa: E402

LABELS = np.array([0] * 900 + [1] * 90 + [2] * 9 + list(range(3, NUM_CLASSES)))


def test_effective_num_between_none_and_inv():
    inv = class_weights(LABELS, "inv").numpy()
    cb = class_weights(LABELS, "effective_num", beta=0.999).numpy()
    cb_near_inv = class_weights(LABELS, "effective_num", beta=0.999999).numpy()
    ratio = lambda w: w[2] / w[0]  # noqa: E731  lớp hiếm / lớp lớn
    assert 1 < ratio(cb) < ratio(inv)
    assert np.allclose(cb_near_inv, inv, rtol=1e-2)


def test_logit_adjusted_tau0_equals_ce():
    logits, y = torch.randn(8, NUM_CLASSES), torch.randint(0, NUM_CLASSES, (8,))
    prior = torch.full((NUM_CLASSES,), 1 / NUM_CLASSES)
    la = LogitAdjustedLoss(torch.rand(NUM_CLASSES) + 0.01, tau=0.0)(logits, y)
    assert torch.allclose(la, torch.nn.functional.cross_entropy(logits, y))
    # prior đều -> dịch logit một hằng số -> loss không đổi
    assert torch.allclose(LogitAdjustedLoss(prior, tau=1.0)(logits, y), torch.nn.functional.cross_entropy(logits, y))


@pytest.mark.parametrize("name", ["ce", "focal", "logit_adjusted"])
def test_build_loss_all(name):
    cfg = {"loss": {"name": name, "class_weight": "effective_num", "la_tau": 1.0}}
    loss = build_loss(cfg, LABELS)(torch.randn(4, NUM_CLASSES), torch.tensor([0, 1, 2, 3]))
    assert torch.isfinite(loss)


@pytest.mark.parametrize("q", [0.0, 0.5, 1.0])
def test_sampler_q_class_mass(q):
    s = make_sampler(LABELS, q)
    w = s.weights.numpy()
    mass = np.array([w[LABELS == c].sum() for c in range(NUM_CLASSES)])
    counts = np.bincount(LABELS, minlength=NUM_CLASSES)
    expected = counts ** (1 - q)
    assert np.allclose(mass / mass.sum(), expected / expected.sum())
    assert make_sampler(LABELS, None) is None


def test_overlay_config_merge_and_tag():
    cfg = load_config([ROOT / "configs/baselines/vit_small.yaml", ROOT / "configs/imbalance/crt.yaml"])
    assert cfg["name"] == "vit_small" and cfg["tag"] == "crt"
    assert cfg["crt"]["enabled"] and cfg["loss"]["class_weight"] == "none"
    assert cfg["data"]["img_size"] == 224  # giữ nguyên phần của baseline


@pytest.mark.parametrize("ov", sorted((ROOT / "configs" / "imbalance").glob("*.yaml")), ids=lambda p: p.stem)
def test_imbalance_overlays_valid(ov):
    cfg = load_config([ROOT / "configs/default.yaml", ov])
    assert torch.isfinite(build_loss(cfg, LABELS)(torch.randn(4, NUM_CLASSES), torch.tensor([0, 1, 2, 3])))
    make_sampler(LABELS, cfg["train"].get("sampler_q"))


# ---------------------------------------------------------------- metric ISIC + file nộp
import pandas as pd  # noqa: E402

from milk10k import CLASSES  # noqa: E402
from milk10k.inference import validate_submission  # noqa: E402
from milk10k.metrics import postprocess  # noqa: E402


def test_postprocess_top1_exactly_one_positive():
    p = torch.softmax(torch.randn(200, NUM_CLASSES), 1).numpy().astype(np.float64)
    s = postprocess(p, "top1")
    assert ((s > 0.5).sum(axis=1) == 1).all()
    assert (s.argmax(1) == p.argmax(1)).all() and s.min() >= 0 and s.max() <= 1


def test_isic_freebie_and_threshold():
    # Lớp không có mẫu dương và không dự đoán dương -> sensitivity/dice = 1.0 (quy ước ISIC)
    y = np.zeros(4, dtype=int)
    p = np.zeros((4, NUM_CLASSES))
    p[:, 0] = 0.9
    m = compute_metrics(y, p, "softmax")
    assert m["per_class"]["BCC"]["dice"] == 1.0 and m["per_class"]["AKIEC"]["dice"] == 1.0
    p[:, 0] = 0.5  # đúng 0.5 KHÔNG tính là dương (.gt(0.5))
    assert compute_metrics(y, p, "softmax")["per_class"]["AKIEC"]["sensitivity"] == 0.0


def test_validate_submission():
    ids = [f"IL_{i}" for i in range(3)]
    sub = pd.DataFrame(np.full((3, NUM_CLASSES), 0.1), columns=CLASSES)
    sub.insert(0, "lesion_id", ids)
    validate_submission(sub, ids)
    with pytest.raises(ValueError):
        validate_submission(sub.assign(BCC=1.5), ids)
    with pytest.raises(ValueError):
        validate_submission(sub.iloc[:2], ids)


# ---------------------------------------------------------------- run_grid (notebook Kaggle)
import yaml  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import run_grid  # noqa: E402


def _exp(name):
    return yaml.safe_load((ROOT / "experiments" / name).read_text(encoding="utf-8"))


def test_stage1_grid_order_and_names():
    jobs = run_grid.build_jobs(_exp("stage1_baselines.yaml"), "configs/env/kaggle_t4.yaml")
    assert len(jobs) == 15   # 5 backbone (thêm dinov2_base) x 3 nhánh ảnh
    # mỗi backbone: clin -> derm -> clin+derm
    assert [j.name for j in jobs[:3]] == ["resnet152__ce_sqrtinv__clin", "resnet152__ce_sqrtinv__derm",
                                          "resnet152__ce_sqrtinv__clin+derm"]


def test_stage2_grid_filter_and_effective_config():
    jobs = run_grid.build_jobs(_exp("stage2_imbalance.yaml"), "configs/env/kaggle_t4.yaml", ["resnet152"])
    assert len(jobs) == 30 and len({j.name for j in jobs}) == 30   # 10 overlay (9 + bce) x 3 nhánh ảnh
    j = next(j for j in jobs if j.name == "resnet152__crt__derm")
    cfg = load_config([ROOT / c for c in j.configs], j.sets)
    assert cfg["crt"]["enabled"] and cfg["model"]["views"] == ["derm"]
    assert cfg["train"]["batch_size"] == 8 and cfg["model"]["grad_checkpointing"] is False  # riêng backbone > env
    assert cfg["keep_checkpoints"] is False and cfg["tag"] == "crt"
    with pytest.raises(SystemExit):
        run_grid.build_jobs(_exp("stage2_imbalance.yaml"), None, ["resnet50"])


def test_restore_and_done(tmp_path):
    prev, out = tmp_path / "prev", tmp_path / "out"
    for name, files in [("a__t__clin", ["metrics.json", "submission.csv", "fold0/best.pt"]),
                        ("b__t__clin", ["metrics.json"])]:  # b dở dang -> không khôi phục
        for f in files:
            (prev / name / f).parent.mkdir(parents=True, exist_ok=True)
            (prev / name / f).write_text("{}")
    out.mkdir()
    assert run_grid.restore([prev], out, names={"x__t__clin"}) == 0      # chỉ chép run thuộc lưới đang chạy
    assert run_grid.restore([prev], out) == 1
    assert run_grid.is_done(out / "a__t__clin") and not (out / "a__t__clin" / "fold0" / "best.pt").exists()
    assert not (out / "b__t__clin").exists()


def test_grid_suffix_and_cli_override_priority():
    jobs = run_grid.build_jobs(_exp("stage1_baselines.yaml"), "configs/env/kaggle_t4.yaml", ["resnet152"],
                               ["train.batch_size=4", "train.epochs=30"], suffix="ep30")
    assert jobs[0].name == "resnet152__ce_sqrtinv__clin__ep30"
    cfg = load_config([ROOT / c for c in jobs[0].configs], jobs[0].sets)
    assert cfg["train"]["batch_size"] == 4 and cfg["train"]["epochs"] == 30  # override notebook > riêng backbone
    assert "data.img_size" in run_grid.effective_table(jobs)


# ---------------------------------------------------------------- multimodal MoE (A, B, C, D)
from milk10k.models.moe import TokenEncoder  # noqa: E402


def _moe(arch, views, extra=()):
    cfg = load_config([ROOT / "configs/default.yaml", ROOT / f"configs/moe/{arch}.yaml"],
                      ["model.pretrained=false", "model.backbone=resnet18", f"model.views=[{','.join(views)}]", *extra])
    return cfg, build_model(cfg, 34)


@pytest.mark.parametrize("arch", list("ABCDE"))
@pytest.mark.parametrize("views", [["clin"], ["derm"], ["clin", "derm"]], ids=["clin", "derm", "clin+derm"])
def test_moe_forward_loss_backward(arch, views):
    cfg, m = _moe(arch, views)
    m.set_class_prior(torch.full((NUM_CLASSES,), 1 / NUM_CLASSES))
    batch = {"images": {v: torch.randn(4, 3, 64, 64) for v in views}, "meta": torch.randn(4, 34)}
    y = torch.tensor([0, 1, 6, 10])
    m.train()
    logits = m(batch)
    assert logits.shape == (4, NUM_CLASSES)
    loss = m.compute_loss(logits, y, build_loss(cfg, LABELS))
    assert torch.isfinite(loss)
    loss.backward()
    assert m.tokens.encoder.conv1.weight.grad is not None          # gradient tới backbone
    m.eval()
    p = m(batch).float().softmax(1)
    assert torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)
    keys = set(m.last_explain)
    n_tok = len(views) + 2
    expected = {"A": {f"gate_{t}" for t in [*views, "demo", "monet"]},
                "B": {f"expert_{t}" for t in ["cls", *views, "demo", "monet"]}, "E": set()}
    expected.update(C=expected["B"], D=expected["A"])
    assert keys == expected[arch]
    if arch in "AD":
        g = torch.stack([m.last_explain[f"gate_{t}"] for t in [*views, "demo", "monet"]], 1)
        assert g.shape == (4, n_tok) and torch.allclose(g.sum(1), torch.ones(4), atol=1e-5)


def test_moe_longtail_heads_and_prior():
    _, m = _moe("C", ["derm"], ["moe.lt_taus=[0.0,0.5,1.0]"])
    assert len(m.head.heads) == 3 and m.head.taus == [0.0, 0.5, 1.0]
    prior = torch.tensor([0.5] + [0.05] * 10)
    m.set_class_prior(prior)
    assert torch.allclose(m.head.log_prior.exp(), prior)
    assert m.head_module() is m.head


def test_modality_dropout_keeps_one_token():
    enc = TokenEncoder("resnet18", ["clin", "derm"], False, 64, 32, False, modality_dropout=1.0, dropout=0.0)
    enc.train()
    x = enc({"images": {v: torch.randn(6, 3, 64, 64) for v in ("clin", "derm")}, "meta": torch.randn(6, 34)})
    missing = enc.missing + enc.type_emb
    is_missing = torch.isclose(x, missing.expand_as(x), atol=1e-6).all(-1)   # [6, 4]
    assert (is_missing.sum(1) == 3).all()   # p=1: che hết, rồi giữ lại đúng 1 nguồn


def test_moe_param_groups_split_backbone():
    _, m = _moe("B", ["clin", "derm"], ["moe.fusion_lr_mult=2.0"])
    g_enc, g_rest = m.param_groups(1e-4, 0.1)
    assert g_enc["lr"] == pytest.approx(1e-5) and g_rest["lr"] == pytest.approx(2e-4)
    n_all = sum(1 for _ in m.parameters())
    assert len(list(g_enc["params"])) + len(g_rest["params"]) == n_all


def test_stage3_grid_longtail_uses_only_sampler_overlays():
    exp = _exp("stage3_moe.yaml")
    jobs = run_grid.build_jobs(exp, "configs/env/kaggle_t4.yaml", ["vit_base"], suffix="",
                               only_archs=["A", "C"], only_overlays=["ce_sqrt_inv", "sampler_q05"],
                               only_views=["clin+derm"])
    names = sorted(j.name for j in jobs)
    assert names == sorted(["vit_base__A__ce_sqrtinv__clin+derm", "vit_base__A__samp_q05__clin+derm",
                            "vit_base__C__lt__clin+derm", "vit_base__C__samp_q05__clin+derm"])
    j = next(j for j in jobs if j.name == "vit_base__C__samp_q05__clin+derm")
    cfg = load_config([ROOT / c for c in j.configs], j.sets)
    assert cfg["model"]["name"] == "moe" and cfg["model"]["arch"] == "C" and cfg["train"]["sampler_q"] == 0.5
    with pytest.raises(SystemExit):
        run_grid.build_jobs(exp, None, only_archs=["F"])


def test_moe_E_is_concat_with_longtail():
    from milk10k.models.moe import ConcatFusion
    _, m = _moe("E", ["clin", "derm"])
    assert isinstance(m.fusion, ConcatFusion) and m.longtail and len(m.head.heads) == 3
    assert m.fusion.aux_loss is None                                   # không có load-balancing
    jobs = run_grid.build_jobs(_exp("stage3_moe.yaml"), None, ["vit_base"], only_archs=["E"],
                               only_overlays=["ce_sqrt_inv", "sampler_q05"], only_views=["derm"])
    assert sorted(j.name for j in jobs) == ["vit_base__E__lt__derm", "vit_base__E__samp_q05__derm"]


# ---------------------------------------------------------------- BCE / sigmoid / resize / aug / drop path (stage 4)
from PIL import Image as _Image  # noqa: E402

from milk10k.data.transforms import build_transforms as _bt  # noqa: E402
from milk10k.engine import nll  # noqa: E402
from milk10k.losses import PosWeightedBCE, bce_pos_weight  # noqa: E402
from milk10k.metrics import output_activation, resolve_postprocess  # noqa: E402


def test_bce_pos_weight_and_loss():
    w = bce_pos_weight(LABELS, 10.0)
    assert w[0] < 1.0 + 1e-6 or w[0] == pytest.approx((len(LABELS) - 900) / 900)   # lớp lớn: trọng số nhỏ
    assert w.max() == pytest.approx(10.0)                                          # bị chặn ở 10
    loss = PosWeightedBCE(w)(torch.randn(4, NUM_CLASSES, requires_grad=True), torch.tensor([0, 1, 2, 3]))
    loss.backward()
    assert torch.isfinite(loss)
    assert build_loss({"loss": {"name": "bce", "pos_weight_clip": 0}}, LABELS).pos_weight is None


def test_postprocess_auto_and_sigmoid():
    assert resolve_postprocess({"loss": {"name": "bce"}, "predict": {"postprocess": "auto"}}) == "sigmoid"
    assert resolve_postprocess({"loss": {"name": "ce"}, "predict": {"postprocess": "auto"}}) == "top1"
    assert resolve_postprocess({"loss": {"name": "ce"}, "predict": {"postprocess": "top1"}}) == "top1"
    assert output_activation({"loss": {"name": "bce"}}) == "sigmoid"
    with pytest.raises(ValueError):
        resolve_postprocess({"loss": {"name": "ce"}, "predict": {"postprocess": "sigmoid"}})
    p = np.full((2, NUM_CLASSES), 0.1); p[0, [1, 9]] = 0.8        # sigmoid: 2 lớp dương ở lesion 0
    assert (postprocess(p, "sigmoid") == p).all()
    m = compute_metrics(np.array([1, 0]), p, "sigmoid")
    assert m["per_class"]["BCC"]["sensitivity"] == 1.0 and m["per_class"]["SCCKA"]["specificity"] < 1.0
    assert np.isfinite(nll(p, np.array([1, 0]), "sigmoid"))


@pytest.mark.parametrize("resize", ["pad", "squash"])
@pytest.mark.parametrize("aug", ["basic", "strong"])
def test_transforms_resize_aug(resize, aug):
    im = _Image.new("RGB", (600, 450), (255, 255, 255))
    for train in (True, False):
        x = _bt(224, train, resize=resize, aug=aug)(im)
        assert x.shape == (3, 224, 224) and torch.isfinite(x).all()
    val = _bt(224, False, resize=resize, aug=aug)(im)
    has_pad = (val[:, :20] < 0).all()            # pad đen ở mép trên (âm sau normalize), squash thì không
    assert bool(has_pad) == (resize == "pad")
    with pytest.raises(ValueError):
        _bt(224, False, resize="crop")


def test_drop_path_and_bce_longtail_guard(tmp_path):
    cfg = load_config(ROOT / "configs/default.yaml", ["model.pretrained=false", "model.backbone=vit_tiny_patch16_224",
                                                     "model.drop_path_rate=0.1", "data.img_size=64"])
    m = build_model(cfg)
    assert any(type(x).__name__ == "DropPath" for x in m.modules())
    cfg_lt = load_config([ROOT / "configs/default.yaml", ROOT / "configs/moe/D.yaml", ROOT / "configs/imbalance/bce.yaml"])
    from milk10k.metrics import output_activation as oa
    assert oa(cfg_lt) == "sigmoid"     # engine sẽ báo lỗi khi gặp tổ hợp này với hướng long-tail


@pytest.mark.parametrize("ov", sorted((ROOT / "configs" / "ablation").glob("*.yaml")), ids=lambda p: p.stem)
def test_ablation_overlays_valid(ov):
    cfg = load_config([ROOT / "configs/baselines/vit_base.yaml", ov])
    assert cfg["tag"] == yaml.safe_load(ov.read_text(encoding="utf-8"))["tag"]
    assert torch.isfinite(build_loss(cfg, LABELS)(torch.randn(4, NUM_CLASSES), torch.tensor([0, 1, 2, 3])))


def test_grid_skip_lt_base_and_inherited_sampler():
    exp = _exp("stage3_moe.yaml")
    jobs = run_grid.build_jobs(exp, None, ["vit_base"], only_archs=["B", "D"], only_overlays=["r5_all", "r5_nobce"],
                               only_views=["clin+derm"], lt_base=False)
    assert sorted(j.name for j in jobs) == ["vit_base__B__r5_all__clin+derm", "vit_base__B__r5_nobce__clin+derm",
                                            "vit_base__D__r5_nobce__clin+derm"]
    jobs4 = run_grid.build_jobs(_exp("stage4_ablation.yaml"), None, ["vit_base"], only_views=["clin+derm"])
    assert [j.name.split("__")[1] for j in jobs4] == ["r1_bce", "r2_squash", "r3_aug", "r4_lr", "r5_all"]


# ---------------------------------------------------------------- DINOv2 + concat MLP, full_data
@pytest.mark.parametrize("concat_meta", [False, True])
def test_concat_mlp_dinov2(concat_meta):
    cfg = load_config(ROOT / "configs/baselines/dinov2_base.yaml",
                      ["model.pretrained=false", f"model.concat_meta={str(concat_meta).lower()}"])
    m = build_model(cfg, 34).eval()
    assert m.encoder.num_features == 768 and m.uses_metadata == concat_meta
    lin1, lin2 = [x for x in m.head if isinstance(x, torch.nn.Linear)]
    assert lin1.in_features == 768 * 2 + (34 if concat_meta else 0) and lin2.out_features == NUM_CLASSES   # MLP 2 lớp
    batch = {"images": {v: torch.randn(2, 3, 224, 224) for v in ("clin", "derm")}, "meta": torch.randn(2, 34)}
    with torch.no_grad():
        assert m(batch).shape == (2, NUM_CLASSES)


def test_dinov2_img_size_multiple_of_14():
    for size in (224, 336):
        cfg = load_config(ROOT / "configs/baselines/dinov2_base.yaml",
                          ["model.pretrained=false", f"data.img_size={size}", "model.views=[derm]"])
        m = build_model(cfg).eval()
        with torch.no_grad():
            assert m({"images": {"derm": torch.randn(1, 3, size, size)}}).shape == (1, NUM_CLASSES)


@pytest.mark.parametrize("n", [None, 0, 4, 12])
def test_dinov2_trainable_blocks(n):
    v = "null" if n is None else n
    cfg = load_config(ROOT / "configs/baselines/dinov2_base.yaml", ["model.pretrained=false", f"model.trainable_blocks={v}"])
    e = build_model(cfg).encoder
    trainable = [any(p.requires_grad for p in b.parameters()) for b in e.blocks]
    if n is None or n == 12:                        # 12/12 block = fine-tune toàn bộ, kể cả patch embed
        assert all(p.requires_grad for p in e.parameters())
        assert all(trainable) and all(p.requires_grad for p in e.patch_embed.parameters())
    else:
        assert trainable == [False] * (12 - n) + [True] * n
        assert not any(p.requires_grad for p in e.patch_embed.parameters()) and e.norm.weight.requires_grad
    # mặc định của config DINOv2 là 4 block cuối
    assert load_config(ROOT / "configs/baselines/dinov2_base.yaml")["model"]["trainable_blocks"] == 4


@pytest.mark.parametrize("cfg_name", ["swin_base", "cnn_convnext_base", "cnn_resnet152"])
def test_trainable_stages_other_backbones(cfg_name):
    cfg = load_config(ROOT / f"configs/baselines/{cfg_name}.yaml", ["model.pretrained=false", "model.trainable_blocks=1"])
    e = build_model(cfg).encoder
    n_tr, n_all = (sum(p.numel() for p in e.parameters() if p.requires_grad), sum(p.numel() for p in e.parameters()))
    assert 0 < n_tr < n_all


# ---------------------------------------------------------------- ablation (stage 6)
def test_moe_without_metadata_has_only_image_tokens():
    cfg = load_config([ROOT / "configs/baselines/vit_small.yaml", ROOT / "configs/moe/D.yaml"],
                      ["model.pretrained=false", "moe.d_model=64", "moe.use_metadata=false"])
    m = build_model(cfg, meta_dim=34).eval()
    assert m.tokens.modalities == ["clin", "derm"] and not hasattr(m.tokens, "demo")
    assert len(m.aux_heads) == 2 and m.uses_metadata is False
    s = cfg["data"]["img_size"]
    batch = {"images": {v: torch.randn(2, 3, s, s) for v in ["clin", "derm"]}, "meta": torch.randn(2, 34)}
    with torch.no_grad():
        assert m(batch).shape == (2, NUM_CLASSES)
    assert set(m.last_explain) == {"gate_clin", "gate_derm"}


def test_stage6_variant_jobs_one_factor_and_folds():
    exp = _exp("stage6_ablation.yaml")
    jobs = run_grid.build_variant_jobs(exp, "configs/env/kaggle_t4.yaml", only_variants=["M0", "CD", "nosamp"])
    names = [j.name for j in jobs]
    assert names[:3] == ["swin_base_384__abl_M0__f0", "swin_base_384__abl_CD__f0", "swin_base_384__abl_nosamp__f0"]
    assert len(jobs) == 5 + 5 + 1                          # M0, CD: 5 fold; nosamp: fold 0
    cd = next(j for j in jobs if j.name == "swin_base_384__abl_CD__f3")
    cfg = load_config([ROOT / c for c in cd.configs], cd.sets)
    assert cfg["moe"]["use_metadata"] is False and cfg["train"]["folds"] == [3] and cfg["moe"]["d_model"] == 256
    ns = next(j for j in jobs if "nosamp" in j.name)
    assert load_config([ROOT / c for c in ns.configs], ns.sets)["train"]["sampler_q"] is None
    only = run_grid.build_variant_jobs(exp, None, only_variants=["E"], folds=[1, 2])
    assert [j.name for j in only] == ["swin_base_384__abl_E__f1", "swin_base_384__abl_E__f2"]


def test_stage7_backbone_jobs_same_recipe():
    exp = _exp("stage7_backbones.yaml")
    jobs = run_grid.build_variant_jobs(exp, "configs/env/colab_a100.yaml")
    assert len(jobs) == 16 and jobs[0].name == "swin_large_384__abl_M0__f0"
    assert "swin_base_384__abl_M0__f0" in [j.name for j in jobs]           # trùng tên stage 6 -> được dùng lại
    cfgs = {j.name: load_config([ROOT / c for c in j.configs], j.sets) for j in jobs}
    for name, cfg in cfgs.items():
        full = "__abl_M0__" in name
        assert cfg["model"]["name"] == ("moe" if full else "image"), name
        assert cfg["train"]["lr"] == 5e-5 and cfg["train"]["sampler_q"] == 0.5 and cfg["model"]["dropout"] == 0.4
        assert cfg["model"]["drop_path_rate"] == 0.1 and cfg["train"]["backbone_lr_mult"] == 1.0
        assert cfg["train"]["batch_size"] * cfg["train"]["accum_steps"] == 64 and cfg["train"]["folds"] == [0]
    assert cfgs["dinov2_base_392__abl_img__f0"]["data"]["img_size"] == 392
    assert cfgs["dinov2_base_392__abl_M0__f0"]["model"].get("trainable_blocks") is None
    assert cfgs["swin_large_384__abl_M0__f0"]["train"]["batch_size"] == 8
    assert cfgs["resnet50_384__abl_img__f0"]["data"]["img_size"] == 384


@pytest.mark.parametrize("cfg_name", ["cnn_resnet50_384", "cnn_convnext_base_384", "dinov2_base_392"])
def test_stage7_new_backbones_build(cfg_name):
    cfg = load_config(ROOT / f"configs/baselines/{cfg_name}.yaml", ["model.pretrained=false", "data.img_size=112"])
    m = build_model(cfg).eval()
    batch = {"images": {v: torch.randn(1, 3, 112, 112) for v in ["clin", "derm"]}, "meta": torch.randn(1, 34)}
    with torch.no_grad():
        assert m(batch).shape == (1, NUM_CLASSES)


def test_class_thresholds_monotone_mapping():
    from milk10k.thresholds import apply_thresholds, fit_thresholds, nested_threshold_scores
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(NUM_CLASSES), size=300)
    y = p.argmax(1)
    t = np.full(NUM_CLASSES, 0.3)
    s = apply_thresholds(p, t)
    assert np.array_equal(s > 0.5, p > 0.3) and s.min() >= 0 and s.max() <= 1
    assert fit_thresholds(y, p).shape == (NUM_CLASSES,)
    scores, per_fold, nested = nested_threshold_scores(y, p, np.arange(300) % 3)
    assert nested and len(per_fold) == 3 and scores.shape == p.shape


def _fake_run(d, fold, rng, test_ids):
    from milk10k import CLASSES
    import json
    d.mkdir(parents=True)
    n = 60
    p = rng.dirichlet(np.ones(len(CLASSES)), size=n)
    y = np.arange(n) % len(CLASSES)
    oof = pd.DataFrame(p, columns=CLASSES)
    oof.insert(0, "lesion_id", [f"L{fold}_{i}" for i in range(n)])
    oof.insert(1, "fold", fold)
    oof.insert(2, "label", y)
    oof.to_csv(d / "oof.csv", index=False)
    tp = pd.DataFrame(rng.dirichlet(np.ones(len(CLASSES)), size=len(test_ids)), columns=CLASSES)
    tp.insert(0, "lesion_id", test_ids)
    tp.to_csv(d / "test_probs.csv", index=False)
    m = compute_metrics(y, p, "top1")
    (d / "metrics.json").write_text(json.dumps({"postprocess": "top1", "overall": {k: v for k, v in m.items()
                                                                                    if k != "per_class"}}))


import pandas as pd  # noqa: E402


def test_ablation_tables_end_to_end(tmp_path):
    import subprocess
    rng = np.random.default_rng(1)
    test_ids = [f"T{i}" for i in range(25)]
    for v, folds in [("M0", [0, 1, 2]), ("CD", [0, 1, 2]), ("E", [0])]:
        for f in folds:
            _fake_run(tmp_path / "runs" / f"swin_base_384__abl_{v}__f{f}", f, rng, test_ids)
    for name in ["swin_base_384__abl_img__f0", "resnet50_384__abl_M0__f0", "resnet50_384__abl_img__f0"]:
        _fake_run(tmp_path / "runs" / name, 0, rng, test_ids)               # stage 7: nhiều backbone
    out = tmp_path / "tables"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/ablation_tables.py"), "--dirs", str(tmp_path / "runs"),
                        "--out", str(out)], capture_output=True, text=True, encoding="utf-8",
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr[-2000:]
    md = (out / "ablation_tables.md").read_text(encoding="utf-8")
    assert "± " in md and "(3 fold" in md and "(1 fold)" in md
    for name in ["swin_base_384__abl_M0__cv3", "swin_base_384__abl_M0__cv3_thr", "swin_base_384__abl_CD__cv3"]:
        sub = pd.read_csv(out / "submissions" / name / "submission.csv")
        assert len(sub) == 25 and sub.iloc[:, 1:].to_numpy().max() <= 1
    assert (out / "thresholds_M0.csv").exists() and len(pd.read_csv(out / "table5_decision.csv")) == 3
    xl = pd.ExcelFile(out / "ablation_results.xlsx")
    assert {"1_SOTA", "3_Thanh_phan", "Tom_tat_variant", "Chi_tiet_fold", "Theo_lop", "Nguong_M0"} <= set(xl.sheet_names)
    t4 = pd.read_excel(xl, "4_Backbone")
    assert list(t4["Backbone"]) == ["ResNet-50", "Swin-B"] and t4["Δ (full − chỉ backbone)"].astype(str).str.match(r"[+-]?0\.").all()
    summ = pd.read_excel(xl, "Tom_tat_variant")
    assert list(summ["Variant"]) == ["M0", "CD", "E", "img"] and summ.loc[1, "Số fold"] == 3
    assert len(pd.read_excel(xl, "Chi_tiet_fold")) == 8 and len(pd.read_excel(xl, "Theo_lop")) == 4 * NUM_CLASSES


def test_amp_dtype_and_colab_env():
    from milk10k import engine
    engine.set_amp_dtype("bf16")
    assert engine.AMP_DTYPE is torch.bfloat16
    engine.set_amp_dtype("fp16")
    assert engine.AMP_DTYPE is torch.float16
    cfg = load_config([ROOT / "configs/baselines/swin_base_384.yaml", ROOT / "configs/env/colab_a100.yaml"])
    assert cfg["train"]["amp_dtype"] == "bf16" and cfg["model"]["grad_checkpointing"] is False
    assert cfg["train"]["batch_size"] * cfg["train"]["accum_steps"] == 64


def test_shared_dir_claims_between_machines(tmp_path):
    shared = tmp_path / "drive_outputs"
    assert run_grid.try_claim(shared, "r1", "may1:1") == "claimed"
    assert run_grid.try_claim(shared, "r1", "may2:7") == "busy"        # máy 1 đang chạy
    assert run_grid.try_claim(shared, "r1", "may1:1") == "claimed"     # chính máy 1 nhận lại được
    old = time.time() - run_grid.CLAIM_STALE_S - 60                    # máy 1 ngừng cập nhật quá lâu
    os.utime(run_grid.claim_path(shared, "r1"), (old, old))
    assert run_grid.try_claim(shared, "r1", "may2:7") == "claimed"
    run_grid.release_claim(shared, "r1")
    assert not run_grid.claim_path(shared, "r1").exists()
    done = shared / "r2"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    (done / "submission.csv").write_text("")
    assert run_grid.try_claim(shared, "r2", "may2:7") == "done"


def test_grid_worker_skips_runs_of_other_machine(tmp_path):
    shared = tmp_path / "drive_outputs"
    assert run_grid.try_claim(shared, "busy_run", "may_khac:1") == "claimed"   # máy khác đang chạy
    (shared / "done_run").mkdir(parents=True)
    (shared / "done_run" / "metrics.json").write_text("{}")
    (shared / "done_run" / "submission.csv").write_text("")
    jobs = [run_grid.Job("busy_run", [], []), run_grid.Job("done_run", [], [])]
    grid = run_grid.Grid(jobs, tmp_path / "out", time.time() + 3600, 0.01, 1, shared)
    grid.retry_busy = False                            # mặc định: run bị giữ được đưa về cuối hàng chờ thử lại
    grid.worker(None)                                  # không job nào được train
    assert [j.status for j in jobs] == ["busy_elsewhere", "done_elsewhere"]
    # Cùng máy (cùng hostname), tiến trình mới: nhận lại được run do chính máy này đánh dấu trước đó
    assert run_grid.try_claim(shared, "own_run", grid.owner) == "claimed"
    assert run_grid.try_claim(shared, "own_run", run_grid.Grid([], tmp_path / "o2", 0, 1, 1, shared).owner) == "claimed"


def test_grid_requeues_busy_run_until_claim_goes_stale(tmp_path, monkeypatch):
    shared = tmp_path / "drive_outputs"
    assert run_grid.try_claim(shared, "r", "may_khac") == "claimed"
    job = run_grid.Job("r", [], [])
    grid = run_grid.Grid([job], tmp_path / "out", time.time() + 3600, 0.0001, 0, shared)
    calls = []

    def fake_run(j, gpu):
        calls.append(j.name)
        j.status = "done"
    monkeypatch.setattr(grid, "run", fake_run)
    monkeypatch.setattr(run_grid, "CLAIM_STALE_S", 0.0)  # đánh dấu của máy khác coi như đã cũ ngay
    monkeypatch.setattr(run_grid.time, "sleep", lambda s: None)
    old = time.time() - 5
    os.utime(run_grid.claim_path(shared, "r"), (old, old))
    grid.worker(None)
    assert calls == ["r"] and job.status == "done"


import time  # noqa: E402


MGSP_VARIANTS = [[], ["mgsp.k_meta=0", "mgsp.k_static=4"], ["mgsp.attn_views=[derm]"], ["mgsp.use_cls=false"],
                 ["mgsp.joint=true"], ["mgsp.k_meta=4", "mgsp.k_static=4"]]


@pytest.mark.parametrize("backbone", ["vit_tiny_patch16_224", "swin_tiny_patch4_window7_224", "convnext_atto"])
@pytest.mark.parametrize("extra", MGSP_VARIANTS, ids=lambda e: ",".join(e) or "full")
def test_mgsp_forward(backbone, extra):
    cfg = load_config(ROOT / "configs" / "default.yaml",
                      ["model.pretrained=false", "model.name=mgsp", f"model.backbone={backbone}", "data.img_size=224",
                       "mgsp.n_heads=4", *extra])
    model = build_model(cfg, meta_dim=34).eval()
    batch = {"images": {v: torch.randn(2, 3, 224, 224) for v in ("clin", "derm")}, "meta": torch.randn(2, 34)}
    with torch.no_grad():
        assert model(batch).shape == (2, NUM_CLASSES)
    for k, t in model.last_explain.items():                  # 1 số mỗi mẫu -> cột oof.csv
        assert t.shape == (2,) and torch.isfinite(t).all(), k
    for w in model.last_attn.values():                        # bản đồ attention: mỗi query cộng lại bằng 1
        assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-4)
    if "mgsp.joint=true" in extra:
        assert torch.allclose(model.last_explain["mass_clin"] + model.last_explain["mass_derm"], torch.ones(2), atol=1e-4)
    groups = model.param_groups(1e-4, 0.5)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))


def test_stage8_grid_configs():
    """Mọi run của lưới stage 8 tạo được mô hình đúng loại (không tải trọng số)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import yaml
    from run_grid import build_variant_jobs
    from milk10k.utils import resolve_path
    exp = yaml.safe_load(open(ROOT / "experiments" / "stage8_mgsp.yaml", encoding="utf-8"))
    jobs = build_variant_jobs(exp, "configs/env/colab_a100.yaml")
    assert len(jobs) == 3 * 5 + 5
    for j in jobs:
        if not j.name.endswith("__f0"):
            continue
        cfg = load_config([resolve_path(c) for c in j.configs], [*j.sets, "model.pretrained=false"])
        assert cfg["data"]["img_size"] == 224 and cfg["train"]["sampler_q"] == 0.5
        model = build_model(cfg, meta_dim=34)
        want = {"R1": "ConcatMLP", "R2": "ConcatMLP"}.get(j.extra["variant"], "MGSP")
        assert type(model).__name__ == want, j.name


@pytest.mark.parametrize("backbone", ["vit_tiny_patch16_224", "swin_tiny_patch4_window7_224"])
def test_hmf_forward_loss_backward(backbone):
    """HMF: forward/loss/backward chạy, mọi tham số mới nhận gradient, đầu ra là log-xác suất hợp lệ."""
    cfg = load_config([ROOT / "configs" / "default.yaml", ROOT / "configs" / "moe" / "HMF.yaml"],
                      ["model.pretrained=false", f"model.backbone={backbone}", "data.img_size=224",
                       "moe.d_model=64", "hmf.attn_heads=4", "model.layer_decay=0.75"])
    model = build_model(cfg, meta_dim=34).train()
    model.set_class_prior(torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES))
    batch = {"images": {v: torch.randn(3, 3, 224, 224) for v in ("clin", "derm")}, "meta": torch.randn(3, 34)}
    out = model(batch)
    assert out.shape == (3, NUM_CLASSES)
    assert torch.allclose(out.softmax(-1).sum(-1), torch.ones(3), atol=1e-4)
    assert model.tokens.modalities == ["clin", "derm", "demo", "monet", "q_clin", "q_derm"]
    loss = model.compute_loss(out, torch.tensor([0, 3, 9]), torch.nn.CrossEntropyLoss())
    loss.backward()
    for name in ("early", "pool", "q_proj", "meta_query"):
        mod = getattr(model, name)
        assert all(p.grad is not None for p in mod.parameters()), name
    assert {"gate_q_clin", "ent_clin", "ent_derm"} <= set(model.last_explain)
    groups = model.param_groups(1e-4, 1.0)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    if backbone.startswith("vit"):                              # layer decay: lr giảm dần theo block
        lrs = [g["lr"] for g in groups[:-1]]
        assert lrs == sorted(lrs) and lrs[0] < lrs[-1] <= 1e-4


def test_derm_backbones_arch_and_conversion():
    """PanDerm/DermLIP dựng được kiến trúc ViT-B/16 (không tải trọng số); chuyển khoá PanDerm đúng định dạng timm."""
    from milk10k.models.derm_backbones import convert_panderm, create_dermlip, create_panderm
    enc = create_panderm(224, pretrained=False)
    fake = {}
    for k, v in enc.state_dict().items():                       # dựng checkpoint giả theo khoá PanDerm gốc
        k2 = k.replace(".ls1.gamma", ".gamma_1").replace(".ls2.gamma", ".gamma_2")
        if k2.endswith("attn.qkv.bias"):
            d = v.shape[0] // 3
            fake[k2.replace("qkv.bias", "q_bias")], fake[k2.replace("qkv.bias", "v_bias")] = v[:d], v[2 * d:]
        else:
            fake[k2] = v
    fake["teacher.x"] = torch.zeros(1)
    conv = convert_panderm(fake)
    missing, unexpected = enc.load_state_dict(conv, strict=False)
    assert not missing and not unexpected
    assert torch.equal(conv["blocks.0.attn.qkv.bias"][768:1536], torch.zeros(768))   # k không có bias
    for create in (create_panderm, create_dermlip):
        e = create(224, pretrained=False)
        assert e.num_features == 768 and e.forward_features(torch.randn(1, 3, 224, 224)).shape == (1, 197, 768)


def test_stage9_grid_configs():
    """Lưới stage 9: 7 cặp backbone x variant x 5 fold, đúng loại mô hình, đúng sampler / layer decay."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import yaml
    from run_grid import build_variant_jobs
    from milk10k.utils import resolve_path
    exp = yaml.safe_load(open(ROOT / "experiments" / "stage9_pretrain_hybrid.yaml", encoding="utf-8"))
    jobs = build_variant_jobs(exp, "configs/env/colab_a100.yaml")
    assert len(jobs) == 7 * 5
    assert all(j.name.endswith("__f0") for j in jobs[:7])          # fold 0 của mọi cặp chạy trước
    pairs = {j.name.rsplit("__f", 1)[0] for j in jobs}
    assert pairs == {"vit_base__abl_D", "panderm_base__abl_D", "dermlip_vit_b16__abl_D", "panderm_base__abl_HMF",
                     "dermlip_vit_b16__abl_HMF", "swin_base_384__abl_HMF", "swin_base_384__abl_q1"}
    for j in jobs[:7]:
        cfg = load_config([resolve_path(c) for c in j.configs], [*j.sets, "model.pretrained=false"])
        bb = j.name.split("__")[0]
        assert cfg["moe"]["d_model"] == 256 and cfg["model"]["arch"] == "D"
        assert cfg["train"]["sampler_q"] == (1.0 if j.extra["variant"] == "q1" else 0.5)
        assert cfg["model"].get("layer_decay") == (None if bb == "swin_base_384" else 0.75)
        assert cfg["data"]["img_size"] == (384 if bb == "swin_base_384" else 224)
        model = build_model(cfg, meta_dim=34)
        want = "HybridMetaFusion" if j.extra["variant"] == "HMF" else "MultimodalMoE"
        assert type(model).__name__ == want, j.name


@pytest.mark.parametrize("vit,cnn", [("vit_tiny_patch16_224", "convnext_atto"),
                                     ("swin_tiny_patch4_window7_224", "efficientnet_b0")])
def test_hybrid_moe_forward_loss_backward(vit, cnn):
    """Hybrid CNN + ViT: 6 token, mọi nhánh nhận gradient, mọi tham số nằm trong đúng 1 nhóm optimizer."""
    cfg = load_config([ROOT / "configs" / "default.yaml", ROOT / "configs" / "moe" / "HYB.yaml"],
                      ["model.pretrained=false", f"model.backbone={vit}", f"hybrid.cnn_backbone={cnn}",
                       "data.img_size=224", "moe.d_model=64"])
    model = build_model(cfg, meta_dim=34).train()
    assert type(model).__name__ == "HybridMoE"
    model.set_class_prior(torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES))
    batch = {"images": {v: torch.randn(3, 3, 224, 224) for v in ("clin", "derm")}, "meta": torch.randn(3, 34)}
    out = model(batch)
    assert out.shape == (3, NUM_CLASSES)
    assert torch.allclose(out.softmax(-1).sum(-1), torch.ones(3), atol=1e-4)
    assert model.tokens.modalities == ["clin", "derm", "demo", "monet", "clin_cnn", "derm_cnn"]
    model.compute_loss(out, torch.tensor([0, 3, 9]), torch.nn.CrossEntropyLoss()).backward()
    for mod in (model.cnn, model.cnn_proj, model.tokens.encoder):
        assert any(p.grad is not None for p in mod.parameters())
    assert {"gate_clin_cnn", "gate_derm_cnn", "gate_clin"} <= set(model.last_explain)
    groups = model.param_groups(1e-4, 0.5)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))


def test_stage10_grid_configs():
    """Lưới stage 10: 2 ViT x 2 CNN = 4 run fold 0, recipe M0 (d 256, sampler q0.5, 384 px)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import yaml
    from run_grid import build_variant_jobs
    from milk10k.utils import resolve_path
    exp = yaml.safe_load(open(ROOT / "experiments" / "stage10_hybrid.yaml", encoding="utf-8"))
    jobs = build_variant_jobs(exp, "configs/env/colab_a100.yaml")
    assert {j.name for j in jobs} == {"swin_base_384__abl_HC__f0", "swin_base_384__abl_HE__f0",
                                      "vit_base_384__abl_HC__f0", "vit_base_384__abl_HE__f0"}
    for j in jobs:
        cfg = load_config([resolve_path(c) for c in j.configs], [*j.sets, "model.pretrained=false"])
        assert cfg["model"]["name"] == "hybrid_moe" and cfg["model"]["arch"] == "D"
        assert cfg["moe"]["d_model"] == 256 and cfg["train"]["sampler_q"] == 0.5 and cfg["data"]["img_size"] == 384
        assert cfg["train"]["batch_size"] * cfg["train"]["accum_steps"] == 64 and cfg["train"]["lr"] == 5.0e-5
        assert cfg["train"]["backbone_lr_mult"] == 1.0 and cfg["model"]["drop_path_rate"] == 0.1
        want = "convnext_base" if "HC" in j.name else "tf_efficientnetv2_m"
        assert cfg["hybrid"]["cnn_backbone"].startswith(want)


@pytest.mark.parametrize("arch", ["F", "G"])
def test_token_moe_forward_loss_backward(arch):
    """F (top-k MoE) / G (Soft MoE) trên chuỗi 4 token: forward/loss/backward, expert nhận gradient, có cột expert_*."""
    cfg = load_config([ROOT / "configs" / "default.yaml", ROOT / "configs" / "moe" / f"{arch}.yaml"],
                      ["model.pretrained=false", "model.backbone=vit_tiny_patch16_224", "data.img_size=224",
                       "moe.d_model=64"])
    model = build_model(cfg, meta_dim=34).train()
    model.set_class_prior(torch.full((NUM_CLASSES,), 1.0 / NUM_CLASSES))
    batch = {"images": {v: torch.randn(3, 3, 224, 224) for v in ("clin", "derm")}, "meta": torch.randn(3, 34)}
    out = model(batch)
    assert out.shape == (3, NUM_CLASSES)
    assert torch.allclose(out.softmax(-1).sum(-1), torch.ones(3), atol=1e-4)
    loss = model.compute_loss(out, torch.tensor([0, 3, 9]), torch.nn.CrossEntropyLoss())
    loss.backward()
    experts = model.fusion.moe.experts if arch == "F" else model.fusion.experts
    assert all(any(p.grad is not None for p in e.parameters()) for e in experts) or arch == "F"
    assert (model.fusion.aux_loss is not None) == (arch == "F")
    assert set(model.last_explain) == {f"expert_{m}" for m in ("clin", "derm", "demo", "monet")}
    if arch == "G":                                             # Soft MoE: mọi expert đều nhận gradient (không route cứng)
        assert model.fusion.phi.grad is not None and model.fusion.phi.shape == (64, 4)


def test_stage11_grid_configs():
    """Lưới stage 11: 2 run fold 0 (TK, SM) trên Swin-B-384, recipe M0."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import yaml
    from run_grid import build_variant_jobs
    from milk10k.utils import resolve_path
    exp = yaml.safe_load(open(ROOT / "experiments" / "stage11_token_moe.yaml", encoding="utf-8"))
    jobs = build_variant_jobs(exp, "configs/env/kaggle_t4.yaml")
    assert [j.name for j in jobs] == ["swin_base_384__abl_TK__f0", "swin_base_384__abl_SM__f0"]
    for j in jobs:
        cfg = load_config([resolve_path(c) for c in j.configs], [*j.sets, "model.pretrained=false"])
        assert cfg["model"]["arch"] == ("F" if "TK" in j.name else "G")
        assert cfg["moe"]["d_model"] == 256 and cfg["train"]["sampler_q"] == 0.5 and cfg["data"]["img_size"] == 384
        assert cfg["train"]["batch_size"] * cfg["train"]["accum_steps"] == 64
        assert type(build_model(cfg, meta_dim=34)).__name__ == "MultimodalMoE"


# ---------------------------------------------------------------- stage 12 (TAIMMA camera-ready)
@pytest.mark.parametrize("groups,dim", [(None, 34), (["clinical"], 20), (["monet"], 14), (["monet", "clinical"], 34)])
def test_metadata_groups(groups, dim):
    cfg = load_config(ROOT / "configs" / "default.yaml")
    df = load_train_df(cfg)
    enc = MetadataEncoder(groups).fit(df)
    X = enc.transform(df)
    assert enc.dim == dim == X.shape[1] == len(enc.feature_names)
    back = MetadataEncoder().load_state_dict(enc.state_dict())       # checkpoint giữ nhóm trường
    assert back.feature_names == enc.feature_names
    old = MetadataEncoder().load_state_dict({"age_mean": 1.0, "age_std": 1.0})   # checkpoint cũ -> 34 chiều
    assert old.dim == 34
    with pytest.raises(ValueError):
        MetadataEncoder(["demo"])


@pytest.mark.parametrize("shared", [False, True])
def test_metablock_forward_backward(shared):
    cfg = load_config(ROOT / "configs" / "default.yaml",
                      ["model.pretrained=false", "model.name=metablock", "model.backbone=vit_tiny_patch16_224",
                       "data.img_size=224", f"metablock.shared={str(shared).lower()}", "metablock.module_lr_mult=10"])
    model = build_model(cfg, meta_dim=20)
    batch = {"images": {v: torch.randn(3, 3, 224, 224) for v in ("clin", "derm")}, "meta": torch.randn(3, 20)}
    out = model(batch)
    assert out.shape == (3, NUM_CLASSES)
    out.sum().backward()
    assert all(p.grad is not None for p in model.blocks.parameters())
    for k, t in model.last_explain.items():
        assert t.shape == (3,) and torch.isfinite(t).all(), k
    groups = model.param_groups(1e-4, 1.0)
    assert sum(len(g["params"]) for g in groups) == len(list(model.parameters()))
    assert [g["lr"] for g in groups] == [1e-4, pytest.approx(1e-3), 1e-4]


def test_mgsp_module_lr_mult():
    cfg = load_config(ROOT / "configs" / "default.yaml",
                      ["model.pretrained=false", "model.name=mgsp", "model.backbone=vit_tiny_patch16_224",
                       "data.img_size=224", "mgsp.n_heads=4", "mgsp.module_lr_mult=10"])
    model = build_model(cfg, meta_dim=34)
    enc, mod, head = model.param_groups(5e-5, 1.0)
    assert enc["lr"] == 5e-5 and mod["lr"] == pytest.approx(5e-4) and head["lr"] == 5e-5
    assert len(head["params"]) == len(list(model.head.parameters()))
    assert sum(len(g["params"]) for g in (enc, mod, head)) == len(list(model.parameters()))


def test_stage12_grid_configs():
    """Lưới stage 12: 4 variant x 5 fold, đúng mô hình, đúng số chiều metadata, cùng recipe stage 8."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import yaml
    from run_grid import build_variant_jobs
    from milk10k.utils import resolve_path
    exp = yaml.safe_load(open(ROOT / "experiments" / "stage12_camera_ready.yaml", encoding="utf-8"))
    jobs = build_variant_jobs(exp, "configs/env/colab_a100.yaml")
    assert len(jobs) == 4 * 5
    df = load_train_df(load_config(ROOT / "configs" / "default.yaml"))
    want = {"R9": ("ConcatMLP", 20), "R10": ("ConcatMLP", 14), "R11": ("MGSP", 34), "R12": ("MetaBlockFusion", 34)}
    for j in jobs:
        if not j.name.endswith("__f0"):
            continue
        cfg = load_config([resolve_path(c) for c in j.configs], [*j.sets, "model.pretrained=false"])
        assert cfg["data"]["img_size"] == 224 and cfg["train"]["sampler_q"] == 0.5
        assert cfg["train"]["lr"] == 5e-5 and cfg["train"]["backbone_lr_mult"] == 1.0 and cfg["model"]["dropout"] == 0.4
        dim = MetadataEncoder(cfg["data"].get("meta_groups")).fit(df).dim
        name, d = want[j.extra["variant"]]
        assert dim == d, j.name
        model = build_model(cfg, meta_dim=dim)
        assert type(model).__name__ == name and model.uses_metadata, j.name
