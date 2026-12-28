"""Offline integration tests for the calibration builder and Auto-Merge."""
import hashlib
import io
import json
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from PIL import Image
from backends.smb.smb.data import input_record
from scripts import auto_merge as auto, prepare_calib as calib


def png():
    stream = io.BytesIO()
    Image.new("RGB", (4, 4), "blue").save(stream, "PNG")
    return stream.getvalue()


class Workspace(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory(prefix="merge test ")
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()

    def write(self, rows, name="train"):
        path = self.root / (name + ".jsonl")
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path


class Calibration(Workspace):
    def test_registry_and_all_formatters(self):
        expected = {"reasoning", "code", "ocr", "gui", "grounding", "translation",
                    "medical_text", "medical_vl", "general_vqa", "general_anchor"}
        self.assertEqual(set(calib.DOMAIN_REGISTRY), expected)
        image = self.root / "image.png"
        image.write_bytes(png())
        src = {"src": "https://example.invalid/image"}
        example = dict(question="ask", problem="implement", instruction="find", context="passage",
                       opa="a", opb="b", opc="c", opd="d", choices=["yes", "no"], image=src,
                       translation={"en": "hello", "zh": "你好"}, images=[src],
                       texts=[{"user": "describe", "assistant": "SECRET"}],
                       **{field: "SECRET" for field in calib.REFERENCE_KEYS})
        for domain, spec in calib.DOMAIN_REGISTRY.items():
            for source in spec.get("sources", [spec]):
                with self.subTest(domain=domain, dataset=source["dataset"]):
                    self.assertEqual(source["split"], "train")
                    self.assertTrue(source["config"] and source["license"])
                    raw = example.copy()
                    if domain == "general_anchor" and source["modality"] == "MLLM":
                        del raw["instruction"]
                    prompt, url = calib.format_row(domain, raw)
                    self.assertEqual(bool(url), source["modality"] == "MLLM")
                    row = dict(question=prompt, images=[str(image)] if url else [])
                    self.assertFalse(row.keys() & calib.REFERENCE_KEYS)
                    self.assertNotIn("SECRET", json.dumps(row))
                    self.assertFalse(input_record(row, domain, "train", 1)["reference_answer_consumed"])
        for domain, text in [("gui", "Locate the UI element described as: find"),
                             ("medical_text", "A. a\nB. b\nC. c\nD. d"), ("general_vqa", "A. yes\nB. no"),
                             ("general_anchor", "find\n\nContext:\npassage"), ("code", "implement")]:
            self.assertIn(text, calib.format_row(domain, example)[0])
        for i, (source, target) in enumerate([("hello", "你好"), ("你好", "hello")]):
            question, _ = calib.format_row("translation", example, i)
            self.assertTrue(question.endswith(source))
            self.assertNotIn(target, question)

    def test_rows_retry_and_limits(self):
        transient = HTTPError("", 429, "", {}, None)
        with patch.dict("os.environ", HF_TOKEN="dummy"), patch.object(calib.time, "sleep") as delay, \
                patch.object(calib, "urlopen", side_effect=[transient, io.BytesIO(b"{}")]) as fetch:
            calib.fetch_rows_page("org/data", "default", "train", 5, 999)
            delay.assert_called_once_with(1)
            request = fetch.call_args.args[0]
            self.assertEqual(parse_qs(urlsplit(request.full_url).query)["length"], ["100"])
            self.assertEqual(request.get_header("Authorization"), "Bearer dummy")
            self.assertEqual(request.get_header("User-agent"), "UniMerge-PrepareCalib/1.1")

    def test_pack_and_anchor(self):
        def page(dataset, config, split, offset, length, timeout):
            self.assertEqual(split, "train")
            rows = []
            for n in range(offset, offset + length):
                src = {"src": f"https://example.invalid/{n}"}
                if config == "vqav2":
                    row = dict(images=[src], texts=[dict(user=str(n), assistant="SECRET")])
                elif dataset.startswith("databricks"):
                    row = dict(instruction=str(n), response="SECRET")
                else:
                    row = dict(question=str(n), image=src, answers=["SECRET"])
                rows.append({"row": row})
            return {"num_rows_total": 8, "rows": rows}

        def image(url, timeout):
            return b"broken" if url.endswith("/1") else png()

        with patch.object(calib, "fetch_rows_page", page), patch.object(calib, "download", image):
            for domain in ("ocr", "general_anchor"):
                entry = calib.prepare_domain(domain, self.root, samples=4)
                path = Path(entry["jsonl_path"])
                self.assertTrue(calib.validate_jsonl(path, 4, strict_answer_free=True)["ok"])
                self.assertEqual(entry["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertNotIn("SECRET", path.read_text())
                records = list(map(json.loads, path.read_text().splitlines()))
                self.assertEqual(sum(bool(r["images"]) for r in records), 4 if domain == "ocr" else 2)
                for n, record in enumerate(records):
                    input_record(record, domain, path, n)
                    for name in record["images"]:
                        self.assertTrue(Path(name).is_absolute())
                        with Image.open(name) as img:
                            self.assertEqual(img.size, (4, 4))
                            img.verify()
                with self.assertRaises(FileExistsError):
                    calib.prepare_domain(domain, self.root, samples=4)
                again = calib.prepare_domain(domain, self.root, samples=4, overwrite=True)
                self.assertEqual(again["sha256"], entry["sha256"])
        self.assertEqual(set(json.loads((self.root / "manifest.json").read_bytes())), {"ocr", "general_anchor"})

    def test_import_mergebench(self):
        image_dir = self.root / "image"
        image_dir.mkdir()
        for name in ("a.png", "b.png"):
            (image_dir / name).write_bytes(png())
        (self.root / "3k").mkdir()
        query = "First <image> then <image> — compare."
        source = self.write([
            dict(query="<image>click", system="UI", images=["image/a.png"], response="SECRET", bbox=[1]),
            dict(messages=[dict(role="user", content=query), dict(role="assistant", content="SECRET"),
                           dict(role="user", content="follow-up")], images=["image/b.png", "image/a.png"]),
            dict(query="Conversation: SECRET", history_turns=1, images=["image/b.png"]),
        ], "3k/sample")
        original = source.read_bytes()
        out = self.root / "calib"
        result = subprocess.check_output([sys.executable, calib.__file__, "--import-mergebench",
                                          str(source), "--out", str(out), "--json"], cwd=out.parent)
        target = out / source.name
        self.assertEqual(json.loads(result), [dict(path=str(target), imported=2, skipped_history=1)])
        a, b = str(image_dir / "a.png"), str(image_dir / "b.png")
        self.assertEqual(list(map(json.loads, target.read_bytes().splitlines())), [
            dict(question="<image>click", system="UI", images=[a]),
            dict(question=query, images=[b, a]),
        ])
        self.assertTrue(calib.validate_jsonl(target, 2, strict_answer_free=True)["ok"])
        for existing in (source.parent, out):
            with self.assertRaises(FileExistsError):
                calib.import_mergebench(source, existing)
        self.assertEqual(source.read_bytes(), original)

    def test_import_mergebench_path_and_row_errors(self):
        root = self.root / "dataset"
        root.mkdir()
        (root / "ok.png").write_bytes(png())
        outside = self.root / "outside.png"
        outside.write_bytes(png())
        (root / "link.png").symlink_to(outside)
        (root / "bad.png").write_bytes(b"bad")
        good = dict(query="<image>ask", images=["ok.png"])
        out = self.root / "calib"
        for images in ([], "ok.png", ["missing"], ["bad.png"], ["../outside.png"],
                       [str(outside)], ["link.png"], ["ok.png", "ok.png"]):
            with self.subTest(images=images):
                source = self.write([good, dict(good, images=images)])
                with self.assertRaisesRegex(ValueError, "line 2"):
                    calib.import_mergebench(source, out, root)
                self.assertFalse((out / source.name).exists())

    def test_import_mergebench_batch_conflicts(self):
        out = self.root / "calib"
        out.mkdir()
        (out / "existing.jsonl").write_text("keep")
        (self.root / "image.png").write_bytes(png())
        source = self.write([dict(query="<image>ask", images=["image.png"])])
        for extra, reason in [(["1k/train.jsonl"], "Duplicate filenames"),
                              (["existing.jsonl"], "exists"), (["--overwrite"], "overwrite"),
                              (["--samples", "16"], "all eligible rows")]:
            with self.subTest(extra=extra):
                result = subprocess.run([sys.executable, calib.__file__, "--out", str(out),
                                         "--image-root", str(self.root), "--import-mergebench",
                                         str(source), *extra], capture_output=True, text=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn(reason, result.stderr)
                self.assertFalse((out / source.name).exists())
                self.assertEqual((out / "existing.jsonl").read_text(), "keep")

    def test_validator_parity(self):
        broken = self.root / "broken.png"
        broken.write_bytes(b"bad")
        for row in [None, {"question": " "}, {"query": "ask", "images": {}},
                    {"question": "ask", "images": ["relative.png"]},
                    {"question": "<image> <image> count", "images": [str(broken)]},
                    {"question": "<image>", "images": [str(broken)]},
                    {"question": "x", "messages": []}, {"query": "x", "system": 1}]:
            with self.assertRaises(ValueError):
                input_record(row, "a", "train", 1)
            self.assertFalse(calib.validate_jsonl(self.write([row]), check_images=False)["ok"])
        path = self.write([{"query": "ask", "images": [str(broken)]}])
        self.assertFalse(calib.validate_jsonl(path)["ok"])
        self.assertTrue(calib.validate_jsonl(path, check_images=False)["ok"])
        path.write_bytes(b'bad\n\xff\n')
        self.assertFalse(calib.validate_jsonl(path)["ok"])
        path = self.write([{"query": ["ask"]}, {"question": "ask"},
                           {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "ask"},
                                         {"role": "assistant", "content": "secret"}]}])
        self.assertEqual(calib.validate_jsonl(path)["duplicates"], 1)
        self.assertFalse(calib.validate_jsonl(path, 3)["ok"])
        self.assertTrue(calib.validate_jsonl(path, 2)["ok"])
        self.assertFalse(calib.validate_jsonl(path, strict_answer_free=True)["ok"])
        for key in calib.REFERENCE_KEYS:
            path = self.write([{"question": "x", key: "secret"}])
            self.assertTrue(calib.validate_jsonl(path)["warnings"])
            self.assertFalse(calib.validate_jsonl(path, strict_answer_free=True)["ok"])


class Planner(Workspace):
    def test_discovery(self):
        self.assertGreaterEqual(len(auto.load_radar_catalog()), 294)
        def find(*args):
            return auto.discover(auto.parser().parse_args(["discover", "--limit", "500", *args]))
        allow = ["--license-allow", "apache-2.0,mit"]
        for term in ["llamaindex/OCRia-1", "AfriqueQwen3.5"]:
            self.assertTrue(find("--query", term))
            self.assertFalse(find("--query", term, *allow))
        results = find("--base", "qwen3.5-9b", "--domain", "ocr_doc_chart,gui_web",
                       "--modality", "MLLM", "--sort", "likes", *allow)
        self.assertTrue(results)
        self.assertEqual(results, sorted(results, key=lambda r: -r["likes"]))
        for row in results:
            self.assertIn("Qwen3.5-9B", row["verifiedBase"])
            self.assertEqual(row["modality"], "MLLM")
            self.assertIn(row["calibration_domain"], ("ocr", "gui"))
            self.assertIn(row["lic"].lower(), ("mit", "apache-2.0"))

    def test_license_and_routing(self):
        for status, tokens in [("permissive", ["Apache-2.0", "mit"]), ("attribution", ["cc-by-4.0"]),
                               ("restricted", ["ocria-1", "OpenRAIL-M", "other", "CC-BY-NC-4.0"]),
                               ("unspecified", [None, "unknown", "Pending"])]:
            for token in tokens:
                self.assertEqual(auto.audit_license(token)["status"], status)
        domains = {r["domain"] for r in auto.load_radar_catalog()}
        self.assertEqual(domains, set(auto.ROUTES) | {"medical_bio", "ecommerce"})
        for row in auto.load_radar_catalog():
            key = auto.infer_calibration_domain(domain=row["domain"], modality=row["modality"])
            self.assertIn(key, calib.DOMAIN_REGISTRY)
        for role, expected in [("med", "medical_vl"), ("code", "code"), ("doc", "ocr"),
                               ("math", "reasoning"), ("robo", "grounding"), ("screen", "gui"),
                               ("afrique", "translation"), ("omni", "general_vqa")]:
            self.assertEqual(auto.infer_calibration_domain(role, modality="MLLM"), expected)

    def checkpoint(self, name, visual):
        path = self.root / name
        path.mkdir()
        config = dict(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"], vision_config={})
        (path / "config.json").write_text(json.dumps(config))
        (path / "README.md").write_text("---\nlicense: mit\n---\n")
        keys = ["model.layers.0", "mtp.0"] + (["model.visual.x"] if visual else [])
        header = json.dumps({k: dict(dtype="U8", shape=[1], data_offsets=[i, i+1])
                             for i, k in enumerate(keys)}).encode()
        header += b" " * (-len(header) % 8)
        (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(len(keys)))
        return str(path)

    def test_strategies_and_launcher(self):
        paths = [self.checkpoint(name, visual) for name, visual in [("base", True), ("doc", True), ("code", False)]]
        common = ["plan", "--offline", "--base", paths[0], "--expert", "ocr=" + paths[1],
                  "--expert", "code=" + paths[2], "--calib-dir", str(self.root),
                  "--output", str(self.root / "run" / "model")]
        def build(*args):
            return auto.build_plan(auto.parser().parse_args(common + list(args)))
        plan = build()
        self.assertEqual(plan["samples_per_expert"], 256)
        self.assertEqual(plan["visual_policy"], "exclude_text_only")
        self.assertEqual([x["has_visual_weights"] for x in plan["experts"]], [True, False])
        self.assertEqual(plan["base"]["tensor_count"], 3)
        self.assertTrue(plan["base"]["has_mtp_weights"])
        self.assertEqual(plan["base"]["license"]["status"], "permissive")
        self.assertEqual(build("--dataset", "code=translation")["baseline"], "calibflow")
        self.assertEqual(build("--baseline", "cads-flow-irls")["baseline"], "cads-flow-irls")
        self.assertNotIn("general_anchor", build("--baseline", "calibflow", "--lambda-gen", "0")["merge_command"])
        for domain in ("ocr", "code", "general_anchor"):
            self.write([{"question": str(i)} for i in range(256)], domain)
        for objective, method in [("balanced", "cads-flow"), ("fast", "cads-flow"),
                                  ("general_retention", "calibflow"), ("data_free", "wudi")]:
            plan = build("--objective", objective)
            self.assertEqual(plan["baseline"], method)
            self.assertNotIn("--cads-gram-cache", plan["merge_command"])
            if method == "calibflow":
                self.assertIn("--lambda-gen 1.0", plan["merge_command"])
                self.assertNotIn("--calibflow-reweight-mode", plan["merge_command"])
                self.assertIn("general_anchor.jsonl", plan["merge_command"])
            if method == "wudi":
                self.assertNotIn("--dataset", plan["merge_command"])
                self.assertNotIn("--samples-per-expert", plan["merge_command"])
            run = subprocess.run([sys.executable, *shlex.split(plan["dry_run_command"])[1:]],
                                 cwd=auto.ROOT, capture_output=True, text=True, check=True)
            self.assertTrue(json.loads(run.stdout)["dry_run"])
        for invalid in [("--gpus", "1,1"), ("--expert", "base=/bad"), ("--dataset", "bad=code")]:
            with self.assertRaises(ValueError):
                build(*invalid)

    def test_index_and_remote_profiles(self):
        path = Path(self.checkpoint("sharded", False))
        index = {"weight_map": {"visual.encoder": "part.safetensors", "text": "part.safetensors"}}
        (path / "model.safetensors.index.json").write_text(json.dumps(index))
        profile = auto.profile_checkpoint(str(path), "ocr", [], True)
        self.assertFalse(profile["local_ready"])
        self.assertEqual(profile["tensor_count"], 2)
        self.assertTrue(profile["has_visual_weights"])
        (path / "model.safetensors").rename(path / "part.safetensors")
        (path / "config.json").write_text(json.dumps({"model_type": "different"}))
        self.assertTrue(auto.profile_checkpoint(str(path), "ocr", [], True)["architecture_mismatch"])
        metadata = dict(cardData={"license": "cc-by-4.0"}, tags=["image-text-to-text"], gated=True,
                        config={"architectures": ["Qwen3_5ForConditionalGeneration"]})
        with patch.object(auto, "urlopen", return_value=io.BytesIO(json.dumps(metadata).encode())):
            remote = auto.profile_checkpoint("example/model", "med", [], False)
        self.assertEqual(remote["license"]["status"], "attribution")
        self.assertEqual(remote["calibration_domain"], "medical_vl")
        self.assertTrue(remote["gated"])
        with patch.object(auto, "urlopen", side_effect=TimeoutError("timeout")):
            self.assertIn("unavailable", auto.profile_checkpoint("example/model", "code", [], False)["warnings"][0])

    def test_missing_only_and_explicit_execution(self):
        base = self.checkpoint("base", True)
        src = {name: self.checkpoint(name, False) for name in ("math", "code")}
        experts = self.root / "experts.json"
        experts.write_text(json.dumps(src))
        self.write([{"question": "existing"}], "reasoning")
        plan_file = self.root / "plan.json"
        args = auto.parser().parse_args(["plan", "--offline", "--base", base, "--experts-json", str(experts),
                                         "--calib-dir", str(self.root), "--samples-per-expert", "1",
                                         "--write-plan", str(plan_file), "--prepare-calib", "--run-dry-run"])
        plan = auto.build_plan(args)
        self.assertEqual(plan["parameter_scope"], "without-vision")
        self.assertIn("reasoning,code", plan["prepare_calib_command"])
        self.assertNotIn("reasoning", plan["prepare_missing_command"])
        def prepare(command):
            if "prepare_calib.py" in command:
                self.write([{"question": "implement"}], "code")
        with patch("sys.stdout", io.StringIO()), patch.object(auto, "invoke", side_effect=prepare) as launch:
            auto.run_plan(args)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(launch.call_args.args[0], plan["dry_run_command"])
            self.assertFalse(json.loads(plan_file.read_bytes())["missing_datasets"])
            args.execute = True
            launch.reset_mock()
            auto.run_plan(args)
            self.assertEqual([c.args[0] for c in launch.call_args_list], [plan["dry_run_command"], plan["merge_command"]])

    def test_pool_size_and_visual_policy(self):
        args = auto.parser().parse_args(["plan", "--base", "x", "--expert", "a=a", "--expert", "b=b"])
        pool = [dict(modality="MLLM", tier="general")] * 8
        self.assertEqual(auto.recommend_strategy(pool, args)["baseline"], "calibflow")
        self.assertEqual(auto.recommend_strategy(pool[:2], args)["visual_policy"], "include_all")
        self.assertEqual(auto.recommend_strategy(pool[:2], args)["baseline"], "cads-flow")

    def test_remote_execution_guard(self):
        args = auto.parser().parse_args(["plan", "--base", "Qwen/Qwen3.5-9B", "--offline", "--execute",
                                         "--expert", "ocr=OpenTensorLab/Qwen3.5-9B-Signature",
                                         "--expert", "code=Tesslate/OmniCoder-9B"])
        with patch.object(auto, "urlopen") as network, patch.object(auto, "invoke") as invoke, \
                patch("sys.stdout", io.StringIO()), self.assertRaisesRegex(ValueError, "hf download"):
            auto.run_plan(args)
        network.assert_not_called()
        invoke.assert_not_called()


if __name__ == "__main__":
    unittest.main()
