import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qwen4_pro as pro


FAKE_HARDWARE = {
    "gpu_name": "Test GPU", "vram_gb": 8.0, "ram_gb": 14.0,
    "unified": False, "cpu_threads": 16,
}


def args_for(**overrides):
    values = {
        "vram": 8.0, "ram": 14.0, "quant": "IQ2_XXS", "ctx": 32768,
        "kv": "q8_0", "threads": 16, "os_vram": 0.2, "os_ram": 4.5,
        "fit_target": 640, "safety_margin": 0.75, "depth": 4096, "generation": 16,
        "repetitions": 1, "warmup": False, "batch": 2048, "ubatch": 512,
    }
    values.update(overrides)
    return type("Args", (), values)()


class PlanTests(unittest.TestCase):
    def test_filled_context_commands_and_mode_specific_flags(self):
        with mock.patch.object(pro, "hardware_probe", return_value=FAKE_HARDWARE):
            plan = pro.make_plan(args_for(), "/models/test.gguf")
        # Exact per-layer packing + the 0.75 GiB safety margin.  This is the
        # largest split that leaves real headroom at 32K; the old average-size
        # math returned 19 and the 14/41 128K split was measured to OOM.
        self.assertEqual(plan["gpu_expert_layers"], 18)
        decode = pro.benchmark_command(plan, args_for(model="/models/test.gguf", llama_bench="/bin/llama-bench"), "static", "decode")
        prefill = pro.benchmark_command(plan, args_for(model="/models/test.gguf", llama_bench="/bin/llama-bench"), "static", "prefill")
        self.assertEqual(decode[decode.index("-d") + 1], "4096")
        self.assertEqual(decode[decode.index("-n") + 1], "16")
        self.assertNotIn("-pg", decode)
        self.assertEqual(prefill[prefill.index("-p") + 1], "4096")
        self.assertEqual(prefill[prefill.index("-n") + 1], "0")
        self.assertIn("-ot", decode)
        cpu_moe = pro.benchmark_command(plan, args_for(model="/models/test.gguf", llama_bench="/bin/llama-bench"), "cpu_moe", "decode")
        fit = pro.benchmark_command(plan, args_for(model="/models/test.gguf", llama_bench="/bin/llama-bench"), "fit", "decode")
        self.assertIn("-ncmoe", cpu_moe)
        self.assertNotIn("-ot", cpu_moe)
        self.assertNotIn("--moe-cache-mib", cpu_moe)
        self.assertIn("-fitt", fit)
        self.assertIn("-fitc", fit)

    def test_128k_split_avoids_the_measured_oom_configuration(self):
        with mock.patch.object(pro, "hardware_probe", return_value=FAKE_HARDWARE):
            plan = pro.make_plan(args_for(ctx=131072), "/models/test.gguf")
        # 14/41 at 128K was measured to CUDA-OOM at batch 2048 / ubatch 512
        # on the 8 GB RTX 5060.  The planner must stay below it.
        self.assertLess(plan["gpu_expert_layers"], 14)
        self.assertEqual(plan["gpu_expert_layers"], 12)

    def test_too_small_vram_fails_instead_of_emitting_oom_command(self):
        with mock.patch.object(pro, "hardware_probe", return_value=FAKE_HARDWARE):
            plan = pro.make_plan(args_for(vram=3, ctx=131072), "/models/test.gguf")
        self.assertFalse(plan["gpu_base_fits"])
        with self.assertRaisesRegex(ValueError, "does not fit"):
            pro.benchmark_command(plan, args_for(model="/models/test.gguf", llama_bench="/bin/llama-bench"), "static", "decode")


class BackendTests(unittest.TestCase):
    def test_cpu_fallback_is_invalid_on_nvidia(self):
        nvidia = dict(FAKE_HARDWARE, gpu_name="NVIDIA GeForce RTX 5060 Laptop GPU")
        self.assertFalse(pro.backend_is_valid("CPU", nvidia))
        self.assertTrue(pro.backend_is_valid("CUDA", nvidia))
        self.assertTrue(pro.backend_is_valid("", nvidia))

    def test_bundled_cudart_is_added_to_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "llama-bench"
            binary.write_bytes(b"")
            cudart = root / "cudart-cuda-12.8"
            cudart.mkdir()
            (cudart / "libcudart.so.12").write_bytes(b"")
            env = pro.benchmark_env(binary)
        self.assertIn(str(cudart), env["LD_LIBRARY_PATH"].split(":"))


class ModelTests(unittest.TestCase):
    def test_multishard_model_set_hash_and_missing_shard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "model-00001-of-00002.gguf"
            second = root / "model-00002-of-00002.gguf"
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            metadata = pro.model_metadata(first)
            self.assertEqual(len(metadata["files"]), 2)
            self.assertEqual(len(metadata["model_set_sha256"]), 64)
            second.unlink()
            with self.assertRaisesRegex(ValueError, "Missing model shard"):
                pro.model_file_set(first)


class ReportTests(unittest.TestCase):
    def test_report_separates_prefill_decode_and_keeps_failure(self):
        common = {
            "return_code": 0, "elapsed_s": 1.2,
            "telemetry": {"peak_gpu_used_mib": 123, "peak_process_rss_mib": 456, "process_disk_read_bytes": 789},
            "stdout_log": "stdout.log", "stderr_log": "stderr.log", "stderr_tail": "",
        }
        prefill = dict(common, label="static_prefill", mode="static", kind="prefill", status="completed", benchmark_records=[{
            "n_prompt": 4096, "n_gen": 0, "avg_ts": 800.0, "samples_ts": [800.0],
        }])
        decode = dict(common, label="static_decode", mode="static", kind="decode", status="completed", benchmark_records=[{
            "n_prompt": 0, "n_gen": 16, "n_depth": 4096, "avg_ts": 40.0, "samples_ts": [40.0],
        }])
        failed = dict(common, label="fit_decode", mode="fit", kind="decode", status="failed", return_code=1,
                      benchmark_records=None, stderr_tail="cudaMalloc failed: <private>")
        payload = {"created_at": "now", "results": [prefill, decode, failed], "metadata": {"model": {"entry_path": "<model>"}}}
        with tempfile.TemporaryDirectory() as tmp:
            paths = pro.write_reports(payload, tmp)
            report = Path(paths["html"]).read_text()
            self.assertIn("4112", report)
            self.assertIn("40.0", report)
            self.assertIn("800.0", report)
            self.assertIn("failed", report)
            self.assertIn("&lt;private&gt;", report)
            self.assertNotIn("<private>", report)
            with open(paths["csv"], newline="") as handle:
                rows = list(csv_reader(handle))
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[1]["total_context_tokens"], "4112")


def csv_reader(handle):
    import csv
    return csv.DictReader(handle)


class UtilityTests(unittest.TestCase):
    def test_diagnose_known_cuda_failure(self):
        findings = pro.diagnose_text("ggml_cuda_host_malloc: cudaMalloc failed: out of memory")
        self.assertEqual(findings[0]["title"], "CUDA VRAM exhaustion")
        self.assertTrue(any("-ub 256" in fix for fix in findings[0]["fixes"]))

    def test_run_one_preserves_json_and_logs(self):
        script = "import json; print(json.dumps([{'n_prompt': 0, 'n_gen': 2, 'n_depth': 4, 'avg_ts': 3.0}]))"
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pro, "read_gpu", return_value=None), \
                mock.patch.object(pro, "read_process", return_value={"rss_mib": 10.0, "read_bytes": 20}):
            result = pro.run_one([sys.executable, "-c", script], Path(tmp), "smoke", 10)
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["benchmark_records"][0]["avg_ts"], 3.0)
            self.assertTrue((Path(tmp) / "smoke.stderr.log").exists())


if __name__ == "__main__":
    unittest.main()
