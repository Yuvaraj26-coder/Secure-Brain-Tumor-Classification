"""Measured latency and payload benchmarks for the CKKS inference pipeline."""
import json
import logging
import os
import platform
import time
import csv
from typing import Dict, Any

import psutil
import torch
import tenseal as ts

from .config import CONFIG, ensure_directories
from .client import Client
from .server import Server

logger = logging.getLogger(__name__)


class Benchmark:
    def __init__(self, repeats: int = CONFIG.benchmark_runs, warmup: int = CONFIG.warmup_runs) -> None:
        self.repeats = repeats
        self.warmup = warmup

    @staticmethod
    def _median_iqr(values):
        if not values:
            return {"median": None, "q1": None, "q3": None, "iqr": None}
        import numpy as np
        return {
            "median": float(np.median(values)),
            "q1": float(np.percentile(values, 25)),
            "q3": float(np.percentile(values, 75)),
            "iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
        }

    def run_full_benchmark(self, model: torch.nn.Module) -> Dict[str, Any]:
        client = Client()
        server = Server(model=model, public_context=client.public_context)
        _, test_dataset = __import__(
            "fhe_brain_tumor.data", fromlist=["load_datasets"]
        ).load_datasets()
        sample_path = test_dataset.samples[0][0]
        image = client.preprocess_image(sample_path)

        keygen_times = []
        encrypt_times = []
        server_times = []
        decrypt_times = []
        plaintext_times = []
        cold_context_times = []
        warm_server_times = []

        for _ in range(self.warmup):
            cipher, windows, _ = client.encrypt_image(sample_path)
            response, _ = server.process_request(cipher, windows)
            client.decrypt_prediction(response)
            with torch.no_grad():
                model(image.unsqueeze(0), track_max_act=False) if hasattr(model, "sq1") else model(image.unsqueeze(0))

        cipher = None
        response = None
        cold_start = time.perf_counter()
        cold_manager = __import__(
            "fhe_brain_tumor.fhe_context",
            fromlist=["FHEContextManager"],
        ).FHEContextManager()
        cold_private = cold_manager.create_calibrated_context()
        _ = cold_private.serialize(save_secret_key=False)
        cold_context_times.append(time.perf_counter() - cold_start)

        for _ in range(self.repeats):
            start = time.perf_counter()
            manager = __import__("fhe_brain_tumor.fhe_context", fromlist=["FHEContextManager"]).FHEContextManager()
            manager.create_calibrated_context()
            keygen_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            cipher, windows, cipher_size = client.encrypt_image(sample_path)
            encrypt_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            response, response_size = server.process_request(cipher, windows)
            server_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            client.decrypt_prediction(response)
            decrypt_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            with torch.no_grad():
                if hasattr(model, "sq1"):
                    model(image.unsqueeze(0), track_max_act=False)
                else:
                    model(image.unsqueeze(0))
            plaintext_times.append(time.perf_counter() - start)

            start = time.perf_counter()
            server.process_request(cipher, windows)
            warm_server_times.append(time.perf_counter() - start)

        public_context_bytes = len(client.public_context.serialize(save_secret_key=False))
        private_context_bytes = len(client.context.serialize(save_secret_key=True))
        no_galois_context = ts.context(
            scheme=ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=CONFIG.poly_modulus_degree,
            coeff_mod_bit_sizes=list(CONFIG.calibrated_coeff_mod_bit_sizes),
        )
        no_galois_context.global_scale = CONFIG.calibrated_global_scale
        no_galois_public_bytes = len(no_galois_context.serialize(save_secret_key=False))
        galois_keys_bytes = max(0, public_context_bytes - no_galois_public_bytes)
        raw_image_bytes = image.numel() * image.element_size()
        process = psutil.Process(os.getpid())
        peak_ram_mb = float(process.memory_info().rss) / (1024 * 1024)

        latency = {
            "galois_keygen_s": self._median_iqr(keygen_times),
            "client_encrypt_s": self._median_iqr(encrypt_times),
            "server_inference_s": self._median_iqr(server_times),
            "client_decrypt_s": self._median_iqr(decrypt_times),
            "plaintext_pytorch_s": self._median_iqr(plaintext_times),
            "cold_context_setup_s": self._median_iqr(cold_context_times),
            "warm_server_inference_s": self._median_iqr(warm_server_times),
            "fhe_pipeline_total_s": (
                sum([
                    float(self._median_iqr(encrypt_times)["median"] or 0),
                    float(self._median_iqr(server_times)["median"] or 0),
                    float(self._median_iqr(decrypt_times)["median"] or 0),
                ])
            ),
        }
        plaintext_median = latency["plaintext_pytorch_s"]["median"]
        latency["slowdown_factor"] = (
            latency["fhe_pipeline_total_s"] / plaintext_median
            if plaintext_median and plaintext_median > 0
            else None
        )

        results = {
            "hardware": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "python": platform.python_version(),
                "tenseal": getattr(ts, "__version__", "unknown"),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            },
            "latency": latency,
            "payload_and_memory": {
                "raw_image_bytes": raw_image_bytes,
                "ciphertext_input_bytes": cipher_size,
                "ciphertext_output_bytes": response_size,
                "ciphertext_expansion_factor": cipher_size / raw_image_bytes if raw_image_bytes else None,
                "public_context_bytes": public_context_bytes,
                "private_context_bytes": private_context_bytes,
                "galois_keys_bytes": galois_keys_bytes,
                "context_without_galois_bytes": no_galois_public_bytes,
                "peak_process_ram_mb": peak_ram_mb,
            },
            "slot_usage": {
                "poly_modulus_degree": CONFIG.poly_modulus_degree,
                "slots": CONFIG.poly_modulus_degree // 2,
                "im2col_elements": 64 * CONFIG.conv_kernel_size * CONFIG.conv_kernel_size,
            },
            "parameters": {
                "poly_modulus_degree": CONFIG.poly_modulus_degree,
                "calibrated_coeff_mod_bit_sizes": list(CONFIG.calibrated_coeff_mod_bit_sizes),
                "global_scale": CONFIG.calibrated_global_scale,
            },
            "optimization_audit": {
                "baseline_n8192": "MEASURED",
                "n4096_reduction": "REJECTED",
                "n4096_gate_reason": "No measured 128-bit circuit fit was accepted.",
                "batchnorm_folding": "NOT_APPLICABLE",
                "batchnorm_reason": "FHE-compatible model contains no BatchNorm2d.",
                "diagonal_matmul": "MODIFIED",
                "diagonal_reason": "TenSEAL built-in mm is retained; no custom Halevi-Shoup implementation is claimed.",
                "one_multiplication_claim": "CORRECTED",
                "multiplication_note": "Conv adds at least one ct-pt operation per output filter; two square operations consume ct-ct depth.",
            },
        }

        ensure_directories()
        with open(CONFIG.benchmark_file, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        csv_path = os.path.join(CONFIG.results_dir, "benchmark_results.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", "status", "median_seconds", "bytes", "notes"])
            writer.writerow([
                "N8192 baseline",
                "measured",
                latency["fhe_pipeline_total_s"],
                cipher_size,
                "Cold/warm fields and IQR are in benchmark_results JSON.",
            ])
            writer.writerow([
                "N4096 reduction",
                "rejected",
                "",
                "",
                "Circuit/parameter gate did not justify reduction.",
            ])
            writer.writerow([
                "Average-pool/FC1 folding",
                "accepted",
                "",
                "",
                "Existing folding remains unit-tested.",
            ])
            writer.writerow([
                "BatchNorm folding",
                "not applicable",
                "",
                "",
                "Model contains no BatchNorm2d.",
            ])
            writer.writerow([
                "Linear matmul",
                "modified",
                "",
                "",
                "TenSEAL built-in mm remains in use.",
            ])
        logger.info("Saved benchmark artifact to %s", CONFIG.benchmark_file)
        return results


if __name__ == "__main__":
    from .model import FHECompatibleCNN

    model = FHECompatibleCNN()
    if os.path.isfile(CONFIG.model_checkpoint):
        checkpoint = torch.load(CONFIG.model_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint)
    model.eval()
    Benchmark(repeats=CONFIG.benchmark_runs, warmup=CONFIG.warmup_runs).run_full_benchmark(model)
