import argparse
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_all


def configuration(root: Path) -> dict:
    values = {
        "project_root": root,
        "release_root": root,
        "ptbxl_root": root / "ptbxl",
        "melp_root": root / "MELP-main",
        "melp_weights": root / "model.safetensors",
        "melp_embeddings_root": root / "melp_outputs",
        "melp_linear_probe_root": root / "melp_probe",
        "zeta_root": root / "Zeta-main",
        "zeta_checkpoint": root / "best.pt",
        "zeta_outputs_root": root / "zeta_outputs",
        "fusion_preparation_root": root / "fusion_preparation",
        "fusion_datasets_root": root / "fusion_datasets",
        "fusion_training_root": root / "fusion_training",
        "flan_t5_snapshot_root": root / "flan_snapshot",
        "pipeline_log_root": root / "pipeline_logs",
        "temporary_root": root / "temporary",
        "reproduction_runs_root": root / "reproduction_runs",
        "conda_env": "melp_fusion",
        "device": "auto",
        "num_workers": 0,
        "melp_batch_size": 2,
        "zeta_batch_size": 3,
        "zeta_text_batch_size": 4,
        "fusion_batch_size": 5,
    }
    return values


def arguments(root: Path, *extra: str) -> argparse.Namespace:
    return run_all.parse_args(
        ["--config", str(root / "config.yaml"), "--no-conda-reexec", *extra]
    )


class OneClickEntryTests(unittest.TestCase):
    def test_01_argument_parsing(self):
        args = run_all.parse_args(
            [
                "--config",
                "config.yaml",
                "--resume",
                "--device",
                "cpu",
                "--force-stage",
                "melp",
            ]
        )
        self.assertTrue(args.resume)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.force_stage, ["melp"])

    def test_02_repository_root_location(self):
        self.assertEqual(
            run_all.REPOSITORY_ROOT,
            Path(run_all.__file__).resolve().parent,
        )
        self.assertTrue((run_all.REPOSITORY_ROOT / "run_all.py").is_file())

    def test_03_config_supports_chinese_and_space_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "含 中文 space"
            root.mkdir()
            values = configuration(root)
            path = root / "paths.local.yaml"
            path.write_text(
                "\n".join(
                    f'{key}: "{value}"' for key, value in values.items()
                ),
                encoding="utf-8",
            )
            loaded = run_all.load_config(path)
            self.assertEqual(loaded["release_root"], root.resolve())
            self.assertEqual(loaded["zeta_batch_size"], 3)

    def test_04_conda_reexec_preserves_arguments(self):
        original = [
            "--config",
            "x.yaml",
            "--resume",
            "--from-stage",
            "zeta",
            "--device",
            "cuda",
        ]
        command = run_all.build_reexec_command(
            "conda.exe", "melp_fusion", original
        )
        self.assertEqual(command[-len(original) :], original)
        self.assertEqual(command[:6], [
            "conda.exe",
            "run",
            "--no-capture-output",
            "-n",
            "melp_fusion",
            "python",
        ])

    def test_05_conda_infinite_recursion_is_blocked(self):
        with self.assertRaises(run_all.PipelineError):
            run_all.should_reexec(
                "melp_fusion", "base", False, True, False
            )

    def test_06_stage_order(self):
        self.assertEqual(
            run_all.selected_stages(None, None), run_all.STAGES
        )

    def test_07_from_stage(self):
        self.assertEqual(
            run_all.selected_stages("fusion_preparation", None),
            ("fusion_preparation", "fusion_training", "verify"),
        )

    def test_08_to_stage(self):
        self.assertEqual(
            run_all.selected_stages(None, "zeta"),
            ("preflight", "melp", "zeta"),
        )

    def test_09_dry_run_executes_no_subprocess(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(root, "--dry-run")
            pipeline = run_all.Pipeline(args, configuration(root), [])
            with mock.patch.object(
                run_all, "preflight", return_value={"status": "passed"}
            ), mock.patch.object(
                run_all, "command_is_valid", return_value=False
            ), mock.patch.object(
                run_all, "execute_command"
            ) as execute:
                self.assertEqual(pipeline.dry_run(), 0)
                execute.assert_not_called()

    def test_10_validate_only_does_not_run_models(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(root, "--validate-only")
            pipeline = run_all.Pipeline(args, configuration(root), [])
            report = {
                "status": "passed",
                "fusion_training": {"prediction_sets": 136},
            }
            with mock.patch.object(
                run_all, "validate_all", return_value=report
            ), mock.patch.object(
                run_all, "execute_command"
            ) as execute:
                self.assertEqual(pipeline.validate_only(), 0)
                execute.assert_not_called()

    def test_11_resume_skips_valid_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(
                root,
                "--resume",
                "--from-stage",
                "melp",
                "--to-stage",
                "melp",
            )
            pipeline = run_all.Pipeline(args, configuration(root), [])
            with mock.patch.object(
                run_all,
                "stage_is_valid",
                return_value=(True, "valid", {"status": "passed"}),
            ), mock.patch.object(
                run_all, "command_is_valid", return_value=True
            ), mock.patch.object(
                run_all, "execute_command"
            ) as execute:
                self.assertEqual(pipeline.run_pipeline(), 0)
                execute.assert_not_called()
                self.assertEqual(
                    pipeline.state["stages"]["melp"]["status"],
                    "skipped_validated",
                )

    def test_12_corrupt_or_missing_output_is_not_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            spec = run_all.CommandSpec(
                "melp.embedding.super_class",
                "melp",
                ("python", "script.py"),
                str(root),
                task="super_class",
            )
            self.assertFalse(
                run_all.command_is_valid(spec, configuration(root))
            )

    def test_13_expected_isca_block_is_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            blocked = root / "zeta_outputs" / "sub_class"
            blocked.mkdir(parents=True)
            (blocked / "blocked_report.json").write_text(
                json.dumps(
                    {
                        "status": "blocked",
                        "missing_class": "ISCA",
                    }
                ),
                encoding="utf-8",
            )
            spec = run_all.CommandSpec(
                "zeta.inference.sub_class",
                "zeta",
                ("python", "script.py"),
                str(root),
                task="sub_class",
                expected_nonzero=True,
            )
            self.assertTrue(
                run_all.command_is_valid(spec, configuration(root))
            )

    def test_14_unexpected_child_failure_stops_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(
                root,
                "--from-stage",
                "zeta",
                "--to-stage",
                "zeta",
            )
            pipeline = run_all.Pipeline(args, configuration(root), [])
            with mock.patch.object(
                run_all,
                "stage_is_valid",
                return_value=(False, "missing", None),
            ), mock.patch.object(
                run_all, "command_is_valid", return_value=False
            ), mock.patch.object(
                run_all, "execute_command", return_value=(7, 0.01)
            ):
                with self.assertRaises(run_all.PipelineError):
                    pipeline.run_pipeline()

    def test_15_pipeline_lock_is_created_and_released(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pipeline.lock"
            lock = run_all.PipelineLock(path, "test", [])
            lock.acquire()
            self.assertTrue(path.is_file())
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["pid"],
                __import__("os").getpid(),
            )
            lock.release()
            self.assertFalse(path.exists())

    def test_16_atomic_json_write_leaves_no_tmp(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.json"
            run_all.atomic_write_json(path, {"status": "passed"})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["status"],
                "passed",
            )
            self.assertFalse(path.with_name("state.json.tmp").exists())

    def test_17_completion_marker_can_be_verified(self):
        marker = (
            run_all.REPOSITORY_ROOT / "ONE_CLICK_PIPELINE_COMPLETE.json"
        )
        if marker.is_file():
            value = json.loads(marker.read_text(encoding="utf-8"))
            self.assertTrue(value["ONE_CLICK_PIPELINE_COMPLETE"])
        else:
            self.assertFalse(marker.exists())

    def test_18_subprocess_execution_does_not_use_shell_true(self):
        source = Path(run_all.__file__).read_text(encoding="utf-8")
        self.assertNotIn("shell=True", source)
        self.assertIn("subprocess.run(", source)
        self.assertIn("check=False", source)

    def test_19_config_values_reach_child_commands(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = configuration(root)
            args = arguments(root)
            commands = run_all.build_commands(config, args)
            command = next(
                item
                for item in commands
                if item.command_id == "melp.embedding.super_class"
            )
            self.assertIn("2", command.command)
            self.assertIn(str(config["melp_weights"]), command.command)
            zeta = next(
                item
                for item in commands
                if item.command_id == "zeta.inference.super_class"
            )
            self.assertIn("3", zeta.command)
            self.assertIn("4", zeta.command)

    def test_20_powershell_is_not_a_runtime_dependency(self):
        source = Path(run_all.__file__).read_text(encoding="utf-8").lower()
        self.assertNotIn(".ps1", source)
        self.assertNotIn("powershell", source)

    def test_21_fresh_run_and_resume_are_mutually_exclusive(self):
        with self.assertRaises(SystemExit):
            run_all.parse_args(
                [
                    "--config",
                    "config.yaml",
                    "--fresh-run",
                    "--run-id",
                    "x",
                    "--resume",
                ]
            )

    def test_22_fresh_run_requires_run_id(self):
        with self.assertRaises(SystemExit):
            run_all.parse_args(["--config", "config.yaml", "--fresh-run"])

    def test_23_fresh_run_never_overwrites_existing_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            existing = root / "reproduction_runs" / "taken"
            existing.mkdir(parents=True)
            args = arguments(root, "--fresh-run", "--run-id", "taken")
            with self.assertRaises(run_all.PipelineError):
                run_all.prepare_execution_config(
                    args, configuration(root)
                )

    def test_24_fresh_run_does_not_use_historical_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old_marker = root / "fusion_training" / "FUSION_EXPERIMENT_COMPLETE.json"
            old_marker.parent.mkdir(parents=True)
            old_marker.write_text('{"status":"complete"}', encoding="utf-8")
            args = arguments(root, "--fresh-run", "--run-id", "new")
            fresh, run_root = run_all.prepare_execution_config(
                args, configuration(root)
            )
            self.assertNotEqual(
                fresh["fusion_training_root"], old_marker.parent
            )
            self.assertTrue(
                run_all.is_within(fresh["fusion_training_root"], run_root)
            )

    def test_25_all_fresh_outputs_are_inside_run_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(root, "--fresh-run", "--run-id", "isolated")
            fresh, run_root = run_all.prepare_execution_config(
                args, configuration(root)
            )
            report = run_all.validate_fresh_output_isolation(fresh)
            self.assertEqual(report["status"], "passed")
            self.assertTrue(
                all(
                    run_all.is_within(Path(path), run_root)
                    for path in report["output_fields"].values()
                )
            )

    def test_26_pretrained_checkpoints_remain_allowed_external_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = configuration(root)
            args = arguments(root, "--fresh-run", "--run-id", "weights")
            fresh, _ = run_all.prepare_execution_config(args, base)
            self.assertEqual(fresh["melp_weights"], base["melp_weights"])
            self.assertEqual(
                fresh["zeta_checkpoint"], base["zeta_checkpoint"]
            )

    def test_27_computed_embedding_and_prediction_roots_are_new(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = configuration(root)
            args = arguments(root, "--fresh-run", "--run-id", "computed")
            fresh, run_root = run_all.prepare_execution_config(args, base)
            self.assertNotEqual(
                fresh["melp_embeddings_root"], base["melp_embeddings_root"]
            )
            self.assertNotEqual(
                fresh["zeta_outputs_root"], base["zeta_outputs_root"]
            )
            self.assertTrue(
                run_all.is_within(fresh["melp_embeddings_root"], run_root)
            )
            self.assertTrue(
                run_all.is_within(fresh["zeta_outputs_root"], run_root)
            )

    def test_28_resume_run_only_targets_the_named_isolated_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / "reproduction_runs" / "interrupted"
            target.mkdir(parents=True)
            args = arguments(root, "--resume-run", "interrupted")
            fresh, run_root = run_all.prepare_execution_config(
                args, configuration(root)
            )
            self.assertEqual(run_root, target.resolve())
            self.assertTrue(args.resume)
            self.assertEqual(fresh["fresh_run_root"], target.resolve())

    def test_29_child_commands_receive_fresh_output_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(root, "--fresh-run", "--run-id", "commands")
            fresh, run_root = run_all.prepare_execution_config(
                args, configuration(root)
            )
            commands = run_all.build_commands(fresh, args)
            melp = next(
                item
                for item in commands
                if item.command_id == "melp.embedding.super_class"
            )
            zeta = next(
                item
                for item in commands
                if item.command_id == "zeta.inference.super_class"
            )
            self.assertIn(str(run_root / "melp" / "embeddings"), " ".join(melp.command))
            self.assertIn(str(run_root / "zeta" / "reproduction"), " ".join(zeta.command))

    def test_30_final_result_printer_reports_all_tasks(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fields = [
                "task",
                "model",
                "AUROC_macro_mean",
                "AUROC_macro_std",
                "AUPRC_macro_mean",
                "AUPRC_macro_std",
                "F1_macro_mean",
                "F1_macro_std",
                "Accuracy_macro_mean",
                "Accuracy_macro_std",
            ]
            with (root / "paper_table_main.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for task in run_all.FUSION_TASKS:
                    for model in (
                        "M0_zeta_raw",
                        "M1_melp_global",
                        "M4_simple_concat",
                        "M6_evidence_gated",
                    ):
                        writer.writerow(
                            {
                                "task": task,
                                "model": model,
                                **{
                                    f"{metric}_{suffix}": value
                                    for metric in (
                                        "AUROC_macro",
                                        "AUPRC_macro",
                                        "F1_macro",
                                        "Accuracy_macro",
                                    )
                                    for suffix, value in (
                                        ("mean", 0.8),
                                        ("std", 0.01),
                                    )
                                },
                            }
                        )
            (root / "paper_table_mean_std.csv").write_text(
                "task,model\n", encoding="utf-8"
            )
            with (root / "bootstrap_comparisons.csv").open(
                "w", encoding="utf-8", newline=""
            ) as handle:
                fields_boot = [
                    "task",
                    "comparator",
                    "ci_2_5",
                    "ci_97_5",
                    "two_sided_bootstrap_p_value",
                ]
                writer = csv.DictWriter(handle, fieldnames=fields_boot)
                writer.writeheader()
                for task in run_all.FUSION_TASKS:
                    writer.writerow(
                        {
                            "task": task,
                            "comparator": "M1_melp_global_3seed_ensemble_mean",
                            "ci_2_5": 0.0,
                            "ci_97_5": 0.1,
                            "two_sided_bootstrap_p_value": 0.01,
                        }
                    )
            output = io.StringIO()
            with mock.patch("sys.stdout", output):
                run_all.print_core_results(root)
            self.assertIn("M6-M1 AUROC", output.getvalue())
            for task in run_all.FUSION_TASKS:
                self.assertIn(task, output.getvalue())

    def test_31_fresh_completion_marker_is_generated(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = configuration(root)
            args = arguments(root, "--fresh-run", "--run-id", "complete")
            fresh, run_root = run_all.prepare_execution_config(args, base)
            training = Path(fresh["fusion_training_root"])
            training.mkdir(parents=True, exist_ok=True)
            (training / "paper_table_main.csv").write_text(
                "task,model\n", encoding="utf-8"
            )
            manifest = {
                "input_fingerprint": "ABC",
                "legacy_result_sentinels_before": {
                    name: run_all.file_identity(path)
                    for name, path in run_all.legacy_result_sentinels(fresh).items()
                },
            }
            value = run_all.finalize_fresh_reproduction(
                fresh, args, {"status": "passed"}, manifest
            )
            marker = (
                run_root / "ONE_CLICK_FRESH_REPRODUCTION_COMPLETE.json"
            )
            self.assertTrue(marker.is_file())
            self.assertTrue(
                value["ONE_CLICK_FRESH_REPRODUCTION_COMPLETE"]
            )
            self.assertTrue((run_root / "output_manifest.json").is_file())

    def test_32_fresh_run_supports_windows_chinese_and_spaces(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "模型 融合"
            root.mkdir()
            args = arguments(root, "--fresh-run", "--run-id", "复现_001")
            with self.assertRaises(run_all.PipelineError):
                run_all.prepare_execution_config(args, configuration(root))
            args = arguments(root, "--fresh-run", "--run-id", "repro_001")
            _, run_root = run_all.prepare_execution_config(
                args, configuration(root)
            )
            self.assertIn("模型 融合", str(run_root))

    def test_33_interrupted_fresh_run_can_be_resumed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = arguments(root, "--fresh-run", "--run-id", "resume_me")
            fresh, run_root = run_all.prepare_execution_config(
                first, configuration(root)
            )
            (run_root / "pipeline_state.json").write_text(
                '{"stages":{"melp":{"status":"completed"}}}',
                encoding="utf-8",
            )
            resume = arguments(root, "--resume-run", "resume_me")
            resumed, resumed_root = run_all.prepare_execution_config(
                resume, configuration(root)
            )
            self.assertEqual(resumed_root, run_root)
            self.assertTrue(resume.resume)
            self.assertEqual(
                resumed["melp_embeddings_root"],
                fresh["melp_embeddings_root"],
            )

    def test_34_historical_result_sha256_stays_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = configuration(root)
            sentinel = root / "fusion_training" / "FUSION_EXPERIMENT_COMPLETE.json"
            sentinel.parent.mkdir(parents=True)
            sentinel.write_text('{"complete":true}', encoding="utf-8")
            args = arguments(root, "--fresh-run", "--run-id", "sha")
            fresh, _ = run_all.prepare_execution_config(args, base)
            before = {
                name: run_all.file_identity(path)
                for name, path in run_all.legacy_result_sentinels(fresh).items()
            }
            run_all.assert_legacy_sentinels_unchanged(
                fresh, {"legacy_result_sentinels_before": before}
            )
            self.assertEqual(
                before["fusion_training_complete"]["sha256"],
                run_all.sha256_file(sentinel),
            )

    def test_35_zeta_preflight_converts_hf_home_to_path(self):
        source = (
            run_all.REPOSITORY_ROOT
            / "src"
            / "zeta_reproduction"
            / "preflight_zeta_ptbxl.py"
        ).read_text(encoding="utf-8")
        self.assertIn("hf_hub = hf_home / \"hub\"", source)
        self.assertIn("hf_hub.glob(", source)
        self.assertNotIn("\"hub\".glob(", source)

    def test_36_code_revision_requires_resume_run(self):
        with self.assertRaises(SystemExit):
            run_all.parse_args(
                [
                    "--config",
                    "config.yaml",
                    "--allow-code-revision",
                ]
            )
        args = run_all.parse_args(
            [
                "--config",
                "config.yaml",
                "--resume-run",
                "interrupted",
                "--allow-code-revision",
            ]
        )
        self.assertTrue(args.allow_code_revision)

    def test_37_zeta_repeatability_uses_identical_singleton_batches(self):
        source = (
            run_all.REPOSITORY_ROOT
            / "src"
            / "zeta_reproduction"
            / "reproduce_zeta_ptbxl.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "first_embedding = encode_ecgs(\n"
            "                    loaded.model, ecg_array[:1], device",
            source,
        )
        self.assertNotIn(
            "np.max(np.abs(ecg_embeddings[:1] - repeat_embedding))",
            source,
        )

    def test_38_failed_zeta_smoke_h5_is_not_accepted_as_complete(self):
        import h5py
        import numpy as np

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = configuration(root)
            smoke = root / "zeta_outputs" / "smoke_super_10"
            smoke.mkdir(parents=True)
            with h5py.File(smoke / "predictions.h5", "w") as handle:
                handle.create_dataset(
                    "possibility_scores",
                    data=np.zeros((10, 5), dtype=np.float32),
                )
                handle.create_dataset(
                    "completed", data=np.ones(10, dtype=np.bool_)
                )
            spec = run_all.CommandSpec(
                "zeta.smoke.super_class.10",
                "zeta",
                ("python", "script.py"),
                str(root),
                task="super_class",
            )
            self.assertFalse(run_all.command_is_valid(spec, config))
            (smoke / "run_config.json").write_text(
                json.dumps(
                    {
                        "status": "completed",
                        "repeatability": {
                            "requested": True,
                            "passed": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(run_all.command_is_valid(spec, config))

    def test_39_stage_skip_requires_every_command_to_be_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = arguments(
                root,
                "--resume",
                "--from-stage",
                "zeta",
                "--to-stage",
                "zeta",
            )
            pipeline = run_all.Pipeline(args, configuration(root), [])
            with mock.patch.object(
                run_all,
                "stage_is_valid",
                return_value=(True, "aggregate valid", {"status": "passed"}),
            ), mock.patch.object(
                run_all, "command_is_valid", return_value=False
            ), mock.patch.object(
                run_all, "execute_command", return_value=(9, 0.01)
            ) as execute:
                with self.assertRaises(run_all.PipelineError):
                    pipeline.run_pipeline()
                execute.assert_called_once()


if __name__ == "__main__":
    unittest.main()
