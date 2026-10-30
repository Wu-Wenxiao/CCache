"""CPU checks for packaging interfaces; no model downloads or GPU use."""
import ast
import csv
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LauncherTests(unittest.TestCase):
    def command(self, integration, action, *extra):
        env = {k: v for k, v in os.environ.items() if k not in {
            'PROMPT_JSON', 'CKPT_DIR', 'WAN_ROOT', 'OUTPUT_DIR', 'QHAT_JSON',
            'CALIBRATION_CSV', 'GPUS_PER_NODE', 'SAMPLE_STEPS', 'SEED',
            'THRESHOLD', 'INIT_Q', 'TASK', 'SIZE', 'MODEL_ID'}}
        args = [sys.executable, str(ROOT/'tools/run.py'), integration, action,
                '--prompts', str(ROOT/'examples/prompts.json'),
                '--checkpoint', '/tmp/test-model', '--wan-root', '/tmp/test-wan',
                '--qhat', '/tmp/test-qhat.json', '--workers', '2', '--dry-run', *extra]
        result = subprocess.run(args, capture_output=True, text=True, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)
        return shlex.split(result.stdout.strip())

    def test_generation_commands_use_valid_downstream_flags(self):
        for integration in ['teacache-flux', 'teacache-wan', 'dicache-wan', 'dicache-flux']:
            actions = ['calibrate', 'infer', 'baseline', 'static'] if integration == 'dicache-flux' else ['calibrate', 'infer']
            for action in actions:
                with self.subTest(integration=integration, action=action):
                    command = self.command(integration, action)
                    index = next(i for i, value in enumerate(command) if value.endswith('.py'))
                    entry = Path(command[index])
                    self.assertTrue(entry.is_file())
                    tree = ast.parse(entry.read_text())
                    flags = {arg.value for node in ast.walk(tree)
                             if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                             and node.func.attr == 'add_argument'
                             for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
                    emitted = {v for v in command[index+1:] if v.startswith('--')}
                    self.assertFalse(emitted - flags, emitted - flags)
                    if action == 'infer' and integration.endswith('wan'):
                        self.assertIn('--nproc-per-node=2', command)
                    if action == 'calibrate' and integration.endswith('wan'):
                        self.assertNotIn('torch.distributed.run', command)

    def test_dicache_flux_defaults_and_parallelism(self):
        command = self.command('dicache-flux', 'infer')
        self.assertEqual(command[command.index('--num_inference_steps')+1], '30')
        self.assertEqual(command[command.index('--rel_l1_thresh')+1], '0.4')
        self.assertEqual(command[command.index('--aci_init_quantile_level')+1], '0.8')
        self.assertIn('--nproc-per-node=2', command)
        calibration = self.command('dicache-flux', 'calibrate')
        self.assertNotIn('torch.distributed.run', calibration)
        self.assertEqual(calibration[calibration.index('--task')+1], 'flux-dev')

    def test_dicache_flux_build_uses_own_schema(self):
        command = self.command('dicache-flux', 'build', '--csv', '/tmp/calibration.csv', '--', '--clip_nonneg')
        self.assertTrue(command[1].endswith('cp_aggregate_flux.py'))
        self.assertIn('--clip_nonneg', command)
        self.assertNotIn('torch.distributed.run', command)

    def test_forwarding_and_paths_with_spaces(self):
        command = self.command('teacache-flux', 'infer', '--output', '/tmp/output with spaces', '--', '--height', '512')
        self.assertIn(str(Path('/tmp/output with spaces').resolve()), command)
        self.assertEqual(command[-2:], ['--height', '512'])

    def test_wan_build_needs_no_model_dependencies(self):
        command = self.command('teacache-wan', 'build', '--csv', '/tmp/calibration.csv')
        self.assertTrue(command[1].endswith('build_wan_qhat.py'))
        self.assertNotIn('torch.distributed.run', command)


class CalibrationTests(unittest.TestCase):
    def test_dicache_flux_quantile_cli_signed_and_clipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'scores.csv'
            source.write_text('prompt_idx,step,cp_score\n0,1,-0.4\n1,1,-0.2\n0,2,0.1\n1,2,0.3\n')
            entry = ROOT/'integrations/dicache/flux/cp_aggregate_flux.py'
            for clipped in [False, True]:
                output = Path(tmp)/str(clipped)
                cmd = [sys.executable, str(entry), '--csv', str(source), '--output_dir', str(output), '--seed', '42', '--confidence_levels', '0.95']
                if clipped:
                    cmd.append('--clip_nonneg')
                result = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                bank = json.loads((output/'stepwise_q_hat_master_seed42.json').read_text())
                self.assertEqual(bank, {'0.95': [0.0, 0.0 if clipped else -0.2, 0.3]})

    def test_signed_score_conversion_preserves_original(self):
        spec = importlib.util.spec_from_file_location('convert_scores', ROOT/'tools/csv_to_true_cp.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp)/'raw.csv', Path(tmp)/'signed.csv'
            original = 'pred_diff,gt_diff,cp_score,prompt\n0.4,0.1,0,example\n0.1,0.5,0.4,example\n'
            source.write_text(original)
            counts = module.convert(source, target, False)
            self.assertEqual(counts, (2, 1, 0, 1))
            self.assertEqual(source.read_text(), original)
            with target.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(rows[0]['cp_score']), -0.3)
            with self.assertRaises(FileExistsError):
                module.convert(source, target, False)

    def test_original_wan_quantile_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp)/'scores.csv', Path(tmp)/'qhat.json'
            source.write_text('step,flow_type,cp_score\n2,even_cond,-0.2\n2,even_cond,0.3\n3,odd_uncond,-0.1\n3,odd_uncond,0.2\n')
            result = subprocess.run([sys.executable, str(ROOT/'tools/build_wan_qhat.py'), str(source), '--output', str(target), '--levels', '0.95'], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(target.read_text()), {'0.95': [0.0, 0.0, 0.3, 0.2]})

    def test_wan_builder_rejects_dicache_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)/'wrong.csv'
            source.write_text('step,flow_type,cp_score\n2,cond,0.2\n')
            result = subprocess.run([sys.executable, str(ROOT/'tools/build_wan_qhat.py'), str(source), '--output', str(Path(tmp)/'qhat.json')], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('even_cond/odd_uncond', result.stderr)


if __name__ == '__main__':
    unittest.main()
