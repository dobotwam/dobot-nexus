import subprocess
import sys
import tempfile
import unittest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest import mock

from dobot_nexus.modules.value import fusion
from dobot_nexus.modules.value.fusion import require_value_dependencies


class ValueDependenciesTest(unittest.TestCase):
    def test_config_and_factory_import_without_torch_or_transformers(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
sys.modules['torch'] = None
sys.modules['transformers'] = None
from dobot_nexus.modules.value.fusion import build_value_model
from dobot_nexus.modules.value.fusion.configuration import ValueModelConfig
""",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_network_processing_and_losses_do_not_import_model_or_job_layers(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                """
import sys
for name in ('dobot_nexus.models', 'dobot_nexus.training', 'dobot_nexus.data',
             'dobot_nexus.algorithms',
             'transformers', 'lerobot'):
    sys.modules[name] = None
from dobot_nexus.modules.value.fusion.modeling_fusion import DobotValueFusion
from dobot_nexus.modules.value.fusion.processing import FusionProcessor
from dobot_nexus.modules.value.losses import categorical_loss
from dobot_nexus.modules.value.distributions import expected_value
""",
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_dependency_error_identifies_the_shared_installation_entry(self):
        with tempfile.TemporaryDirectory() as directory:
            installed_module = Path(directory) / "site-packages" / "fusion" / "__init__.py"
            for installed in ("0.0", None):
                with (
                    self.subTest(installed=installed),
                    mock.patch.object(fusion, "__file__", str(installed_module)),
                    mock.patch(
                        "importlib.metadata.version",
                        return_value=installed,
                        side_effect=PackageNotFoundError("transformers")
                        if installed is None
                        else None,
                    ),
                    self.assertRaises(ImportError) as error,
                ):
                    require_value_dependencies()
                self.assertIn(
                    str(installed_module.with_name("requirements.txt")), str(error.exception)
                )
                self.assertIn(f"found {installed or 'missing'}", str(error.exception))

    def test_b300_fusion_planner_failure_disables_cudnn_once(self):
        torch = mock.Mock()
        torch.cuda.is_available.return_value = True
        torch.cuda.is_bf16_supported.return_value = True
        torch.cuda.get_device_capability.return_value = (10, 3)
        torch.backends.cuda.cudnn_sdp_enabled.return_value = True
        torch.backends.cudnn.is_available.return_value = True
        planner = torch.ops.aten._scaled_dot_product_cudnn_attention
        planner.side_effect = RuntimeError("cuDNN frontend: no execution plan")
        modules = {"torch": torch, "dobot_nexus.models": None, "dobot_nexus.algorithms": None}
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(fusion, "_sdpa_configured", False),
            self.assertLogs(fusion.__name__, level="WARNING"),
        ):
            fusion.configure_cuda_sdpa_for_fusion()
            fusion.configure_cuda_sdpa_for_fusion()
        torch.zeros.assert_called_once_with((1, 1, 1, 72), device="cuda", dtype=torch.bfloat16)
        q = torch.zeros.return_value
        torch.nn.functional.scaled_dot_product_attention.assert_called_once_with(q, q, q)
        planner.assert_called_once_with(q, q, q, None, False)
        torch.backends.cuda.enable_cudnn_sdp.assert_called_once_with(False)
